"""程序入口与装配层。

三种运行模式，共用同一套流水线装配：
  python -m app.main                 图形界面（默认）
  python -m app.main --list-devices  列出 WASAPI 设备后退出
  python -m app.main --check         环境自检（依赖/设备/话术库/大模型）
  python -m app.main --no-ui         无界面模式，转写结果直接打控制台（调试用）

装配顺序是有讲究的：先建管道（队列/时钟），再加载模型（慢，几十秒），
最后才开采集。反过来做会让录音前几秒的音频堆在队列里，等模型就绪时已经过期。
"""

from __future__ import annotations

import argparse
import ctypes
import logging
import os
import queue
import sys
import threading

from .asr.base import ASREngine, create_engine
from .asr.worker import ASRWorker
from .audio.capture import AudioCaptureManager
from .audio.devices import (
    AudioDeviceError,
    describe_devices,
    enumerate_devices,
    resolve_pair,
)
from .audio.vad import EndpointSegmenter, SegmentationWorker
from .config import AppConfig, ensure_dirs, load_config
from .core.bus import EV_EMOTION, EV_STATUS, EV_SUGGESTION, EV_TRANSCRIPT, Bus
from .core.clock import SessionClock
from .core.lifecycle import Supervisor
from .core.orchestrator import LLMWorker, RecommendationWorker
from .core.session import SessionRecorder
from .kb.retriever import Retriever
from .llm.client import LLMClient
from .utils.log import setup_logging
from .utils.text import fmt_clock


class AppController:
    def __init__(self, cfg: AppConfig, log: logging.Logger) -> None:
        self.cfg = cfg
        self.log = log
        self.bus = Bus()
        self.clock = SessionClock()
        self.recorder = SessionRecorder()

        self.engine: ASREngine = create_engine(
            cfg.asr, str(cfg.path(cfg.asr.model_dir)), log
        )
        self.retriever = Retriever(
            cfg.kb, cfg.path(cfg.kb.dir), cfg.path(cfg.kb.index_dir), log
        )
        self.llm = LLMClient(cfg.llm, log)

        self.capture: AudioCaptureManager | None = None
        self.supervisor: Supervisor | None = None
        self.stop_event = threading.Event()
        self.rec_worker: RecommendationWorker | None = None
        self.window = None
        self._closed = False
        self._boot_thread: threading.Thread | None = None

    # ---------------- 启动 ----------------

    def boot_async(self) -> None:
        if self._boot_thread and self._boot_thread.is_alive():
            return
        self._boot_thread = threading.Thread(target=self._boot, name="boot", daemon=True)
        self._boot_thread.start()

    def _boot(self) -> None:
        if self.cfg.asr.backend == "api":
            self._status(f"连接在线语音识别：{self.engine.describe()}")
        else:
            self._status("加载语音识别模型…（首次运行需下载模型，可能数分钟）")
        try:
            self.engine.load()
        except Exception as exc:
            self.log.exception("模型加载失败")
            self._status(f"语音识别不可用：{exc}")
            return
        self._status(f"语音识别就绪：{self.engine.backend}")

        self._status("加载话术库…")
        try:
            self.retriever.ensure_ready()
        except Exception:
            self.log.exception("话术库加载失败")
        self._status(
            f"话术库：{self.retriever.stats.docs} 条"
            f"（语义检索{'开' if self.retriever.stats.vectors else '关'}）"
        )

        if not self.llm.available:
            self._status("大模型未配置，未命中的问题将只给出知识库片段")

        self.start_pipeline()

    def start_pipeline(self) -> None:
        if self.supervisor is not None or self._closed:
            return
        try:
            loopback, mic = resolve_pair(
                self.cfg.audio.loopback_device, self.cfg.audio.mic_device
            )
        except AudioDeviceError as exc:
            self.log.error("%s", exc)
            self._status(f"音频设备不可用：{exc}")
            return

        self.bus.configure(self.cfg.audio.queue_size)
        self.capture = AudioCaptureManager(
            self.cfg.audio, loopback, mic, self.bus, self.clock, self.log
        )
        try:
            self.capture.start()
        except Exception as exc:
            self.log.exception("采集启动失败")
            self._status(f"采集启动失败：{exc}")
            self.capture = None
            return

        self.stop_event = threading.Event()
        self.supervisor = Supervisor(self.log)

        seg_customer = EndpointSegmenter(self.cfg.audio, "customer", self.log)
        seg_agent = EndpointSegmenter(self.cfg.audio, "agent", self.log)

        self.supervisor.spawn(
            SegmentationWorker(
                "segment-customer", self.bus.audio_customer, self.bus.asr_in,
                seg_customer, self.stop_event, self.log,
            ).run,
            "segment-customer",
        )
        self.supervisor.spawn(
            SegmentationWorker(
                "segment-agent", self.bus.audio_agent, self.bus.asr_in,
                seg_agent, self.stop_event, self.log,
            ).run,
            "segment-agent",
        )
        self.supervisor.spawn(
            ASRWorker(
                self.engine, self.bus.asr_in, self.bus.segment_out,
                self.bus.metrics, self.stop_event, self.log,
            ).run,
            "asr-worker",
        )

        self.rec_worker = RecommendationWorker(
            self.cfg, self.bus, self.clock, self.retriever, self.llm,
            self.recorder, self.stop_event, self.log,
        )
        self.supervisor.spawn(self.rec_worker.run, "recommend-worker")
        self.supervisor.spawn(
            LLMWorker(
                self.bus, self.llm, self.recorder, self.stop_event,
                lambda: self.rec_worker.latest_customer_seq if self.rec_worker else 0,
                self.log,
            ).run,
            "llm-worker",
            # 守护线程：HTTP 调用可能卡到超时（8s），不能让它拖住进程退出
            daemon=True,
        )
        self.supervisor.start_all()
        self._status(
            f"监听中 | 客户声：{loopback.name} | 客服声：{mic.name}"
        )

    def stop_pipeline(self) -> None:
        if self.capture is not None:
            self.capture.stop()
            self.capture = None
        self.stop_event.set()
        self.bus.stop_all()
        if self.supervisor is not None:
            self.supervisor.join_all(2.0)
            self.supervisor = None
        # 清掉上一轮遗留的任务：切换设备后不该再上屏上一台设备采到的句子
        for q in (self.bus.asr_in, self.bus.segment_out, self.bus.llm_in):
            self.bus.drain(q)
        self.rec_worker = None
        self._status("已停止")

    # ---------------- 运行期操作 ----------------

    def apply_devices(self, loop_index: int | None, mic_index: int | None) -> None:
        self.log.info("切换设备：loopback=%s mic=%s", loop_index, mic_index)
        self.stop_pipeline()
        self.cfg.audio.loopback_device = loop_index
        self.cfg.audio.mic_device = mic_index
        self.start_pipeline()

    def reload_kb(self) -> None:
        def work() -> None:
            self._status("正在重建话术库索引…")
            try:
                fresh = Retriever(
                    self.cfg.kb, self.cfg.path(self.cfg.kb.dir),
                    self.cfg.path(self.cfg.kb.index_dir), self.log,
                )
                fresh.ensure_ready()
                self.retriever = fresh
                if self.rec_worker is not None:
                    self.rec_worker.retriever = fresh
                self._status(f"话术库已重建：{fresh.stats.docs} 条")
            except Exception as exc:
                self.log.exception("重建话术库失败")
                self._status(f"重建失败：{exc}")

        threading.Thread(target=work, name="kb-reload", daemon=True).start()

    def export_session(self) -> str:
        try:
            directory = self.cfg.path(self.cfg.runtime.session_export_dir)
            jsonl = self.recorder.export_jsonl(directory)
            self.recorder.export_srt(directory)
            self.recorder.export_markdown(directory)
            self._status(f"会话已导出：{jsonl.name}")
            return str(jsonl)
        except Exception as exc:
            self.log.exception("导出会话失败")
            self._status(f"导出失败：{exc}")
            return ""

    def open_settings(self) -> None:
        from .ui.settings_dialog import SettingsDialog

        if self.window is None:
            return
        SettingsDialog(self.window.root, self, self.cfg, self.log)

    # ---------------- 状态 ----------------

    @property
    def audio_running(self) -> bool:
        return self.capture is not None and self.capture.running

    def audio_levels(self) -> dict[str, float]:
        if self.capture is None:
            return {"customer": 0.0, "agent": 0.0}
        return dict(self.capture.levels)

    def list_devices(self):
        try:
            return enumerate_devices()
        except AudioDeviceError:
            return []

    def status_info(self) -> dict:
        info = {
            "kb_docs": self.retriever.stats.docs,
            "kb_vectors": self.retriever.stats.vectors,
            "asr": self.engine.backend if self.engine.loaded else "未就绪",
            "llm": self.llm.describe(),
        }
        if self.capture is not None:
            info["loopback_name"] = self.capture.loopback.name
            info["mic_name"] = self.capture.mic.name
        return info

    def status_line(self) -> str:
        m = self.bus.metrics.snapshot()
        parts = [
            fmt_clock(self.clock.now()),
            f"句 {m['segments']}",
            f"命中 {m['kb_hits']}",
            f"未命中 {m['kb_misses']}",
        ]
        if m["asr_ms_avg"]:
            parts.append(f"ASR {m['asr_ms_avg']:.0f}ms")
        if m["drop"]:
            parts.append(f"丢帧 {m['drop']}")
        if not self.audio_running:
            parts.append("未监听")
        return " | ".join(parts)

    def _status(self, text: str) -> None:
        self.log.info(text)
        self.bus.push_ui(EV_STATUS, text)

    # ---------------- 关闭 ----------------

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.log.info("正在关闭…")
        self.stop_pipeline()
        self.log.info("已关闭")


# ---------------- 运行模式 ----------------


def _enable_dpi_awareness() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def run_gui(cfg: AppConfig, log: logging.Logger) -> int:
    from .ui.window import FloatingWindow

    _enable_dpi_awareness()
    controller = AppController(cfg, log)
    window = FloatingWindow(cfg, controller.bus.ui, controller, log)
    controller.window = window
    controller.boot_async()
    try:
        window.run()
    finally:
        controller.shutdown()
    return 0


def run_headless(cfg: AppConfig, log: logging.Logger) -> int:
    controller = AppController(cfg, log)
    controller.boot_async()
    print("无界面模式，Ctrl+C 结束。转写结果实时输出：\n")
    try:
        while True:
            try:
                kind, payload = controller.bus.ui.get(timeout=0.4)
            except queue.Empty:
                continue
            if kind == EV_TRANSCRIPT:
                print(f"[{fmt_clock(payload.t_start)}] {payload.label}：{payload.text}")
            elif kind == EV_SUGGESTION:
                print(f"    → [{payload.source}] {payload.text}")
            elif kind == EV_EMOTION:
                print(f"    · 情绪：{payload.label} {payload.score}")
            elif kind == EV_STATUS:
                print(f"    · {payload}")
    except KeyboardInterrupt:
        print("\n结束中…")
    finally:
        controller.shutdown()
    return 0


def run_check(cfg: AppConfig, log: logging.Logger, probe_llm: bool = True) -> int:
    # 三级严重度：必需 / 降级可用 / 可选增强。
    # 把「无 GPU」「未配 Key」判成致命错误会让自检在合法配置下失败，比不检查更糟。
    REQUIRED, DEGRADED, OPTIONAL = "必须", "降级", "可选"
    rows: list[tuple[str, bool, str, str]] = []

    def check(name: str, fn, severity: str = REQUIRED) -> None:
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, str(exc)
        rows.append((name, ok, detail, severity))

    def _dep(module: str) -> tuple[bool, str]:
        try:
            __import__(module)
            return True, "已安装"
        except Exception as exc:
            return False, f"缺失（{exc}）"

    check("numpy", lambda: _dep("numpy"))
    check("PyAudioWPatch", lambda: _dep("pyaudiowpatch"))
    check("webrtcvad", lambda: _dep("webrtcvad"))
    check("faster-whisper", lambda: _dep("faster_whisper"))
    check("jieba", lambda: _dep("jieba"))
    check("openai", lambda: _dep("openai"))
    check("soxr", lambda: _dep("soxr"), OPTIONAL)
    check("sentence-transformers", lambda: _dep("sentence_transformers"), OPTIONAL)

    def _cuda() -> tuple[bool, str]:
        import ctranslate2

        count = int(ctranslate2.get_cuda_device_count())
        return count > 0, (f"CUDA 设备 {count} 个" if count else "无 CUDA，将自动用 CPU + int8")

    check("CUDA", _cuda, DEGRADED)

    def _asr() -> tuple[bool, str]:
        engine = create_engine(cfg.asr, str(cfg.path(cfg.asr.model_dir)), log)
        if cfg.asr.backend == "api":
            return engine.probe()
        has_files = any(cfg.path(cfg.asr.model_dir).glob("*"))
        where = "目录已有文件" if has_files else "目录为空，首启会联网下载"
        return True, f"本地 {cfg.asr.model}/{cfg.asr.device} | {where}"

    check(f"语音识别（{cfg.asr.backend}）", _asr)

    def _devices() -> tuple[bool, str]:
        devices = enumerate_devices()
        loops = len([d for d in devices if d.is_loopback])
        inputs = len(devices) - loops
        return loops > 0 and inputs > 0, f"Loopback {loops} 个 / 麦克风 {inputs} 个"

    check("WASAPI 设备", _devices)

    def _kb() -> tuple[bool, str]:
        retriever = Retriever(cfg.kb, cfg.path(cfg.kb.dir), cfg.path(cfg.kb.index_dir), log)
        retriever.ensure_ready()
        vectors = "开" if retriever.stats.vectors else "关（纯 BM25）"
        return retriever.stats.docs > 0, f"{retriever.stats.docs} 条话术 / 语义检索{vectors}"

    check("话术库", _kb)

    llm = LLMClient(cfg.llm, log)
    if probe_llm:
        check("大模型", lambda: llm.probe(), DEGRADED)
    else:
        check("大模型（未探测）", lambda: (llm.available, llm.describe()), DEGRADED)

    print("\n环境自检")
    print("=" * 78)
    for name, ok, detail, severity in rows:
        tag = "[ OK ]" if ok else ("[FAIL]" if severity == REQUIRED else "[WARN]")
        print(f"{tag} {name:<24} {detail}")
    print("=" * 78)

    hard = [n for n, ok, _d, s in rows if not ok and s == REQUIRED]
    degraded = [n for n, ok, _d, s in rows if not ok and s == DEGRADED]
    if degraded:
        print(f"\n降级项（不影响启动，能力受限）：{', '.join(degraded)}")
    if hard:
        print(f"\n存在必须解决的问题：{', '.join(hard)}")
        return 1
    print("\n自检通过。直接运行：python -m app.main")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="app.main", description="实时客服坐席辅助（WASAPI 双路采集 + 本地 ASR + 知识库）"
    )
    parser.add_argument("--config", default=None, help="配置文件路径，默认 ./config.yaml")
    parser.add_argument("--list-devices", action="store_true", help="列出 WASAPI 音频设备后退出")
    parser.add_argument("--check", action="store_true", help="环境自检后退出")
    parser.add_argument("--no-ui", action="store_true", help="无界面模式，结果输出到控制台")
    parser.add_argument("--no-probe", action="store_true", help="自检时不实际调用大模型")
    parser.add_argument("--log-level", default=None, help="DEBUG / INFO / WARNING")
    return parser


CONSOLE_FLAGS = ("--list-devices", "--check", "--help", "-h", "--no-ui")


def _wants_console(argv: list[str] | None) -> bool:
    args = list(sys.argv[1:] if argv is None else argv)
    return any(a in CONSOLE_FLAGS for a in args)


def _attach_parent_console() -> None:
    """打包成 windowed exe 后，命令行参数需要控制台才能输出。

    PyInstaller `console=False` 的产物没有控制台，`sys.stdout` 为 None，
    `print()` 会静默丢弃所有内容——用户执行 `AgentCopilot.exe --check` 只会看到黑屏一闪。
    这里先尝试附着到父进程的控制台（在 cmd/PowerShell 里执行时成立），
    没有父控制台再新建一个。图形模式不会走到这里，避免双击时弹黑框。
    """
    if sys.stdout is not None and sys.stderr is not None:
        return
    if os.name != "nt":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        ATTACH_PARENT_PROCESS = -1
        if not kernel32.AttachConsole(ATTACH_PARENT_PROCESS):
            kernel32.AllocConsole()
        # 这些句柄必须活到进程结束，不能交给 with（见 noqa 说明）
        sys.stdout = open(  # noqa: SIM115
            "CONOUT$", "w", encoding="utf-8", errors="replace", buffering=1
        )
        sys.stderr = open(  # noqa: SIM115
            "CONOUT$", "w", encoding="utf-8", errors="replace", buffering=1
        )
        try:
            sys.stdin = open("CONIN$", encoding="utf-8", errors="replace")  # noqa: SIM115
        except OSError:
            pass
    except Exception:
        pass


def _configure_stdio(argv: list[str] | None = None) -> None:
    """保证 stdout/stderr 可用且为 UTF-8，不因编码或无控制台中断。

    两个真实故障：
    1. Windows 输出被重定向时默认用 ANSI 代码页，打印中文抛 UnicodeEncodeError（退出码 1）；
    2. windowed 打包产物没有控制台，sys.stdout 为 None，命令行输出全部丢失。
    """
    if _wants_console(argv):
        _attach_parent_console()

    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is None:
            try:
                setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))  # noqa: SIM115
            except Exception:
                continue
            stream = getattr(sys, name, None)
        if stream is None:
            continue
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    _configure_stdio(argv)
    args = build_parser().parse_args(argv)

    if args.list_devices:
        print(describe_devices())
        return 0

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    log = setup_logging(
        cfg.path(cfg.runtime.log_dir), args.log_level or cfg.runtime.log_level
    )

    for warning in cfg.warnings:
        log.warning(warning)

    if args.check:
        return run_check(cfg, log, probe_llm=not args.no_probe)

    log.info("配置：ASR=%s/%s | 语义检索=%s | 大模型=%s",
             cfg.asr.model, cfg.asr.device, cfg.kb.enable_vectors, cfg.llm.provider)

    if args.no_ui:
        return run_headless(cfg, log)
    return run_gui(cfg, log)


if __name__ == "__main__":
    sys.exit(main())
