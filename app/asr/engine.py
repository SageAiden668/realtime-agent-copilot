"""faster-whisper 推理封装。

运行时自动探测（这是配置里 device: auto 的实际行为）：
1. 用 ctranslate2 查询 CUDA 设备数；
2. 有卡 → cuda + float16 + 配置里的模型（默认 large-v3）；
3. 无卡 → cpu + int8 + cpu_model（默认 small），避免在 CPU 上跑 large 跑到超时；
4. 有卡但加载失败（缺 cuDNN/cuBLAS 是 Windows 上的常见情况）→ 自动回退 CPU 再试一次。

第 4 条尤其重要：装了显卡但驱动不全的机器很多，直接崩掉不如降级可用。
"""

from __future__ import annotations

import logging
import time

import numpy as np

from ..config import ASRConfig


class WhisperEngine:
    def __init__(self, cfg: ASRConfig, model_root: str, log: logging.Logger) -> None:
        self.cfg = cfg
        self.model_root = model_root
        self.log = log
        self._model = None
        self.loaded = False
        self.backend = "-"
        self.error = ""
        self.load_seconds = 0.0

    # ---------------- 加载 ----------------

    def _cuda_count(self) -> int:
        try:
            import ctranslate2  # type: ignore

            return int(ctranslate2.get_cuda_device_count())
        except Exception:
            return 0

    def _plan(self) -> list[tuple[str, str, str]]:
        device = (self.cfg.device or "auto").lower()
        compute = (self.cfg.compute_type or "auto").lower()
        cuda = self._cuda_count()

        if device == "auto":
            device = "cuda" if cuda > 0 else "cpu"
        if compute == "auto":
            compute = "float16" if device == "cuda" else "int8"

        model = self.cfg.model
        if device == "cpu" and self.cfg.downgrade_on_cpu and self.cfg.cpu_model:
            model = self.cfg.cpu_model

        plans = [(model, device, compute)]
        if device == "cuda":
            fallback_model = self.cfg.cpu_model or model
            plans.append((fallback_model, "cpu", "int8"))
        self.log.info(
            "ASR 计划：CUDA设备数=%d → %s/%s/%s", cuda, plans[0][0], plans[0][1], plans[0][2]
        )
        return plans

    def load(self) -> None:
        from faster_whisper import WhisperModel

        last_error: Exception | None = None
        started = time.perf_counter()
        for model, device, compute in self._plan():
            try:
                self._model = WhisperModel(
                    model,
                    device=device,
                    compute_type=compute,
                    download_root=self.model_root,
                )
                self.backend = f"{model} / {device} / {compute}"
                self.loaded = True
                self.error = ""
                self.load_seconds = time.perf_counter() - started
                self.log.info("ASR 就绪：%s（耗时 %.1fs）", self.backend, self.load_seconds)
                self._warmup()
                return
            except Exception as exc:
                last_error = exc
                self.log.warning("ASR 加载失败 %s/%s/%s：%s", model, device, compute, exc)
        self.error = str(last_error)
        raise RuntimeError(self._hint(last_error))

    @staticmethod
    def _hint(error: Exception) -> str:
        """把底层网络异常翻译成可执行的处置建议。

        首次运行必然要下载模型，而国内网络访问 huggingface.co 经常失败（502/timeout）。
        原始异常对使用者没有意义，这里直接给出三条出路。
        """
        text = str(error)
        network_markers = ("502", "503", "504", "Connection", "Timeout", "timed out",
                           "Max retries", "HTTPSConnection", "SSL", "ProxyError")
        if any(marker in text for marker in network_markers):
            return (
                "语音识别模型下载失败：无法访问 huggingface.co。\n"
                "  三种处理方式（任选其一）：\n"
                "  1) 设置镜像后重试：set HF_ENDPOINT=https://hf-mirror.com\n"
                "  2) 用能联网的机器预下载，把整个 model 目录拷到 models/ 下\n"
                "  3) 改为本地已有模型：config.yaml 里 asr.model 填绝对路径\n"
                f"  原始错误：{text}"
            )
        return f"语音识别模型加载失败：{text}"

    def _warmup(self) -> None:
        """用 1 秒静音跑一次，把首次调用的编译/分配开销挪到启动阶段。"""
        try:
            silence = np.zeros(16000, dtype=np.float32)
            list(self._model.transcribe(silence, language=self.cfg.language or None)[0])
            self.log.debug("ASR 预热完成")
        except Exception as exc:
            self.log.debug("ASR 预热失败（不影响使用）：%s", exc)

    # ---------------- 推理 ----------------

    @property
    def ready(self) -> bool:
        return self.loaded and self._model is not None

    def describe(self) -> str:
        if not self.loaded:
            return f"未加载（计划：{self.cfg.model}/{self.cfg.device}）"
        return self.backend

    def transcribe(self, pcm: bytes, sample_rate: int = 16000) -> tuple[str, float]:
        """返回 (文本, 语音结束位置相对句首的秒数)。"""
        if not self.ready or not pcm:
            return "", 0.0
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if audio.size < sample_rate * 0.2:
            return "", 0.0
        try:
            segments, _info = self._model.transcribe(
                audio,
                language=self.cfg.language or None,
                beam_size=self.cfg.beam_size,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 300, "speech_pad_ms": 100},
                condition_on_previous_text=False,
                initial_prompt=self.cfg.initial_prompt or None,
                no_speech_threshold=0.6,
                temperature=0.0,
            )
            parts: list[str] = []
            end = 0.0
            for seg in segments:
                text = (seg.text or "").strip()
                if text:
                    parts.append(text)
                end = max(end, float(seg.end))
            return "".join(parts), end
        except Exception as exc:
            self.log.warning("ASR 推理失败：%s", exc)
            return "", 0.0
