"""ASR 工作线程（T4）。

为什么单线程串行：CTranslate2 的 CUDA 上下文在多线程并发推理时不仅没有加速，
反而会互相抢占显存与 stream，实测吞吐下降且延迟抖动剧烈。一个会话同时最多
两路说话，串行完全够用，且能保证「先说的先上屏」这一顺序语义。
"""

from __future__ import annotations

import itertools
import logging
import queue
import re
import threading
import time

from ..core.bus import Metrics, put_drop_oldest
from ..core.models import TranscriptSegment, Utterance
from ..utils.text import collapse_spaces
from .base import ASREngine

# whisper 在静音/噪声上常见的幻觉输出，直接丢弃
_GARBAGE = [
    re.compile(r"^(字幕由|字幕提供|请不吝|subscribe|thanks for watching)", re.I),
    re.compile(r"(字幕由.{0,12}提供|请不吝点赞|订阅.{0,6}频道|明镜与点点)"),
    re.compile(r"^[\s。，、,.!?！？~\-—…]*$"),
]

_MIN_CHARS = 2


def is_garbage(text: str) -> bool:
    if not text or len(text.strip()) < _MIN_CHARS:
        return True
    return any(p.search(text) for p in _GARBAGE)


def _dedupe_repeats(text: str) -> str:
    """压制「好的好的好的好的」这类退化重复。"""
    return re.sub(r"(.{2,6}?)\1{3,}", r"\1", text)


class ASRWorker(threading.Thread):
    def __init__(
        self,
        engine: ASREngine,
        in_queue: queue.Queue,
        out_queue: queue.Queue,
        metrics: Metrics,
        stop_event: threading.Event,
        log: logging.Logger,
    ) -> None:
        super().__init__(name="asr-worker", daemon=False)
        self.engine = engine
        self.in_queue = in_queue
        self.out_queue = out_queue
        self.metrics = metrics
        self.stop_event = stop_event
        self.log = log
        self._seq = itertools.count(1)

    def run(self) -> None:
        self.log.info("ASR 线程启动")
        while not self.stop_event.is_set():
            try:
                utt = self.in_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if utt is None:
                break
            try:
                self._process(utt)
            except Exception as exc:  # 单句失败不能拖垮整条流水线
                self.log.exception("ASR 处理异常：%s", exc)
        self.log.info("ASR 线程退出")

    def _process(self, utt: Utterance) -> None:
        started = time.perf_counter()
        text, end_offset = self.engine.transcribe(utt.pcm, utt.sample_rate)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        text = collapse_spaces(_dedupe_repeats(text))
        if is_garbage(text):
            self.log.debug("丢弃无效转写（%s）：%r", utt.speaker, text[:40])
            return

        self.metrics.segments += 1
        self.metrics.asr_ms_total += elapsed_ms
        t_end = utt.t_start + (end_offset or utt.duration)
        seg = TranscriptSegment(
            seq=next(self._seq),
            speaker=utt.speaker,
            t_start=utt.t_start,
            t_end=max(utt.t_start, t_end),
            text=text,
            pcm=utt.pcm,
            latency_ms=elapsed_ms,
        )
        self.log.info(
            "转写 %-8s %.1f-%.1fs (%.0fms) %s",
            seg.label, seg.t_start, seg.t_end, elapsed_ms, seg.text,
        )
        put_drop_oldest(self.out_queue, seg)
