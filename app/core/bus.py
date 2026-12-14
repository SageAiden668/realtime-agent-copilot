"""线程间通信总线。

全部用 queue.Queue，不用 asyncio：
音频回调运行在 PortAudio 的原生线程里，把协程调度器塞进来只会增加复杂度，
而线程 + 队列对 tkinter 主循环是天然友好的。

队列纪律（这是实时性的关键）：
- 音频队列有界，满了丢最旧帧。宁可丢音频，不可让延迟累积——积压 3 秒的
  音频对坐席毫无价值，而且会让「建议」永远晚于客户开口。
- UI 队列有界，满了同样丢最旧事件，但建议类事件做覆盖式合并。
"""

from __future__ import annotations

import queue
from dataclasses import dataclass, field

from .models import AudioChunk, TranscriptSegment

EV_TRANSCRIPT = "transcript"
EV_SUGGESTION = "suggestion"
EV_EMOTION = "emotion"
EV_STATUS = "status"
EV_LOG = "log"
EV_HOTKEY = "hotkey"
EV_SEGMENT_COUNT = "segment_count"


def put_drop_oldest(q: queue.Queue, item) -> bool:
    """非阻塞入队，满了丢最旧。可在音频回调中安全调用。"""
    try:
        q.put_nowait(item)
        return True
    except queue.Full:
        pass
    try:
        q.get_nowait()
    except queue.Empty:
        pass
    try:
        q.put_nowait(item)
        return True
    except queue.Full:
        return False


@dataclass
class Metrics:
    chunks_captured: int = 0
    chunks_dropped: int = 0
    utterances: int = 0
    segments: int = 0
    kb_hits: int = 0
    kb_misses: int = 0
    llm_calls: int = 0
    llm_failures: int = 0
    asr_ms_total: float = 0.0

    @property
    def asr_ms_avg(self) -> float:
        return self.asr_ms_total / self.segments if self.segments else 0.0

    def snapshot(self) -> dict[str, float]:
        return {
            "segments": self.segments,
            "kb_hits": self.kb_hits,
            "kb_misses": self.kb_misses,
            "llm_calls": self.llm_calls,
            "llm_failures": self.llm_failures,
            "asr_ms_avg": round(self.asr_ms_avg, 1),
            "drop": self.chunks_dropped,
        }


@dataclass
class Bus:
    audio_customer: queue.Queue = field(default_factory=lambda: queue.Queue(maxsize=50))
    audio_agent: queue.Queue = field(default_factory=lambda: queue.Queue(maxsize=50))
    asr_in: queue.Queue = field(default_factory=queue.Queue)
    segment_out: queue.Queue = field(default_factory=queue.Queue)
    llm_in: queue.Queue = field(default_factory=lambda: queue.Queue(maxsize=2))
    ui: queue.Queue = field(default_factory=lambda: queue.Queue(maxsize=400))
    metrics: Metrics = field(default_factory=Metrics)

    def configure(self, audio_queue_size: int) -> None:
        self.audio_customer = queue.Queue(maxsize=audio_queue_size)
        self.audio_agent = queue.Queue(maxsize=audio_queue_size)

    def push_ui(self, kind: str, payload) -> None:
        put_drop_oldest(self.ui, (kind, payload))

    def push_segment(self, seg: TranscriptSegment) -> None:
        put_drop_oldest(self.segment_out, seg)

    def drain(self, q: queue.Queue) -> list:
        items = []
        while True:
            try:
                items.append(q.get_nowait())
            except queue.Empty:
                return items

    def audio_queue(self, speaker: str) -> queue.Queue:
        return self.audio_customer if speaker == "customer" else self.audio_agent

    def stop_all(self) -> None:
        """投放哨兵，让各消费线程退出。"""
        for q in (self.asr_in, self.segment_out, self.llm_in):
            put_drop_oldest(q, None)
        for q in (self.audio_customer, self.audio_agent):
            put_drop_oldest(q, None)


def chunk_speaker(chunk: AudioChunk) -> str:
    return chunk.speaker
