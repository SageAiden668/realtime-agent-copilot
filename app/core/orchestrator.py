"""编排层：唯一决定「什么时候该给建议」的地方。

分工：
- RecommendationWorker（T5a，本文件）：消费转写结果，维护对话上下文与情绪，
  命中知识库时立刻上屏；未命中时把任务丢给大模型线程，自己不阻塞。
- LLMWorker（T5b）：串行消费大模型任务，带节流与「过期结果丢弃」。

为什么必须有过期丢弃：
客户说话是连续的，第 3 句的生成结果在第 5 句才回来时，坐席会看到一条对不上
当前语境的话术——这比没有建议更有害。所以只要期间又有新的客户发言，旧结果直接丢。
"""

from __future__ import annotations

import logging
import queue
import random
import threading
import time
from collections import deque
from dataclasses import dataclass

from ..config import AppConfig
from ..kb.loader import split_answer
from ..kb.retriever import Retriever
from ..llm.client import LLMClient
from ..llm.prompts import FALLBACK_LINES, build_assist_messages
from ..nlp.emotion import EmotionTracker
from .bus import EV_EMOTION, EV_SUGGESTION, EV_TRANSCRIPT, Bus, put_drop_oldest
from .clock import SessionClock
from .models import (
    SPEAKER_AGENT,
    SPEAKER_CUSTOMER,
    EmotionState,
    Hit,
    Suggestion,
    TranscriptSegment,
)
from .session import SessionRecorder


@dataclass
class LLMJob:
    seq: int
    customer_text: str
    history: list[tuple[str, str]]
    hits: list[Hit]
    emotion: str


class RecommendationWorker(threading.Thread):
    def __init__(
        self,
        cfg: AppConfig,
        bus: Bus,
        clock: SessionClock,
        retriever: Retriever,
        llm: LLMClient,
        recorder: SessionRecorder,
        stop_event: threading.Event,
        log: logging.Logger,
    ) -> None:
        super().__init__(name="recommend-worker", daemon=False)
        self.cfg = cfg
        self.bus = bus
        self.clock = clock
        self.retriever = retriever
        self.llm = llm
        self.recorder = recorder
        self.stop_event = stop_event
        self.log = log

        self.emotion = EmotionTracker(enable_acoustic=True)
        self.history: deque[tuple[str, str]] = deque(maxlen=max(2, cfg.runtime.history_max_turns * 2))
        self.latest_customer_seq = 0
        self._last_suggestion: tuple[str, float] | None = None
        self._seq = 0

    # ---------------- 线程体 ----------------

    def run(self) -> None:
        self.log.info("建议编排线程启动（话术库就绪=%s）", self.retriever.ready)
        while not self.stop_event.is_set():
            try:
                seg = self.bus.segment_out.get(timeout=0.2)
            except queue.Empty:
                continue
            if seg is None:
                break
            try:
                self._on_segment(seg)
            except Exception as exc:
                self.log.exception("编排异常：%s", exc)
        self.log.info("建议编排线程退出")

    # ---------------- 单句处理 ----------------

    def _on_segment(self, seg: TranscriptSegment) -> None:
        self._seq += 1
        self.recorder.add_segment(seg)

        if seg.speaker == SPEAKER_AGENT and not self.cfg.ui.show_agent_text:
            self.history.append((seg.speaker, seg.text))
            return

        self.bus.push_ui(EV_TRANSCRIPT, seg)

        if seg.speaker != SPEAKER_CUSTOMER:
            self.history.append((seg.speaker, seg.text))
            return

        self.latest_customer_seq = self._seq
        history_snapshot = list(self.history)

        state: EmotionState = self.emotion.update(seg.text, seg.pcm, seg.t_start)
        self.bus.push_ui(EV_EMOTION, state)

        if not self.retriever.ready:
            self.history.append((seg.speaker, seg.text))
            return

        result = self.retriever.retrieve(seg.text)
        self.history.append((seg.speaker, seg.text))

        if result.hit and result.hits:
            self.bus.metrics.kb_hits += 1
            self._emit_kb(seg, result.hits[0])
            return

        self.bus.metrics.kb_misses += 1
        if not self.llm.available:
            self._emit_fallback(seg, result.hits, "未配置大模型")
            return

        job = LLMJob(
            seq=self._seq,
            customer_text=seg.text,
            history=history_snapshot,
            hits=result.hits[:3],
            emotion=state.label,
        )
        if not put_drop_oldest(self.bus.llm_in, job):
            self.log.debug("大模型任务队列拥塞，已丢弃 seq=%d", job.seq)

    # ---------------- 输出 ----------------

    def _emit_kb(self, seg: TranscriptSegment, hit: Hit) -> None:
        main, bullets = split_answer(hit.doc.answer)
        sug = Suggestion(
            seq=self._seq,
            for_seq=seg.seq,
            text=main or hit.doc.answer,
            points=bullets or hit.doc.tags[:3],
            risk="",
            source="kb",
            latency_ms=self.retriever.last_latency_ms,
            note=f"知识库命中 {hit.score:.2f}",
        )
        self._publish(sug)

    def _emit_fallback(self, seg: TranscriptSegment, hits: list[Hit], reason: str) -> None:
        if hits:
            main, bullets = split_answer(hits[0].doc.answer)
            text = main or hits[0].doc.answer
            note = f"{reason}，以下为知识库最接近的片段（{hits[0].score:.2f}）"
            points = bullets
        else:
            text = random.choice(FALLBACK_LINES)
            note = f"{reason}，先安抚并争取处理时间"
            points = ["确认客户诉求", "承诺处理时限"]
        sug = Suggestion(
            seq=self._seq,
            for_seq=seg.seq,
            text=text,
            points=points,
            source="fallback",
            note=note,
        )
        self._publish(sug)

    def _publish(self, sug: Suggestion) -> None:
        now = time.monotonic()
        if self._last_suggestion:
            last_text, last_at = self._last_suggestion
            if last_text == sug.text and now - last_at < 20.0:
                return
        self._last_suggestion = (sug.text, now)
        self.recorder.add_suggestion(sug)
        self.bus.push_ui(EV_SUGGESTION, sug)


class LLMWorker(threading.Thread):
    """T5b：串行消费大模型任务。并发度 1 是刻意的——并发只会让结果乱序。"""

    def __init__(
        self,
        bus: Bus,
        llm: LLMClient,
        recorder: SessionRecorder,
        stop_event: threading.Event,
        latest_seq_getter,
        log: logging.Logger,
    ) -> None:
        super().__init__(name="llm-worker", daemon=False)
        self.bus = bus
        self.llm = llm
        self.recorder = recorder
        self.stop_event = stop_event
        self.latest_seq_getter = latest_seq_getter
        self.log = log

    def run(self) -> None:
        self.log.info("大模型线程启动（%s）", self.llm.describe())
        while not self.stop_event.is_set():
            try:
                job = self.bus.llm_in.get(timeout=0.2)
            except queue.Empty:
                continue
            if job is None:
                break
            try:
                self._process(job)
            except Exception as exc:
                self.log.exception("大模型线程异常：%s", exc)
        self.log.info("大模型线程退出")

    def _process(self, job: LLMJob) -> None:
        if self.latest_seq_getter() > job.seq:
            self.log.debug("丢弃过期任务 seq=%d（当前 %d）", job.seq, self.latest_seq_getter())
            return

        messages = build_assist_messages(
            job.history,
            job.customer_text,
            job.hits,
            job.emotion,
            max_history=6,
        )
        self.bus.metrics.llm_calls += 1
        result = self.llm.chat_json(messages)
        if not result.ok or not result.reply:
            self.bus.metrics.llm_failures += 1
            self._emit_failure(job, result.error)
            return

        if self.latest_seq_getter() > job.seq:
            self.log.debug("结果晚于新发言，已丢弃 seq=%d", job.seq)
            return

        sug = Suggestion(
            seq=job.seq,
            for_seq=job.seq,
            text=result.reply,
            points=result.points,
            risk=result.risk,
            source="llm",
            latency_ms=result.latency_ms,
            note=f"{self.llm.provider}/{self.llm.model}",
        )
        self.recorder.add_suggestion(sug)
        self.bus.push_ui(EV_SUGGESTION, sug)

    def _emit_failure(self, job: LLMJob, error: str) -> None:
        if job.hits:
            main, bullets = split_answer(job.hits[0].doc.answer)
            sug = Suggestion(
                seq=job.seq, for_seq=job.seq,
                text=main or job.hits[0].doc.answer,
                points=bullets,
                source="fallback",
                note=f"模型调用失败，回退到知识库片段（{error[:40]}）",
            )
        else:
            sug = Suggestion(
                seq=job.seq, for_seq=job.seq,
                text=random.choice(FALLBACK_LINES),
                points=["确认客户诉求", "承诺处理时限"],
                source="fallback",
                note=f"模型调用失败（{error[:40]}）",
            )
        self.recorder.add_suggestion(sug)
        self.bus.push_ui(EV_SUGGESTION, sug)
