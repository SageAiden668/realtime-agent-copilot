"""流水线编排：命中直出、未命中转大模型、过期结果丢弃、会话导出。

这里用替身对象（fake retriever / fake LLM）隔离外部依赖，只验证编排逻辑本身。
线程用真实线程跑，因为要验证的正是「跨线程 + 队列」的行为。
"""

from __future__ import annotations

import logging
import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path

from app.config import AppConfig
from app.core.bus import EV_EMOTION, EV_SUGGESTION, EV_TRANSCRIPT, Bus, put_drop_oldest
from app.core.clock import SessionClock
from app.core.models import Hit, KBDoc, RetrievalResult, TranscriptSegment
from app.core.session import SessionRecorder

try:
    import numpy  # noqa: F401

    HAS_NUMPY = True
except Exception:  # pragma: no cover
    HAS_NUMPY = False

DOC = KBDoc(
    id="d1",
    question="我不想交了，我要退保",
    answer="您的心情我完全理解。退保是您的权利。\n- 先说可以退\n- 确认犹豫期",
    tags=["退保"],
)


class FakeRetriever:
    ready = True
    last_latency_ms = 12.0

    def __init__(self, hit: bool = True):
        self.hit = hit

    def retrieve(self, text, top_k=None):
        if not self.hit:
            return RetrievalResult(False, [], 0.2, "low_score")
        return RetrievalResult(True, [Hit(DOC, 0.88, "fused")], 0.88, "hit")


class FakeLLM:
    provider = "fake"
    model = "fake-1"

    def __init__(self, available: bool = True, ok: bool = True):
        self.available = available
        self.ok = ok
        self.calls = 0

    def describe(self):
        return "fake"

    def chat_json(self, messages):
        from app.llm.client import LLMResult

        self.calls += 1
        if not self.ok:
            return LLMResult(False, error="模拟失败")
        return LLMResult(True, "我先帮您核实一下，稍等。", ["要点A"], "不得承诺退费", 420.0)


class TestBus(unittest.TestCase):
    def test_bounded_queue_drops_oldest(self):
        q: queue.Queue = queue.Queue(maxsize=3)
        for i in range(6):
            put_drop_oldest(q, i)
        self.assertEqual([q.get_nowait() for _ in range(3)], [3, 4, 5])

    def test_configure_rebuilds_audio_queues(self):
        bus = Bus()
        old = bus.audio_customer
        bus.configure(7)
        self.assertIsNot(bus.audio_customer, old)
        self.assertEqual(bus.audio_customer.maxsize, 7)

    def test_drain_empties_queue(self):
        bus = Bus()
        for i in range(5):
            bus.asr_in.put(i)
        self.assertEqual(len(bus.drain(bus.asr_in)), 5)
        self.assertEqual(bus.drain(bus.asr_in), [])


def _drain_ui(bus: Bus, duration: float = 1.2):
    events = []
    deadline = time.monotonic() + duration
    while time.monotonic() < deadline:
        try:
            events.append(bus.ui.get(timeout=0.05))
        except queue.Empty:
            continue
    return events


@unittest.skipUnless(HAS_NUMPY, "需要 numpy")
class TestRecommendationWorker(unittest.TestCase):
    def _start(self, retriever, llm):
        from app.core.orchestrator import RecommendationWorker

        cfg = AppConfig()
        bus = Bus()
        recorder = SessionRecorder()
        stop = threading.Event()
        worker = RecommendationWorker(
            cfg, bus, SessionClock(), retriever, llm, recorder, stop, logging.getLogger("test")
        )
        worker.start()
        self.addCleanup(lambda: (stop.set(), bus.stop_all(), worker.join(2)))
        return bus, recorder, worker

    def test_customer_segment_produces_transcript_and_emotion(self):
        bus, _rec, _w = self._start(FakeRetriever(), FakeLLM())
        bus.segment_out.put(
            TranscriptSegment(1, "customer", 1.0, 2.5, "我不想交了，我要退保", None, 300)
        )
        events = _drain_ui(bus)
        kinds = [k for k, _ in events]
        self.assertIn(EV_TRANSCRIPT, kinds)
        self.assertIn(EV_EMOTION, kinds)

    def test_kb_hit_is_shown_immediately_without_llm(self):
        llm = FakeLLM()
        bus, _rec, _w = self._start(FakeRetriever(hit=True), llm)
        bus.segment_out.put(
            TranscriptSegment(1, "customer", 1.0, 2.5, "我不想交了，我要退保", None, 300)
        )
        events = _drain_ui(bus)
        suggestions = [p for k, p in events if k == EV_SUGGESTION]
        self.assertEqual(len(suggestions), 1)
        self.assertEqual(suggestions[0].source, "kb")
        self.assertEqual(suggestions[0].points, ["先说可以退", "确认犹豫期"])
        self.assertEqual(llm.calls, 0)
        self.assertEqual(bus.llm_in.qsize(), 0)

    def test_miss_enqueues_llm_job(self):
        bus, _rec, _w = self._start(FakeRetriever(hit=False), FakeLLM())
        bus.segment_out.put(TranscriptSegment(1, "customer", 1.0, 2.5, "那能退多少", None, 300))
        _drain_ui(bus, 0.6)
        self.assertEqual(bus.llm_in.qsize(), 1)
        self.assertEqual(bus.metrics.kb_misses, 1)

    def test_unavailable_llm_falls_back_to_kb_fragment(self):
        bus, _rec, _w = self._start(FakeRetriever(hit=False), FakeLLM(available=False))
        bus.segment_out.put(TranscriptSegment(1, "customer", 1.0, 2.5, "那能退多少", None, 300))
        events = _drain_ui(bus)
        suggestions = [p for k, p in events if k == EV_SUGGESTION]
        self.assertEqual(len(suggestions), 1)
        self.assertEqual(suggestions[0].source, "fallback")

    def test_agent_segment_is_recorded_but_not_recommended(self):
        bus, rec, _w = self._start(FakeRetriever(), FakeLLM())
        bus.segment_out.put(TranscriptSegment(1, "agent", 1.0, 2.5, "您稍等", None, 300))
        events = _drain_ui(bus, 0.6)
        self.assertIn(EV_TRANSCRIPT, [k for k, _ in events])
        self.assertNotIn(EV_EMOTION, [k for k, _ in events])
        self.assertEqual(len(rec.segments), 1)


@unittest.skipUnless(HAS_NUMPY, "需要 numpy")
class TestLLMWorker(unittest.TestCase):
    def test_result_is_published(self):
        from app.core.orchestrator import LLMJob, LLMWorker

        bus, recorder = Bus(), SessionRecorder()
        stop = threading.Event()
        llm = FakeLLM()
        worker = LLMWorker(bus, llm, recorder, stop, lambda: 0, logging.getLogger("test"))
        worker.start()
        self.addCleanup(lambda: (stop.set(), bus.stop_all(), worker.join(2)))

        bus.llm_in.put(LLMJob(1, "那能退多少", [], [], "疑虑"))
        events = _drain_ui(bus, 1.0)
        suggestions = [p for k, p in events if k == EV_SUGGESTION]
        self.assertEqual(len(suggestions), 1)
        self.assertEqual(suggestions[0].source, "llm")
        self.assertEqual(suggestions[0].risk, "不得承诺退费")

    def test_stale_result_is_dropped(self):
        """第 3 句的生成结果在第 5 句之后才回来时必须丢弃——错位的话术比没有更有害。"""
        from app.core.orchestrator import LLMJob, LLMWorker

        bus, recorder = Bus(), SessionRecorder()
        stop = threading.Event()
        llm = FakeLLM()
        worker = LLMWorker(bus, llm, recorder, stop, lambda: 99, logging.getLogger("test"))
        worker.start()
        self.addCleanup(lambda: (stop.set(), bus.stop_all(), worker.join(2)))

        bus.llm_in.put(LLMJob(3, "过期内容", [], [], "平静"))
        events = _drain_ui(bus, 0.8)
        self.assertEqual([p for k, p in events if k == EV_SUGGESTION], [])

    def test_llm_failure_degrades_to_fallback(self):
        from app.core.orchestrator import LLMJob, LLMWorker

        bus, recorder = Bus(), SessionRecorder()
        stop = threading.Event()
        worker = LLMWorker(
            bus, FakeLLM(ok=False), recorder, stop, lambda: 0, logging.getLogger("test")
        )
        worker.start()
        self.addCleanup(lambda: (stop.set(), bus.stop_all(), worker.join(2)))

        bus.llm_in.put(LLMJob(1, "那能退多少", [], [], "平静"))
        events = _drain_ui(bus, 1.0)
        suggestions = [p for k, p in events if k == EV_SUGGESTION]
        self.assertEqual(len(suggestions), 1)
        self.assertEqual(suggestions[0].source, "fallback")


@unittest.skipUnless(HAS_NUMPY, "需要 numpy")
class TestSessionRecorder(unittest.TestCase):
    def test_exports_three_formats_without_pcm(self):
        rec = SessionRecorder()
        rec.add_segment(TranscriptSegment(1, "customer", 0.0, 1.5, "你好", b"\x00" * 100, 10))
        rec.add_segment(TranscriptSegment(2, "agent", 2.0, 3.0, "您好", b"\x00" * 100, 10))
        rec.add_suggestion(
            __import__("app.core.models", fromlist=["Suggestion"]).Suggestion(
                1, 1, "建议", [], "", "kb", 10.0, "note"
            )
        )

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            jsonl = rec.export_jsonl(out)
            srt = rec.export_srt(out)
            md = rec.export_markdown(out)

            self.assertTrue(jsonl.exists() and srt.exists() and md.exists())
            self.assertNotIn('"pcm"', jsonl.read_text(encoding="utf-8"))
            self.assertIn("00:00:00,000 --> 00:00:01,500", srt.read_text(encoding="utf-8"))
        # 内存里不应保留 PCM（长通话会吃光内存）
        self.assertIsNone(rec.segments[0].pcm)


if __name__ == "__main__":
    unittest.main()
