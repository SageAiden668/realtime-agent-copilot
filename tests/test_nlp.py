"""文本归一化与情绪判定。

情绪分数的绝对值不重要，重要的是**排序与动态特性**：
越激烈的表达分越高、上升快于回落。这才是坐席实际感知到的东西。
"""

from __future__ import annotations

import unittest

from app.nlp.normalize import keywords, query_of, strip_fillers, tokenize

try:
    import numpy  # noqa: F401

    HAS_NUMPY = True
except Exception:  # pragma: no cover
    HAS_NUMPY = False


class TestNormalize(unittest.TestCase):
    def test_fillers_are_removed(self):
        out = strip_fillers("那个就是我想问一下然后这个费用")
        for filler in ("那个", "就是", "然后", "这个"):
            self.assertNotIn(filler, out)

    def test_query_has_no_punctuation(self):
        q = query_of("你们这个月，怎么扣了这么多钱？！")
        self.assertNotIn("，", q)
        self.assertNotIn("？", q)
        self.assertTrue(q)

    def test_tokenize_returns_content_words(self):
        tokens = tokenize("我要退保")
        self.assertTrue(tokens)
        self.assertLessEqual(len(tokens), 12)

    def test_keywords_are_deduped(self):
        kws = keywords("退保 退保 退保 现金价值", top=5)
        self.assertEqual(len(kws), len(set(kws)))


class TestTextIntensity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.nlp.emotion import text_intensity

        cls.f = staticmethod(text_intensity)

    def test_neutral_is_low(self):
        self.assertLess(self.f("你好，请问有什么可以帮您"), 30)

    def test_escalation_is_high(self):
        self.assertGreater(self.f("你们这是欺诈！我要去12315投诉你们！"), 85)

    def test_ordering(self):
        neutral = self.f("你好请问什么事")
        unhappy = self.f("这个费用我不认可")
        angry = self.f("我要投诉你们")
        self.assertLess(neutral, unhappy)
        self.assertLess(unhappy, angry)

    def test_score_is_bounded(self):
        for text in ["", "好", "投诉" * 20, "谢谢" * 10]:
            score = self.f(text)
            self.assertGreaterEqual(score, 0)
            self.assertLessEqual(score, 100)


@unittest.skipUnless(HAS_NUMPY, "需要 numpy")
class TestEmotionTracker(unittest.TestCase):
    def setUp(self):
        from app.nlp.emotion import EmotionTracker

        self.tracker = EmotionTracker(enable_acoustic=False)

    def test_rises_faster_than_it_falls(self):
        """非对称平滑：一句怒吼要立刻拉高，客户冷静下来后不急着回落。"""
        calm = self.tracker.update("你好请问什么事", None, 0.0)
        spike = self.tracker.update("我要投诉你们！骗人的！", None, 1.0)
        settled = self.tracker.update("好的我知道了", None, 2.0)

        self.assertGreater(spike.score, calm.score)
        self.assertEqual(spike.trend, "up")
        # 回落后仍高于初始平静值，避免掩盖已发生的升级
        self.assertGreater(settled.score, calm.score)
        self.assertEqual(settled.trend, "down")

    def test_label_matches_score(self):
        from app.core.models import emotion_label

        for score in range(0, 101, 5):
            self.assertTrue(emotion_label(score))

    def test_acoustic_arousal_separates_loud_from_quiet(self):
        import numpy as np

        from app.audio.resample import float32_to_int16
        from app.nlp.emotion import acoustic_arousal

        sr = 16000
        t = np.arange(sr, dtype=np.float32) / sr
        loud = float32_to_int16((0.6 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)).tobytes()
        quiet = float32_to_int16((0.02 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)).tobytes()

        self.assertGreater(acoustic_arousal(loud), acoustic_arousal(quiet) + 20)


if __name__ == "__main__":
    unittest.main()
