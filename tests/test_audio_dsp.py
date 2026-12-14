"""音频数字信号处理与端点检测。

用合成信号替代真人语音：48k 立体声正弦 + 静音段，既能验证重采样精度，
也能验证 VAD 的起止点是否符合 preroll / hangover 的设计意图。
不需要声卡，因此在 CI 上可跑。
"""

from __future__ import annotations

import logging
import unittest

try:
    import numpy as np

    HAS_NUMPY = True
except Exception:  # pragma: no cover
    HAS_NUMPY = False
    np = None  # type: ignore

from app.config import AppConfig


@unittest.skipUnless(HAS_NUMPY, "需要 numpy")
class TestResample(unittest.TestCase):
    def test_downsample_48k_to_16k_length(self):
        from app.audio.resample import resample

        x = np.zeros(48000, dtype=np.float32)
        self.assertEqual(resample(x, 48000, 16000).size, 16000)

    def test_rms_is_preserved(self):
        """降采样不能改变能量。0.3 幅值正弦的 RMS ≈ 0.212。

        如果抗混叠滤波写错（例如漏掉低通），这里会明显偏离。
        """
        from app.audio.resample import resample, rms

        sr = 48000
        t = np.arange(sr, dtype=np.float32) / sr
        sig = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        out = resample(sig, sr, 16000)
        self.assertAlmostEqual(rms(out), 0.212, places=2)

    def test_identity_when_rate_unchanged(self):
        from app.audio.resample import resample

        x = np.arange(100, dtype=np.float32)
        self.assertTrue(np.array_equal(resample(x, 16000, 16000), x))

    def test_downmix_averages_channels(self):
        from app.audio.resample import downmix

        interleaved = np.array([1.0, 0.0, 0.5, 0.5, -1.0, 1.0], dtype=np.float32)
        mono = downmix(interleaved, 2)
        self.assertEqual(mono.size, 3)
        self.assertAlmostEqual(float(mono[0]), 0.5)

    def test_float_to_int16_clips(self):
        from app.audio.resample import float32_to_int16

        x = np.array([2.0, -2.0, 0.0], dtype=np.float32)
        out = float32_to_int16(x)
        self.assertEqual(out.dtype, np.int16)
        self.assertEqual(int(out[0]), 32767)
        self.assertEqual(int(out[1]), -32767)
        self.assertEqual(int(out[2]), 0)


@unittest.skipUnless(HAS_NUMPY, "需要 numpy")
class TestEndpointSegmenter(unittest.TestCase):
    """切句行为测试。

    刻意强制使用能量 VAD：webrtcvad 是 C 扩展，对合成噪声的判定随版本浮动，
    直接测会让结果不稳定。webrtcvad 后端另有独立用例（只验证它能工作）。
    """

    def _run(self, timeline, frame_ms=30, sr=48000, backend="energy"):
        from app.audio.vad import EndpointSegmenter
        from app.core.models import AudioChunk

        cfg = AppConfig()
        cfg.audio.frame_ms = frame_ms
        seg = EndpointSegmenter(cfg.audio, "customer", logging.getLogger("test.vad"))
        if backend == "energy":
            seg._vad = None

        n = int(sr * frame_ms / 1000)
        rng = np.random.default_rng(7)
        out = []
        for start, end, amp in timeline:
            frames = int(round((end - start) * 1000 / frame_ms))
            for i in range(frames):
                idx = np.arange(n) / sr
                if amp > 0:
                    s = (amp * np.sin(2 * np.pi * 220 * idx) + 0.01 * rng.standard_normal(n))
                else:
                    s = 0.002 * rng.standard_normal(n)
                chunk = AudioChunk("customer", start + i * frame_ms / 1000, sr, s.astype(np.float32))
                out.extend(seg.feed(chunk))
        tail = seg.flush()
        if tail is not None:
            out.append(tail)
        return out

    def test_two_speech_bursts_produce_two_utterances(self):
        utts = self._run([(0.0, 1.0, 0.0), (1.0, 3.0, 0.30), (3.0, 4.0, 0.0),
                          (4.0, 5.5, 0.25), (5.5, 7.0, 0.0)])
        self.assertEqual(len(utts), 2, f"实际切出 {len(utts)} 句")

    def test_preroll_pulls_start_earlier(self):
        """300ms 预卷：语音实际 1.0s 起，切点应落在 0.6~1.0s 之间。"""
        utts = self._run([(0.0, 1.0, 0.0), (1.0, 3.0, 0.30), (3.0, 4.0, 0.0)])
        self.assertTrue(utts)
        self.assertLessEqual(utts[0].t_start, 1.0)
        self.assertGreaterEqual(utts[0].t_start, 0.55)

    def test_pcm_is_16k_int16(self):
        utts = self._run([(0.0, 0.5, 0.0), (0.5, 2.0, 0.3), (2.0, 2.6, 0.0)])
        self.assertTrue(utts)
        utt = utts[0]
        self.assertEqual(utt.sample_rate, 16000)
        samples = len(utt.pcm) // 2                       # int16 = 2 字节
        self.assertAlmostEqual(samples / 16000, utt.duration, delta=0.05)

    def test_short_noise_is_discarded(self):
        """400ms 的响声 + 300ms 预卷仍短于 min_utterance_ms(800)，应被丢弃。"""
        utts = self._run([(0.0, 0.5, 0.0), (0.5, 0.9, 0.3), (0.9, 1.6, 0.0)])
        self.assertEqual(len(utts), 0)

    def test_pure_silence_yields_nothing(self):
        self.assertEqual(len(self._run([(0.0, 2.0, 0.0)])), 0)

    def test_long_speech_is_force_cut(self):
        """超过 max_utterance_ms 必须强制切分，否则建议会一直等不到。"""
        from app.audio.vad import EndpointSegmenter
        from app.core.models import AudioChunk

        cfg = AppConfig()
        cfg.audio.max_utterance_ms = 2000
        seg = EndpointSegmenter(cfg.audio, "customer", logging.getLogger("test.vad"))
        seg._vad = None

        sr, n = 48000, int(48000 * 0.03)
        rng = np.random.default_rng(3)
        out = []
        for i in range(int(6.0 / 0.03)):          # 连续 6 秒讲话
            idx = np.arange(n) / sr
            s = (0.3 * np.sin(2 * np.pi * 220 * idx) + 0.01 * rng.standard_normal(n))
            out.extend(seg.feed(AudioChunk("customer", i * 0.03, sr, s.astype(np.float32))))
        self.assertGreaterEqual(len(out), 2)
        for utt in out:
            self.assertLessEqual(utt.duration, 2.2)


try:
    import webrtcvad  # noqa: F401

    HAS_WEBRTCVAD = True
except Exception:  # pragma: no cover
    HAS_WEBRTCVAD = False


@unittest.skipUnless(HAS_NUMPY and HAS_WEBRTCVAD, "需要 numpy + webrtcvad")
class TestWebrtcvadBackend(unittest.TestCase):
    """验证 webrtcvad 后端真的能工作。

    注意：webrtcvad 对**纯正弦**几乎全部判为静音（实测 3/66 帧），因为它依赖
    谐波结构判断浊音。所以这里必须用「谐波堆」构造类语音信号——纯正弦的用例
    只能证明能量 VAD 通路，证明不了 webrtcvad 通路。
    """

    def _voiced(self, seconds: float, sr: int = 48000, f0: float = 120.0):
        """带共振峰包络的谐波堆：模拟浊音，webrtcvad 会判为语音。"""
        t = np.arange(int(sr * seconds)) / sr
        harm = sum(
            (0.35 / (1 + abs(k * f0 - 700) / 300)) * np.sin(2 * np.pi * k * f0 * t)
            for k in range(1, 25)
        )
        env = 0.55 + 0.45 * np.sin(2 * np.pi * 4.5 * t)
        return (harm * env * 0.9).astype(np.float32)

    def test_backend_is_initialised(self):
        from app.audio.vad import EndpointSegmenter

        seg = EndpointSegmenter(AppConfig().audio, "customer", logging.getLogger("test.vad"))
        self.assertIsNotNone(seg._vad, "webrtcvad 已安装但未初始化")

    def test_harmonic_speech_is_segmented(self):
        from app.audio.vad import EndpointSegmenter
        from app.core.models import AudioChunk

        sr = 48000
        seg = EndpointSegmenter(AppConfig().audio, "customer", logging.getLogger("test.vad"))
        rng = np.random.default_rng(11)
        n = int(sr * 0.03)

        voice = self._voiced(2.0)
        out = []
        # 0.5s 静音 + 2s 浊音 + 0.7s 静音，每次 30ms
        for seg_i in range(int(3.2 / 0.03)):
            t0 = seg_i * n
            if 0.5 <= seg_i * 0.03 < 2.5:
                block = voice[t0:t0 + n]
            else:
                block = (0.001 * rng.standard_normal(n)).astype(np.float32)
            if block.size < n:
                block = np.pad(block, (0, n - block.size))
            out.extend(
                seg.feed(AudioChunk("customer", seg_i * 0.03, sr, block.astype(np.float32)))
            )
        tail = seg.flush()
        if tail is not None:
            out.append(tail)

        self.assertEqual(len(out), 1, f"webrtcvad 应切出 1 句，实际 {len(out)}")
        self.assertGreaterEqual(out[0].duration, 1.5)

    def test_silence_is_not_speech(self):
        from app.audio.vad import EndpointSegmenter

        seg = EndpointSegmenter(AppConfig().audio, "customer", logging.getLogger("test.vad"))
        rng = np.random.default_rng(5)
        frame = (0.0005 * rng.standard_normal(480)).astype(np.int16)
        # 静音帧允许少量误判，但不能过半
        votes = [seg._is_speech(frame) for _ in range(40)]
        self.assertLess(sum(votes) / len(votes), 0.2)


if __name__ == "__main__":
    unittest.main()
