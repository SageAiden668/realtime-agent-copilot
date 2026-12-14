"""在线识别后端。

不联网、不花钱：注入替身客户端，只验证「容器格式是否正确、参数降级是否生效、
失败是否安全返回」。真正的接口连通性由 `run.py --check` 在使用方机器上跑。
"""

from __future__ import annotations

import io
import logging
import unittest
import wave

from app.asr.api_engine import WhisperApiEngine, _text_of, pcm_to_wav
from app.config import ASR_API_PROVIDERS, ASRApiConfig, ASRConfig

PCM = b"\x00\x01" * 16000  # 1 秒 16k/16bit/mono


class FakeTranscriptions:
    def __init__(self, owner):
        self.owner = owner

    def create(self, **kwargs):
        self.owner.calls.append(kwargs)
        if self.owner.reject_language and "language" in kwargs:
            raise RuntimeError("400 invalid parameter: language is not supported")
        return self.owner.response


class FakeAudio:
    def __init__(self, owner):
        self.transcriptions = FakeTranscriptions(owner)


class FakeClient:
    def __init__(self, response=None, reject_language=False):
        self.response = response if response is not None else type("R", (), {"text": " 你好 "})()
        self.reject_language = reject_language
        self.calls = []
        self.audio = FakeAudio(self)


def make_engine(**kw) -> WhisperApiEngine:
    cfg = ASRApiConfig(provider="siliconflow", api_key="sk-test")
    for k, v in kw.items():
        setattr(cfg, k, v)
    return WhisperApiEngine(cfg, "zh", logging.getLogger("test"))


class TestWavContainer(unittest.TestCase):
    def test_header_and_frames(self):
        data = pcm_to_wav(PCM, 16000)
        with wave.open(io.BytesIO(data), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 16000)
            self.assertEqual(wf.getnframes(), 16000)
            self.assertEqual(wf.readframes(wf.getnframes()), PCM)

    def test_container_is_valid_riff(self):
        data = pcm_to_wav(b"\x00" * 320, 16000)
        self.assertTrue(data.startswith(b"RIFF"))
        self.assertEqual(data[8:12], b"WAVE")


class TestProviderResolution(unittest.TestCase):
    def test_defaults_from_provider(self):
        engine = make_engine()
        self.assertEqual(engine.base_url, ASR_API_PROVIDERS["siliconflow"]["base_url"])
        self.assertEqual(engine.model, ASR_API_PROVIDERS["siliconflow"]["model"])

    def test_explicit_values_win(self):
        engine = make_engine(base_url="https://example.com/v1/", model="my-asr")
        self.assertEqual(engine.base_url, "https://example.com/v1")
        self.assertEqual(engine.model, "my-asr")

    def test_custom_without_base_url_is_unavailable(self):
        engine = make_engine(provider="custom")
        self.assertFalse(engine.available)
        self.assertIn("缺少 base_url", engine.describe())

    def test_missing_key_is_reported_actionably(self):
        engine = make_engine(api_key="")
        self.assertFalse(engine.available)
        self.assertIn("COPILOT_ASR_API_KEY", engine.describe())

    def test_load_without_key_raises_with_hint(self):
        engine = make_engine(api_key="")
        with self.assertRaises(RuntimeError) as ctx:
            engine.load()
        self.assertIn("asr.backend: local", str(ctx.exception))


class TestTranscribe(unittest.TestCase):
    def _ready(self, client) -> WhisperApiEngine:
        engine = make_engine()
        engine._client = client
        engine.loaded = True
        engine.backend = "api:test"
        return engine

    def test_returns_text_and_duration(self):
        client = FakeClient()
        engine = self._ready(client)
        text, end = engine.transcribe(PCM)
        self.assertEqual(text, "你好")
        self.assertAlmostEqual(end, 1.0, places=2)

    def test_request_shape(self):
        client = FakeClient()
        engine = self._ready(client)
        engine.transcribe(PCM)
        kwargs = client.calls[0]
        self.assertEqual(kwargs["model"], ASR_API_PROVIDERS["siliconflow"]["model"])
        self.assertEqual(kwargs["language"], "zh")
        name, blob, mime = kwargs["file"]
        self.assertTrue(name.endswith(".wav"))
        self.assertEqual(mime, "audio/wav")
        self.assertTrue(blob.startswith(b"RIFF"))

    def test_language_is_dropped_when_rejected(self):
        client = FakeClient(reject_language=True)
        engine = self._ready(client)
        text, _ = engine.transcribe(PCM)
        self.assertEqual(text, "你好")
        self.assertEqual(len(client.calls), 2)
        self.assertIn("language", client.calls[0])
        self.assertNotIn("language", client.calls[1])
        # 只降级一次，后续请求不再带 language
        engine.transcribe(PCM)
        self.assertNotIn("language", client.calls[2])

    def test_short_audio_is_skipped(self):
        client = FakeClient()
        engine = self._ready(client)
        self.assertEqual(engine.transcribe(b"\x00\x00" * 100), ("", 0.0))
        self.assertEqual(client.calls, [])

    def test_network_error_returns_empty_not_raise(self):
        class Boom(FakeClient):
            def __init__(self):
                super().__init__()
                self.audio = FakeAudio(self)
                self.audio.transcriptions.create = lambda **k: (_ for _ in ()).throw(
                    RuntimeError("connection reset")
                )

        engine = self._ready(Boom())
        self.assertEqual(engine.transcribe(PCM), ("", 0.0))
        self.assertIn("connection reset", engine.error)

    def test_not_ready_returns_empty(self):
        engine = make_engine()
        self.assertEqual(engine.transcribe(PCM), ("", 0.0))


class TestResponseParsing(unittest.TestCase):
    def test_object_dict_str(self):
        self.assertEqual(_text_of(type("R", (), {"text": "甲"})()), "甲")
        self.assertEqual(_text_of({"text": "乙"}), "乙")
        self.assertEqual(_text_of(" 丙 "), "丙")
        self.assertEqual(_text_of(None), "")
        self.assertEqual(_text_of(type("R", (), {})()), "")


class TestConfigValidation(unittest.TestCase):
    def test_unknown_backend_falls_back_to_local(self):
        cfg = ASRConfig(backend="cloud")
        cfg.validate([])
        self.assertEqual(cfg.backend, "local")

    def test_unknown_provider_without_base_url_falls_back(self):
        warn: list[str] = []
        cfg = ASRConfig(backend="api")
        cfg.api.provider = "nonexistent"
        cfg.validate(warn)
        self.assertEqual(cfg.backend, "local")
        self.assertTrue(warn)

    def test_unknown_provider_with_base_url_is_kept(self):
        cfg = ASRConfig(backend="api")
        cfg.api.provider = "nonexistent"
        cfg.api.base_url = "https://my-asr.internal/v1"
        cfg.validate([])
        self.assertEqual(cfg.backend, "api")


if __name__ == "__main__":
    unittest.main()
