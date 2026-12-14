"""配置解析：类型容错、非法值夹取、环境变量优先、落盘回读。"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import yaml

from app.config import AppConfig, _merge_into, _to_dict, load_config, save_config


class TestConfigDefaults(unittest.TestCase):
    def test_defaults_are_constructible(self):
        cfg = AppConfig()
        self.assertEqual(cfg.audio.frame_ms, 30)
        self.assertIsNone(cfg.audio.loopback_device)
        self.assertTrue(cfg.kb.enable_vectors)

    def test_serialization_excludes_warnings(self):
        data = _to_dict(AppConfig())
        self.assertIn("audio", data)
        self.assertNotIn("warnings", data)

    def test_roundtrip_through_yaml(self):
        cfg = AppConfig()
        cfg.audio.mic_device = 7
        cfg.kb.top_k = 5
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            save_config(cfg, path)
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["audio"]["mic_device"], 7)
            self.assertEqual(loaded["kb"]["top_k"], 5)


class TestConfigCoercion(unittest.TestCase):
    def test_string_numbers_are_coerced(self):
        cfg = AppConfig()
        _merge_into(cfg, {"audio": {"frame_ms": "20"}, "kb": {"hit_threshold": "0.7"}})
        self.assertEqual(cfg.audio.frame_ms, 20)
        self.assertIsInstance(cfg.audio.frame_ms, int)
        self.assertAlmostEqual(cfg.kb.hit_threshold, 0.7)

    def test_bad_values_are_clamped_with_warnings(self):
        cfg = AppConfig()
        _merge_into(cfg, {"audio": {"frame_ms": 25, "vad_aggressiveness": 9}, "ui": {"alpha": 0.1}})
        cfg.audio.validate(cfg.warnings)
        cfg.ui.validate(cfg.warnings)
        # webrtcvad 只支持 10/20/30
        self.assertEqual(cfg.audio.frame_ms, 30)
        self.assertEqual(cfg.audio.vad_aggressiveness, 2)
        self.assertAlmostEqual(cfg.ui.alpha, 0.94)
        self.assertEqual(len(cfg.warnings), 3)

    def test_unknown_keys_are_ignored(self):
        cfg = AppConfig()
        _merge_into(cfg, {"audio": {"nonexistent_key": 1}, "totally_unknown": {}})
        self.assertFalse(hasattr(cfg.audio, "nonexistent_key"))


class TestConfigEnvOverride(unittest.TestCase):
    def test_api_key_from_env_wins(self):
        key = "COPILOT_LLM_API_KEY"
        old = os.environ.get(key)
        os.environ[key] = "sk-test-123"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "c.yaml"
                path.write_text("llm:\n  provider: ollama\n", encoding="utf-8")
                cfg = load_config(path)
            self.assertEqual(cfg.llm.api_key, "sk-test-123")
        finally:
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old

    def test_missing_file_is_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "brand-new.yaml"
            cfg = load_config(path)
            self.assertTrue(path.exists())
            self.assertTrue(any("生成" in w for w in cfg.warnings))


if __name__ == "__main__":
    unittest.main()
