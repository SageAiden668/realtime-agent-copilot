"""命令行入口的可用性。

这一组用**子进程**跑真实命令，因为它要验证的正是"进程级"行为：
退出码、stdout 编码、缺依赖时的表现。进程内的单元测试看不到这些。

历史缺陷（已固化为用例）：Windows 上输出重定向到管道时默认用 ANSI 代码页，
打印中文抛 UnicodeEncodeError，`--list-devices` 因此退出码 1，CI 报红。
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_cli(*args: str, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env.pop("PYTHONIOENCODING", None)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "run.py", *args],
        cwd=ROOT,
        capture_output=True,
        env=env,
        timeout=180,
    )


class TestCli(unittest.TestCase):
    def test_help_exits_zero(self):
        r = run_cli("--help")
        self.assertEqual(r.returncode, 0, r.stderr.decode("utf-8", "replace")[-500:])

    def test_list_devices_survives_non_utf8_console(self):
        """cp1252 管道下也必须退出 0 —— 这是 Windows CI 上真实踩过的坑。"""
        r = run_cli("--list-devices", extra_env={"PYTHONIOENCODING": "cp1252"})
        self.assertEqual(
            r.returncode, 0,
            "退出码非 0：\n" + r.stderr.decode("utf-8", "replace")[-800:],
        )
        # 即便控制台是 cp1252，管道里也应是 UTF-8 中文而不是乱码
        self.assertIn("WASAPI", r.stdout.decode("utf-8", "replace"))

    def test_list_devices_without_audio_lib_is_graceful(self):
        """没装 PyAudioWPatch 时应给出可执行提示，而不是抛异常。"""
        r = run_cli("--list-devices")
        self.assertEqual(r.returncode, 0)
        out = r.stdout.decode("utf-8", "replace")
        self.assertTrue("Loopback" in out or "PyAudioWPatch" in out, out[:200])

    def test_unknown_flag_exits_two(self):
        r = run_cli("--nope")
        self.assertEqual(r.returncode, 2)


if __name__ == "__main__":
    unittest.main()
