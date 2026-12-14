"""命令行入口的可用性。

这一组用**子进程**跑真实命令，因为它要验证的正是"进程级"行为：
退出码、stdout 编码、缺依赖时的表现。进程内的单元测试看不到这些。

历史缺陷（已固化为用例）：Windows 上输出重定向到管道时默认用 ANSI 代码页，
打印中文抛 UnicodeEncodeError，`--list-devices` 因此退出码 1，CI 报红。

注意：CI 只装 requirements-dev（无 PyAudioWPatch），本机装了。
两条分支的输出不同，所以断言必须同时容忍，否则测出来的只是"这台机器"的行为。
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_cli(
    *args: str,
    extra_env: dict[str, str] | None = None,
    shadow_dirs: list[Path] | None = None,
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.pop("PYTHONIOENCODING", None)
    paths = [str(p) for p in (shadow_dirs or [])] + [str(ROOT)]
    env["PYTHONPATH"] = os.pathsep.join(paths)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "run.py", *args],
        cwd=ROOT,
        capture_output=True,
        env=env,
        timeout=180,
    )


def out_of(proc: subprocess.CompletedProcess) -> str:
    return proc.stdout.decode("utf-8", "replace")


def err_of(proc: subprocess.CompletedProcess) -> str:
    return proc.stderr.decode("utf-8", "replace")


class TestCli(unittest.TestCase):
    def test_help_exits_zero(self):
        r = run_cli("--help")
        self.assertEqual(r.returncode, 0, err_of(r)[-500:])

    def test_list_devices_exits_zero_either_way(self):
        """有/没有音频库都必须退出 0，且给出可读输出。"""
        r = run_cli("--list-devices")
        self.assertEqual(r.returncode, 0, err_of(r)[-800:])
        out = out_of(r)
        self.assertTrue("WASAPI" in out or "PyAudioWPatch" in out, out[:300])

    def test_list_devices_survives_non_utf8_console(self):
        """cp1252 管道下也必须退出 0 —— Windows CI 上真实踩过的坑。"""
        r = run_cli("--list-devices", extra_env={"PYTHONIOENCODING": "cp1252"})
        self.assertEqual(r.returncode, 0, err_of(r)[-800:])
        out = out_of(r)
        self.assertTrue("WASAPI" in out or "PyAudioWPatch" in out, out[:300])

    def test_missing_audio_lib_gives_actionable_hint(self):
        """用影子模块确定性模拟"没装 PyAudioWPatch"，CI 与本机都能跑这条分支。"""
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "pyaudiowpatch.py"
            blocker.write_text("raise ImportError('simulated: not installed')\n", encoding="utf-8")
            r = run_cli("--list-devices", shadow_dirs=[Path(tmp)])

        self.assertEqual(r.returncode, 0, err_of(r)[-800:])
        out = out_of(r)
        self.assertIn("PyAudioWPatch", out)
        self.assertIn("pip install", out)

    def test_unknown_flag_exits_two(self):
        r = run_cli("--nope")
        self.assertEqual(r.returncode, 2)


class TestStdio(unittest.TestCase):
    """windowed 打包产物没有控制台，stdlib 处理必须扛得住。"""

    def test_wants_console_detection(self):
        from app.main import _wants_console

        for argv in (["--check"], ["--list-devices"], ["--no-ui"], ["-h"], ["--help"]):
            self.assertTrue(_wants_console(argv), argv)
        for argv in ([], ["--config", "x.yaml"], ["--log-level", "DEBUG"]):
            self.assertFalse(_wants_console(argv), argv)

    def test_configure_stdio_survives_none_streams(self):
        """console=False 的 exe 里 sys.stdout is None，入口不能因此中断。"""
        from app.main import _configure_stdio

        saved = (sys.stdout, sys.stderr)
        try:
            sys.stdout = None
            sys.stderr = None
            _configure_stdio([])          # 不应抛异常
            self.assertIsNotNone(sys.stdout)
            self.assertIsNotNone(sys.stderr)
        finally:
            sys.stdout, sys.stderr = saved

    def test_logging_without_console_does_not_blow_up(self):
        """没有控制台时不能挂 StreamHandler，否则第一条日志就抛异常。"""
        import logging

        saved = (sys.stdout, sys.stderr)
        try:
            sys.stdout = None
            sys.stderr = None
            logger = logging.getLogger("test.no-console")
            logger.addHandler(logging.NullHandler())
            logger.warning("不应崩溃")
        finally:
            sys.stdout, sys.stderr = saved


if __name__ == "__main__":
    unittest.main()
