"""时间戳与文本格式化——上屏内容的最后一道工序，错一位就全错。"""

from __future__ import annotations

import unittest

from app.utils.text import (
    collapse_spaces,
    fmt_clock,
    fmt_clock_ms,
    srt_time,
    strip_punct,
    truncate,
)


class TestClockFormat(unittest.TestCase):
    def test_mm_ss(self):
        self.assertEqual(fmt_clock(0), "00:00")
        self.assertEqual(fmt_clock(75.4), "01:15")
        self.assertEqual(fmt_clock(59.9), "00:59")

    def test_hour_rollover(self):
        self.assertEqual(fmt_clock(3671), "1:01:11")

    def test_negative_is_clamped(self):
        self.assertEqual(fmt_clock(-5), "00:00")

    def test_millisecond_precision(self):
        self.assertEqual(fmt_clock_ms(61.5), "01:01.500")

    def test_srt_timestamp(self):
        self.assertEqual(srt_time(0), "00:00:00,000")
        self.assertEqual(srt_time(62.5), "00:01:02,500")
        self.assertEqual(srt_time(3725.25), "01:02:05,250")


class TestTextHelpers(unittest.TestCase):
    def test_collapse_spaces_around_cjk(self):
        self.assertEqual(collapse_spaces("客户 说 这个 保险 没用 。"), "客户说这个保险没用。")

    def test_latin_spaces_are_kept(self):
        self.assertEqual(collapse_spaces("hello  world"), "hello world")

    def test_strip_punct(self):
        self.assertEqual(strip_punct("退保，怎么 办？"), "退保怎么办")

    def test_truncate(self):
        self.assertEqual(truncate("一二三四五", 3), "一二…")
        self.assertEqual(truncate("短", 10), "短")


if __name__ == "__main__":
    unittest.main()
