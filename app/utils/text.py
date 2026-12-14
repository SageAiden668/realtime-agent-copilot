"""文本与时间格式化工具。"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from datetime import datetime

_CJK = r"\u4e00-\u9fff\u3400-\u4dbf"
_SPACE_AROUND_CJK = re.compile(rf"(?<=[{_CJK}])\s+|\s+(?=[{_CJK}])")


def fmt_clock(seconds: float) -> str:
    """会话相对时间 → mm:ss（超过一小时自动进位）。"""
    seconds = max(0.0, float(seconds))
    m, s = divmod(int(seconds), 60)
    if m >= 60:
        h, m = divmod(m, 60)
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def fmt_clock_ms(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    m, s = divmod(seconds, 60)
    return f"{int(m):02d}:{s:06.3f}"


def srt_time(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def collapse_spaces(text: str) -> str:
    """去掉中文字符两侧多余空格（whisper 常在中文里插空格）。"""
    text = text.replace("\u3000", " ")
    text = re.sub(r"[ \t]+", " ", text).strip()
    return _SPACE_AROUND_CJK.sub("", text)


def strip_punct(text: str) -> str:
    out = []
    for ch in text:
        if unicodedata.category(ch).startswith("P") or unicodedata.category(ch) == "Zs":
            continue
        out.append(ch)
    return "".join(out)


def truncate(text: str, limit: int = 80) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def wrap_lines(text: str, width: int = 40) -> list[str]:
    return [text[i : i + width] for i in range(0, len(text), width)] or [""]


def join_segments(texts: Iterable[str]) -> str:
    return collapse_spaces("".join(t.strip() for t in texts if t and t.strip()))


_TIMESTAMP_LINE = re.compile(r"^\s*(\d{2}):(\d{2})\s*$")


def parse_user_time(value: str) -> datetime | None:
    for pattern in ("%Y-%m-%d %H:%M", "%H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(value.strip(), pattern)
        except ValueError:
            continue
    return None


def format_duration(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60:
        return f"{seconds:.1f}s"
    return f"{seconds / 60:.1f}min"
