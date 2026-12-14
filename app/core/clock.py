"""会话时间基。

全部时间戳统一用「单调时钟相对秒」，原因：
- wall clock 会被系统校时（NTP）跳变，导致时间戳回退；
- 两路音频的时间必须可比，才能按真实先后插入对话流。

单调时钟的漂移由同一台机器的同一时钟源保证，几分钟通话内可忽略。
"""

from __future__ import annotations

import time
from datetime import datetime


class SessionClock:
    def __init__(self) -> None:
        self._t0 = time.monotonic()
        self._wall0 = datetime.now()

    def now(self) -> float:
        return time.monotonic() - self._t0

    @property
    def started_at(self) -> datetime:
        return self._wall0

    def wall(self) -> datetime:
        return datetime.now()

    def elapsed(self) -> float:
        return self.now()
