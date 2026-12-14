"""线程监管与优雅退出。

非守护线程必须能在 2 秒内退出，否则 Windows 上进程会卡在 CTranslate2 / CUDA
的析构里，表现为「点了关闭但进程还在」。所以统一：
- 每个线程有独立的 stop_event；
- 退出时先 set event，再往队列塞哨兵，最后 join(timeout=2)；
- join 超时的线程记为泄漏并写日志，不阻塞主流程退出。
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable


class Supervisor:
    def __init__(self, log: logging.Logger | None = None) -> None:
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()
        self._log = log or logging.getLogger("app.supervisor")

    @property
    def stop_event(self) -> threading.Event:
        return self._stop

    def spawn(self, target: Callable[[], None], name: str, daemon: bool = False) -> threading.Thread:
        t = threading.Thread(target=target, name=name, daemon=daemon)
        self._threads.append(t)
        return t

    def start_all(self) -> None:
        for t in self._threads:
            if not t.is_alive():
                t.start()
        self._log.info("已启动线程：%s", ", ".join(t.name for t in self._threads if t.is_alive()))

    def join_all(self, timeout: float = 2.0) -> list[str]:
        deadline = time.monotonic() + timeout
        leaked = []
        for t in self._threads:
            remain = max(0.1, deadline - time.monotonic())
            if t.is_alive():
                t.join(remain)
            if t.is_alive():
                leaked.append(t.name)
        self._threads.clear()
        if leaked:
            self._log.warning("以下线程未在 %.1fs 内退出：%s", timeout, ", ".join(leaked))
        return leaked

    def shutdown(self, timeout: float = 2.0) -> None:
        self._stop.set()
        self.join_all(timeout)
