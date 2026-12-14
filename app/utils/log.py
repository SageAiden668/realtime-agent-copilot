"""日志。

两类输出：
- 控制台：只看 INFO 以上，避免坐席端窗口被刷屏；
- 文件：按大小滚动，保留 5 份，用于事后定位「为什么那句话没识别出来」这类问题。
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

_CONFIGURED = False
_FMT = "%(asctime)s %(levelname)-7s [%(name)-14s] %(message)s"


def setup_logging(log_dir: Path, level: str = "INFO", filename: str = "copilot.log") -> logging.Logger:
    global _CONFIGURED
    root = logging.getLogger()
    if _CONFIGURED:
        return logging.getLogger("app")

    lvl = getattr(logging, str(level).upper(), logging.INFO)
    root.setLevel(lvl)
    formatter = logging.Formatter(_FMT, datefmt="%H:%M:%S")

    console = None
    if sys.stdout is not None:
        # windowed 打包产物没有控制台：此时挂 StreamHandler 会在第一条日志就炸
        console = logging.StreamHandler(stream=sys.stdout)
        console.setLevel(max(lvl, logging.INFO))
        console.setFormatter(formatter)
        root.addHandler(console)

    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_dir / filename, maxBytes=4 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
        file_handler.setLevel(lvl)
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
    except OSError:
        root.warning("日志文件不可写，仅输出到控制台")

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)

    _CONFIGURED = True
    return logging.getLogger("app")


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
