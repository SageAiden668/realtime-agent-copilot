"""ASR 引擎的统一契约与工厂。

两个实现必须满足同一个最小接口，上游（ASRWorker / AppController）只依赖接口：
- `load()`          加载模型或建立连接，失败抛异常（带可执行建议）
- `transcribe(pcm, sample_rate)`  16k/16bit/mono → (文本, 语音结束秒数)
- `ready` / `backend` / `error`

这样换引擎不需要改动流水线的任何一行。
"""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

from ..config import ASRConfig


@runtime_checkable
class ASREngine(Protocol):
    backend: str
    loaded: bool
    error: str

    @property
    def ready(self) -> bool: ...

    def load(self) -> None: ...

    def transcribe(self, pcm: bytes, sample_rate: int = 16000) -> tuple[str, float]: ...

    def describe(self) -> str: ...


def create_engine(cfg: ASRConfig, model_root: str, log: logging.Logger) -> ASREngine:
    if cfg.backend == "api":
        from .api_engine import WhisperApiEngine

        return WhisperApiEngine(cfg.api, cfg.language, log)

    from .engine import WhisperEngine

    return WhisperEngine(cfg, model_root, log)
