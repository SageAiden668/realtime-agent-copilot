"""大模型客户端（OpenAI 兼容协议）。

一套实现覆盖云端与本地，靠 provider 切换：
- deepseek  → https://api.deepseek.com/v1      deepseek-chat
- qwen      → DashScope 兼容模式              qwen-plus
- openai    → https://api.openai.com/v1        gpt-4o-mini
- ollama    → http://127.0.0.1:11434/v1        qwen2.5:7b（本地，需先 ollama pull）
- custom    → 自填 base_url / model（vLLM、One-API、各类中转都适用）

Ollama 走 /v1 兼容端点而不是原生 /api/chat：这样本地与云端共用一条代码路径，
也让「数据不出内网」与「用云端大模型」变成改一行配置的事。

失败策略：短超时（8s）+ 单次重试 + 立即返回 None。
坐席场景里「等 30 秒拿到完美答案」等于没有答案，宁可降级用检索片段。
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field

from ..config import LLMConfig

PROVIDERS: dict[str, dict[str, str]] = {
    "openai": {"base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini"},
    "deepseek": {"base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat"},
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-plus",
    },
    "moonshot": {"base_url": "https://api.moonshot.cn/v1", "model": "moonshot-v1-8k"},
    "ollama": {"base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5:7b"},
    "custom": {"base_url": "", "model": ""},
}

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


@dataclass
class LLMResult:
    ok: bool
    reply: str = ""
    points: list[str] = field(default_factory=list)
    risk: str = ""
    error: str = ""
    latency_ms: float = 0.0


class LLMClient:
    def __init__(self, cfg: LLMConfig, log: logging.Logger) -> None:
        self.cfg = cfg
        self.log = log
        self._client = None
        self._lock = threading.Lock()
        self._last_call = 0.0
        self.last_error = ""
        self.call_count = 0

    # ---------------- 解析配置 ----------------

    @property
    def provider(self) -> str:
        return (self.cfg.provider or "custom").strip().lower()

    def _defaults(self) -> dict[str, str]:
        return PROVIDERS.get(self.provider, PROVIDERS["custom"])

    @property
    def base_url(self) -> str:
        return (self.cfg.base_url or self._defaults()["base_url"]).rstrip("/")

    @property
    def model(self) -> str:
        return self.cfg.model or self._defaults()["model"]

    def _api_key(self) -> str:
        if self.cfg.api_key:
            return self.cfg.api_key
        if self.provider == "ollama":
            return "ollama"                      # 本地服务不校验，占位即可
        return ""

    @property
    def available(self) -> bool:
        if not self.base_url or not self.model:
            return False
        return bool(self._api_key())

    def describe(self) -> str:
        if not self.base_url or not self.model:
            return f"未配置（provider={self.provider}，缺少 base_url 或 model）"
        if not self._api_key():
            return f"{self.provider} | {self.model} | 缺少 API Key，请设置环境变量 {self.cfg.api_key_env}"
        return f"{self.provider} | {self.model} | {self.base_url}"

    # ---------------- 调用 ----------------

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        from openai import OpenAI

        self._client = OpenAI(
            base_url=self.base_url,
            api_key=self._api_key(),
            timeout=self.cfg.timeout_s,
            max_retries=max(0, int(self.cfg.max_retries)),
        )
        return self._client

    def _throttle(self) -> None:
        gap = float(self.cfg.min_interval_s)
        if gap <= 0:
            return
        with self._lock:
            wait = self._last_call + gap - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()

    def reset_throttle(self) -> None:
        with self._lock:
            self._last_call = 0.0

    def chat_json(self, messages: list[dict[str, str]]) -> LLMResult:
        if not self.available:
            return LLMResult(ok=False, error="未配置可用的模型服务")
        self._throttle()
        started = time.perf_counter()
        try:
            client = self._ensure_client()
            content = self._request(client, messages, json_mode=True)
            payload = self._parse(content)
            if payload is None:
                content = self._request(client, messages, json_mode=False)
                payload = self._parse(content)
            if payload is None:
                return LLMResult(ok=False, error="返回内容不是合法 JSON", latency_ms=self._elapsed(started))
            self.call_count += 1
            return LLMResult(
                ok=True,
                reply=str(payload.get("reply") or payload.get("text") or "").strip(),
                points=[str(p) for p in (payload.get("points") or [])][:4],
                risk=str(payload.get("risk") or "").strip(),
                latency_ms=self._elapsed(started),
            )
        except Exception as exc:
            self.last_error = str(exc)
            self.log.warning("大模型调用失败：%s", exc)
            return LLMResult(ok=False, error=str(exc), latency_ms=self._elapsed(started))

    def _request(self, client, messages: list[dict[str, str]], json_mode: bool) -> str:
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": float(self.cfg.temperature),
            "max_tokens": int(self.cfg.max_tokens),
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception:
            if not json_mode:
                raise
            # 部分兼容端点不支持 response_format，去掉再试
            kwargs.pop("response_format", None)
            resp = client.chat.completions.create(**kwargs)
        if not resp.choices:
            return ""
        message = resp.choices[0].message
        content = message.content
        if isinstance(content, list):  # 少数实现返回分段内容
            return "".join(str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in content)
        return content or ""

    @staticmethod
    def _parse(content: str) -> dict | None:
        if not content:
            return None
        text = content.strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
        try:
            data = json.loads(text)
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            pass
        match = _JSON_BLOCK.search(text)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            return None

    @staticmethod
    def _elapsed(started: float) -> float:
        return (time.perf_counter() - started) * 1000.0

    def probe(self) -> tuple[bool, str]:
        """连通性自检，供 --check 使用（会真实发一次最小请求）。"""
        if not self.available:
            return False, self.describe()
        result = self.chat_json(
            [
                {"role": "system", "content": '只输出 JSON：{"reply":"ok","points":[],"risk":""}'},
                {"role": "user", "content": "ping"},
            ]
        )
        if result.ok:
            return True, f"可用（{result.latency_ms:.0f}ms）| {self.describe()}"
        return False, f"不可用：{result.error} | {self.describe()}"
