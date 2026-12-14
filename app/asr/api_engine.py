"""在线识别后端（OpenAI 兼容 /audio/transcriptions）。

用它的场景很具体：内网机器下不到本地模型（huggingface 不可达、磁盘/显卡不够），
但通话本身还在进行，坐席需要可用能力。此时把 16k 单声道 WAV 直接 POST 给托管接口，
是改动最小、当天能上的方案。

代价必须让使用方知情：**客户语音会离开本机**。README 的合规章节已同步更新，
`asr.backend: api` 是非默认配置，不会被无意启用。

实测可达性（无 Key 时应返回 401/403 而非超时）：
    SiliconFlow / DashScope / 智谱 / Groq 可达；OpenAI 在部分网络下不可达。
"""

from __future__ import annotations

import io
import logging
import time
import wave

from ..config import ASR_API_PROVIDERS, ASRApiConfig


def pcm_to_wav(pcm: bytes, sample_rate: int = 16000) -> bytes:
    """16bit 单声道裸 PCM → 标准 WAV。所有托管接口都要求容器格式。"""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


class WhisperApiEngine:
    def __init__(self, cfg: ASRApiConfig, language: str, log: logging.Logger) -> None:
        self.cfg = cfg
        self.language = language
        self.log = log
        self._client = None
        self.loaded = False
        self.error = ""
        self.backend = "-"
        self.load_seconds = 0.0
        self._supports_language = True

    # ---------------- 配置解析 ----------------

    @property
    def provider(self) -> str:
        return (self.cfg.provider or "custom").strip().lower()

    def _defaults(self) -> dict[str, str]:
        return ASR_API_PROVIDERS.get(self.provider, {"base_url": "", "model": ""})

    @property
    def base_url(self) -> str:
        return (self.cfg.base_url or self._defaults()["base_url"]).rstrip("/")

    @property
    def model(self) -> str:
        return self.cfg.model or self._defaults()["model"]

    def _api_key(self) -> str:
        return self.cfg.api_key or f"<未设置 {self.cfg.api_key_env}>"

    @property
    def available(self) -> bool:
        return bool(self.base_url and self.model and self.cfg.api_key)

    def describe(self) -> str:
        if not self.base_url or not self.model:
            return f"未配置（provider={self.provider}，缺少 base_url 或 model）"
        if not self.cfg.api_key:
            return (
                f"{self.provider} | {self.model} | 缺少 API Key，"
                f"请设置环境变量 {self.cfg.api_key_env}"
            )
        return f"{self.provider} | {self.model} | {self.base_url}"

    # ---------------- 生命周期 ----------------

    def load(self) -> None:
        if not self.available:
            raise RuntimeError(
                "在线语音识别未配置完整：" + self.describe() + "\n"
                "  设置环境变量后重启，例如：\n"
                f"    set {self.cfg.api_key_env}=sk-xxxx\n"
                "  或改回本地识别：config.yaml → asr.backend: local"
            )
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("缺少 openai 依赖：pip install openai") from exc

        started = time.perf_counter()
        self._client = OpenAI(
            base_url=self.base_url,
            api_key=self.cfg.api_key,
            timeout=self.cfg.timeout_s,
            max_retries=max(0, int(self.cfg.max_retries)),
        )
        self.backend = f"api:{self.provider}/{self.model}"
        self.loaded = True
        self.load_seconds = time.perf_counter() - started
        self.log.info("ASR 就绪：%s（%s）", self.backend, self.base_url)

    @property
    def ready(self) -> bool:
        return self.loaded and self._client is not None

    # ---------------- 识别 ----------------

    def transcribe(self, pcm: bytes, sample_rate: int = 16000) -> tuple[str, float]:
        if not self.ready or not pcm:
            return "", 0.0
        duration = len(pcm) / 2.0 / sample_rate
        if duration < 0.2:
            return "", 0.0

        wav = pcm_to_wav(pcm, sample_rate)
        started = time.perf_counter()
        try:
            text = self._request(wav)
        except Exception as exc:
            self.error = str(exc)
            self.log.warning("在线识别失败（%.1fs 音频）：%s", duration, exc)
            return "", 0.0
        self.log.debug(
            "在线识别完成 %.1fs 音频 → %d 字，耗时 %.0fms",
            duration, len(text), (time.perf_counter() - started) * 1000,
        )
        return text, duration

    def _request(self, wav: bytes) -> str:
        kwargs = {
            "model": self.model,
            "file": ("chunk.wav", wav, "audio/wav"),
            "response_format": "json",
        }
        if self.language and self._supports_language:
            kwargs["language"] = self.language
        try:
            resp = self._client.audio.transcriptions.create(**kwargs)
        except Exception as exc:
            # 部分平台不接受 language 参数（如 SenseVoice 自带语种判定），去掉再试一次
            if "language" in kwargs and _is_bad_param(exc):
                self._supports_language = False
                kwargs.pop("language")
                self.log.info("该接口不接受 language 参数，已自动省略")
                resp = self._client.audio.transcriptions.create(**kwargs)
            else:
                raise
        return _text_of(resp)

    # ---------------- 自检 ----------------

    def probe(self) -> tuple[bool, str]:
        """只读探测：列出模型，不产生识别费用。"""
        if not self.available:
            return False, self.describe()
        try:
            from openai import OpenAI

            client = OpenAI(
                base_url=self.base_url, api_key=self.cfg.api_key, timeout=10.0, max_retries=0
            )
            ids = [m.id for m in client.models.list().data]
            return True, f"可用，{len(ids)} 个模型 | {self.describe()}"
        except Exception as exc:
            return False, f"不可用：{exc} | {self.describe()}"


def _is_bad_param(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(k in text for k in ("language", "unexpected", "invalid", "400", "unsupported"))


def _text_of(resp) -> str:
    if resp is None:
        return ""
    if isinstance(resp, str):
        return resp.strip()
    if isinstance(resp, dict):
        return str(resp.get("text") or "").strip()
    return str(getattr(resp, "text", "") or "").strip()
