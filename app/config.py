"""配置加载。

设计要点：
1. 单一数据源 —— dataclass 定义默认值，YAML 只做覆盖，因此任何字段缺失都能跑。
2. 环境变量优先 —— 密钥永不落盘到 config.yaml（写到环境变量即可）。
3. 路径归一 —— 配置里的相对路径统一相对项目根目录解析，避免受 CWD 影响。

配置解析失败属常见故障（缩进错误、类型写错）。默认值兜底后单字段出错不应拖垮整机启动，
所以采用「逐字段容错」：非法值保留默认并记录，由调用方统一打印告警。
"""

from __future__ import annotations

import copy
import os
import sys
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


def _project_root() -> Path:
    """项目根目录。

    打包后（PyInstaller one-folder）`__file__` 指向 _internal 内部，
    配置、模型、日志必须落在 exe 同级目录，否则用户找不到也改不了。
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


PROJECT_ROOT = _project_root()
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
EXAMPLE_CONFIG_PATH = PROJECT_ROOT / "config.example.yaml"


@dataclass
class AudioConfig:
    loopback_device: int | None = None
    mic_device: int | None = None
    frame_ms: int = 30
    preroll_ms: int = 300
    hangover_ms: int = 500
    min_utterance_ms: int = 800
    max_utterance_ms: int = 12000
    vad_aggressiveness: int = 2
    queue_size: int = 50
    input_format: str = "float32"

    def validate(self, warn: list[str]) -> None:
        if self.frame_ms not in (10, 20, 30):
            warn.append(f"audio.frame_ms={self.frame_ms} 不受 webrtcvad 支持，已改为 30")
            self.frame_ms = 30
        if not (0 <= self.vad_aggressiveness <= 3):
            warn.append("audio.vad_aggressiveness 需在 0~3，已改为 2")
            self.vad_aggressiveness = 2
        if self.queue_size < 4:
            warn.append("audio.queue_size 过小，已改为 50")
            self.queue_size = 50
        if self.max_utterance_ms <= self.min_utterance_ms:
            warn.append("audio.max_utterance_ms 需大于 min_utterance_ms，已改为 12000")
            self.max_utterance_ms = 12000


@dataclass
class ASRApiConfig:
    """在线识别（OpenAI 兼容 /audio/transcriptions）。

    存在的理由：内网机器常常下不到本地模型（huggingface 不可达），
    而 Whisper 类 HTTP 接口是同一套推理能力的托管版，改一行配置即可用。
    代价是客户语音会离开本机——这一点必须让使用方知情。
    """

    provider: str = "siliconflow"   # siliconflow | openai | groq | dashscope | custom
    base_url: str = ""
    model: str = ""
    api_key: str = ""
    api_key_env: str = "COPILOT_ASR_API_KEY"
    timeout_s: float = 12.0
    max_retries: int = 1


@dataclass
class ASRConfig:
    backend: str = "local"          # local | api
    model: str = "large-v3"
    device: str = "auto"
    compute_type: str = "auto"
    cpu_model: str = "small"
    downgrade_on_cpu: bool = True
    language: str = "zh"
    beam_size: int = 5
    model_dir: str = "models"
    initial_prompt: str = "以下是客服与客户的普通话电话通话。"
    api: ASRApiConfig = field(default_factory=ASRApiConfig)

    def validate(self, warn: list[str]) -> None:
        if self.backend not in ("local", "api"):
            warn.append(f"asr.backend={self.backend} 无效，已改为 local")
            self.backend = "local"
        if self.backend == "api" and not (self.api.base_url or self.api.provider in ASR_API_PROVIDERS):
            warn.append(f"asr.api.provider={self.api.provider} 未知且未填 base_url，将退化为 local")
            self.backend = "local"


# 各 provider 的默认端点与模型（模型名以各平台文档为准，可被 config 覆盖）
ASR_API_PROVIDERS: dict[str, dict[str, str]] = {
    "siliconflow": {"base_url": "https://api.siliconflow.cn/v1", "model": "FunAudioLLM/SenseVoiceSmall"},
    "openai": {"base_url": "https://api.openai.com/v1", "model": "whisper-1"},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "model": "whisper-large-v3-turbo"},
    "dashscope": {"base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "paraformer-v2"},
}


@dataclass
class KBConfig:
    dir: str = "data/kb"
    index_dir: str = "data/index"
    top_k: int = 3
    hit_threshold: float = 0.55
    margin: float = 0.06
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    enable_vectors: bool = True
    rrf_k: int = 60
    bm25_weight: float = 1.0
    vector_weight: float = 1.0


@dataclass
class LLMConfig:
    provider: str = "deepseek"
    base_url: str = ""
    model: str = ""
    api_key: str = ""
    api_key_env: str = "COPILOT_LLM_API_KEY"
    temperature: float = 0.3
    max_tokens: int = 512
    timeout_s: float = 8.0
    max_retries: int = 1
    min_interval_s: float = 2.0


@dataclass
class UIConfig:
    alpha: float = 0.94
    width: int = 430
    height: int = 700
    topmost: bool = True
    font_family: str = "Microsoft YaHei UI"
    font_size: int = 10
    show_agent_text: bool = True
    hotkeys: bool = True
    toggle_hotkey: str = "ctrl+alt+h"
    click_through_hotkey: str = "ctrl+alt+t"

    def validate(self, warn: list[str]) -> None:
        if not (0.3 <= self.alpha <= 1.0):
            warn.append("ui.alpha 需在 0.3~1.0，已改为 0.94")
            self.alpha = 0.94


@dataclass
class RuntimeConfig:
    log_dir: str = "logs"
    log_level: str = "INFO"
    session_export_dir: str = "sessions"
    history_max_turns: int = 6


@dataclass
class AppConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    kb: KBConfig = field(default_factory=KBConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    warnings: list[str] = field(default_factory=list)

    def path(self, rel: str) -> Path:
        """把配置里的相对路径解析为绝对路径。"""
        p = Path(rel)
        return p if p.is_absolute() else PROJECT_ROOT / p


def _coerce(current: Any, value: Any) -> Any:
    """按默认值类型做一次轻量转换，容忍 YAML 里的字符串型数字。"""
    if isinstance(current, bool):
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if isinstance(current, int) and not isinstance(current, bool):
        try:
            return int(value)
        except (TypeError, ValueError):
            return current
    if isinstance(current, float):
        try:
            return float(value)
        except (TypeError, ValueError):
            return current
    return value


def _merge_into(obj: Any, data: dict[str, Any]) -> None:
    for f in fields(obj):
        if f.name not in data:
            continue
        value = data[f.name]
        current = getattr(obj, f.name)
        if is_dataclass(current):
            if isinstance(value, dict):
                _merge_into(current, value)
            continue
        if value is None:
            setattr(obj, f.name, None)
        else:
            setattr(obj, f.name, _coerce(current, value))


def _to_dict(obj: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in fields(obj):
        value = getattr(obj, f.name)
        if f.name == "warnings":
            continue
        out[f.name] = _to_dict(value) if is_dataclass(value) else value
    return out


def _apply_env(cfg: AppConfig) -> None:
    key = os.environ.get(cfg.llm.api_key_env) or os.environ.get("OPENAI_API_KEY")
    if key:
        cfg.llm.api_key = key
    if os.environ.get("COPILOT_LLM_PROVIDER"):
        cfg.llm.provider = os.environ["COPILOT_LLM_PROVIDER"].strip()
    if os.environ.get("COPILOT_LLM_MODEL"):
        cfg.llm.model = os.environ["COPILOT_LLM_MODEL"].strip()
    if os.environ.get("COPILOT_LLM_BASE_URL"):
        cfg.llm.base_url = os.environ["COPILOT_LLM_BASE_URL"].strip()
    if os.environ.get("COPILOT_ASR_MODEL"):
        cfg.asr.model = os.environ["COPILOT_ASR_MODEL"].strip()
    if os.environ.get("COPILOT_ASR_BACKEND"):
        cfg.asr.backend = os.environ["COPILOT_ASR_BACKEND"].strip()
    asr_key = os.environ.get(cfg.asr.api.api_key_env)
    if asr_key:
        cfg.asr.api.api_key = asr_key
    if os.environ.get("COPILOT_ASR_PROVIDER"):
        cfg.asr.api.provider = os.environ["COPILOT_ASR_PROVIDER"].strip()
    if os.environ.get("COPILOT_ASR_BASE_URL"):
        cfg.asr.api.base_url = os.environ["COPILOT_ASR_BASE_URL"].strip()


def save_config(cfg: AppConfig, path: Path | None = None) -> Path:
    target = path or DEFAULT_CONFIG_PATH
    data = _to_dict(copy.deepcopy(cfg))
    target.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )
    return target


def load_config(path: str | Path | None = None) -> AppConfig:
    """加载配置；文件不存在时用默认值生成一份，方便首次运行。"""
    target = Path(path) if path else DEFAULT_CONFIG_PATH
    cfg = AppConfig()

    if target.exists():
        try:
            raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            cfg.warnings.append(f"配置文件解析失败（{exc}），已使用默认值")
            raw = {}
        if isinstance(raw, dict):
            _merge_into(cfg, raw)
    else:
        try:
            if EXAMPLE_CONFIG_PATH.exists():
                target.write_text(EXAMPLE_CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
                raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
                if isinstance(raw, dict):
                    _merge_into(cfg, raw)
            else:
                save_config(cfg, target)
            cfg.warnings.append(f"未找到配置，已生成 {target.name}，请按需修改后重启")
        except OSError as exc:
            cfg.warnings.append(f"生成配置文件失败（{exc}），本次使用默认值运行")

    _apply_env(cfg)
    cfg.audio.validate(cfg.warnings)
    cfg.asr.validate(cfg.warnings)
    cfg.ui.validate(cfg.warnings)
    if cfg.kb.top_k < 1:
        cfg.kb.top_k = 1
    return cfg


def ensure_dirs(cfg: AppConfig) -> None:
    for rel in (
        cfg.asr.model_dir,
        cfg.kb.index_dir,
        cfg.runtime.log_dir,
        cfg.runtime.session_export_dir,
    ):
        cfg.path(rel).mkdir(parents=True, exist_ok=True)
    cfg.path(cfg.kb.dir).mkdir(parents=True, exist_ok=True)
