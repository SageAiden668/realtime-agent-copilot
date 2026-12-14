"""贯穿全链路的不可变数据模型。

说话人只分两类，且由「采集设备」决定，不做声纹分离：
- customer：WASAPI Loopback 采到的系统播放声（客户）
- agent：麦克风采到的本地说话声（客服）
"""

from __future__ import annotations

from dataclasses import dataclass, field

SPEAKER_CUSTOMER = "customer"
SPEAKER_AGENT = "agent"
SPEAKER_LABELS = {SPEAKER_CUSTOMER: "客户", SPEAKER_AGENT: "客服"}


@dataclass(slots=True)
class AudioChunk:
    """采集回调产出的原始帧（已下混为单声道 float32，未重采样）。"""

    speaker: str
    t: float                 # 会话相对时间（秒），采集回调时刻
    sample_rate: int
    samples: object          # np.ndarray, dtype=float32, shape=(n,)


@dataclass(slots=True)
class Utterance:
    """端点检测切出的一句完整语音。"""

    speaker: str
    t_start: float
    t_end: float
    pcm: bytes               # 16kHz / 16bit / mono
    sample_rate: int = 16000

    @property
    def duration(self) -> float:
        return max(0.0, self.t_end - self.t_start)


@dataclass(slots=True)
class TranscriptSegment:
    """ASR 输出的一句话。"""

    seq: int
    speaker: str
    t_start: float
    t_end: float
    text: str
    pcm: bytes | None = None
    latency_ms: float = 0.0

    @property
    def label(self) -> str:
        return SPEAKER_LABELS.get(self.speaker, self.speaker)


@dataclass(slots=True)
class KBDoc:
    """一条标准话术。"""

    id: str
    question: str
    answer: str
    tags: list[str] = field(default_factory=list)
    source: str = ""


@dataclass(slots=True)
class Hit:
    doc: KBDoc
    score: float
    source: str = "fused"


@dataclass(slots=True)
class RetrievalResult:
    hit: bool
    hits: list[Hit] = field(default_factory=list)
    score: float = 0.0
    reason: str = "empty"     # hit | low_score | ambiguous | empty | not_ready


@dataclass(slots=True)
class Suggestion:
    """要上屏的推荐话术。"""

    seq: int
    for_seq: int
    text: str
    points: list[str] = field(default_factory=list)
    risk: str = ""
    source: str = "fallback"  # kb | llm | fallback
    latency_ms: float = 0.0
    note: str = ""


@dataclass(slots=True)
class EmotionState:
    label: str
    score: int                # 0~100，越高越激烈
    trend: str = "flat"       # up | down | flat
    ts: float = 0.0


EMOTION_LEVELS = (
    (30, "平静"),
    (50, "疑虑"),
    (70, "不满"),
    (85, "愤怒"),
    (101, "投诉倾向"),
)


def emotion_label(score: int) -> str:
    for upper, label in EMOTION_LEVELS:
        if score < upper:
            return label
    return "投诉倾向"
