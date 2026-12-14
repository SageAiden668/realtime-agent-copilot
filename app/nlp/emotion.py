"""客户情绪判定。

双通道融合，理由是单一通道都会误判：
- 文本通道：能抓语义层的不满（「你们这算什么规定」），但漏掉「用词平静、语气很冲」；
- 声学通道：能量/过零率/基频抖动，能抓「在吼但没说什么狠话」，但怕噪声。

工业上更准的做法是训练 SER 模型，但公开集（IEMOCAP 等）是英文表演语料，
迁到国内电话音上掉点严重，且要拖 torch。这里用轻量规则 + 声学特征，
把「要不要提高警惕」这个二值判断做对，比把情绪分类做精细更重要。
"""

from __future__ import annotations

import numpy as np

from ..core.models import EmotionState, emotion_label

NEG_LEXICON: dict[str, int] = {
    "投诉": 18, "曝光": 20, "起诉": 22, "律师": 16, "消协": 18, "工信部": 20,
    "12315": 20, "监管": 14, "举报": 18, "骗子": 26, "欺诈": 26, "骗人": 22,
    "垃圾": 14, "恶心": 18, "无语": 12, "离谱": 16, "过分": 16, "凭什么": 16,
    "不满意": 14, "不认可": 12, "不认同": 12, "不接受": 12, "不同意": 10,
    "怎么回事": 10, "什么意思": 8, "生气": 16, "愤怒": 22, "受不了": 18,
    "忍不了": 18, "烦": 10, "催": 6, "急": 6, "耽误": 12, "损失": 12,
    "赔偿": 14, "退钱": 12, "搞错": 10, "搞什么": 16, "什么玩意": 20,
    "太差": 16, "差劲": 16, "态度": 10, "不管": 10, "没人管": 16,
    "推脱": 14, "拖延": 12, "坑": 12, "说不过去": 12, "不合理": 12,
    "违规": 14, "霸王条款": 16, "重复扣费": 16,
}

POS_LEXICON: dict[str, int] = {
    "谢谢": -8, "感谢": -8, "辛苦了": -8, "理解": -6, "满意": -10,
    "好的": -3, "可以": -3, "没问题": -6, "麻烦了": -4, "支持": -4,
}

INTENSIFIERS = ("非常", "特别", "太", "极其", "真的", "根本", "完全", "一直", "已经", "简直")


def text_intensity(text: str) -> int:
    """0~100，纯规则，零延迟。"""
    if not text:
        return 0
    score = 22
    hits = 0
    for word, weight in NEG_LEXICON.items():
        if word in text:
            score += weight
            hits += 1
    for word, weight in POS_LEXICON.items():
        if word in text:
            score += weight
    if hits:
        score += min(hits, 4) * 4                     # 多个负面词叠加
    for word in INTENSIFIERS:
        if word in text:
            score += 5
    score += min(text.count("！") + text.count("!"), 3) * 5
    score += min(text.count("？") + text.count("?"), 3) * 2
    if len(text) > 40 and hits >= 2:                  # 长句 + 多次抱怨 = 纠缠
        score += 6
    return int(max(0, min(100, score)))


def _pitch(frame: np.ndarray, sr: int) -> float | None:
    x = frame - float(frame.mean())
    energy = float(np.sqrt(np.mean(np.square(x))))
    if energy < 0.01:
        return None
    min_lag = max(2, int(sr / 400))
    max_lag = int(sr / 70)
    if max_lag >= x.size:
        return None
    ac = np.correlate(x, x, mode="full")[x.size - 1 :]
    if ac[0] <= 0:
        return None
    seg = ac[min_lag:max_lag]
    if seg.size == 0:
        return None
    lag = int(np.argmax(seg)) + min_lag
    if ac[lag] / ac[0] < 0.3:                          # 清音/噪声，不算基频
        return None
    return float(sr) / lag


def acoustic_arousal(pcm: bytes, sample_rate: int = 16000) -> int:
    """0~100，语音的「激动程度」（响、尖、音高跳动）。"""
    if not pcm:
        return 0
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    frame_len = int(sample_rate * 0.03)
    n = x.size // frame_len
    if n < 5:
        return 0
    frames = x[: n * frame_len].reshape(n, frame_len)
    rms = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-12)
    loud_db = 20.0 * np.log10(rms + 1e-9)
    thr = float(np.percentile(loud_db, 60))
    active = frames[loud_db >= thr]
    if active.shape[0] == 0:
        return 0

    loud = float(np.mean(loud_db[loud_db >= thr]))
    loud_n = _clip01((loud + 40.0) / 28.0)            # -40dB→0, -12dB→1

    zcr = np.mean(np.abs(np.diff(np.sign(active), axis=1)) > 0, axis=1)
    zcr_n = _clip01(float(np.mean(zcr)) / 0.25)

    f0s = [f for f in (_pitch(af, sample_rate) for af in active[:60]) if f]
    if len(f0s) >= 3:
        arr = np.asarray(f0s)
        cv = float(np.std(arr) / max(1.0, float(np.mean(arr))))
        pitch_n = _clip01(cv / 0.45)
    else:
        pitch_n = 0.3

    return int(round(100.0 * (0.55 * loud_n + 0.15 * zcr_n + 0.30 * pitch_n)))


def _clip01(v: float) -> float:
    return 0.0 if v < 0 else (1.0 if v > 1 else v)


class EmotionTracker:
    """把逐句的瞬时分数平滑成一条能上屏的情绪曲线。"""

    def __init__(self, enable_acoustic: bool = True) -> None:
        self.enable_acoustic = enable_acoustic
        self.score: float | None = None
        self._last: float | None = None

    def update(self, text: str, pcm: bytes | None, ts: float) -> EmotionState:
        text_score = text_intensity(text)
        if self.enable_acoustic and pcm:
            acoustic = acoustic_arousal(pcm)
            raw = 0.72 * text_score + 0.28 * acoustic
        else:
            raw = float(text_score)

        if self.score is None:
            self.score = raw
        else:
            # 非对称平滑：升高快、回落慢。
            # 对称 EMA 会让一句明显的怒吼只推到「不满」，坐席还没来得及警惕；
            # 而情绪回落太快又会让「刚骂完人」的客户在下一句显得平静，掩盖升级风险。
            alpha = 0.35 if raw > self.score else 0.75
            self.score = alpha * self.score + (1 - alpha) * raw

        prev = self._last if self._last is not None else self.score
        delta = self.score - prev
        trend = "up" if delta > 3 else ("down" if delta < -3 else "flat")
        self._last = self.score

        value = int(round(max(0.0, min(100.0, self.score))))
        return EmotionState(label=emotion_label(value), score=value, trend=trend, ts=ts)

    def reset(self) -> None:
        self.score = None
        self._last = None
