"""端点检测（VAD）与语音分段。

流程：采集帧（任意采样率）→ 重采样 16k → 累积到 30ms 帧 → VAD 判定 → 攒成一句。

三个参数决定体验，都在 config 里可调：
- preroll_ms：语音起点前多留 300ms。不留的话「喂」这种短促起音经常被切掉。
- hangover_ms：尾静音 500ms 判定一句结束。太小会把一句话切成两半，
  太大会让建议迟到——500ms 是通话场景的经验值。
- min_utterance_ms：短于此视为咳嗽/键盘声丢弃，避免污染对话流。

webrtcvad 缺失时退化为能量阈值检测（自适应噪声底），效果差一些但流程不断。
"""

from __future__ import annotations

import logging
import queue
import threading
from collections import deque

import numpy as np

from ..config import AudioConfig
from ..core.bus import put_drop_oldest
from ..core.models import AudioChunk, Utterance
from .resample import float32_to_int16, resample

try:  # 可选依赖
    import webrtcvad as _webrtcvad  # type: ignore
except Exception:  # pragma: no cover
    _webrtcvad = None

TARGET_SR = 16000


class EndpointSegmenter:
    def __init__(self, cfg: AudioConfig, speaker: str, log: logging.Logger | None = None) -> None:
        self.cfg = cfg
        self.speaker = speaker
        self.log = log or logging.getLogger("app.vad")
        self.target_sr = TARGET_SR
        self.frame_ms = cfg.frame_ms
        self.frame_len = int(self.target_sr * self.frame_ms / 1000)

        self._vad = None
        if _webrtcvad is not None:
            try:
                self._vad = _webrtcvad.Vad(int(cfg.vad_aggressiveness))
            except Exception as exc:
                self.log.warning("webrtcvad 初始化失败（%s），退化为能量 VAD", exc)

        self._preroll: deque[np.ndarray] = deque(maxlen=max(1, cfg.preroll_ms // self.frame_ms))
        self._frames: list[np.ndarray] = []
        self._active = False
        self._silence_ms = 0
        self._t0 = 0.0
        self._cursor: float | None = None
        self._buf = np.zeros(0, dtype=np.int16)
        self._noise_floor = 0.004

    # ---------------- 对外 ----------------

    def feed(self, chunk: AudioChunk) -> list[Utterance]:
        out: list[Utterance] = []
        if self._cursor is None:
            self._cursor = chunk.t

        samples = resample(chunk.samples, chunk.sample_rate, self.target_sr)
        pcm = float32_to_int16(samples)
        if pcm.size:
            self._buf = pcm if self._buf.size == 0 else np.concatenate((self._buf, pcm))

        while self._buf.size >= self.frame_len:
            frame = self._buf[: self.frame_len]
            self._buf = self._buf[self.frame_len :]
            t_frame = self._cursor
            self._cursor += self.frame_ms / 1000.0
            utt = self._consume(frame, t_frame)
            if utt is not None:
                out.append(utt)
        return out

    def flush(self) -> Utterance | None:
        if self._active:
            return self._close()
        self._reset()
        return None

    # ---------------- 内部 ----------------

    def _consume(self, frame: np.ndarray, t_frame: float) -> Utterance | None:
        if self._is_speech(frame):
            if not self._active:
                self._active = True
                self._frames = list(self._preroll)
                self._t0 = t_frame - len(self._frames) * self.frame_ms / 1000.0
                self._preroll.clear()
            self._frames.append(frame)
            self._silence_ms = 0
        else:
            if not self._active:
                self._preroll.append(frame)
                return None
            self._frames.append(frame)
            self._silence_ms += self.frame_ms
            if self._silence_ms >= self.cfg.hangover_ms:
                return self._close()
            return None

        if self._active and len(self._frames) * self.frame_ms >= self.cfg.max_utterance_ms:
            return self._close()
        return None

    def _is_speech(self, frame: np.ndarray) -> bool:
        if self._vad is not None:
            try:
                return bool(self._vad.is_speech(frame.tobytes(), self.target_sr))
            except Exception:
                pass
        x = frame.astype(np.float32) / 32768.0
        level = float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0
        if level < self._noise_floor * 1.5:
            self._noise_floor = 0.98 * self._noise_floor + 0.02 * level
        return level > max(0.010, self._noise_floor * 3.0)

    def _close(self) -> Utterance | None:
        frames = self._frames
        trim = int(self._silence_ms // self.frame_ms)
        if trim > 0 and trim < len(frames):
            frames = frames[:-trim]
        total_ms = len(frames) * self.frame_ms
        t0 = max(0.0, self._t0)
        self._reset()
        if total_ms < self.cfg.min_utterance_ms or not frames:
            return None
        pcm = np.concatenate(frames).astype(np.int16).tobytes()
        return Utterance(
            speaker=self.speaker,
            t_start=t0,
            t_end=t0 + total_ms / 1000.0,
            pcm=pcm,
            sample_rate=self.target_sr,
        )

    def _reset(self) -> None:
        self._frames = []
        self._active = False
        self._silence_ms = 0
        self._preroll.clear()


class SegmentationWorker(threading.Thread):
    """消费音频队列 → 切句 → 投递到 ASR 队列。每路一个实例（T3a / T3b）。"""

    def __init__(
        self,
        name: str,
        in_queue: queue.Queue,
        out_queue: queue.Queue,
        segmenter: EndpointSegmenter,
        stop_event: threading.Event,
        log: logging.Logger,
    ) -> None:
        super().__init__(name=name, daemon=False)
        self.in_queue = in_queue
        self.out_queue = out_queue
        self.segmenter = segmenter
        self.stop_event = stop_event
        self.log = log
        self.utterance_count = 0

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                chunk = self.in_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if chunk is None:
                break
            for utt in self.segmenter.feed(chunk):
                self._emit(utt)
        tail = self.segmenter.flush()
        if tail is not None:
            self._emit(tail)
        self.log.debug("%s 退出，累计切句 %d", self.name, self.utterance_count)

    def _emit(self, utt: Utterance) -> None:
        self.utterance_count += 1
        put_drop_oldest(self.out_queue, utt)
