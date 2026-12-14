"""双路音频采集：Loopback（客户）+ 麦克风（客服）。

采集回调里只做三件事：拿字节 → 下混单声道 → 入队。
绝不在回调里做重采样、VAD 或任何可能阻塞的操作——回调阻塞会直接导致
WASAPI 缓冲溢出，表现为「说话吞字」，而且这种故障很难在日志里看出来。

格式协商：不同声卡支持的格式不同（多数 loopback 只给 float32 48k 立体声，
个别 USB 声卡只给 int16）。这里按候选项逐一尝试，第一个能打开的组合胜出，
避免用户因为换了耳机就启动失败。
"""

from __future__ import annotations

import logging

import numpy as np

from ..config import AudioConfig
from ..core.bus import Bus, put_drop_oldest
from ..core.clock import SessionClock
from ..core.models import SPEAKER_AGENT, SPEAKER_CUSTOMER, AudioChunk
from .devices import DeviceInfo, import_pyaudio
from .resample import downmix

_CANDIDATES = [
    ("float32", 0),   # (格式, 声道数上限)；0 表示用设备原生声道
    ("int16", 0),
    ("float32", 2),
    ("int16", 2),
    ("float32", 1),
    ("int16", 1),
]


class AudioCaptureManager:
    def __init__(
        self,
        cfg: AudioConfig,
        loopback: DeviceInfo,
        mic: DeviceInfo,
        bus: Bus,
        clock: SessionClock,
        log: logging.Logger,
    ) -> None:
        self.cfg = cfg
        self.loopback = loopback
        self.mic = mic
        self.bus = bus
        self.clock = clock
        self.log = log

        self.levels: dict[str, float] = {SPEAKER_CUSTOMER: 0.0, SPEAKER_AGENT: 0.0}
        self._pa = None
        self._streams: list = []
        self._pyaudio = None
        self._running = False

    # ---------------- 生命周期 ----------------

    def start(self) -> None:
        if self._running:
            return
        self._pyaudio = import_pyaudio()
        self._pa = self._pyaudio.PyAudio()
        try:
            self._streams.append(
                self._open(self.loopback, SPEAKER_CUSTOMER, self.bus.audio_customer)
            )
            self._streams.append(self._open(self.mic, SPEAKER_AGENT, self.bus.audio_agent))
        except Exception:
            self.stop()
            raise
        self._running = True
        self.log.info("采集已启动 | 客户声=%s | 客服声=%s", self.loopback.name, self.mic.name)

    def stop(self) -> None:
        self._running = False
        for stream in self._streams:
            try:
                if stream.is_active():
                    stream.stop_stream()
                stream.close()
            except Exception:
                pass
        self._streams.clear()
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None
            self.log.info("采集已停止")

    @property
    def running(self) -> bool:
        return self._running

    # ---------------- 打开单个流 ----------------

    def _open(self, device: DeviceInfo, speaker: str, out_queue) -> object:
        last_error: Exception | None = None
        frames = max(64, int(device.rate * self.cfg.frame_ms / 1000))

        for fmt_name, ch_cap in _CANDIDATES:
            pa_format = (
                self._pyaudio.paFloat32 if fmt_name == "float32" else self._pyaudio.paInt16
            )
            channels = device.channels if ch_cap == 0 else min(ch_cap, device.channels)
            channels = max(1, channels)
            try:
                stream = self._pa.open(
                    format=pa_format,
                    channels=channels,
                    rate=int(device.rate),
                    frames_per_buffer=frames,
                    input=True,
                    input_device_index=device.index,
                    stream_callback=self._make_callback(
                        speaker, fmt_name, channels, int(device.rate), out_queue
                    ),
                )
                if not stream.is_active():
                    stream.start_stream()
                self.log.info(
                    "打开 %s: %s | %s | %dch | %dHz | %d samples/帧",
                    speaker, device.name, fmt_name, channels, device.rate, frames,
                )
                return stream
            except Exception as exc:  # 逐个候选降级
                last_error = exc
                continue

        raise RuntimeError(f"无法打开设备 {device.name}：{last_error}")

    # ---------------- 回调 ----------------

    def _make_callback(self, speaker: str, fmt_name: str, channels: int, rate: int, out_queue):
        bus = self.bus
        clock = self.clock
        is_float = fmt_name == "float32"

        def callback(in_data, frame_count, time_info, status):
            if not self._running:
                return (None, self._pyaudio.paComplete)
            if status and status != self._pyaudio.paNoError:
                self.log.debug("采集状态告警 %s: %s", speaker, status)

            t = clock.now()
            dtype = np.float32 if is_float else np.int16
            raw = np.frombuffer(in_data, dtype=dtype)
            samples = raw if is_float else raw.astype(np.float32) / 32768.0

            level = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))) if samples.size else 0.0
            # 指数平滑，给 UI 一个不抖动的电平值
            self.levels[speaker] = self.levels.get(speaker, 0.0) * 0.7 + level * 0.3

            mono = downmix(samples, channels)
            ok = put_drop_oldest(
                out_queue,
                AudioChunk(speaker=speaker, t=t, sample_rate=rate, samples=mono),
            )
            if not ok:
                bus.metrics.chunks_dropped += 1
            bus.metrics.chunks_captured += 1
            return (None, self._pyaudio.paContinue)

        return callback
