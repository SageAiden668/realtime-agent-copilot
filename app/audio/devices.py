"""WASAPI 设备枚举与选择。

为什么用 pyaudiowpatch 而不是虚拟声卡方案（VB-Cable 之类）：
WASAPI 的 loopback 采集允许直接抓取「某个渲染端点的输出」，
不需要在系统里插一个虚拟设备、也不需要用户改默认播放设备。
资金与运维成本都是零，且不会因为用户误切设备而静音。

关键约束：loopback 设备在 Windows 上表现为「带 maxInputChannels 的输入端点」，
且 isLoopbackDevice=True，必须与对应的渲染设备成对使用。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..core.models import SPEAKER_AGENT, SPEAKER_CUSTOMER


class AudioDeviceError(RuntimeError):
    pass


def import_pyaudio():
    try:
        import pyaudiowpatch as pyaudio  # type: ignore
    except ImportError as exc:  # pragma: no cover - 依赖缺失时的明确提示
        raise AudioDeviceError(
            "缺少音频库 PyAudioWPatch。请执行：pip install PyAudioWPatch"
        ) from exc
    return pyaudio


@dataclass
class DeviceInfo:
    index: int
    name: str
    channels: int
    rate: int
    is_loopback: bool

    @property
    def kind(self) -> str:
        return "loopback" if self.is_loopback else "input"

    def __str__(self) -> str:
        tag = "LOOPBACK" if self.is_loopback else "INPUT"
        return f"[{self.index:>2}] {tag:<8} {self.channels}ch {self.rate}Hz  {self.name}"


def enumerate_devices() -> list[DeviceInfo]:
    pyaudio = import_pyaudio()
    pa = pyaudio.PyAudio()
    try:
        wasapi_index = pa.get_host_api_info_by_type(pyaudio.paWASAPI)["index"]
        result: list[DeviceInfo] = []
        for i in range(pa.get_device_count()):
            info = pa.get_device_info_by_index(i)
            if int(info.get("hostApi", -1)) != wasapi_index:
                continue
            channels = int(info.get("maxInputChannels", 0))
            if channels <= 0:
                continue
            result.append(
                DeviceInfo(
                    index=int(info["index"]),
                    name=str(info.get("name", "")).strip(),
                    channels=channels,
                    rate=int(round(float(info.get("defaultSampleRate", 48000)))),
                    is_loopback=bool(info.get("isLoopbackDevice", False)),
                )
            )
        return result
    finally:
        pa.terminate()


def describe_devices() -> str:
    try:
        devices = enumerate_devices()
    except AudioDeviceError as exc:
        return str(exc)
    loopbacks = [d for d in devices if d.is_loopback]
    inputs = [d for d in devices if not d.is_loopback]
    lines = ["", "WASAPI 设备列表", "=" * 72, "", "【客户声 → 选 Loopback】"]
    lines += [f"  {d}" for d in loopbacks] or ["  （无，请确认系统存在可用的播放设备）"]
    lines += ["", "【客服声 → 选麦克风 INPUT】"]
    lines += [f"  {d}" for d in inputs] or ["  （无，请确认麦克风已连接）"]
    lines += ["", "把上面的数字填到 config.yaml 的 audio.loopback_device / audio.mic_device，", ""]
    return "\n".join(lines)


def _default_loopback_index() -> int | None:
    pyaudio = import_pyaudio()
    pa = pyaudio.PyAudio()
    try:
        info = pa.get_default_wasapi_loopback()
        return int(info["index"])
    except Exception:
        return None
    finally:
        pa.terminate()


def _default_input_index() -> int | None:
    pyaudio = import_pyaudio()
    pa = pyaudio.PyAudio()
    try:
        info = pa.get_default_input_device_info()
        return int(info["index"])
    except Exception:
        return None
    finally:
        pa.terminate()


def resolve_loopback(preferred: int | None) -> DeviceInfo:
    devices = [d for d in enumerate_devices() if d.is_loopback]
    if not devices:
        raise AudioDeviceError("未找到任何 WASAPI Loopback 设备，请确认有可用的播放设备")
    if preferred is not None:
        for d in devices:
            if d.index == preferred:
                return d
        raise AudioDeviceError(f"指定的 loopback_device={preferred} 不可用，请重新运行 --list-devices")
    default_idx = _default_loopback_index()
    for d in devices:
        if d.index == default_idx:
            return d
    return devices[0]


def resolve_mic(preferred: int | None) -> DeviceInfo:
    devices = [d for d in enumerate_devices() if not d.is_loopback]
    if not devices:
        raise AudioDeviceError("未找到任何 WASAPI 输入设备（麦克风）")
    if preferred is not None:
        for d in devices:
            if d.index == preferred:
                return d
        raise AudioDeviceError(f"指定的 mic_device={preferred} 不可用，请重新运行 --list-devices")
    default_idx = _default_input_index()
    for d in devices:
        if d.index == default_idx:
            return d
    return devices[0]


def resolve_pair(loopback_pref: int | None, mic_pref: int | None) -> tuple[DeviceInfo, DeviceInfo]:
    return resolve_loopback(loopback_pref), resolve_mic(mic_pref)


SPEAKER_OF = {"loopback": SPEAKER_CUSTOMER, "input": SPEAKER_AGENT}
