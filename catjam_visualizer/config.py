"""Persistent per-profile latency configuration and Wired/Bluetooth output device detection."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_WIRED_LATENCY_MS = 0.0
DEFAULT_BLUETOOTH_LATENCY_MS = 170.0
DEFAULT_BASELINE_OFFSET_MS = 170.0

_BT_RE = re.compile(r"(bluez|bluetooth|a2dp|hands[-_ ]?free|\bhfp\b|\bhsp\b|bthenum|bthhf|\bbth\b|wireless)", re.IGNORECASE)
_WIRED_RE = re.compile(r"\b(analog|alc\d+|realtek|hdmi|displayport|spdif|iec958|built-in)\b", re.IGNORECASE)


def get_config_path() -> Path:
    """Return OS-appropriate config file path."""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
        return base / "CatJamVisualizer" / "config.json"
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "catjam-visualizer" / "config.json"


@dataclass
class VisualizerConfig:
    auto_switch_profile: bool = True
    baseline_offset_ms: float = DEFAULT_BASELINE_OFFSET_MS
    profiles: dict[str, float] = field(
        default_factory=lambda: {
            "wired": DEFAULT_WIRED_LATENCY_MS,
            "bluetooth": DEFAULT_BLUETOOTH_LATENCY_MS,
        }
    )
    last_profile: str = "wired"
    device_overrides: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path | None = None) -> VisualizerConfig:
        cfg_path = path or get_config_path()
        if not cfg_path.exists():
            return cls()
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()

        raw_profiles = data.get("profiles", {})
        profiles = {
            "wired": float(raw_profiles.get("wired", DEFAULT_WIRED_LATENCY_MS)),
            "bluetooth": float(raw_profiles.get("bluetooth", DEFAULT_BLUETOOTH_LATENCY_MS)),
        }
        overrides = {
            str(k): str(v)
            for k, v in data.get("device_overrides", {}).items()
            if v in ("wired", "bluetooth")
        }
        last_prof = str(data.get("last_profile", "wired"))
        if last_prof not in ("wired", "bluetooth"):
            last_prof = "wired"
        return cls(
            auto_switch_profile=bool(data.get("auto_switch_profile", True)),
            baseline_offset_ms=float(data.get("baseline_offset_ms", DEFAULT_BASELINE_OFFSET_MS)),
            profiles=profiles,
            last_profile=last_prof,
            device_overrides=overrides,
        )

    def save(self, path: Path | None = None) -> None:
        cfg_path = path or get_config_path()
        try:
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "auto_switch_profile": self.auto_switch_profile,
                "baseline_offset_ms": self.baseline_offset_ms,
                "profiles": self.profiles,
                "last_profile": self.last_profile,
                "device_overrides": self.device_overrides,
            }
            cfg_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError:
            pass


def classify_device_text(text: str, device_overrides: dict[str, str] | None = None, device_name: str = "") -> str:
    """Classify an audio output device description/properties as 'bluetooth' or 'wired'."""
    if device_overrides and device_name and device_name in device_overrides:
        return device_overrides[device_name]
    if _BT_RE.search(text):
        return "bluetooth"
    if _WIRED_RE.search(text):
        return "wired"
    return "wired"


def _detect_linux_output(device_overrides: dict[str, str] | None = None) -> tuple[str, str] | None:
    """Inspect active PipeWire/Pulse default audio sink using wpctl or pactl."""
    if shutil.which("wpctl"):
        try:
            out = subprocess.check_output(
                ["wpctl", "inspect", "@DEFAULT_AUDIO_SINK@"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.5,
            )
            nick = ""
            node_name = ""
            for line in out.splitlines():
                s = line.strip()
                if s.startswith("node.nick ="):
                    nick = s.split("=", 1)[1].strip().strip('"')
                elif s.startswith("node.description =") and not nick:
                    nick = s.split("=", 1)[1].strip().strip('"')
                elif s.startswith("node.name ="):
                    node_name = s.split("=", 1)[1].strip().strip('"')
            dev_name = nick or node_name or "Default Sink"
            profile = classify_device_text(out, device_overrides, dev_name)
            return profile, dev_name
        except Exception:
            pass

    if shutil.which("pactl"):
        try:
            default_sink = subprocess.check_output(
                ["pactl", "get-default-sink"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.5,
            ).strip()
            sinks_out = subprocess.check_output(
                ["pactl", "list", "sinks"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.5,
            )
            blocks = sinks_out.split("Sink #")
            for blk in blocks:
                if f"Name: {default_sink}" in blk:
                    desc = default_sink
                    for line in blk.splitlines():
                        if line.strip().startswith("Description:"):
                            desc = line.split(":", 1)[1].strip()
                            break
                    profile = classify_device_text(blk, device_overrides, desc)
                    return profile, desc
            if default_sink:
                return classify_device_text(default_sink, device_overrides, default_sink), default_sink
        except Exception:
            pass

    return None


def _detect_windows_output(device_overrides: dict[str, str] | None = None) -> tuple[str, str] | None:
    """Inspect default Windows audio output endpoint via PyAudioWPatch + Registry."""
    dev_name = ""
    try:
        import pyaudiowpatch as pyaudio  # type: ignore[import-not-found]

        p = pyaudio.PyAudio()
        try:
            wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            info = p.get_device_info_by_index(wasapi["defaultOutputDevice"])
            dev_name = str(info.get("name", ""))
        finally:
            p.terminate()
    except Exception:
        pass

    extra_text = dev_name
    # Also check Windows MMDevices Render registry for BTHENUM / BTHHFENUM enumerator clues
    try:
        import winreg  # type: ignore[import-not-found]

        render_key_path = r"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Render"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, render_key_path) as root:
            idx = 0
            while True:
                try:
                    sub_name = winreg.EnumKey(root, idx)
                    idx += 1
                except OSError:
                    break
                try:
                    with winreg.OpenKey(root, sub_name) as dev_key:
                        state, _ = winreg.QueryValueEx(dev_key, "DeviceState")
                        if state != 1:  # 1 = DEVICE_STATE_ACTIVE
                            continue
                        with winreg.OpenKey(dev_key, "Properties") as props:
                            vals = []
                            j = 0
                            while True:
                                try:
                                    _, v, _ = winreg.EnumValue(props, j)
                                    j += 1
                                    if isinstance(v, str):
                                        vals.append(v)
                                except OSError:
                                    break
                            joined = " ".join(vals)
                            if dev_name and any(part in joined for part in dev_name.split()[:2]):
                                extra_text = f"{dev_name} {joined}"
                                break
                except OSError:
                    continue
    except Exception:
        pass

    if not dev_name:
        return None
    return classify_device_text(extra_text, device_overrides, dev_name), dev_name


def detect_output_profile(device_overrides: dict[str, str] | None = None) -> tuple[str, str] | None:
    """Return ('bluetooth' | 'wired', device_name) for the current default audio output, or None."""
    if sys.platform == "win32":
        return _detect_windows_output(device_overrides)
    return _detect_linux_output(device_overrides)


class OutputProfileMonitor:
    """Background poller that tracks active audio output device ('wired' vs 'bluetooth')."""

    def __init__(self, config: VisualizerConfig, poll_interval_s: float = 2.0) -> None:
        self._config = config
        self._poll_interval = poll_interval_s
        self._lock = threading.Lock()
        self._profile = config.last_profile
        self._device_name = ""
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._poll_once()
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _poll_once(self) -> None:
        res = detect_output_profile(self._config.device_overrides)
        if res is not None:
            prof, dev = res
            with self._lock:
                self._profile = prof
                self._device_name = dev

    def _loop(self) -> None:
        while not self._stop_evt.wait(self._poll_interval):
            self._poll_once()

    def get_current(self) -> tuple[str, str]:
        with self._lock:
            return self._profile, self._device_name

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
