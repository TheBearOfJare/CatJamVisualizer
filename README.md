# CatJam Visualizer

A transparent, beat-synced CatJam desktop overlay for **Linux (PipeWire)** and **Windows (WASAPI loopback)** that automatically syncs the the cat to real time playing system audio.

## Features

- **Cat motion beat-stop analyzer** (`catjam_visualizer/cat_analyzer.py`): Finds seamless loop bounds, trims encoder border artifacts, keys out the greenscreen with green spill suppression, and locates exact down-beat stop frames so every head nod lands on the musical beat.
- **Real-time tempo & phase tracker** (`catjam_visualizer/audio_beat_tracker.py`): Multi-band bin-wise spectral flux onset detector with adaptive whitening, `65–220 BPM` autocorrelation + transition-aware hysteresis, and a smooth comb phase-locked loop.
- **Transparent tray overlay** (`catjam_visualizer/visualizer.py`): Frameless always-on-top `PyQt6` window with premultiplied-alpha frame blending, system tray controls (Show/Hide, Click-Through lock, BPM HUD, `0.5x`/`1.0x`/`2.0x` tempo multiplier, audio sync offset for wired/Bluetooth latency, phase snap).

## Linux Installation & Usage

Requires system `ffmpeg` and `pipewire` (`pw-record`).

```bash
chmod +x install_linux.sh
./install_linux.sh
```

Then launch **CatJam Visualizer** from your desktop launcher, or run:

```bash
catjam-visualizer
```

Test directly with an audio file:

```bash
python3 visualizer.py --audio "Second Hand News 2004 Remaster.mp3" --hud
```

## Windows Build (System Tray `.exe`)

On Windows, audio is captured automatically from your default playback device via WASAPI loopback (`PyAudioWPatch`) and `ffmpeg` is bundled via `imageio-ffmpeg`.

Build locally on Windows:

```powershell
pip install ".[windows]" pyinstaller
pyinstaller --clean --noconfirm catjam_windows.spec
```

The standalone tray app is output to dist\CatJamVisualizer\CatJamVisualizer.exe
Release zips for windows are also availible in the releases tab
## Controls

- **Left-drag**: Move the cat anywhere on screen (uses native Wayland/X11/Windows window move when supported)
- **Scroll wheel**: Resize live
- **Hover**: Reveal the live BPM & beat-lock indicator pill (or pass `--hud` to keep it visible)
- **Keyboard (when cat is focused)**: `[` / `]` or `Left` / `Right` nudges audio latency compensation by `±10 ms` (`Ctrl`: `±2 ms`, `Shift`: `±50 ms`, `0`: reset to `0 ms`)
- **Right-click / System Tray icon**: Show/Hide, Click-Through mode, Tempo Multiplier (`0.5x` / `1.0x` / `2.0x`), **Audio Latency → Open Live Sync Tuner...** (`-300 ms` to `+500 ms` slider & 1 ms spinbox; auto-detects **Wired** (`0 ms` default) vs **Bluetooth** (`170 ms` default) and saves your custom latency per profile in `~/.config/catjam-visualizer/config.json` / `%APPDATA%\CatJamVisualizer\config.json`), Snap Beat Phase Now, Reset Position, Quit
