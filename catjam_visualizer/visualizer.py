"""CatJam cross-platform transparent beat-synced visualizer with system tray."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .audio_beat_tracker import FileAudioSource, RealtimeBeatTracker, create_live_audio_source
from .cat_analyzer import (
    CatAnalysis,
    analyze_cat_video,
    default_icon_path,
    default_video_path,
    find_ffmpeg,
    load_keyed_loop,
    phase_to_frame_float,
    sample_blended_frame,
)
from .config import OutputProfileMonitor, VisualizerConfig


def render_headless_verification(
    analysis: CatAnalysis,
    audio_path: Path,
    out_path: Path,
    width: int = 480,
    fps: float = 60.0,
    duration_sec: float = 16.0,
    audio_latency_ms: float = 0.0,
    baseline_offset_ms: float = 170.0,
) -> None:
    """Render an offline verification MP4 over a dark checkerboard with BPM/beat HUD and audio."""
    rgba_loop = load_keyed_loop(analysis, target_width=width, premultiply=False)
    h, w = rgba_loop.shape[1], rgba_loop.shape[2]

    yy, xx = np.mgrid[0:h, 0:w]
    checker = (((yy // 20) + (xx // 20)) % 2).astype(np.float32)
    bg = np.where(checker[..., None] > 0, 38.0, 26.0) * np.ones((1, 1, 3), dtype=np.float32)

    tracker = RealtimeBeatTracker()
    ffmpeg = find_ffmpeg()
    cmd_audio = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-t",
        str(duration_sec),
        "-ac",
        "1",
        "-ar",
        str(tracker.sr),
        "-f",
        "f32le",
        "-",
    ]
    raw_audio = subprocess.check_output(cmd_audio)
    samples = np.frombuffer(raw_audio, dtype=np.float32)

    cmd_vid = [
        ffmpeg,
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-i",
        str(audio_path),
        "-t",
        str(duration_sec),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd_vid, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    n_frames = int(round(duration_sec * fps))
    audio_idx = 0
    for fi in range(n_frames):
        t = fi / fps
        target_sample = min(len(samples), int(round(t * tracker.sr)))
        if target_sample > audio_idx:
            tracker.process_audio(samples[audio_idx:target_sample], wall_time=t)
            audio_idx = target_sample

        st = tracker.get_state(t)
        advance_ms = baseline_offset_ms - audio_latency_ms
        offset_beats = (advance_ms / 1000.0) * (st.bpm / 60.0)
        eff_phase = st.beat_phase + offset_beats
        if st.is_silent and analysis.upbeat_positions:
            fpos = float(analysis.upbeat_positions[0])
        else:
            fpos = phase_to_frame_float(eff_phase, analysis)

        fg = sample_blended_frame(rgba_loop, fpos).astype(np.float32)
        alpha = fg[..., 3:4] / 255.0
        comp = np.clip(fg[..., :3] * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)

        frac = eff_phase % 1.0
        pulse = max(0.0, 1.0 - frac * 3.5)
        bar_color = np.array([min(255, int(80 + 175 * pulse)), min(255, int(40 + 215 * pulse)), 120], dtype=np.uint8)
        comp[12:24, w - 36 : w - 12] = bar_color
        proc.stdin.write(comp.tobytes())

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg render failed with code {ret}")


def run_gui(analysis: CatAnalysis, args: argparse.Namespace) -> int:
    from PyQt6.QtCore import QPoint, QRect, Qt, QTimer
    from PyQt6.QtGui import QAction, QActionGroup, QColor, QFont, QIcon, QImage, QPainter, QPainterPath, QPixmap
    from PyQt6.QtWidgets import (
        QApplication,
        QCheckBox,
        QDialog,
        QHBoxLayout,
        QLabel,
        QMenu,
        QPushButton,
        QSlider,
        QSpinBox,
        QSystemTrayIcon,
        QVBoxLayout,
        QWidget,
    )

    cfg = VisualizerConfig.load(args.config)
    if args.baseline_offset_ms is not None:
        cfg.baseline_offset_ms = args.baseline_offset_ms

    profile_monitor = OutputProfileMonitor(cfg)
    profile_monitor.start()
    detected_profile, detected_device = profile_monitor.get_current()

    rgba_loop = load_keyed_loop(analysis, target_width=args.width, premultiply=True)
    frame_h, frame_w = rgba_loop.shape[1], rgba_loop.shape[2]

    tracker = RealtimeBeatTracker()
    if args.audio:
        source = FileAudioSource(tracker, args.audio, play_audio=True)
    else:
        source = create_live_audio_source(tracker, target=args.target)

    app = QApplication(sys.argv)
    tray_available = QSystemTrayIcon.isSystemTrayAvailable()
    if tray_available and not args.no_tray:
        app.setQuitOnLastWindowClosed(False)

    class CatJamOverlay(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("CatJam Visualizer")
            self._always_on_top = True
            self._click_through = False
            self._apply_window_flags()
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            self.setMouseTracking(True)

            self.display_scale = 1.0
            self.resize(frame_w, frame_h)
            self._place_default_position()

            self.blend_frames = not args.no_blend
            self.show_hud = args.hud
            self.hovering = False
            self.tempo_mult = 1.0
            self.config = cfg
            self.baseline_offset_ms = cfg.baseline_offset_ms
            self.active_profile = detected_profile if cfg.auto_switch_profile else cfg.last_profile
            self.active_device = detected_device
            self._cli_latency_override = args.audio_latency_ms is not None
            self.audio_latency_ms = (
                args.audio_latency_ms
                if args.audio_latency_ms is not None
                else cfg.profiles.get(self.active_profile, 0.0)
            )
            self._hud_flash_until = 0.0
            self._drag_pos: QPoint | None = None
            self._sync_dialog: QDialog | None = None
            self._sync_slider: QSlider | None = None
            self._sync_spin: QSpinBox | None = None
            self._sync_profile_lbl: QLabel | None = None
            self._sync_auto_chk: QCheckBox | None = None

            self._rest_frame = float(analysis.upbeat_positions[0]) if analysis.upbeat_positions else 0.0
            self._last_frame_pos = self._rest_frame
            self._current_rgba = np.ascontiguousarray(rgba_loop[int(self._rest_frame)])
            self._beat_flash = 0.0
            self._last_int_beat = -1
            self._status_bpm = 120.0
            self._status_conf = 0.0
            self._is_silent = True

            self._shared_actions: list[QAction] = []
            self._act_visible: QAction | None = None
            self._act_click_through: QAction | None = None
            self._act_hud: QAction | None = None
            self._act_blend: QAction | None = None
            self._act_top: QAction | None = None

            self._timer = QTimer(self)
            self._timer.timeout.connect(self._on_tick)
            self._timer.start(max(8, int(round(1000.0 / args.fps))))

        def _place_default_position(self) -> None:
            screen = QApplication.primaryScreen()
            if screen is None:
                return
            avail = screen.availableGeometry()
            x = max(avail.left(), avail.right() - self.width() - 24)
            y = max(avail.top(), avail.bottom() - self.height() - 12)
            self.move(x, y)

        def _apply_window_flags(self) -> None:
            flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.Tool
            if self._always_on_top:
                flags |= Qt.WindowType.WindowStaysOnTopHint
            if self._click_through:
                flags |= Qt.WindowType.WindowTransparentForInput
            self.setWindowFlags(flags)

        def set_always_on_top(self, enabled: bool) -> None:
            self._always_on_top = enabled
            was_visible = self.isVisible()
            self._apply_window_flags()
            if was_visible:
                self.show()

        def set_click_through(self, enabled: bool) -> None:
            self._click_through = enabled
            self.hovering = False
            was_visible = self.isVisible()
            self._apply_window_flags()
            if was_visible:
                self.show()

        def set_cat_visible(self, visible: bool) -> None:
            if visible:
                self.show()
                self.raise_()
            else:
                self.hide()
            if self._act_visible is not None:
                self._act_visible.setChecked(visible)

        def toggle_visible(self) -> None:
            self.set_cat_visible(not self.isVisible())

        def _on_tick(self) -> None:
            if self.config.auto_switch_profile and not self._cli_latency_override:
                prof, dev = profile_monitor.get_current()
                if prof != self.active_profile or dev != self.active_device:
                    changed_prof = prof != self.active_profile
                    self.active_profile = prof
                    self.active_device = dev
                    if changed_prof:
                        self.audio_latency_ms = self.config.profiles.get(prof, 0.0)
                        self.config.last_profile = prof
                        self.config.save(args.config)
                        self._hud_flash_until = time.monotonic() + 2.5
                    self._refresh_sync_dialog()

            st = tracker.get_state()
            self._status_bpm = st.bpm * self.tempo_mult
            self._status_conf = st.confidence
            self._is_silent = st.is_silent

            if st.is_silent:
                m = len(rgba_loop)
                diff = ((self._rest_frame - self._last_frame_pos + m / 2) % m) - m / 2
                self._last_frame_pos = (self._last_frame_pos + 0.12 * diff) % m
                self._beat_flash *= 0.85
            else:
                advance_ms = self.baseline_offset_ms - self.audio_latency_ms
                offset_beats = (advance_ms / 1000.0) * (st.bpm / 60.0)
                eff_phase = (st.beat_phase + offset_beats) * self.tempo_mult
                cur_int = int(np.floor(eff_phase))
                if cur_int != self._last_int_beat:
                    self._last_int_beat = cur_int
                    self._beat_flash = 1.0
                else:
                    self._beat_flash *= 0.84
                self._last_frame_pos = phase_to_frame_float(eff_phase, analysis)

            if not self.isVisible():
                return

            if self.blend_frames:
                self._current_rgba = np.ascontiguousarray(sample_blended_frame(rgba_loop, self._last_frame_pos))
            else:
                idx = int(round(self._last_frame_pos)) % len(rgba_loop)
                self._current_rgba = np.ascontiguousarray(rgba_loop[idx])
            self.update()

        def paintEvent(self, event) -> None:  # noqa: N802
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

            img = QImage(
                self._current_rgba.data,
                frame_w,
                frame_h,
                4 * frame_w,
                QImage.Format.Format_RGBA8888_Premultiplied,
            )
            painter.drawImage(self.rect(), img)

            if self.show_hud or self.hovering or time.monotonic() < self._hud_flash_until:
                self._draw_hud(painter)
            painter.end()

        def _draw_hud(self, painter: QPainter) -> None:
            w, h = self.width(), self.height()
            prof_tag = "BT" if self.active_profile == "bluetooth" else "Wired"
            lat_suffix = f" · {prof_tag} {self.audio_latency_ms:+.0f}ms"
            pill_w = min(255, max(165, w - 20))
            pill_h = 26
            x = max(8, (w - pill_w) // 2)
            y = h - pill_h - 8
            rect = QRect(x, y, pill_w, pill_h)

            path = QPainterPath()
            path.addRoundedRect(float(x), float(y), float(pill_w), float(pill_h), 13.0, 13.0)
            painter.fillPath(path, QColor(18, 20, 26, 200))

            dot_alpha = int(120 + 135 * self._beat_flash)
            dot_color = QColor(120, 120, 130, 180) if self._is_silent else QColor(85, 240, 135, dot_alpha)
            painter.setBrush(dot_color)
            painter.setPen(Qt.PenStyle.NoPen)
            r = 4.5 + 2.0 * self._beat_flash
            painter.drawEllipse(int(x + 14 - r), int(y + pill_h / 2 - r), int(2 * r), int(2 * r))

            painter.setPen(QColor(235, 240, 248))
            painter.setFont(QFont("Sans", 9, QFont.Weight.DemiBold))
            if source.error:
                label = "Audio Err (see console)"
            elif self._is_silent:
                label = f"Waiting...{lat_suffix}"
            else:
                lock = "LOCK" if self._status_conf > 0.4 else "SYNC"
                label = f"{self._status_bpm:5.1f} BPM · {lock}{lat_suffix}"
            painter.drawText(rect.adjusted(26, 0, -8, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, label)

        def _refresh_sync_dialog(self) -> None:
            val_int = int(round(self.audio_latency_ms))
            if self._sync_slider is not None and self._sync_slider.value() != val_int:
                self._sync_slider.blockSignals(True)
                self._sync_slider.setValue(val_int)
                self._sync_slider.blockSignals(False)
            if self._sync_spin is not None and self._sync_spin.value() != val_int:
                self._sync_spin.blockSignals(True)
                self._sync_spin.setValue(val_int)
                self._sync_spin.blockSignals(False)
            if self._sync_profile_lbl is not None:
                prof_name = "Bluetooth" if self.active_profile == "bluetooth" else "Wired"
                dev_str = f" ({self.active_device})" if self.active_device else ""
                self._sync_profile_lbl.setText(f"Active profile: <b>{prof_name}</b>{dev_str}")
            if self._sync_auto_chk is not None:
                self._sync_auto_chk.blockSignals(True)
                self._sync_auto_chk.setChecked(self.config.auto_switch_profile)
                self._sync_auto_chk.blockSignals(False)

        def set_active_profile(self, profile: str, remember_device: bool = True) -> None:
            if profile not in ("wired", "bluetooth"):
                return
            self._cli_latency_override = False
            self.active_profile = profile
            if remember_device and self.active_device:
                self.config.device_overrides[self.active_device] = profile
            self.audio_latency_ms = self.config.profiles.get(profile, 0.0)
            self.config.last_profile = profile
            self.config.save(args.config)
            self._hud_flash_until = time.monotonic() + 2.5
            self._refresh_sync_dialog()
            self.update()

        def set_auto_switch_profile(self, enabled: bool) -> None:
            self.config.auto_switch_profile = enabled
            if enabled:
                prof, dev = profile_monitor.get_current()
                self.active_profile = prof
                self.active_device = dev
                self.audio_latency_ms = self.config.profiles.get(prof, 0.0)
                self.config.last_profile = prof
            self.config.save(args.config)
            self._refresh_sync_dialog()
            self.update()

        def set_audio_latency_ms(self, val_ms: float) -> None:
            clamped = float(np.clip(round(val_ms), -300.0, 500.0))
            self._cli_latency_override = False
            self.audio_latency_ms = clamped
            self.config.profiles[self.active_profile] = clamped
            self.config.last_profile = self.active_profile
            self.config.save(args.config)
            self._hud_flash_until = time.monotonic() + 2.0
            self._refresh_sync_dialog()
            self.update()

        def open_sync_tuner(self) -> None:
            if self._sync_dialog is not None:
                self._refresh_sync_dialog()
                self._sync_dialog.show()
                self._sync_dialog.raise_()
                self._sync_dialog.activateWindow()
                return

            dlg = QDialog(self)
            dlg.setWindowTitle("CatJam Audio Sync Tuner")
            dlg.setWindowFlags(dlg.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
            layout = QVBoxLayout(dlg)

            prof_lbl = QLabel(dlg)
            layout.addWidget(prof_lbl)

            auto_chk = QCheckBox("Auto-switch profile when output switches (Wired / Bluetooth)", dlg)
            auto_chk.setChecked(self.config.auto_switch_profile)
            auto_chk.toggled.connect(self.set_auto_switch_profile)
            layout.addWidget(auto_chk)

            prof_btns = QHBoxLayout()
            btn_wired = QPushButton("Use Wired Profile", dlg)
            btn_wired.clicked.connect(lambda: self.set_active_profile("wired"))
            btn_bt = QPushButton("Use Bluetooth Profile", dlg)
            btn_bt.clicked.connect(lambda: self.set_active_profile("bluetooth"))
            prof_btns.addWidget(btn_wired)
            prof_btns.addWidget(btn_bt)
            layout.addLayout(prof_btns)

            info = QLabel(
                "Changes save automatically to the active profile (Wired or Bluetooth) for next launch."
            )
            info.setWordWrap(True)
            layout.addWidget(info)

            row = QHBoxLayout()
            slider = QSlider(Qt.Orientation.Horizontal, dlg)
            slider.setRange(-300, 500)
            slider.setSingleStep(5)
            slider.setPageStep(25)
            slider.setValue(int(round(self.audio_latency_ms)))

            spin = QSpinBox(dlg)
            spin.setRange(-300, 500)
            spin.setSingleStep(5)
            spin.setSuffix(" ms")
            spin.setValue(int(round(self.audio_latency_ms)))

            slider.valueChanged.connect(lambda v: self.set_audio_latency_ms(float(v)))
            spin.valueChanged.connect(lambda v: self.set_audio_latency_ms(float(v)))

            row.addWidget(slider, 1)
            row.addWidget(spin)
            layout.addLayout(row)

            presets = QHBoxLayout()
            for label, val in [("0ms (Wired def)", 0), ("+100ms", 100), ("+170ms (BT def)", 170), ("+200ms", 200)]:
                btn = QPushButton(label, dlg)
                btn.clicked.connect(lambda _, v=val: self.set_audio_latency_ms(float(v)))
                presets.addWidget(btn)
            layout.addLayout(presets)

            nudge = QHBoxLayout()
            for delta in (-25, -5, -1, 1, 5, 25):
                btn = QPushButton(f"{delta:+d}ms", dlg)
                btn.clicked.connect(lambda _, d=delta: self.set_audio_latency_ms(self.audio_latency_ms + d))
                nudge.addWidget(btn)
            layout.addLayout(nudge)

            self._sync_dialog = dlg
            self._sync_slider = slider
            self._sync_spin = spin
            self._sync_profile_lbl = prof_lbl
            self._sync_auto_chk = auto_chk
            self._refresh_sync_dialog()
            dlg.resize(430, 230)
            dlg.show()

        def keyPressEvent(self, event) -> None:  # noqa: N802
            mods = event.modifiers()
            step = 50.0 if (mods & Qt.KeyboardModifier.ShiftModifier) else (
                2.0 if (mods & Qt.KeyboardModifier.ControlModifier) else 10.0
            )
            key = event.key()
            if key in (Qt.Key.Key_Left, Qt.Key.Key_BracketLeft):
                self.set_audio_latency_ms(self.audio_latency_ms - step)
                event.accept()
            elif key in (Qt.Key.Key_Right, Qt.Key.Key_BracketRight):
                self.set_audio_latency_ms(self.audio_latency_ms + step)
                event.accept()
            elif key == Qt.Key.Key_0:
                self.set_audio_latency_ms(0.0)
                event.accept()
            else:
                super().keyPressEvent(event)

        def enterEvent(self, event) -> None:  # noqa: N802
            if not self._click_through:
                self.hovering = True
                self.update()

        def leaveEvent(self, event) -> None:  # noqa: N802
            self.hovering = False
            self.update()

        def mousePressEvent(self, event) -> None:  # noqa: N802
            if event.button() == Qt.MouseButton.LeftButton:
                win_handle = self.windowHandle()
                if win_handle is not None and win_handle.startSystemMove():
                    event.accept()
                    return
                self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
                event.accept()
            elif event.button() == Qt.MouseButton.RightButton:
                self.build_menu(include_visibility=tray_available and not args.no_tray).exec(
                    event.globalPosition().toPoint()
                )
                event.accept()

        def mouseMoveEvent(self, event) -> None:  # noqa: N802
            if self._drag_pos is not None and (event.buttons() & Qt.MouseButton.LeftButton):
                self.move(event.globalPosition().toPoint() - self._drag_pos)
                event.accept()

        def mouseReleaseEvent(self, event) -> None:  # noqa: N802
            self._drag_pos = None

        def wheelEvent(self, event) -> None:  # noqa: N802
            delta = event.angleDelta().y()
            factor = 1.08 if delta > 0 else (1.0 / 1.08)
            self.display_scale = float(np.clip(self.display_scale * factor, 0.35, 3.0))
            new_w = max(120, int(round(frame_w * self.display_scale)))
            new_h = max(90, int(round(frame_h * self.display_scale)))
            self.resize(new_w, new_h)
            event.accept()

        def build_menu(self, include_visibility: bool = True) -> QMenu:
            menu = QMenu(self)

            if include_visibility:
                act_vis = QAction("Show Cat", menu, checkable=True, checked=self.isVisible())
                act_vis.toggled.connect(self.set_cat_visible)
                menu.addAction(act_vis)
                self._act_visible = act_vis

                act_click = QAction("Click-Through (Lock Position)", menu, checkable=True, checked=self._click_through)
                act_click.toggled.connect(self.set_click_through)
                menu.addAction(act_click)
                self._act_click_through = act_click
                menu.addSeparator()

            act_hud = QAction("Always Show BPM HUD", menu, checkable=True, checked=self.show_hud)
            act_hud.toggled.connect(lambda v: setattr(self, "show_hud", v))
            menu.addAction(act_hud)

            act_blend = QAction("Smooth Frame Blending", menu, checkable=True, checked=self.blend_frames)
            act_blend.toggled.connect(lambda v: setattr(self, "blend_frames", v))
            menu.addAction(act_blend)

            act_top = QAction("Always on Top", menu, checkable=True, checked=self._always_on_top)
            act_top.toggled.connect(self.set_always_on_top)
            menu.addAction(act_top)

            mult_menu = menu.addMenu("Tempo Multiplier")
            mult_grp = QActionGroup(menu)
            for label, val in [("0.5x (Half-time)", 0.5), ("1.0x (Normal)", 1.0), ("2.0x (Double-time)", 2.0)]:
                a = QAction(label, menu, checkable=True, checked=abs(self.tempo_mult - val) < 1e-3)
                a.triggered.connect(lambda _, m=val: setattr(self, "tempo_mult", m))
                mult_grp.addAction(a)
                mult_menu.addAction(a)

            prof_label = "BT" if self.active_profile == "bluetooth" else "Wired"
            lat_menu = menu.addMenu(f"Audio Latency ({prof_label}: {self.audio_latency_ms:+.0f} ms)")
            act_tune = QAction("Open Live Sync Tuner...", menu)
            act_tune.triggered.connect(self.open_sync_tuner)
            lat_menu.addAction(act_tune)

            act_auto = QAction("Auto-Detect Wired / Bluetooth", menu, checkable=True, checked=self.config.auto_switch_profile)
            act_auto.toggled.connect(self.set_auto_switch_profile)
            lat_menu.addAction(act_auto)

            prof_grp = QActionGroup(menu)
            wired_val = self.config.profiles.get("wired", 0.0)
            bt_val = self.config.profiles.get("bluetooth", 170.0)
            for label, pkey in [(f"Wired Profile ({wired_val:+.0f} ms)", "wired"), (f"Bluetooth Profile ({bt_val:+.0f} ms)", "bluetooth")]:
                a = QAction(label, menu, checkable=True, checked=(self.active_profile == pkey))
                a.triggered.connect(lambda _, p=pkey: self.set_active_profile(p))
                prof_grp.addAction(a)
                lat_menu.addAction(a)

            lat_menu.addSeparator()
            lat_grp = QActionGroup(menu)
            for label, ms in [
                ("-50 ms", -50.0),
                ("0 ms", 0.0),
                ("+50 ms", 50.0),
                ("+100 ms", 100.0),
                ("+170 ms", 170.0),
                ("+200 ms", 200.0),
            ]:
                a = QAction(label, menu, checkable=True, checked=abs(self.audio_latency_ms - ms) < 1e-3)
                a.triggered.connect(lambda _, off=ms: self.set_audio_latency_ms(off))
                lat_grp.addAction(a)
                lat_menu.addAction(a)
            lat_menu.addSeparator()
            for delta in (-25.0, -10.0, 10.0, 25.0):
                a = QAction(f"Nudge {delta:+.0f} ms", menu)
                a.triggered.connect(lambda _, d=delta: self.set_audio_latency_ms(self.audio_latency_ms + d))
                lat_menu.addAction(a)

            act_resync = QAction("Snap Beat Phase Now", menu)
            act_resync.triggered.connect(tracker.reset_phase)
            menu.addAction(act_resync)

            act_reset_pos = QAction("Reset Window Position", menu)
            act_reset_pos.triggered.connect(self._place_default_position)
            menu.addAction(act_reset_pos)

            menu.addSeparator()
            act_quit = QAction("Quit", menu)
            act_quit.triggered.connect(QApplication.quit)
            menu.addAction(act_quit)
            return menu

    def _build_tray_icon() -> QIcon:
        icon_file = default_icon_path()
        if icon_file.exists():
            return QIcon(str(icon_file))
        beat_idx = analysis.beat_positions[0] if analysis.beat_positions else 0
        raw_icon = np.ascontiguousarray(rgba_loop[beat_idx])
        qimg = QImage(raw_icon.data, frame_w, frame_h, 4 * frame_w, QImage.Format.Format_RGBA8888_Premultiplied)
        return QIcon(QPixmap.fromImage(qimg))

    win = CatJamOverlay()
    tray: QSystemTrayIcon | None = None
    if tray_available and not args.no_tray:
        tray_icon = _build_tray_icon()
        app.setWindowIcon(tray_icon)
        win.setWindowIcon(tray_icon)
        tray = QSystemTrayIcon(tray_icon, parent=app)
        tray.setToolTip("CatJam Visualizer")

        tray_menu = win.build_menu(include_visibility=True)
        tray.setContextMenu(tray_menu)

        def _sync_tray_menu() -> None:
            for old in tray_menu.findChildren(QMenu, options=Qt.FindChildOption.FindDirectChildrenOnly):
                old.deleteLater()
            updated = win.build_menu(include_visibility=True)
            tray_menu.clear()
            for act in updated.actions():
                tray_menu.addAction(act)
            updated.setParent(tray_menu)

        tray_menu.aboutToShow.connect(_sync_tray_menu)

        def _on_tray_activated(reason: QSystemTrayIcon.ActivationReason) -> None:
            if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick):
                win.toggle_visible()

        tray.activated.connect(_on_tray_activated)
        tray.show()

    source.start()
    if not args.start_hidden:
        win.show()
    ret = app.exec()
    if tray is not None:
        tray.hide()
    profile_monitor.stop()
    source.stop()
    if source.error:
        print(f"Audio source error: {source.error}", file=sys.stderr)
    return ret


def main() -> int:
    parser = argparse.ArgumentParser(description="CatJam transparent beat-synced visualizer.")
    parser.add_argument("--video", type=Path, default=default_video_path(), help="Path to CatJam greenscreen video")
    parser.add_argument("--audio", type=Path, default=None, help="Optional audio file (instead of live loopback capture)")
    parser.add_argument("--target", type=str, default=None, help="Optional PipeWire node or Windows audio device name")
    parser.add_argument("--width", type=int, default=380, help="Overlay width in pixels (scroll wheel resizes live)")
    parser.add_argument("--fps", type=float, default=60.0, help="Render framerate")
    parser.add_argument(
        "--audio-latency-ms",
        "--phase-offset-ms",
        dest="audio_latency_ms",
        type=float,
        default=None,
        help="Override external output audio latency in ms for this session",
    )
    parser.add_argument(
        "--baseline-offset-ms",
        type=float,
        default=None,
        help="Internal phase advance in ms for 0ms-latency calibration (default: 170.0)",
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional path to config.json")
    parser.add_argument("--hud", action="store_true", help="Always show BPM HUD pill (otherwise shown on hover)")
    parser.add_argument("--no-blend", action="store_true", help="Disable inter-frame blending")
    parser.add_argument("--no-tray", action="store_true", help="Disable system tray icon")
    parser.add_argument("--start-hidden", action="store_true", help="Start minimized to system tray")
    parser.add_argument("--reanalyze", action="store_true", help="Force recomputing CatJam beat analysis")
    parser.add_argument("--render-test", type=Path, default=None, help="Headless verification MP4 output path")
    parser.add_argument("--render-duration", type=float, default=16.0, help="Duration in seconds for --render-test")
    args = parser.parse_args()

    analysis = analyze_cat_video(args.video, force=args.reanalyze)
    print(
        f"Loaded CatJam: {len(analysis.loop_indices)} frames, {len(analysis.beat_positions)} beats "
        f"(native {analysis.native_bpm:.1f} BPM)"
    )

    if args.render_test is not None:
        if args.audio is None:
            parser.error("--render-test requires --audio <path>")
        render_headless_verification(
            analysis,
            args.audio,
            args.render_test,
            width=args.width,
            fps=args.fps,
            duration_sec=args.render_duration,
            audio_latency_ms=args.audio_latency_ms if args.audio_latency_ms is not None else 0.0,
            baseline_offset_ms=args.baseline_offset_ms if args.baseline_offset_ms is not None else 170.0,
        )
        print(f"Saved headless verification video to {args.render_test}")
        return 0

    return run_gui(analysis, args)


if __name__ == "__main__":
    raise SystemExit(main())
