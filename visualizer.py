"""CatJam PipeWire Beat-Synced Transparent Visualizer."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from audio_beat_tracker import FileAudioSource, PipeWireAudioSource, RealtimeBeatTracker
from cat_analyzer import (
    CatAnalysis,
    analyze_cat_video,
    load_keyed_loop,
    phase_to_frame_float,
    sample_blended_frame,
)

DEFAULT_VIDEO = Path(__file__).with_name("cat-vibingcatjam-green-screen-meme-template-video-954c50f2.mp4")


def render_headless_verification(
    analysis: CatAnalysis,
    audio_path: Path,
    out_path: Path,
    width: int = 480,
    fps: float = 60.0,
    duration_sec: float = 16.0,
    phase_offset_ms: float = 0.0,
) -> None:
    """Render an offline verification MP4 over a dark checkerboard with BPM/beat HUD and audio."""
    rgba_loop = load_keyed_loop(analysis, target_width=width)
    h, w = rgba_loop.shape[1], rgba_loop.shape[2]

    yy, xx = np.mgrid[0:h, 0:w]
    checker = (((yy // 20) + (xx // 20)) % 2).astype(np.float32)
    bg = np.where(checker[..., None] > 0, 38.0, 26.0) * np.ones((1, 1, 3), dtype=np.float32)

    tracker = RealtimeBeatTracker()
    cmd_audio = [
        "ffmpeg",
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
        "ffmpeg",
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
        offset_beats = (phase_offset_ms / 1000.0) * (st.bpm / 60.0)
        eff_phase = st.beat_phase + offset_beats
        if st.is_silent and analysis.upbeat_positions:
            fpos = float(analysis.upbeat_positions[0])
        else:
            fpos = phase_to_frame_float(eff_phase, analysis)

        fg = sample_blended_frame(rgba_loop, fpos).astype(np.float32)
        alpha = fg[..., 3:4] / 255.0
        comp = np.clip(fg[..., :3] * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)

        # Draw subtle beat pulse bar in top-right corner
        frac = eff_phase % 1.0
        pulse = max(0.0, 1.0 - frac * 3.5)
        bar_color = np.array([min(255, int(80 + 175 * pulse)), min(255, int(40 + 215 * pulse)), 120], dtype=np.uint8)
        comp[12:24, w - 36 : w - 12] = bar_color

        proc.stdin.write(comp.tobytes())

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg render failed with code {ret}")


def run_gui(
    analysis: CatAnalysis,
    args: argparse.Namespace,
) -> int:
    from PyQt6.QtCore import QPoint, QRect, Qt, QTimer
    from PyQt6.QtGui import QAction, QActionGroup, QColor, QFont, QImage, QPainter, QPainterPath
    from PyQt6.QtWidgets import QApplication, QMenu, QWidget

    rgba_loop = load_keyed_loop(analysis, target_width=args.width)
    frame_h, frame_w = rgba_loop.shape[1], rgba_loop.shape[2]

    tracker = RealtimeBeatTracker()
    if args.audio:
        source: PipeWireAudioSource | FileAudioSource = FileAudioSource(tracker, args.audio, play_audio=True)
    else:
        source = PipeWireAudioSource(tracker, target=args.target, capture_sink=True)

    class CatJamOverlay(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("CatJam Visualizer")
            self._always_on_top = True
            self._apply_window_flags()
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            self.setMouseTracking(True)

            self.display_scale = 1.0
            self.resize(frame_w, frame_h)

            self.blend_frames = not args.no_blend
            self.show_hud = args.hud
            self.hovering = False
            self.tempo_mult = 1.0
            self.phase_offset_ms = args.phase_offset_ms
            self._drag_pos: QPoint | None = None

            self._rest_frame = float(analysis.upbeat_positions[0]) if analysis.upbeat_positions else 0.0
            self._last_frame_pos = self._rest_frame
            self._current_rgba = rgba_loop[int(self._rest_frame)]
            self._beat_flash = 0.0
            self._last_int_beat = -1
            self._status_bpm = 120.0
            self._status_conf = 0.0
            self._is_silent = True

            self._timer = QTimer(self)
            self._timer.timeout.connect(self._on_tick)
            self._timer.start(max(8, int(round(1000.0 / args.fps))))

        def _apply_window_flags(self) -> None:
            flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.Tool
            if self._always_on_top:
                flags |= Qt.WindowType.WindowStaysOnTopHint
            self.setWindowFlags(flags)

        def _on_tick(self) -> None:
            st = tracker.get_state()
            self._status_bpm = st.bpm * self.tempo_mult
            self._status_conf = st.confidence
            self._is_silent = st.is_silent

            if st.is_silent:
                # Smoothly settle toward neutral resting frame
                m = len(rgba_loop)
                diff = ((self._rest_frame - self._last_frame_pos + m / 2) % m) - m / 2
                self._last_frame_pos = (self._last_frame_pos + 0.12 * diff) % m
                self._beat_flash *= 0.85
            else:
                offset_beats = (self.phase_offset_ms / 1000.0) * (st.bpm / 60.0)
                eff_phase = (st.beat_phase + offset_beats) * self.tempo_mult
                cur_int = int(np.floor(eff_phase))
                if cur_int != self._last_int_beat:
                    self._last_int_beat = cur_int
                    self._beat_flash = 1.0
                else:
                    self._beat_flash *= 0.84
                self._last_frame_pos = phase_to_frame_float(eff_phase, analysis)

            if self.blend_frames:
                self._current_rgba = sample_blended_frame(rgba_loop, self._last_frame_pos)
            else:
                idx = int(round(self._last_frame_pos)) % len(rgba_loop)
                self._current_rgba = rgba_loop[idx]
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
                QImage.Format.Format_RGBA8888,
            )
            painter.drawImage(self.rect(), img)

            if self.show_hud or self.hovering:
                self._draw_hud(painter)
            painter.end()

        def _draw_hud(self, painter: QPainter) -> None:
            w, h = self.width(), self.height()
            pill_w = min(190, max(130, w - 20))
            pill_h = 26
            x = max(8, (w - pill_w) // 2)
            y = h - pill_h - 8
            rect = QRect(x, y, pill_w, pill_h)

            path = QPainterPath()
            path.addRoundedRect(float(x), float(y), float(pill_w), float(pill_h), 13.0, 13.0)
            painter.fillPath(path, QColor(18, 20, 26, 195))

            # Beat dot
            dot_alpha = int(120 + 135 * self._beat_flash)
            dot_color = QColor(120, 120, 130, 180) if self._is_silent else QColor(85, 240, 135, dot_alpha)
            painter.setBrush(dot_color)
            painter.setPen(Qt.PenStyle.NoPen)
            r = 4.5 + 2.0 * self._beat_flash
            painter.drawEllipse(int(x + 14 - r), int(y + pill_h / 2 - r), int(2 * r), int(2 * r))

            # Text
            painter.setPen(QColor(235, 240, 248))
            font = QFont("Sans", 9, QFont.Weight.DemiBold)
            painter.setFont(font)
            if source.error:
                label = "Audio Err (see console)"
            elif self._is_silent:
                label = "Waiting for audio..."
            else:
                lock = "LOCK" if self._status_conf > 0.4 else "SYNC"
                label = f"{self._status_bpm:5.1f} BPM · {lock}"
            painter.drawText(rect.adjusted(26, 0, -8, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, label)

        def enterEvent(self, event) -> None:  # noqa: N802
            self.hovering = True
            self.update()

        def leaveEvent(self, event) -> None:  # noqa: N802
            self.hovering = False
            self.update()

        def mousePressEvent(self, event) -> None:  # noqa: N802
            if event.button() == Qt.MouseButton.LeftButton:
                self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
                event.accept()
            elif event.button() == Qt.MouseButton.RightButton:
                self._show_context_menu(event.globalPosition().toPoint())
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

        def _show_context_menu(self, global_pos: QPoint) -> None:
            menu = QMenu(self)

            act_hud = QAction("Always Show BPM HUD", self, checkable=True, checked=self.show_hud)
            act_hud.toggled.connect(lambda v: setattr(self, "show_hud", v))
            menu.addAction(act_hud)

            act_blend = QAction("Smooth Frame Blending", self, checkable=True, checked=self.blend_frames)
            act_blend.toggled.connect(lambda v: setattr(self, "blend_frames", v))
            menu.addAction(act_blend)

            act_top = QAction("Always on Top", self, checkable=True, checked=self._always_on_top)

            def _toggle_top(v: bool) -> None:
                self._always_on_top = v
                self._apply_window_flags()
                self.show()

            act_top.toggled.connect(_toggle_top)
            menu.addAction(act_top)

            mult_menu = menu.addMenu("Tempo Multiplier")
            mult_grp = QActionGroup(self)
            for label, val in [("0.5x (Half-time)", 0.5), ("1.0x (Normal)", 1.0), ("2.0x (Double-time)", 2.0)]:
                a = QAction(label, self, checkable=True, checked=abs(self.tempo_mult - val) < 1e-3)
                a.triggered.connect(lambda _, m=val: setattr(self, "tempo_mult", m))
                mult_grp.addAction(a)
                mult_menu.addAction(a)

            lat_menu = menu.addMenu("Audio Sync Offset")
            lat_grp = QActionGroup(self)
            for label, ms in [("-40 ms", -40.0), ("0 ms (Wired)", 0.0), ("+50 ms", 50.0), ("+150 ms (Bluetooth)", 150.0)]:
                a = QAction(label, self, checkable=True, checked=abs(self.phase_offset_ms - ms) < 1e-3)
                a.triggered.connect(lambda _, off=ms: setattr(self, "phase_offset_ms", off))
                lat_grp.addAction(a)
                lat_menu.addAction(a)

            act_resync = QAction("Snap Beat Phase Now", self)
            act_resync.triggered.connect(tracker.reset_phase)
            menu.addAction(act_resync)

            menu.addSeparator()
            act_quit = QAction("Quit", self)
            act_quit.triggered.connect(QApplication.quit)
            menu.addAction(act_quit)
            menu.exec(global_pos)

    app = QApplication(sys.argv)
    win = CatJamOverlay()
    source.start()
    win.show()
    ret = app.exec()
    source.stop()
    if source.error:
        print(f"Audio source error: {source.error}", file=sys.stderr)
    return ret


def main() -> int:
    parser = argparse.ArgumentParser(description="CatJam PipeWire transparent beat-synced visualizer.")
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO, help="Path to CatJam greenscreen video")
    parser.add_argument("--audio", type=Path, default=None, help="Optional audio file (instead of PipeWire live capture)")
    parser.add_argument("--target", type=str, default=None, help="Optional PipeWire target node name/serial")
    parser.add_argument("--width", type=int, default=380, help="Overlay width in pixels (scroll wheel resizes live)")
    parser.add_argument("--fps", type=float, default=60.0, help="Render framerate")
    parser.add_argument("--phase-offset-ms", type=float, default=0.0, help="Audio latency compensation in ms")
    parser.add_argument("--hud", action="store_true", help="Always show BPM HUD pill (otherwise shown on hover)")
    parser.add_argument("--no-blend", action="store_true", help="Disable inter-frame blending")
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
            phase_offset_ms=args.phase_offset_ms,
        )
        print(f"Saved headless verification video to {args.render_test}")
        return 0

    return run_gui(analysis, args)


if __name__ == "__main__":
    raise SystemExit(main())
