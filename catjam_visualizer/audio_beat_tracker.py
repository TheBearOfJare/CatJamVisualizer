"""Real-time audio tempo and beat-phase tracker for PipeWire (Linux), WASAPI loopback (Windows), and audio files."""

from __future__ import annotations

import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .cat_analyzer import find_ffmpeg


@dataclass
class BeatState:
    bpm: float
    beat_phase: float  # continuous beat count; integer crossings are audio beats
    confidence: float  # 0..1 tempo/beat lock confidence
    rms: float
    is_silent: bool


class AudioSource(Protocol):
    error: str | None

    def start(self) -> None: ...
    def stop(self) -> None: ...


def _resample_to_mono(samples: np.ndarray, src_rate: int, dst_rate: int, channels: int) -> np.ndarray:
    """Mix interleaved or 2D audio to mono float32 and resample to dst_rate."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1 and channels > 1:
        n = len(arr) // channels
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        arr = arr[: n * channels].reshape(n, channels).mean(axis=1)
    elif arr.ndim == 2:
        arr = arr.mean(axis=1)

    if len(arr) == 0 or src_rate == dst_rate:
        return arr

    out_len = max(1, int(round(len(arr) * dst_rate / src_rate)))
    x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
    x_new = np.linspace(0.0, 1.0, out_len, endpoint=False)
    return np.interp(x_new, x_old, arr).astype(np.float32)


class RealtimeBeatTracker:
    """Causal real-time tempo estimator + phase-locked beat oscillator."""

    def __init__(
        self,
        sample_rate: int = 22050,
        hop_size: int = 256,
        win_size: int = 1024,
        min_bpm: float = 65.0,
        max_bpm: float = 220.0,
        prior_bpm: float = 120.0,
    ) -> None:
        self.sr = int(sample_rate)
        self.hop = int(hop_size)
        self.win = int(win_size)
        self.sr_env = self.sr / self.hop

        self.hann = np.hanning(self.win).astype(np.float32)
        freqs = np.fft.rfftfreq(self.win, 1.0 / self.sr)
        self.b_kick = (freqs >= 30.0) & (freqs < 140.0)
        self.b_lowmid = (freqs >= 140.0) & (freqs < 500.0)
        self.b_mid = (freqs >= 500.0) & (freqs < 2500.0)
        self.b_high = (freqs >= 2500.0) & (freqs < 7000.0)

        self.min_lag = max(2, int(round(self.sr_env * 60.0 / max_bpm)))
        self.max_lag = max(self.min_lag + 2, int(round(self.sr_env * 60.0 / min_bpm)))
        self.lags = np.arange(self.min_lag, self.max_lag + 1)
        bpms = 60.0 * self.sr_env / self.lags
        self.tempo_prior = np.exp(-0.5 * (np.log2(bpms / prior_bpm) / 0.65) ** 2).astype(np.float32)

        self._pcm_buf = np.zeros(0, dtype=np.float32)
        self._prev_log_spec = np.zeros(len(freqs), dtype=np.float32)

        max_env = int(6.0 * self.sr_env)
        self._osf_raw = deque(maxlen=max_env)
        self._osf = deque(maxlen=max_env)
        self._local_stat_win = int(0.9 * self.sr_env)
        self._env_frames_total = 0

        self._bpm = 120.0
        self._bpm_history: deque[float] = deque(maxlen=7)
        self._transition_cands: deque[float] = deque(maxlen=5)
        self._beat_phase = 0.0
        self._confidence = 0.0
        self._rms = 0.0
        self._slow_rms = 0.0
        self._silent_frames = 0
        self._is_silent = True
        self._last_update_wall = time.monotonic()
        self._lock = threading.Lock()

        self._tempo_update_interval = max(8, int(0.20 * self.sr_env))
        self._phase_update_interval = max(4, int(0.08 * self.sr_env))

    def process_audio(self, samples: np.ndarray, wall_time: float | None = None) -> BeatState:
        """Ingest mono float32 PCM samples and update tempo & beat phase."""
        if len(samples) == 0:
            return self.get_state(wall_time)

        now = time.monotonic() if wall_time is None else wall_time
        samples = np.asarray(samples, dtype=np.float32).ravel()

        with self._lock:
            self._pcm_buf = np.concatenate([self._pcm_buf, samples])

            while len(self._pcm_buf) >= self.win:
                frame = self._pcm_buf[: self.win]
                self._pcm_buf = self._pcm_buf[self.hop :]

                rms = float(np.sqrt(np.mean(frame * frame)))
                self._rms = 0.85 * self._rms + 0.15 * rms
                self._slow_rms = 0.992 * self._slow_rms + 0.008 * rms
                if self._rms < 0.0025:
                    self._silent_frames += 1
                else:
                    self._silent_frames = 0
                self._is_silent = self._silent_frames > int(0.6 * self.sr_env)

                spec = np.abs(np.fft.rfft(frame * self.hann))
                scale = 20.0 / max(0.015, self._slow_rms)
                log_spec = np.log1p(scale * spec)
                bin_flux = np.maximum(0.0, log_spec - self._prev_log_spec)
                self._prev_log_spec = log_spec

                raw_val = float(
                    0.42 * bin_flux[self.b_kick].mean()
                    + 0.26 * bin_flux[self.b_lowmid].mean()
                    + 0.12 * bin_flux[self.b_mid].mean()
                    + 0.20 * bin_flux[self.b_high].mean()
                )
                self._osf_raw.append(raw_val)

                tail = np.array(list(self._osf_raw)[-self._local_stat_win :], dtype=np.float32)
                local_m = float(np.mean(tail))
                local_sd = float(np.std(tail)) + 1e-4
                self._osf.append(max(0.0, (raw_val - local_m) / local_sd))

                self._env_frames_total += 1

                dt_hop = self.hop / self.sr
                if not self._is_silent:
                    self._beat_phase += dt_hop * (self._bpm / 60.0)

                if self._env_frames_total % self._tempo_update_interval == 0:
                    self._update_tempo()
                if self._env_frames_total % self._phase_update_interval == 0:
                    self._update_phase()

            self._last_update_wall = now
            return BeatState(
                bpm=self._bpm,
                beat_phase=self._beat_phase,
                confidence=self._confidence,
                rms=self._rms,
                is_silent=self._is_silent,
            )

    def _update_tempo(self) -> None:
        if self._is_silent or len(self._osf) < self.max_lag * 2:
            self._confidence *= 0.85
            return

        win_len = min(len(self._osf), int(4.5 * self.sr_env))
        seg = np.array(list(self._osf)[-win_len:], dtype=np.float32)
        if len(seg) >= 5:
            seg = 0.25 * np.roll(seg, 1) + 0.50 * seg + 0.25 * np.roll(seg, -1)

        if float(np.std(seg)) < 1e-4:
            self._confidence *= 0.8
            return

        seg_z = seg - float(seg.mean())
        ac = np.correlate(seg_z, seg_z, mode="full")[len(seg_z) - 1 :]
        ac0 = float(ac[0]) if ac[0] > 1e-9 else 1e-9
        ac_norm = ac / ac0

        scores = np.zeros(len(self.lags), dtype=np.float32)
        for i, lag in enumerate(self.lags):
            s = float(ac_norm[lag])
            if 2 * lag < len(ac_norm):
                s += 0.35 * max(0.0, float(ac_norm[2 * lag]))
            if 3 * lag < len(ac_norm):
                s += 0.15 * max(0.0, float(ac_norm[3 * lag]))
            scores[i] = max(0.0, s) * self.tempo_prior[i]

        best_i = int(np.argmax(scores))
        peak_score = float(scores[best_i])
        mean_score = float(np.mean(scores)) + 1e-6
        conf = float(np.clip((peak_score / mean_score - 1.15) / 2.2, 0.0, 1.0))

        if 0 < best_i < len(scores) - 1:
            y0, y1, y2 = float(scores[best_i - 1]), float(scores[best_i]), float(scores[best_i + 1])
            denom = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
            best_lag = float(self.lags[best_i]) + float(np.clip(delta, -0.5, 0.5))
        else:
            best_lag = float(self.lags[best_i])

        bpm_raw = 60.0 * self.sr_env / best_lag
        self._confidence = 0.65 * self._confidence + 0.35 * conf

        if conf < 0.08:
            return

        if len(self._bpm_history) >= 3:
            med = float(np.median(self._bpm_history))
            rel_diff = abs(bpm_raw - med) / max(1.0, med)
            is_octave_flip = abs(bpm_raw / med - 2.0) < 0.12 or abs(bpm_raw / med - 0.5) < 0.08
            if rel_diff > 0.18:
                self._transition_cands.append(bpm_raw)
                needed = 4 if is_octave_flip else 3
                if len(self._transition_cands) >= needed:
                    recent = list(self._transition_cands)[-needed:]
                    anchor = float(np.median(recent))
                    folded: list[float] = []
                    for x in recent:
                        cands = [x, 0.5 * x, 2.0 * x]
                        folded.append(min(cands, key=lambda c: abs(c - anchor)))
                    t_med = float(np.median(folded))
                    if max(abs(x - t_med) / max(1.0, t_med) for x in folded) < 0.12:
                        self._bpm_history.clear()
                        self._bpm_history.extend(folded)
                        self._transition_cands.clear()
                        self._bpm = t_med
                return

        self._transition_cands.clear()
        self._bpm_history.append(bpm_raw)
        med_bpm = float(np.median(self._bpm_history))
        self._bpm = 0.70 * self._bpm + 0.30 * med_bpm

    def _update_phase(self) -> None:
        if self._is_silent or self._confidence < 0.08 or len(self._osf) < int(2.2 * self.sr_env):
            return

        seg = np.array(self._osf, dtype=np.float32)
        if len(seg) >= 5:
            seg = 0.25 * np.roll(seg, 1) + 0.50 * seg + 0.25 * np.roll(seg, -1)
        n_seg = len(seg)
        period_frames = (60.0 / self._bpm) * self.sr_env
        if period_frames < 4.0:
            return

        n_bins = 32
        thetas = np.linspace(0.0, 1.0, n_bins, endpoint=False)
        max_beats = min(5, int((n_seg - 2) / period_frames))
        if max_beats < 2:
            return

        comb_scores = np.zeros(n_bins, dtype=np.float32)
        for bi, theta in enumerate(thetas):
            total = 0.0
            w_sum = 0.0
            for m in range(max_beats):
                pos = (n_seg - 1.0) - (m + theta) * period_frames
                if pos < 0.0 or pos >= n_seg - 1.0:
                    continue
                i0 = int(pos)
                frac = pos - i0
                val = (1.0 - frac) * float(seg[i0]) + frac * float(seg[i0 + 1])
                w = 0.82 ** m
                total += w * val
                w_sum += w
            if w_sum > 0.0:
                comb_scores[bi] = total / w_sum

        best_bi = int(np.argmax(comb_scores))
        y0 = float(comb_scores[(best_bi - 1) % n_bins])
        y1 = float(comb_scores[best_bi])
        y2 = float(comb_scores[(best_bi + 1) % n_bins])
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        target_frac = ((best_bi + float(np.clip(delta, -0.5, 0.5))) / n_bins) % 1.0

        cur_frac = self._beat_phase % 1.0
        err = ((target_frac - cur_frac + 0.5) % 1.0) - 0.5

        mean_c = float(np.mean(comb_scores)) + 1e-6
        sharpness = float(np.clip((y1 / mean_c - 1.0) / 1.2, 0.15, 1.0))
        eff_conf = max(0.25, self._confidence)
        gain = 0.28 * eff_conf * sharpness
        max_step = 0.14 if abs(err) < 0.25 else 0.22
        step = float(np.clip(gain * err, -max_step, max_step))
        self._beat_phase += step

    def reset_phase(self) -> None:
        """Snap current fractional phase to 0 (useful for manual tap/re-sync)."""
        with self._lock:
            self._beat_phase = round(self._beat_phase)

    def get_state(self, wall_time: float | None = None) -> BeatState:
        """Return interpolated beat state for smooth 60fps rendering."""
        now = time.monotonic() if wall_time is None else wall_time
        with self._lock:
            dt = max(0.0, min(0.25, now - self._last_update_wall))
            phase = self._beat_phase
            if not self._is_silent:
                phase += dt * (self._bpm / 60.0)
            return BeatState(
                bpm=self._bpm,
                beat_phase=phase,
                confidence=self._confidence,
                rms=self._rms,
                is_silent=self._is_silent,
            )


class PipeWireAudioSource:
    """Streams live system playback audio from PipeWire via pw-record into RealtimeBeatTracker."""

    def __init__(
        self,
        tracker: RealtimeBeatTracker,
        target: str | None = None,
        capture_sink: bool = True,
        latency_ms: int = 20,
    ) -> None:
        self.tracker = tracker
        self.target = target
        self.capture_sink = capture_sink
        self.latency_ms = latency_ms
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self.error: str | None = None

    def start(self) -> None:
        if not shutil.which("pw-record"):
            self.error = "pw-record not found. Install pipewire-utils / pipewire."
            return
        cmd = [
            "pw-record",
            "--rate",
            str(self.tracker.sr),
            "--channels",
            "1",
            "--format",
            "f32",
            "--container",
            "raw",
            "--latency",
            f"{self.latency_ms}ms",
        ]
        if self.capture_sink:
            cmd += ["-P", "stream.capture.sink=true"]
        if self.target:
            cmd += ["--target", self.target]
        cmd.append("-")

        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        chunk_bytes = self.tracker.hop * 4 * 2
        try:
            while not self._stop_evt.is_set():
                data = self._proc.stdout.read(chunk_bytes)
                if not data:
                    if self._proc.poll() is not None:
                        err = (
                            self._proc.stderr.read().decode("utf-8", errors="replace").strip()
                            if self._proc.stderr
                            else ""
                        )
                        if err:
                            self.error = err
                        break
                    time.sleep(0.005)
                    continue
                n_floats = len(data) // 4
                if n_floats > 0:
                    samples = np.frombuffer(data[: n_floats * 4], dtype=np.float32)
                    self.tracker.process_audio(samples)
        except Exception as exc:
            self.error = str(exc)

    def stop(self) -> None:
        self._stop_evt.set()
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None


class WasapiLoopbackAudioSource:
    """Streams live Windows system audio via WASAPI loopback (PyAudioWPatch or soundcard)."""

    def __init__(self, tracker: RealtimeBeatTracker, target: str | None = None) -> None:
        self.tracker = tracker
        self.target = target
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self.error: str | None = None

    def start(self) -> None:
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            import pyaudiowpatch as pyaudio  # type: ignore[import-not-found]

            self._run_pyaudiowpatch(pyaudio)
            return
        except ImportError:
            pass

        try:
            import soundcard as sc  # type: ignore[import-not-found]

            self._run_soundcard(sc)
            return
        except ImportError:
            self.error = "Install PyAudioWPatch or soundcard for Windows WASAPI loopback audio."

    def _run_pyaudiowpatch(self, pyaudio) -> None:
        while not self._stop_evt.is_set():
            p = pyaudio.PyAudio()
            stream = None
            try:
                wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
                default_speakers = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
                loopback = None
                for dev in p.get_loopback_device_info_generator():
                    if self.target:
                        if self.target.lower() in dev["name"].lower():
                            loopback = dev
                            break
                    elif default_speakers["name"] in dev["name"]:
                        loopback = dev
                        break
                if loopback is None:
                    loopback = next(p.get_loopback_device_info_generator(), None)
                if loopback is None:
                    self.error = "No WASAPI loopback audio device found."
                    return

                src_rate = int(loopback["defaultSampleRate"])
                channels = max(1, int(loopback["maxInputChannels"]))
                frames_per_buf = max(256, int(src_rate * 0.02))
                stream = p.open(
                    format=pyaudio.paFloat32,
                    channels=channels,
                    rate=src_rate,
                    frames_per_buffer=frames_per_buf,
                    input=True,
                    input_device_index=loopback["index"],
                )
                self.error = None
                while not self._stop_evt.is_set():
                    raw = stream.read(frames_per_buf, exception_on_overflow=False)
                    arr = np.frombuffer(raw, dtype=np.float32)
                    mono = _resample_to_mono(arr, src_rate, self.tracker.sr, channels)
                    if len(mono) > 0:
                        self.tracker.process_audio(mono)
            except Exception as exc:
                self.error = str(exc)
                time.sleep(0.5)
            finally:
                if stream is not None:
                    try:
                        stream.stop_stream()
                        stream.close()
                    except Exception:
                        pass
                p.terminate()

    def _run_soundcard(self, sc) -> None:
        try:
            speaker = sc.default_speaker()
            mic = sc.get_microphone(id=str(speaker.name), include_loopback=True)
            src_rate = 48000
            chunk_frames = int(src_rate * 0.02)
            with mic.recorder(samplerate=src_rate, channels=2) as rec:
                while not self._stop_evt.is_set():
                    data = rec.record(numframes=chunk_frames)
                    mono = _resample_to_mono(data, src_rate, self.tracker.sr, 2)
                    if len(mono) > 0:
                        self.tracker.process_audio(mono)
        except Exception as exc:
            self.error = str(exc)

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)


def create_live_audio_source(tracker: RealtimeBeatTracker, target: str | None = None) -> AudioSource:
    """Create the appropriate OS live system-audio loopback source."""
    if sys.platform == "win32":
        return WasapiLoopbackAudioSource(tracker, target=target)
    return PipeWireAudioSource(tracker, target=target, capture_sink=True)


class FileAudioSource:
    """Streams an audio file in real-time into RealtimeBeatTracker (optionally with playback)."""

    def __init__(self, tracker: RealtimeBeatTracker, audio_path: str | Path, play_audio: bool = True) -> None:
        self.tracker = tracker
        self.audio_path = Path(audio_path)
        self.play_audio = play_audio
        self._thread: threading.Thread | None = None
        self._play_proc: subprocess.Popen[bytes] | None = None
        self._stop_evt = threading.Event()
        self.error: str | None = None

    def start(self) -> None:
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        cmd = [
            find_ffmpeg(),
            "-v",
            "error",
            "-i",
            str(self.audio_path),
            "-ac",
            "1",
            "-ar",
            str(self.tracker.sr),
            "-f",
            "f32le",
            "-",
        ]
        try:
            kwargs = {}
            if sys.platform == "win32":
                si = subprocess.STARTUPINFO()
                si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                kwargs = {"startupinfo": si, "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
            raw = subprocess.check_output(cmd, **kwargs)
        except Exception as exc:
            self.error = str(exc)
            return

        samples = np.frombuffer(raw, dtype=np.float32)
        pw_play_stream = None
        win_stream = None
        win_pa = None
        if self.play_audio:
            if sys.platform != "win32" and shutil.which("pw-play"):
                try:
                    self._play_proc = subprocess.Popen(
                        ["pw-play", "--rate", str(self.tracker.sr), "--channels", "1", "--format", "f32", "--raw", "-"],
                        stdin=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                    )
                    pw_play_stream = self._play_proc.stdin
                except Exception:
                    self._play_proc = None
            elif sys.platform == "win32":
                try:
                    import pyaudiowpatch as pyaudio  # type: ignore[import-not-found]

                    win_pa = pyaudio.PyAudio()
                    win_stream = win_pa.open(
                        format=pyaudio.paFloat32,
                        channels=1,
                        rate=self.tracker.sr,
                        output=True,
                    )
                except Exception:
                    win_stream = None

        chunk = self.tracker.hop * 2
        t0 = time.monotonic()
        idx = 0
        try:
            while not self._stop_evt.is_set() and idx < len(samples):
                seg = samples[idx : idx + chunk]
                idx += len(seg)
                self.tracker.process_audio(seg)
                if pw_play_stream is not None:
                    try:
                        pw_play_stream.write(seg.tobytes())
                        pw_play_stream.flush()
                    except (BrokenPipeError, OSError, ValueError):
                        try:
                            pw_play_stream.close()
                        except OSError:
                            pass
                        pw_play_stream = None
                        self._play_proc = None
                elif win_stream is not None:
                    try:
                        win_stream.write(seg.tobytes())
                    except Exception:
                        win_stream = None
                target_t = t0 + idx / self.tracker.sr
                sleep_s = target_t - time.monotonic()
                if sleep_s > 0:
                    time.sleep(sleep_s)
        finally:
            if win_stream is not None:
                try:
                    win_stream.stop_stream()
                    win_stream.close()
                except Exception:
                    pass
            if win_pa is not None:
                win_pa.terminate()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._play_proc is not None:
            if self._play_proc.stdin is not None:
                try:
                    self._play_proc.stdin.close()
                except (BrokenPipeError, OSError, ValueError):
                    pass
            self._play_proc.terminate()
            try:
                self._play_proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self._play_proc.kill()
            self._play_proc = None


def evaluate_audio_file(audio_path: str | Path) -> list[tuple[float, BeatState]]:
    """Run deterministic offline simulation of RealtimeBeatTracker on an audio file."""
    tracker = RealtimeBeatTracker()
    cmd = [
        find_ffmpeg(),
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-ac",
        "1",
        "-ar",
        str(tracker.sr),
        "-f",
        "f32le",
        "-",
    ]
    raw = subprocess.check_output(cmd)
    samples = np.frombuffer(raw, dtype=np.float32)
    chunk = tracker.hop * 2
    snapshots: list[tuple[float, BeatState]] = []
    next_log = 2.0
    for i in range(0, len(samples), chunk):
        t = i / tracker.sr
        state = tracker.process_audio(samples[i : i + chunk], wall_time=t)
        if t >= next_log:
            snapshots.append((t, state))
            next_log += 2.0
    return snapshots


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate real-time beat tracker on an audio file.")
    parser.add_argument("audio", help="Path to audio file")
    args = parser.parse_args()
    snaps = evaluate_audio_file(args.audio)
    for t, st in snaps[:20]:
        print(
            f"t={t:5.1f}s | BPM={st.bpm:6.2f} | phase={st.beat_phase:7.2f} "
            f"| conf={st.confidence:.2f} | rms={st.rms:.4f} | silent={st.is_silent}"
        )
