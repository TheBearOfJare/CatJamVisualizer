"""CatJam video analyzer: loop detection, beat-stop frame identification, chroma keying, and asset loading."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


def resource_path(rel_path: str | Path) -> Path:
    """Resolve package asset path for both source tree and PyInstaller frozen builds."""
    rel = Path(rel_path)
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cand = Path(meipass) / "catjam_visualizer" / rel
        if cand.exists():
            return cand
    return Path(__file__).resolve().parent / rel


def default_video_path() -> Path:
    """Return bundled CatJam video path (or workspace fallback)."""
    bundled = resource_path("assets/catjam.mp4")
    if bundled.exists():
        return bundled
    legacy = Path(__file__).resolve().parent.parent / "cat-vibingcatjam-green-screen-meme-template-video-954c50f2.mp4"
    return legacy


def default_icon_path() -> Path:
    """Return bundled CatJam icon PNG path."""
    return resource_path("assets/catjam_icon.png")


def find_ffmpeg() -> str:
    """Locate ffmpeg binary from PATH or imageio-ffmpeg fallback."""
    sys_bin = shutil.which("ffmpeg")
    if sys_bin:
        return sys_bin
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError(
            "ffmpeg not found. Install ffmpeg (Linux) or imageio-ffmpeg (Windows/pip)."
        ) from exc


def find_ffprobe() -> str | None:
    """Locate ffprobe binary from PATH if available."""
    return shutil.which("ffprobe")


def _subprocess_kwargs() -> dict:
    """Hide console windows when spawning helper processes in frozen Windows GUI apps."""
    if sys.platform == "win32":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        return {"startupinfo": si, "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {}


@dataclass
class CatAnalysis:
    video_path: str
    fps: float
    total_frames: int
    width: int
    height: int
    crop_box: tuple[int, int, int, int]  # (y0, y1, x0, x1)
    loop_indices: list[int]  # exact source frame indices forming a seamless loop
    beat_positions: list[int]  # indices into loop_indices where down-beat stops occur
    upbeat_positions: list[int]  # indices into loop_indices where up-beat stops occur
    native_bpm: float
    key_rgb: tuple[float, float, float]


def probe_video(video_path: str | Path) -> tuple[int, int, float]:
    """Return (width, height, fps) for the video's first video stream."""
    ffprobe = find_ffprobe()
    if ffprobe:
        cmd = [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate",
            "-of",
            "json",
            str(video_path),
        ]
        info = json.loads(subprocess.check_output(cmd, **_subprocess_kwargs()).decode("utf-8"))
        stream = info["streams"][0]
        num, den = stream["r_frame_rate"].split("/")
        fps = float(num) / float(den)
        return int(stream["width"]), int(stream["height"]), fps

    # Fallback when ffprobe isn't bundled (e.g., imageio-ffmpeg on Windows): parse `ffmpeg -i` stderr
    import re

    ffmpeg = find_ffmpeg()
    proc = subprocess.run(
        [ffmpeg, "-i", str(video_path)],
        capture_output=True,
        text=True,
        **_subprocess_kwargs(),
    )
    text = proc.stderr or ""
    m = re.search(r"Video:.*?,\s*(\d+)x(\d+).*?([\d.]+)\s*fps", text)
    if not m:
        raise RuntimeError(f"Could not probe video resolution/fps from {video_path}")
    return int(m.group(1)), int(m.group(2)), float(m.group(3))


def load_video_frames(
    video_path: str | Path,
    scale_width: int | None = None,
    scale_height: int | None = None,
    max_frames: int | None = None,
) -> np.ndarray:
    """Decode video frames as uint8 RGB array of shape (N, H, W, 3)."""
    w, h, _ = probe_video(video_path)
    out_w = scale_width or w
    out_h = scale_height or h
    cmd = [find_ffmpeg(), "-v", "error", "-i", str(video_path)]
    if scale_width or scale_height:
        cmd += ["-vf", f"scale={out_w}:{out_h}"]
    if max_frames is not None:
        cmd += ["-vframes", str(max_frames)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.check_output(cmd, **_subprocess_kwargs())
    n = len(raw) // (out_w * out_h * 3)
    return np.frombuffer(raw[: n * out_w * out_h * 3], dtype=np.uint8).reshape(n, out_h, out_w, 3)


def _estimate_key_color(frames: np.ndarray) -> np.ndarray:
    """Estimate the greenscreen background RGB color from green-dominant pixels."""
    sample = frames[:: max(1, len(frames) // 20)].astype(np.float32)
    r, g, b = sample[..., 0], sample[..., 1], sample[..., 2]
    ge = g - np.maximum(r, b)
    bg_mask = ge > max(40.0, float(np.percentile(ge, 70)))
    if not np.any(bg_mask):
        return np.array([34.0, 184.0, 23.0], dtype=np.float32)
    return np.median(sample[bg_mask], axis=0)


def _detect_border_margins(frame0: np.ndarray, key_rgb: np.ndarray) -> tuple[int, int, int, int]:
    """Trim thin black/white encoder border strips from top/bottom/left/right edges."""
    h, w, _ = frame0.shape
    f = frame0.astype(np.float32)

    def _edge_trim(lines: np.ndarray) -> int:
        trim = 0
        for idx in range(min(12, len(lines))):
            line = lines[idx]
            mean_lum = float(line.mean())
            green_frac = float((line[:, 1] - np.maximum(line[:, 0], line[:, 2]) > 35).mean())
            is_border_artifact = (mean_lum < 18.0 or mean_lum > 240.0) and green_frac < 0.5
            if is_border_artifact:
                trim = idx + 1
            else:
                if idx + 1 < min(12, len(lines)):
                    nxt = lines[idx + 1]
                    nxt_lum = float(nxt.mean())
                    if (nxt_lum < 18.0 or nxt_lum > 240.0) and green_frac < 0.7:
                        trim = idx + 1
                        continue
                break
        return trim

    top = _edge_trim(f)
    key_ge = float(key_rgb[1] - max(key_rgb[0], key_rgb[2]))
    while top < 12:
        bg_check = f[top, int(w * 0.7) : int(w * 0.95)]
        ge_row = float((bg_check[:, 1] - np.maximum(bg_check[:, 0], bg_check[:, 2])).mean())
        if ge_row < 0.75 * key_ge:
            top += 1
        else:
            break

    bot_trim = _edge_trim(f[::-1])
    while bot_trim < 12:
        r_idx = h - 1 - bot_trim
        bg_check = f[r_idx, int(w * 0.7) : int(w * 0.95)]
        ge_row = float((bg_check[:, 1] - np.maximum(bg_check[:, 0], bg_check[:, 2])).mean())
        if ge_row < 0.75 * key_ge:
            bot_trim += 1
        else:
            break

    left = _edge_trim(np.transpose(f, (1, 0, 2)))
    right_trim = _edge_trim(np.transpose(f[:, ::-1, :], (1, 0, 2)))
    while right_trim < 12:
        c_idx = w - 1 - right_trim
        bg_check = f[int(h * 0.2) : int(h * 0.8), c_idx]
        ge_col = float((bg_check[:, 1] - np.maximum(bg_check[:, 0], bg_check[:, 2])).mean())
        if ge_col < 0.75 * key_ge:
            right_trim += 1
        else:
            break

    return top, h - bot_trim, left, w - right_trim


def _detect_loop_slice(small_frames: np.ndarray) -> tuple[int, int]:
    """Detect if the video repeats identically (e.g. 660 frames = 2x330) and return [0, period)."""
    n = len(small_frames)
    if n >= 60 and n % 2 == 0:
        half = n // 2
        diff_half = float(
            np.mean(np.abs(small_frames[:half].astype(np.float32) - small_frames[half:].astype(np.float32)))
        )
        if diff_half < 3.0:
            return 0, half
    return 0, n


def analyze_cat_video(
    video_path: str | Path,
    cache_path: str | Path | None = None,
    force: bool = False,
) -> CatAnalysis:
    """Analyze CatJam video to find crop bounds, seamless loop indices, and beat-stop frames."""
    video_path = Path(video_path).resolve()
    if cache_path is None:
        cache_path = video_path.with_suffix(".catjam.json")
    else:
        cache_path = Path(cache_path)

    if cache_path.exists() and not force:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        cached_name = data.get("video_name") or Path(data.get("video_path", "")).name
        if cached_name == video_path.name:
            return CatAnalysis(
                video_path=str(video_path),
                fps=float(data["fps"]),
                total_frames=int(data["total_frames"]),
                width=int(data["width"]),
                height=int(data["height"]),
                crop_box=tuple(data["crop_box"]),
                loop_indices=list(data["loop_indices"]),
                beat_positions=list(data["beat_positions"]),
                upbeat_positions=list(data["upbeat_positions"]),
                native_bpm=float(data["native_bpm"]),
                key_rgb=tuple(data["key_rgb"]),
            )

    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    orig_w, orig_h, fps = probe_video(video_path)

    aw, ah = 320, 180
    small = load_video_frames(video_path, scale_width=aw, scale_height=ah)
    total_frames = len(small)
    l_start, l_end = _detect_loop_slice(small)
    small_loop = small[l_start:l_end].astype(np.float32)

    full_sample = load_video_frames(video_path, max_frames=min(total_frames, l_end))[
        :: max(1, (l_end - l_start) // 20)
    ]
    key_rgb = _estimate_key_color(full_sample)
    y0, y1, x0, x1 = _detect_border_margins(full_sample[0], key_rgb)

    sx0_b = int(np.ceil(x0 * aw / orig_w))
    sx1_b = int(np.floor(x1 * aw / orig_w))
    sy0_b = int(np.ceil(y0 * ah / orig_h))
    sy1_b = int(np.floor(y1 * ah / orig_h))
    sub_s = small_loop[:, sy0_b:sy1_b, sx0_b:sx1_b, :]
    ge_s = sub_s[..., 1] - np.maximum(sub_s[..., 0], sub_s[..., 2])
    fg_any = (ge_s < 35.0).any(axis=0)
    ys_fg, xs_fg = np.where(fg_any)
    if len(xs_fg) > 0:
        scale_x = orig_w / aw
        scale_y = orig_h / ah
        pad = 24
        x_min_px = int(np.floor((sx0_b + xs_fg.min()) * scale_x))
        x_max_px = int(np.ceil((sx0_b + xs_fg.max() + 1) * scale_x))
        y_min_px = int(np.floor((sy0_b + ys_fg.min()) * scale_y))
        y_max_px = int(np.ceil((sy0_b + ys_fg.max() + 1) * scale_y))
        new_x0 = x0 if x_min_px - x0 < pad else max(x0, x_min_px - pad)
        new_x1 = min(x1, x_max_px + pad)
        new_y0 = y0 if y_min_px - y0 < pad else max(y0, y_min_px - pad)
        new_y1 = y1 if y1 - y_max_px < pad else min(y1, y_max_px + pad)
        y0, y1, x0, x1 = new_y0, new_y1, new_x0, new_x1

    sx0 = max(1, int(x0 * aw / orig_w))
    sx1 = min(aw - 1, int(x1 * aw / orig_w))
    sy0 = max(1, int(y0 * ah / orig_h))
    sy1 = min(ah - 1, int(y1 * ah / orig_h))
    roi = small_loop[:, sy0:sy1, sx0:sx1, :]
    n = len(roi)

    ge = roi[..., 1] - np.maximum(roi[..., 0], roi[..., 2])
    mask = (ge < 25.0).astype(np.float32)
    yy = np.arange(roi.shape[1], dtype=np.float32).reshape(1, -1, 1)
    xx = np.arange(roi.shape[2], dtype=np.float32).reshape(1, 1, -1)
    mass = np.maximum(mask.sum(axis=(1, 2)), 1.0)
    yc = (mask * yy).sum(axis=(1, 2)) / mass
    xc = (mask * xx).sum(axis=(1, 2)) / mass

    coords = np.stack([xc - xc.mean(), yc - yc.mean()], axis=1)
    drift = gaussian_filter1d(coords, sigma=10.0, axis=0, mode="wrap")
    coords_hp = coords - drift
    cov = np.cov(coords_hp.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmax(eigvals))]
    if (axis[0] + axis[1]) < 0:
        axis = -axis
    nod_pos = coords_hp @ axis + 0.35 * coords_hp[:, 1]

    nxt = np.roll(roi, -1, axis=0)
    prv = np.roll(roi, 1, axis=0)
    vel = np.mean(np.abs(nxt - prv), axis=(1, 2, 3))
    vel_smooth = gaussian_filter1d(vel, sigma=0.7, mode="wrap")

    min_dist = max(4, int(round(fps * 60.0 / 200.0)))
    prom = max(0.35, 0.35 * float(np.std(nod_pos)))

    pos_3 = np.tile(nod_pos, 3)
    vel_3 = np.tile(vel_smooth, 3)
    vel_min_3, _ = find_peaks(-vel_3, distance=max(3, min_dist // 2), prominence=0.15)
    vel_min_set = set(int(i % n) for i in vel_min_3)

    down_3, _ = find_peaks(pos_3, distance=min_dist, prominence=prom)
    down_raw = sorted(set(int(i % n) for i in down_3 if n <= i < 2 * n))

    up_3, _ = find_peaks(-pos_3, distance=min_dist, prominence=prom)
    up_raw = sorted(set(int(i % n) for i in up_3 if n <= i < 2 * n))

    def _snap_to_vel_min(peaks: list[int]) -> list[int]:
        snapped: list[int] = []
        for p in peaks:
            best = p
            best_v = vel_smooth[p]
            for d in (-2, -1, 0, 1, 2):
                cand = (p + d) % n
                if cand in vel_min_set and vel_smooth[cand] <= best_v + 0.5:
                    best = cand
                    best_v = vel_smooth[cand]
            if not snapped or abs(best - snapped[-1]) > 2:
                snapped.append(best)
        return sorted(set(snapped))

    beats = _snap_to_vel_min(down_raw)
    upbeats = _snap_to_vel_min(up_raw)

    loop_indices = [l_start + i for i in range(n)]
    if len(beats) >= 3:
        wrap_gap = (beats[0] + n) - beats[-1]
        if wrap_gap <= 5:
            seam_diff = float(np.mean(np.abs(roi[beats[0]] - roi[beats[-1]])))
            if seam_diff < 2.5:
                start_idx = beats[0]
                end_idx = beats[-1]
                kept = list(range(start_idx, end_idx))
                remap = {orig: pos for pos, orig in enumerate(kept)}
                loop_indices = [l_start + i for i in kept]
                beats = [remap[b] for b in beats[:-1] if b in remap]
                upbeats = [remap[u] for u in upbeats if u in remap]

    m_len = len(loop_indices)
    if len(beats) >= 2:
        intervals = np.diff(beats + [beats[0] + m_len])
        median_frames = float(np.median(intervals))
        native_bpm = 60.0 * fps / median_frames
    else:
        native_bpm = 120.0

    analysis = CatAnalysis(
        video_path=str(video_path),
        fps=fps,
        total_frames=total_frames,
        width=orig_w,
        height=orig_h,
        crop_box=(y0, y1, x0, x1),
        loop_indices=loop_indices,
        beat_positions=beats,
        upbeat_positions=upbeats,
        native_bpm=round(native_bpm, 2),
        key_rgb=(round(float(key_rgb[0]), 2), round(float(key_rgb[1]), 2), round(float(key_rgb[2]), 2)),
    )
    payload = asdict(analysis)
    payload["video_name"] = video_path.name
    try:
        cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError:
        pass  # Read-only install directory (e.g. system site-packages)
    return analysis


def chromakey_rgba(
    frames_rgb: np.ndarray,
    key_rgb: tuple[float, float, float] = (34.0, 184.0, 23.0),
    low_thresh: float = 14.0,
    high_thresh: float = 58.0,
    despill: float = 1.0,
    premultiply: bool = False,
) -> np.ndarray:
    """Convert uint8 RGB frames (N, H, W, 3) to clean despill-corrected RGBA (N, H, W, 4)."""
    f = frames_rgb.astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    max_rb = np.maximum(r, b)
    green_excess = g - max_rb

    alpha = 1.0 - np.clip((green_excess - low_thresh) / max(1.0, high_thresh - low_thresh), 0.0, 1.0)
    dist_key = np.sqrt(((f - np.array(key_rgb, dtype=np.float32)) ** 2).sum(axis=-1))
    alpha = np.minimum(alpha, np.clip((dist_key - 25.0) / 45.0, 0.0, 1.0))

    spill = np.maximum(0.0, green_excess)
    g_despilled = g - despill * spill * (1.0 - 0.5 * alpha)

    if premultiply:
        r = r * alpha
        g_despilled = g_despilled * alpha
        b = b * alpha

    out = np.empty((*frames_rgb.shape[:3], 4), dtype=np.uint8)
    out[..., 0] = np.clip(r, 0, 255).astype(np.uint8)
    out[..., 1] = np.clip(g_despilled, 0, 255).astype(np.uint8)
    out[..., 2] = np.clip(b, 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return out


def load_keyed_loop(
    analysis: CatAnalysis,
    target_width: int | None = None,
    premultiply: bool = False,
) -> np.ndarray:
    """Load, crop, resize, and chroma-key all loop frames into RGBA uint8 array (M, H, W, 4)."""
    y0, y1, x0, x1 = analysis.crop_box
    crop_w = x1 - x0
    crop_h = y1 - y0
    if target_width is not None and target_width != crop_w:
        out_w = int(target_width)
        out_h = max(2, int(round(crop_h * out_w / crop_w)) & ~1)
        vf = f"crop={crop_w}:{crop_h}:{x0}:{y0},scale={out_w}:{out_h}:flags=lanczos"
    else:
        out_w, out_h = crop_w, crop_h
        vf = f"crop={crop_w}:{crop_h}:{x0}:{y0}"

    max_src_frame = max(analysis.loop_indices) + 1
    cmd = [
        find_ffmpeg(),
        "-v",
        "error",
        "-i",
        analysis.video_path,
        "-vframes",
        str(max_src_frame),
        "-vf",
        vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    raw = subprocess.check_output(cmd, **_subprocess_kwargs())
    n = len(raw) // (out_w * out_h * 3)
    all_frames = np.frombuffer(raw[: n * out_w * out_h * 3], dtype=np.uint8).reshape(n, out_h, out_w, 3)
    loop_rgb = all_frames[analysis.loop_indices]
    return chromakey_rgba(loop_rgb, key_rgb=analysis.key_rgb, premultiply=premultiply)


def phase_to_frame_float(beat_phase: float, analysis: CatAnalysis) -> float:
    """Map continuous musical beat_phase (integer = beat) to fractional loop frame index."""
    beats = analysis.beat_positions
    k_beats = len(beats)
    m = len(analysis.loop_indices)
    if k_beats == 0:
        return (beat_phase * 15.0) % m

    beat_idx = int(np.floor(beat_phase))
    frac = float(beat_phase - beat_idx)
    k = beat_idx % k_beats
    b0 = beats[k]
    b1 = beats[(k + 1) % k_beats]
    if b1 <= b0:
        b1 += m
    return (b0 + frac * (b1 - b0)) % m


def sample_blended_frame(rgba_loop: np.ndarray, frame_pos: float) -> np.ndarray:
    """Linearly blend two adjacent RGBA frames for smooth arbitrary-tempo playback."""
    m = len(rgba_loop)
    i0 = int(np.floor(frame_pos)) % m
    i1 = (i0 + 1) % m
    t = float(frame_pos - np.floor(frame_pos))
    if t < 0.05:
        return rgba_loop[i0]
    if t > 0.95:
        return rgba_loop[i1]
    blended = (1.0 - t) * rgba_loop[i0].astype(np.float32) + t * rgba_loop[i1].astype(np.float32)
    return blended.astype(np.uint8)


def export_normalized_video(
    analysis: CatAnalysis,
    output_path: str | Path,
    target_bpm: float = 120.0,
    out_fps: float = 60.0,
) -> None:
    """Export a tempo-normalized transparent WebM video where every beat lands at exact target_bpm."""
    rgba_loop = load_keyed_loop(analysis)
    h, w = rgba_loop.shape[1], rgba_loop.shape[2]
    k_beats = len(analysis.beat_positions)
    duration = k_beats * (60.0 / target_bpm)
    n_out = int(round(duration * out_fps))

    output_path = Path(output_path)
    cmd = [
        find_ffmpeg(),
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{w}x{h}",
        "-r",
        str(out_fps),
        "-i",
        "-",
        "-c:v",
        "libvpx-vp9",
        "-pix_fmt",
        "yuva420p",
        "-b:v",
        "2M",
        str(output_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, **_subprocess_kwargs())
    assert proc.stdin is not None
    for i in range(n_out):
        t = i / out_fps
        beat_phase = t * (target_bpm / 60.0)
        fpos = phase_to_frame_float(beat_phase, analysis)
        frame = sample_blended_frame(rgba_loop, fpos)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg exited with code {ret}")


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Analyze CatJam greenscreen video for beat stops and loop seams.")
    parser.add_argument("video", nargs="?", default=str(default_video_path()), help="Path to CatJam video")
    parser.add_argument("--reanalyze", action="store_true", help="Ignore cached analysis JSON and recompute")
    parser.add_argument("--export-normalized", help="Optional path (.webm) to export tempo-normalized alpha video")
    parser.add_argument("--bpm", type=float, default=120.0, help="Target BPM for --export-normalized")
    args = parser.parse_args()

    res = analyze_cat_video(args.video, force=args.reanalyze)
    print(f"Video: {res.video_path}")
    print(f"Resolution: {res.width}x{res.height} @ {res.fps:.2f} fps ({res.total_frames} frames)")
    print(f"Crop box (y0,y1,x0,x1): {res.crop_box}")
    print(f"Seamless loop length: {len(res.loop_indices)} frames (source {res.loop_indices[0]}..{res.loop_indices[-1]})")
    print(f"Detected down-beat stop frames ({len(res.beat_positions)}): {res.beat_positions}")
    print(f"Detected up-beat stop frames ({len(res.upbeat_positions)}): {res.upbeat_positions}")
    print(f"Estimated native tempo: {res.native_bpm:.2f} BPM")
    print(f"Estimated chroma-key RGB: {res.key_rgb}")

    if args.export_normalized:
        print(f"Exporting normalized {args.bpm} BPM transparent WebM to {args.export_normalized}...")
        export_normalized_video(res, args.export_normalized, target_bpm=args.bpm)
        print("Done.")


if __name__ == "__main__":
    _main()
