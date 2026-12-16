"""Compatibility shim re-exporting catjam_visualizer.audio_beat_tracker."""

from catjam_visualizer.audio_beat_tracker import *  # noqa: F401, F403

if __name__ == "__main__":
    import argparse
    from catjam_visualizer.audio_beat_tracker import evaluate_audio_file

    parser = argparse.ArgumentParser(description="Evaluate real-time beat tracker on an audio file.")
    parser.add_argument("audio", help="Path to audio file")
    args = parser.parse_args()
    for t, st in evaluate_audio_file(args.audio)[:20]:
        print(
            f"t={t:5.1f}s | BPM={st.bpm:6.2f} | phase={st.beat_phase:7.2f} "
            f"| conf={st.confidence:.2f} | rms={st.rms:.4f} | silent={st.is_silent}"
        )
