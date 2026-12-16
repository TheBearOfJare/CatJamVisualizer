"""Compatibility launcher delegating to catjam_visualizer.visualizer."""

from catjam_visualizer.visualizer import main

if __name__ == "__main__":
    raise SystemExit(main())
