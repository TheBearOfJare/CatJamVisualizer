"""Allow `python -m catjam_visualizer` execution."""

from .visualizer import main

if __name__ == "__main__":
    raise SystemExit(main())
