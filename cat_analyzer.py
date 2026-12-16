"""Compatibility shim re-exporting catjam_visualizer.cat_analyzer."""

from catjam_visualizer.cat_analyzer import *  # noqa: F401, F403
from catjam_visualizer.cat_analyzer import _main

if __name__ == "__main__":
    _main()
