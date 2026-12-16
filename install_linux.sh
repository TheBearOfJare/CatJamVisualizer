#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Checking system audio/video dependencies..."
for bin in ffmpeg pw-record; do
  if ! command -v "$bin" >/dev/null 2>&1; then
    echo "Warning: '$bin' was not found on PATH. Install 'ffmpeg' and 'pipewire-utils' (or 'pipewire') from your distro." >&2
  fi
done

if command -v pipx >/dev/null 2>&1; then
  echo "Installing catjam-visualizer with pipx..."
  pipx install --force "$ROOT_DIR"
  BIN_PATH="$HOME/.local/bin/catjam-visualizer"
else
  echo "pipx not found; installing with pip --user..."
  python3 -m pip install --user --upgrade "$ROOT_DIR"
  BIN_PATH="$(python3 -c 'import site, pathlib; print(pathlib.Path(site.USER_BASE) / "bin" / "catjam-visualizer")')"
fi

ICON_DIR="$HOME/.local/share/icons/hicolor/256x256/apps"
APP_DIR="$HOME/.local/share/applications"
mkdir -p "$ICON_DIR" "$APP_DIR"

cp "$ROOT_DIR/catjam_visualizer/assets/catjam_icon.png" "$ICON_DIR/catjam-visualizer.png"

cat > "$APP_DIR/catjam-visualizer.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=CatJam Visualizer
Comment=Beat-synced transparent CatJam overlay for PipeWire audio
Exec=$BIN_PATH
Icon=catjam-visualizer
Terminal=false
Categories=AudioVideo;Audio;
Keywords=music;visualizer;pipewire;catjam;beat;
EOF

echo "Installed! Launch 'CatJam Visualizer' from your app launcher or run: $BIN_PATH"
