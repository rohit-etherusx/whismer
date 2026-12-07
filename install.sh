#!/bin/sh
# Registers Whismer with the desktop, with Alt+W as its global shortcut.
set -e
dir=$(cd "$(dirname "$0")" && pwd)
mkdir -p ~/.local/share/applications
cat > ~/.local/share/applications/whismer.desktop <<DESKTOP
[Desktop Entry]
Type=Application
Name=Whismer
Comment=Local voice dictation
Exec="$dir/.venv/bin/python" "$dir/whismer.py"
Icon=audio-input-microphone
Categories=Utility;
X-KDE-Shortcuts=Alt+W
DESKTOP
kbuildsycoca6
