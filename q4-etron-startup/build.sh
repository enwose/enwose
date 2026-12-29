#!/usr/bin/env bash
# Rebuilds everything from scratch into out/: fonts, textures, models, frames, videos, boot-animation zips.
# Needs Python with requirements.txt installed, plus ffmpeg and curl. Allow about an hour and a quarter on four CPU cores.
# Rendering picks up where it left off if you stop it and run this again.
# For a screen of another size: ./build.sh --size 1920x720
# For another paint colour: Q4_PAINT=glacier_white ./build.sh   (names are in PAINTS in src/scene.py; use a fresh WORK folder, or finished frames keep the old colour)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
py="${PYTHON:-python3}"
work="${WORK:-$here/build}"
mkdir -p "$work/fonts"

font() {   # Archivo, SIL Open Font License, from Google Fonts
  [ -s "$work/fonts/$2" ] && return
  local url
  url=$(curl -fsS "https://fonts.googleapis.com/css2?family=$1&display=swap" | grep -o 'https://fonts.gstatic.com[^)]*' | tail -1)
  curl -fsS -o "$work/fonts/$2" "$url"
}
font "Archivo:wdth,wght@100,400" Archivo-Regular.ttf
font "Archivo:wdth,wght@125,600" ArchivoExp-SemiBold.ttf
font "Archivo:wdth,wght@125,500" ArchivoExp-Medium.ttf
font "Archivo:wdth,wght@112,400" ArchivoSemiExp-Regular.ttf
font "Archivo:wdth,wght@112,500" ArchivoSemiExp-Medium.ttf

cd "$here/src"
"$py" textures.py "$work"
"$py" ui.py "$work/fonts" "$work"
"$py" q4_chassis.py "$work"
"$py" q4_cabin.py 0.007 "$work"
"$py" render.py "$work" "$work/fonts" "$work/masks" 157 239 --spp 12 --mask
"$py" render.py "$work" "$work/fonts" "$work/frames" 1 239
"$py" package.py "$work" "$work/frames" "$work/masks" "$here/out" "$@"
