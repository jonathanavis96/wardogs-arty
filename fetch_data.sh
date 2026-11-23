#!/usr/bin/env bash
# Re-download map images and heightmaps named in data/game.json from wardogs.zone.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/maps data/height
python3 - <<'PY' | while read -r kind url; do
import json
for m in json.load(open('data/game.json'))['maps'].values():
    print('maps', m['image']); print('height', m['terrain']['height'])
PY
  out="data/$kind/$(basename "$url" | cut -d. -f1).webp"
  [ -s "$out" ] || curl -sfL -A "wardogs-arty/1.0 (+https://alldonesites.com)" "https://wardogs.zone$url" -o "$out"
done
[ -x .venv/bin/python ] || { uv venv -q .venv && uv pip install -q --python .venv/bin/python opencv-python-headless numpy pillow; }
echo ok
