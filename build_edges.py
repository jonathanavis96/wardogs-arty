#!/usr/bin/env python3
"""Precompute what locate.match_edges compares, for a page that places screenshots in the browser without the
map pictures: each map's edge-direction field (locate.edge_features of the whole map) at 640 and 1280 pixels
across (25.6 and 12.8 m a pixel), over the playable square and a margin round it, at 4 bits a channel.

  .venv/bin/python build_edges.py OUT_DIR

Writes OUT_DIR/<map>-<n>.bin and OUT_DIR/edges.json. Each .bin is zlib-compressed, one byte a pixel, row by row:
the |g|·cos 2θ channel in the high four bits and |g|·sin 2θ in the low four, each stored as 8 + round(v / k),
clipped to 1..15. edges.json says where each file sits on its map (x0, y0, w, h in pixels of that level), its
k, and its size. No map picture is written out.

What the browser loses against locate.match_edges, measured with this data on the test screenshots (see README):
the 2560 and 5120 levels (the fine fit runs at 1280 at most), the 4-bit rounding, and the fine fit's windows are
cut from the whole map's field instead of being levelled (CLAHE) on their own.
"""

import json
import sys
import zlib
from pathlib import Path

import numpy as np

import arty
import locate

LEVELS = {640: 64, 1280: 96}  # map pixels across: margin round the playable square, in that level's pixels
BITS = 4
LIMIT = 2 ** (BITS - 1) - 1  # stored values run -7..7
CLIP_PERCENTILE = 99.9  # k puts this share of edge strengths inside the range


def extent(mid, n, margin):
    a, b, c, d = arty.GAME["maps"][mid]["playable"]
    x0, y0 = max(0, int(a * n) - margin), max(0, int(b * n) - margin)
    x1, y1 = min(n, int(np.ceil(c * n)) + margin), min(n, int(np.ceil(d * n)) + margin)
    return x0, y0, x1 - x0, y1 - y0


def pack(field):
    """4-bit values of the two channels, one byte a pixel, and the scale k that turns a value back into the field."""
    k = float(np.percentile(np.hypot(field[..., 0], field[..., 1]), CLIP_PERCENTILE)) / LIMIT
    q = np.clip(np.round(field / k), -LIMIT, LIMIT).astype(np.int16) + LIMIT + 1
    return ((q[..., 0] << 4) | q[..., 1]).astype(np.uint8), k


def unpack(data, w, h, k):
    b = np.frombuffer(zlib.decompress(data), np.uint8).reshape(h, w).astype(np.int16)
    return np.dstack([(b >> 4) - LIMIT - 1, (b & 15) - LIMIT - 1]).astype(np.float32) * np.float32(k)


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        about="Edge-direction fields of the War Dogs maps for locate.match_edges, built by build_edges.py",
        bits=BITS,
        levels=list(LEVELS),
        maps={},
    )
    for mid in arty.GAME["maps"]:
        manifest["maps"][mid] = {}
        for n, margin in LEVELS.items():
            x0, y0, w, h = extent(mid, n, margin)
            field = locate._map_edges(mid, n)[y0 : y0 + h, x0 : x0 + w]
            packed, k = pack(field)
            data = zlib.compress(packed.tobytes(), 9)
            name = f"{mid}-{n}.bin"
            (out / name).write_bytes(data)
            back = unpack(data, w, h, k)
            r = float(np.corrcoef(back.ravel(), field.ravel())[0, 1])
            manifest["maps"][mid][str(n)] = dict(file=name, x0=x0, y0=y0, w=w, h=h, k=round(k, 6), bytes=len(data))
            print(f"{name:20} {w:5} x {h:<5} {len(data) / 1e6:5.2f} MB  correlation with the full field {r:.3f}")
    (out / "edges.json").write_text(json.dumps(manifest, indent=1) + "\n")
    total = sum(e["bytes"] for m in manifest["maps"].values() for e in m.values())
    print(f"total {total / 1e6:.2f} MB in {out}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__.split("\n\n")[1])
    build(Path(sys.argv[1]))
