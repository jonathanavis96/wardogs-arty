#!/usr/bin/env python3
"""Turn pixel positions on a War Dogs map screenshot into game coordinates, then solve.

The screenshot is matched against the real map images (SIFT + RANSAC), so it can be
any zoom or crop of the tactical map. Pick the gun and target pixels by looking at it.

  .venv/bin/python locate.py shot.png --gun 812,440 --target 1033,290 [--map bakurani] [--weapon l81]
  .venv/bin/python locate.py shot.png --grid      # writes shot.grid.png with game-coordinate lines drawn on
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

import arty

ROOT = Path(__file__).resolve().parent
WORK = 2048  # map images are matched at this size (5120 source)


def load_map(mid):
    cache = ROOT / f"data/cache/{mid}.sift.npz"
    img = cv2.imread(str(ROOT / "data/maps" / f"{mid}.webp"), cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (WORK, WORK), interpolation=cv2.INTER_AREA)
    sift = cv2.SIFT_create(nfeatures=40000)
    if cache.exists():
        z = np.load(cache)
        return z["pts"], z["desc"]
    kp, desc = sift.detectAndCompute(img, None)
    pts = np.array([k.pt for k in kp], np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, pts=pts, desc=desc)
    return pts, desc


def register(shot_gray, mid):
    """Return (2x3 affine shot->map-uv, inliers) or (None, 0)."""
    mpts, mdesc = load_map(mid)
    h, w = shot_gray.shape
    scale = 1600 / max(h, w) if max(h, w) > 1600 else 1.0
    g = cv2.resize(shot_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else shot_gray
    kp, desc = cv2.SIFT_create(nfeatures=8000).detectAndCompute(g, None)
    if desc is None or len(kp) < 10:
        return None, 0
    matches = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 64}).knnMatch(desc, mdesc, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return None, len(good)
    src = np.float32([kp[m.queryIdx].pt for m in good]) / scale
    dst = np.float32([mpts[m.trainIdx] for m in good]) / WORK
    A, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3 / WORK, maxIters=5000)
    return (A, int(mask.sum())) if A is not None else (None, 0)


def best_map(shot_gray, want=None):
    ids = [arty.ALIASES.get(want.lower(), want.lower())] if want else list(arty.GAME["maps"])
    results = [(mid, *register(shot_gray, mid)) for mid in ids]
    results.sort(key=lambda r: -r[2])
    return results


def px_to_game(A, mid, px):
    u, v = A @ np.array([px[0], px[1], 1.0])
    c = arty.GAME["maps"][mid]["coords"]
    return c["x0"] + u * (c["x1"] - c["x0"]), c["y0"] + v * (c["y1"] - c["y0"])


def draw_grid(path, img, A, mid, step=5.0):
    """Overlay game-coordinate grid lines (every `step` units = 500 m) to check the fit."""
    Ainv = cv2.invertAffineTransform(A)
    c = arty.GAME["maps"][mid]["coords"]
    out = img.copy()
    for k in np.arange(0, 163.84 + 1e-6, step):
        for horiz in (False, True):
            pts = []
            for s in np.linspace(0, 163.84, 400):
                gx, gy = (s, k) if horiz else (k, s)
                uv = ((gx - c["x0"]) / (c["x1"] - c["x0"]), (gy - c["y0"]) / (c["y1"] - c["y0"]))
                pts.append(Ainv @ np.array([uv[0], uv[1], 1.0]))
            pts = np.int32(pts)
            cv2.polylines(out, [pts], False, (0, 255, 255), 1, cv2.LINE_AA)
            p = pts[200]
            if 0 <= p[0] < out.shape[1] and 0 <= p[1] < out.shape[0]:
                cv2.putText(
                    out,
                    f"{'y' if horiz else 'x'}{k:g}",
                    (int(p[0]) + 3, int(p[1]) - 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
    cv2.imwrite(str(path), out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shot")
    ap.add_argument("--gun", help="pixel x,y of the gun / your position")
    ap.add_argument("--target", help="pixel x,y of the target")
    ap.add_argument("--map")
    ap.add_argument("--weapon", default="sph2", choices=list(arty.GAME["guns"]))
    ap.add_argument("--grid", action="store_true")
    a = ap.parse_args()
    img = cv2.imread(a.shot)
    if img is None:
        sys.exit(f"cannot read {a.shot}")
    ranked = best_map(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), a.map)
    mid, A, inl = ranked[0]
    print("match:", ", ".join(f"{arty.GAME['maps'][m]['name']}={n}" for m, _, n in ranked), file=sys.stderr)
    if A is None or inl < 15:
        sys.exit("could not line the screenshot up with a map; read the coordinates off it instead")
    mpp = np.hypot(*A[:, 0]) * arty.GAME["maps"][mid]["worldW"]
    print(
        f"map {arty.GAME['maps'][mid]['name']}, {inl} matching features, {mpp:.2f} m per screenshot pixel",
        file=sys.stderr,
    )
    if a.grid:
        out = Path(a.shot).with_suffix(".grid.png")
        draw_grid(out, img, A, mid)
        print("grid overlay:", out, file=sys.stderr)
    if a.gun and a.target:
        g = px_to_game(A, mid, [float(v) for v in a.gun.split(",")])
        t = px_to_game(A, mid, [float(v) for v in a.target.split(",")])
        print(f"gun x{g[0]:.2f}, y{g[1]:.2f}   target x{t[0]:.2f}, y{t[1]:.2f}")
        arty.show(arty.run(mid, g, t, a.weapon))


if __name__ == "__main__":
    main()
