#!/usr/bin/env python3
"""Turn pixel positions on a War Dogs map screenshot into game coordinates, then solve.

The screenshot is matched against the real map images, so it can be any zoom or crop of
the tactical map. Two ways, tried in this order:

1. SIFT + RANSAC (`best_map`): exact, and copes with rotation, but only when the screenshot
   looks like the site's map image (a crop of it, say).
2. Edge directions (`match_edges`): the game draws its map as a grey satellite image, not the
   site's painted one, and SIFT finds almost nothing in common (5 matches on a real screenshot).
   The roads and buildings still line up, so this compares where the edges run, at every zoom,
   on all four maps: a coarse pass at low resolution, then the best places again at full
   resolution, then a fine fit. North must be up, as it is on the in-game map.

Pick the gun and target pixels by looking at it, or use web.py and draw the arrow.

  .venv/bin/python locate.py shot.png --gun 812,440 --target 1033,290 [--map bakurani] [--weapon l81]
  .venv/bin/python locate.py shot.png --grid      # writes shot.grid.png with game-coordinate lines drawn on
"""

import argparse
import functools
import sys
from pathlib import Path

import cv2
import numpy as np

import arty

ROOT = Path(__file__).resolve().parent
WORK = 2048  # map images are matched at this size (5120 source)
FULL = 5120  # the map images' own size: the edge match's fine fit runs on it
MIN_INLIERS = 15  # SIFT: fewer matching features than this is no match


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


def map_ids(want=None):
    """The maps to try: all four, or the one named (by its name or its id). A name that is not one of
    the game's maps is refused here, because the id goes into a file path."""
    if not want:
        return list(arty.GAME["maps"])
    mid = arty.ALIASES.get(str(want).lower(), str(want).lower())
    if mid not in arty.GAME["maps"]:
        raise ValueError(f"unknown map {want!r}")
    return [mid]


def best_map(shot_gray, want=None):
    ids = map_ids(want)
    results = [(mid, *register(shot_gray, mid)) for mid in ids]
    results.sort(key=lambda r: -r[2])
    return results


def px_to_game(A, mid, px):
    u, v = A @ np.array([px[0], px[1], 1.0])
    c = arty.GAME["maps"][mid]["coords"]
    return c["x0"] + u * (c["x1"] - c["x0"]), c["y0"] + v * (c["y1"] - c["y0"])


# ---------- edge directions (for real in-game screenshots) ----------
EDGE_LEVELS = (640, 1280, 2560)  # coarse pass: the map at 25.6, 12.8 and 6.4 m per pixel
EDGE_MIN_SIDE = 32  # the coarse template's shorter side, in pixels, at least
EDGE_SCALES = (0.35, 25.0, 1.08)  # screenshot metres per pixel tried: from, to, step factor
EDGE_KEEP = 120  # coarse places checked again at full resolution
# When a placement is trusted. Measured on 27 real frames and 13 game pictures with no map in them: a wrong
# place can score as high as 0.28, so the score says little; what tells them apart is the lead over the best
# place elsewhere (over 150 m away, or on another map). Right places led by 0.08 to 0.51, which was 42% to 85%
# of their score; pictures with no map led by 0.055 at most, 21% of their score at most.
EDGE_MIN_SCORE = 0.15  # the best place's score must reach this
EDGE_MIN_LEAD = 0.07  # and beat the best place elsewhere by this much
EDGE_MIN_LEAD_SHARE = 0.3  # and by this share of its own score
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def edge_features(gray):
    """Where the edges run, not how bright they are: the gradient's direction, doubled so a road
    that is lighter than its verge on one map and darker on the other still counts, and weighted
    by its strength. Two float channels, |g|·cos 2θ and |g|·sin 2θ, after local contrast levelling."""
    g = _CLAHE.apply(gray).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    inv = 1 / (cv2.magnitude(gx, gy) + 1e-3)
    return cv2.merge([(gx * gx - gy * gy) * inv, 2 * gx * gy * inv])


@functools.lru_cache(maxsize=16)
def _map_gray(mid, n=FULL):
    if n != FULL:
        return cv2.resize(_map_gray(mid), (n, n), interpolation=cv2.INTER_AREA)
    return cv2.imread(str(ROOT / "data/maps" / f"{mid}.webp"), cv2.IMREAD_GRAYSCALE)


@functools.lru_cache(maxsize=12)
def _map_edges(mid, n):
    return edge_features(_map_gray(mid, n))


def _fine_level(shot_shape, s, limit=512):
    """The sharpest map level at which the screenshot, scaled to it, is at most `limit` pixels across."""
    for n in (FULL, 2560, 1280, 640):
        if max(shot_shape) * s / (16384 / n) <= limit:
            return n
    return 640


def _peaks(r, k, rad):
    r = r.copy()
    out = []
    for _ in range(k):
        _, mx, _, loc = cv2.minMaxLoc(r)
        if mx <= 0:
            break
        out.append((mx, loc))
        x, y = loc
        r[max(0, y - rad) : y + rad + 1, max(0, x - rad) : x + rad + 1] = -1
    return out


def _resized(shot, f):
    return cv2.resize(shot, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)


def _fit_window(shot, mid, s, X, Y, slack, n):
    """Score the screenshot at s metres per pixel with its top-left corner near (X, Y) metres, on the
    map at n pixels across, searching `slack` pixels each way. Returns (score, X, Y), sub-pixel."""
    m = arty.GAME["maps"][mid]["worldW"] / n
    t = edge_features(_resized(shot, s / m))
    th, tw = t.shape[:2]
    big = _map_gray(mid, n)
    x0, y0 = max(0, int(X / m) - slack), max(0, int(Y / m) - slack)
    win = big[y0 : y0 + th + 2 * slack, x0 : x0 + tw + 2 * slack]
    if win.shape[0] <= th or win.shape[1] <= tw:
        return -1.0, X, Y
    r = cv2.matchTemplate(edge_features(win), t, cv2.TM_CCOEFF_NORMED)
    r[~np.isfinite(r)] = -1
    _, mx, _, (px, py) = cv2.minMaxLoc(r)

    def vertex(a, b, c):  # the top of a parabola through three neighbours
        d = a - 2 * b + c
        return 0.0 if d >= 0 else max(-0.5, min(0.5, 0.5 * (a - c) / d))

    dx = vertex(r[py, px - 1], mx, r[py, px + 1]) if 0 < px < r.shape[1] - 1 else 0.0
    dy = vertex(r[py - 1, px], mx, r[py + 1, px]) if 0 < py < r.shape[0] - 1 else 0.0
    return float(mx), (x0 + px + dx) * m, (y0 + py + dy) * m


def match_edges(shot_gray, want=None):
    """Place a screenshot by its edge directions. Returns a dict with the map, the 2x3 affine from
    screenshot pixels to map fractions (u, v), the screenshot's metres per pixel, the score and the
    best score elsewhere, and whether it is trusted; or None when nothing came close."""
    ids = map_ids(want)
    h, w = shot_gray.shape
    cands = []
    s, s_hi, step = EDGE_SCALES
    while s <= s_hi:
        for n in EDGE_LEVELS:  # the coarsest map level that still leaves the template big enough
            m = 16384 / n
            if min(w, h) * s / m >= EDGE_MIN_SIDE or n == EDGE_LEVELS[-1]:
                break
        t = edge_features(_resized(shot_gray, s / m))
        th, tw = t.shape[:2]
        for mid in ids:
            a, b, c, d = arty.GAME["maps"][mid]["playable"]
            x0, y0 = max(0, int(a * n) - tw // 2), max(0, int(b * n) - th // 2)
            x1, y1 = min(n, int(c * n) + tw // 2), min(n, int(d * n) + th // 2)
            if x1 - x0 <= tw or y1 - y0 <= th:
                continue
            r = cv2.matchTemplate(_map_edges(mid, n)[y0:y1, x0:x1], t, cv2.TM_CCOEFF_NORMED)
            r[~np.isfinite(r)] = -1
            for sc, (x, y) in _peaks(r, 4, max(3, tw // 4)):
                cands.append((sc, mid, s, (x + x0) * m, (y + y0) * m))  # top-left corner in metres
        s *= step
    if not cands:
        return None
    cands.sort(key=lambda c: -c[0])
    fine = []
    for _, mid, s, X, Y in cands[:EDGE_KEEP]:
        best = (-1.0,)
        n = _fine_level(shot_gray.shape, s)
        slack = 24 + int(0.04 * max(w, h) * s / (16384 / n))
        for ds in (0.94, 0.97, 1.0, 1.03, 1.06):
            sc, x, y = _fit_window(shot_gray, mid, s * ds, X, Y, slack, n)
            if sc > best[0]:
                best = (sc, mid, s * ds, x, y)
        fine.append(best)
    fine.sort(key=lambda c: -c[0])
    sc, mid, s, X, Y = fine[0]
    # the fine fit, on a sharper level: half-percent zoom steps, then the top of the curve through the best three
    n = _fine_level(shot_gray.shape, s, 1400)
    slack = 4 + 2 * n // _fine_level(shot_gray.shape, s)  # a pixel or two of the level it was found on
    tries = [(k, *_fit_window(shot_gray, mid, s * (1 + 0.005 * k), X, Y, slack, n)) for k in range(-6, 7)]
    i = max(range(len(tries)), key=lambda j: tries[j][1])
    k, sc, X, Y = tries[i]
    if 0 < i < len(tries) - 1:
        a, b, c = tries[i - 1][1], sc, tries[i + 1][1]
        dd = a - 2 * b + c
        k += 0.0 if dd >= 0 else max(-0.5, min(0.5, 0.5 * (a - c) / dd))
    s *= 1 + 0.005 * k
    lead_to = max((c[0] for c in fine[1:] if c[1] != mid or np.hypot(c[3] - X, c[4] - Y) > 150), default=0.0)
    # the screenshot's top-left corner is at (X, Y) metres and its pixel centres sit half a pixel in
    W_m, H_m = arty.GAME["maps"][mid]["worldW"], arty.GAME["maps"][mid]["worldH"]
    A = np.array([[s / W_m, 0.0, (X + 0.5 * s) / W_m], [0.0, s / H_m, (Y + 0.5 * s) / H_m]])
    return dict(
        map=mid,
        A=A,
        m_per_px=s,
        score=sc,
        next_best=lead_to,
        ok=sc >= EDGE_MIN_SCORE and sc - lead_to >= max(EDGE_MIN_LEAD, EDGE_MIN_LEAD_SHARE * sc),
    )


# ---------- the map panel inside a full-screen screenshot ----------
def _line_runs(mask, min_len):
    """Long vertical lines in a mask: [(x, y0, y1)], one for each group of neighbouring columns whose
    longest unbroken run is at least min_len."""
    h, w = mask.shape
    run, best, end = np.zeros(w, np.int32), np.zeros(w, np.int32), np.zeros(w, np.int32)
    for y in range(h):
        run = (run + 1) * mask[y]
        up = run > best
        best[up], end[up] = run[up], y + 1
    out, x = [], 0
    while x < w:
        if best[x] < min_len:
            x += 1
            continue
        x1 = x
        while x1 + 1 < w and best[x1 + 1] >= min_len:
            x1 += 1
        k = x + int(np.argmax(best[x : x1 + 1]))
        out.append((0.5 * (x + x1), int(end[k] - best[k]), int(end[k])))
        x = x1 + 1
    return out


def find_panel(gray):
    """The game draws its map as a square panel with a thin light border, in the middle of the screen
    with the world still showing round it. Returns the inside of that panel as (x0, y0, x1, y1) in
    pixels, or None when the picture has no such square (a screenshot already cut down to the map)."""
    h, w = gray.shape
    if min(h, w) < 300:
        return None
    g = gray.astype(np.int16)
    d = max(2, round(h / 480))  # the border is about a 500th of the screen's height thick

    def ridge(a):  # a pixel lighter than the ones d to its left and to its right, joined over small gaps
        r = np.zeros(a.shape, np.uint8)
        r[:, d:-d] = (a[:, d:-d] - np.maximum(a[:, : -2 * d], a[:, 2 * d :])) > 10
        return cv2.morphologyEx(r, cv2.MORPH_CLOSE, np.ones((max(2 * d + 3, round(0.015 * h)), 1), np.uint8)).astype(
            bool
        )

    shortest = int(0.25 * min(h, w))
    upright, level = _line_runs(ridge(g), shortest), _line_runs(ridge(g.T), shortest)
    best = None
    for i, (xl, a0, a1) in enumerate(upright):
        for xr, b0, b1 in upright[i + 1 :]:
            side = xr - xl
            if side < shortest:
                continue
            across = [y for y, x0, x1 in level if min(x1, xr) - max(x0, xl) >= 0.8 * side]
            for j, yt in enumerate(across):
                for yb in across[j + 1 :]:
                    if abs((yb - yt) - side) > 0.04 * side + 6:
                        continue
                    # each upright must run most of the way from the top line to the bottom one
                    if min(a1, yb) - max(a0, yt) < 0.8 * side or min(b1, yb) - max(b0, yt) < 0.8 * side:
                        continue
                    if best is None or side > best[2] - best[0]:
                        best = (xl, yt, xr, yb)
    if best is None:
        return None
    x0, y0, x1, y1 = best
    return int(np.ceil(x0 + d + 1)), int(np.ceil(y0 + d + 1)), int(x1 - d - 1), int(y1 - d - 1)


def locate(img_bgr, want=None, log=None, place=None):
    """Place a screenshot. A full-screen screenshot is cut down to the game's map panel first; if that
    cannot be placed, or there is no panel, the whole picture is tried. Returns a dict with the map,
    the affine A (screenshot pixels to map fractions), the method, how sure it is, the metres per
    screenshot pixel and the panel if one was used; `ok` is False when nothing placed it.
    `place` does the placing of one grey picture (web.py passes one that runs both ways at once)."""
    place = place or place_one
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    panel = find_panel(gray)
    if panel:
        x0, y0, x1, y1 = panel
        if log:
            log(f"map panel: {x1 - x0} x {y1 - y0} pixels at {x0},{y0}")
        got = place(gray[y0:y1, x0:x1], want, log)
        if got["ok"]:
            A = got["A"].copy()
            A[:, 2] -= A[:, :2] @ np.array([x0, y0], float)  # back to the whole screenshot's pixels
            return dict(got, A=A, panel=[x0, y0, x1, y1])
        if log:
            log("the panel alone could not be placed; trying the whole picture")
    return place(gray, want, log)


def sift_result(ranked, log=None):
    """best_map()'s answer as a placement, or None when SIFT did not place the picture."""
    mid, A, inl = ranked[0]
    if log:
        log("match: " + ", ".join(f"{arty.GAME['maps'][m]['name']}={n}" for m, _, n in ranked))
    if A is None or inl < MIN_INLIERS:
        return None
    mpp = float(np.hypot(*A[:, 0]) * arty.GAME["maps"][mid]["worldW"])
    # features that all land on one spot of the map give a fit with no size at all: not a placement
    if not EDGE_SCALES[0] * 0.5 <= mpp <= EDGE_SCALES[1] * 2:
        if log:
            log(f"that fit is {mpp:.3g} m per pixel, which no screenshot is; ignoring it")
        return None
    return dict(ok=True, map=mid, A=A, method="sift", inliers=inl, m_per_px=mpp)


def edge_result(e, ranked, log=None):
    """match_edges()'s answer as a placement, or the not-placed answer."""
    if log and e:
        log(
            f"edge match: {arty.GAME['maps'][e['map']]['name']}, score {e['score']:.2f} "
            f"(best elsewhere {e['next_best']:.2f}), {e['m_per_px']:.3f} m per screenshot pixel"
        )
    if e and e["ok"]:
        return dict(ok=True, method="edges", **{k: v for k, v in e.items() if k != "ok"})
    return dict(ok=False, map=e["map"] if e else ranked[0][0], method="none", inliers=ranked[0][2], edges=e)


def place_one(gray, want=None, log=None):
    """Both ways in turn: SIFT, then edge directions if SIFT found no match."""
    ranked = best_map(gray, want)
    return sift_result(ranked, log) or edge_result(match_edges(gray, want), ranked, log)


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
    found = locate(img, a.map, log=lambda line: print(line, file=sys.stderr))
    if not found["ok"]:
        sys.exit("could not line the screenshot up with a map; read the coordinates off it instead")
    mid, A, mpp = found["map"], found["A"], found["m_per_px"]
    how = f"{found['inliers']} matching features" if found["method"] == "sift" else "matching edge directions"
    print(f"map {arty.GAME['maps'][mid]['name']}, {how}, {mpp:.2f} m per screenshot pixel", file=sys.stderr)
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
