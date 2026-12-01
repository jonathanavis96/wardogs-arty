#!/usr/bin/env python3
"""War Dogs artillery solver: gun position + target position -> azimuth and sight mils.

A port of the solver in https://wardogs.zone/calculators/artillery (its client
bundle: gun ballistics, map extents, terrain heightmaps). See README.md.

Usage:
  arty.py MAP GUN_X GUN_Y TARGET_X TARGET_Y [--gun sph2|l81]
  arty.py bakurani "x83.64, y72.85" "x85.10, y70.02"
Coordinates are the game's map coordinates (the X/Y the tactical map shows,
0..163.84, one unit = 100 m, Y grows northwards).
"""

import argparse
import functools
import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
GAME = json.loads((ROOT / "data/game.json").read_text())
MUZZLE_M = 2.0
ALIASES = {"bakurani": "kavkazi", "ozeti": "europe", "zestafona": "northamerica", "sabatulo": "russia"}


# ---------- ballistics (same integrator as the site) ----------
def curve_at(curve, v):
    if not curve:
        return 1.0
    if v <= curve[0][0]:
        return curve[0][1]
    if v >= curve[-1][0]:
        return curve[-1][1]
    for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
        if x0 <= v <= x1:
            return y0 + (y1 - y0) * (v - x0) / (x1 - x0) if x1 > x0 else y0
    return curve[-1][1]


def model_of(gun):
    return dict(
        velocity=gun["launchSpeed"],
        gravity=GAME["gravity"],
        k=gun["dragK"],
        curve=gun.get("dragCurve"),
        dt=gun.get("stepS", 0.01),
    )


def fly(model, ang, stop=None):
    """Yield (x, y, t) per integrator step until the shell is spent. stop(x,y) ends early."""
    g, k, curve, dt = model["gravity"], model["k"], model["curve"], model["dt"]
    x = y = 0.0
    vx, vy = model["velocity"] * math.cos(ang), model["velocity"] * math.sin(ang)
    n = 0
    t = 0.0
    while t < 240 and y > -1000 and vx > 0:
        s = math.hypot(vx, vy)
        d = k * curve_at(curve, s) * s
        x += vx * dt
        y += vy * dt
        vx -= d * vx * dt
        vy -= (d * vy + g) * dt
        n += 1
        t = n * dt
        yield x, y, t, vx, vy


def sight_deg(sight, mil):
    return (mil + sight["milOffset"]) * sight["degPerMil"]


def sight_mils(sight, deg):
    return deg / sight["degPerMil"] - sight["milOffset"]


@functools.lru_cache(maxsize=None)
def arc_table(gun_id):
    cache = ROOT / f"data/cache/{gun_id}.json"
    gun = GAME["guns"][gun_id]
    model = model_of(gun)
    if cache.exists():
        raw = json.loads(cache.read_text())
        return model, [
            (a, np.array(xs, np.float32), np.array(ys, np.float32), np.array(ts, np.float32)) for a, xs, ys, ts in raw
        ]
    s = gun["sight"]
    lo, hi = sight_deg(s, s["minMil"]), sight_deg(s, s["maxMil"])
    angles = []
    a = lo
    while a <= hi + 1e-9:
        angles.append(a)
        a += 0.5
    if abs(angles[-1] - hi) > 1e-9:
        angles.append(hi)
    shots = []
    stride = max(1, round(0.1 / model["dt"]))
    for deg in angles:
        ang = math.radians(deg)
        xs, ys, ts = [0.0], [0.0], [0.0]
        n = 0
        last = None
        for x, y, t, _, _ in fly(model, ang):
            n += 1
            last = (x, y, t)
            if n % stride == 0:
                xs.append(x)
                ys.append(y)
                ts.append(t)
        if n % stride != 0 and last:
            xs.append(last[0])
            ys.append(last[1])
            ts.append(last[2])
        shots.append((ang, np.array(xs, np.float32), np.array(ys, np.float32), np.array(ts, np.float32)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps([[a, xs.tolist(), ys.tolist(), ts.tolist()] for a, xs, ys, ts in shots]))
    return model, shots


def interp_shot(shot, dist):
    _, xs, ys, ts = shot
    if len(xs) < 2 or dist < 0 or dist > xs[-1]:
        return None
    i = int(np.searchsorted(xs, dist, side="right")) - 1
    i = min(max(i, 0), len(xs) - 2)
    span = float(xs[i + 1] - xs[i])
    f = (dist - float(xs[i])) / span if span > 0 else 0.0
    return float(ys[i] + f * (ys[i + 1] - ys[i])), float(ts[i] + f * (ts[i + 1] - ts[i]))


def fly_to_x(model, ang, dist):
    px, py, pt = 0.0, 0.0, 0.0
    pvy = model["velocity"] * math.sin(ang)
    pvx = model["velocity"] * math.cos(ang)
    for x, y, t, vx, vy in fly(model, ang):
        if x >= dist:
            f = (dist - px) / (x - px) if pvx > 0 else 0.0
            return py + pvy * model["dt"] * f, pt + model["dt"] * f
        px, py, pt, pvx, pvy = x, y, t, vx, vy
    return None


def solve(model, shots, dist, rise):
    """Low and high arc angles (radians) that land at horizontal dist with height rise."""

    def probe(ang, shot=None):
        r = interp_shot(shot, dist) if shot is not None else fly_to_x(model, ang, dist)
        if r is None:
            return dict(a=ang, above=False, y=0.0, t=0.0, short=True)
        return dict(a=ang, above=r[0] > rise, y=r[0], t=r[1], short=False)

    def refine(p, q):
        s, i = p, q
        best = q if p["short"] else p
        err = abs(best["y"] - rise)
        for _ in range(12):
            if err < 0.05:
                break
            e, t = s["y"] - rise, i["y"] - rise
            span = i["a"] - s["a"]
            if s["short"] or i["short"] or e == t:
                n = s["a"] + span / 2
            else:
                n = s["a"] + e / (e - t) * span
            m = 0.02 * span
            n = min(max(n, s["a"] + m), i["a"] - m)
            d = probe(n)
            if not d["short"]:
                de = abs(d["y"] - rise)
                if de < err:
                    best, err = d, de
            if d["above"] == s["above"]:
                s = d
            else:
                i = d
        return best["a"], best["t"]

    low = high = None
    prev = None
    for shot in shots:
        cur = probe(shot[0], shot)
        if prev is not None and prev["above"] != cur["above"]:
            a, t = refine(prev, cur)
            if prev["above"]:
                high = (a, t)
            else:
                low = (a, t)
        prev = cur
    return low, high


def range_band(shots, rise=0.0):
    lo, hi = math.inf, 0.0
    for _, xs, ys, _ in shots:
        for j in range(1, len(xs)):
            a, b = ys[j - 1] - rise, ys[j] - rise
            if a >= 0 and b <= 0:
                f = 0 if a == b else a / (a - b)
                x = float(xs[j - 1] + f * (xs[j] - xs[j - 1]))
                if x >= 0:
                    hi, lo = max(hi, x), min(lo, x)
                break
    return (lo if math.isfinite(lo) else 0.0), hi


def hud_range(hud, mils, plane_drop):
    """What the sight's RNG column should read once these mils are set (Bakurani only)."""
    ang = math.radians((mils + hud["milOffset"]) * hud["degPerMil"])
    m = dict(velocity=hud["velocity"], gravity=hud["gravity"], k=hud["k"], curve=None, dt=hud["stepS"])
    floor = -hud["heightScale"] * plane_drop
    px = py = 0.0
    for x, y, t, _, _ in fly(m, ang):
        if py >= floor and y < floor:
            return px + (x - px) * (py - floor) / (py - y)
        px, py = x, y
    return None


# ---------- map ----------
class Terrain:
    def __init__(self, mp):
        t = mp["terrain"]
        rgb = np.asarray(Image.open(ROOT / "data/height" / f"{mp['id']}.webp").convert("RGB"))
        self.cells = (rgb[..., 0].astype(np.uint16) << 8) | rgb[..., 1]
        self.size, self.minM, self.stepM = t["size"], t["minM"], t["stepM"]

    def cell(self, i, j):
        if i < 0 or j < 0 or i >= self.size or j >= self.size:
            return None
        c = int(self.cells[j, i])
        return None if c == 0 else self.minM + (c - 1) * self.stepM

    def at(self, u, v):
        x, y = u * self.size - 0.5, v * self.size - 0.5
        i, j = math.floor(x), math.floor(y)
        fx, fy = x - i, y - j
        a, b, c, d = self.cell(i, j), self.cell(i + 1, j), self.cell(i, j + 1), self.cell(i + 1, j + 1)
        vals = [h for h in (a, b, c, d) if h is not None]
        if not vals:
            return None
        if len(vals) < 4:
            return sum(vals) / len(vals)
        return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


@functools.lru_cache(maxsize=None)
def terrain_of(mid):
    """One Terrain per map, kept: web.py solves many times a minute."""
    return Terrain(GAME["maps"][mid])


def game_to_uv(mp, gx, gy):
    c = mp["coords"]
    return (gx - c["x0"]) / (c["x1"] - c["x0"]), (gy - c["y0"]) / (c["y1"] - c["y0"])


def parse_xy(text):
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    if len(nums) < 2:
        raise SystemExit(f"cannot read a coordinate pair from {text!r}")
    return float(nums[0]), float(nums[1])


def blocked(model, ang, terrain, g_uv, t_uv, dist, gun_h, mp):
    """True if the arc hits terrain before reaching the target (same check as the site)."""
    d = mp["worldW"] / terrain.size
    lo, hi = 2 * d, dist - 3 * d
    if hi <= lo:
        return False
    base = gun_h + MUZZLE_M
    pts = list(fly(model, ang))
    xs = np.array([p[0] for p in pts])
    ys = np.array([p[1] for p in pts])
    s = lo
    while s <= hi:
        y = np.interp(s, xs, ys)
        f = s / dist
        h = terrain.at(g_uv[0] + (t_uv[0] - g_uv[0]) * f, g_uv[1] + (t_uv[1] - g_uv[1]) * f)
        if h is not None and y <= h - base:
            return True
        s += d
    return False


def compass(az):
    pts = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return pts[int((az + 11.25) // 22.5) % 16]


def run(map_name, gun_xy, tgt_xy, gun_id="sph2"):
    mid = ALIASES.get(map_name.lower(), map_name.lower())
    if mid not in GAME["maps"]:
        raise SystemExit(f"unknown map {map_name!r}; maps: " + ", ".join(m["name"] for m in GAME["maps"].values()))
    mp, gun = GAME["maps"][mid], GAME["guns"][gun_id]
    g_uv, t_uv = game_to_uv(mp, *gun_xy), game_to_uv(mp, *tgt_xy)
    dx, dy = (t_uv[0] - g_uv[0]) * mp["worldW"], (t_uv[1] - g_uv[1]) * mp["worldH"]
    dist = math.hypot(dx, dy)
    az = (math.degrees(math.atan2(dx, -dy)) - mp["north"] + 360) % 360 if dist else 0.0
    terrain = terrain_of(mid)
    gh, th = terrain.at(*g_uv), terrain.at(*t_uv)
    rise = (th - gh) if gh is not None and th is not None else 0.0
    model, shots = arc_table(gun_id)
    low, high = solve(model, shots, dist, rise) if dist > 0 else (None, None)
    out = dict(
        map=mp["name"],
        gun=gun["name"],
        distance_m=round(dist),
        azimuth_deg=round(az, 1),
        compass=compass(az),
        gun_alt_m=gh and round(gh),
        target_alt_m=th and round(th),
        rise_m=round(rise),
        arcs={},
    )
    for name, arc in (("low", low), ("high", high)):
        if not arc:
            continue
        mils = round(sight_mils(gun["sight"], math.degrees(arc[0])) * 10) / 10
        a = dict(
            mils=mils,
            elevation_deg=round(math.degrees(arc[0]), 2),
            flight_s=round(arc[1], 1),
            hits_terrain=blocked(model, arc[0], terrain, g_uv, t_uv, dist, gh or 0.0, mp),
        )
        if gun.get("hud") and mp.get("hudPlaneM") is not None and gh is not None:
            r = hud_range(gun["hud"], mils, gh - mp["hudPlaneM"])
            a["hud_rng_m"] = r and round(r)
        out["arcs"][name] = a
    if not out["arcs"]:
        lo, hi = range_band(shots, rise)
        out["out_of_range"] = "too close (dead zone)" if dist < lo else "too far"
        out["range_band_m"] = [round(lo), round(hi)]
    return out


def show(o):
    print(f"{o['map']} · {o['gun']}")
    print(f"  AIM {o['azimuth_deg']}°  ({o['compass']})   distance {o['distance_m']} m   rise {o['rise_m']:+d} m")
    if "out_of_range" in o:
        print(f"  OUT OF RANGE: {o['out_of_range']} (reach {o['range_band_m'][0]}–{o['range_band_m'][1]} m)")
    for name, a in o["arcs"].items():
        extra = f"  sight RNG should read ~{a['hud_rng_m']} m" if a.get("hud_rng_m") else ""
        warn = "  ⚠ hits terrain on the way" if a["hits_terrain"] else ""
        print(f"  {name.upper():4} arc: {a['mils']} mils  ({a['elevation_deg']}°, {a['flight_s']} s){extra}{warn}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("map")
    ap.add_argument("coords", nargs="+", help="gun then target: 'x83.64, y72.85' 'x85, y70' or four numbers")
    ap.add_argument("--gun", default="sph2", choices=list(GAME["guns"]))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if len(a.coords) == 4:
        gxy, txy = (float(a.coords[0]), float(a.coords[1])), (float(a.coords[2]), float(a.coords[3]))
    elif len(a.coords) == 2:
        gxy, txy = parse_xy(a.coords[0]), parse_xy(a.coords[1])
    else:
        ap.error("give the gun and the target: two 'x.., y..' pairs or four numbers")
    res = run(a.map, gxy, txy, a.gun)
    print(json.dumps(res, indent=1)) if a.json else show(res)
