#!/usr/bin/env python3
"""A page to use while playing: paste a map screenshot, draw an arrow from your gun to the target,
and read where to turn and what to set.

  .venv/bin/python web.py              # then open http://127.0.0.1:8765/ in your browser
  .venv/bin/python web.py --port 9000 --open

It runs on this computer only (it listens on 127.0.0.1) and uses nothing but the standard library's
http.server and the existing locate.py and arty.py. Screenshots are read in memory and never saved.

The page (web/index.html) talks to three addresses:
  GET  /api/info                 maps and guns
  POST /api/locate?map=<id>      body: the image file; finds the map and where the screenshot sits on it
  POST /api/solve                JSON {map, gun, target, weapon, A?}: gun and target are screenshot pixels
                                 when A (from /api/locate) is given, otherwise game coordinates
"""

import argparse
import json
import math
import struct
import sys
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

import arty
import locate

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "web" / "index.html"
MAX_UPLOAD = 40 * 1024 * 1024
MAX_SIDE = 8192  # pixels: wider than an 8K screen; a bigger picture is refused before it is decoded
POOL = ThreadPoolExecutor(max_workers=2)
MORTAR_MARK = 50  # the L81 sight labels its MIL column every 50 (550, 600, 650, 700)


def image_size(data):
    """(width, height) read from the file's own header, without decoding it. None when it is not a
    PNG, JPEG, WebP or BMP. A tiny file can claim a huge picture; this is checked before decoding."""
    if data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR" and len(data) >= 24:
        return struct.unpack(">II", data[16:24])
    if data[:2] == b"BM" and len(data) >= 26:
        w, h = struct.unpack("<ii", data[18:26])
        return abs(w), abs(h)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and len(data) >= 30:
        kind = data[12:16]
        if kind == b"VP8X":
            return 1 + int.from_bytes(data[24:27], "little"), 1 + int.from_bytes(data[27:30], "little")
        if kind == b"VP8L":
            bits = int.from_bytes(data[21:25], "little")
            return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
        if kind == b"VP8 ":
            w, h = struct.unpack("<HH", data[26:30])
            return w & 0x3FFF, h & 0x3FFF
    if data[:2] == b"\xff\xd8":
        i = 2
        while i + 9 <= len(data):
            if data[i] != 0xFF or data[i + 1] == 0xFF:
                i += 1
                continue
            m = data[i + 1]
            if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):  # a start-of-frame block holds the size
                h, w = struct.unpack(">HH", data[i + 5 : i + 9])
                return w, h
            if m in (0x00, 0x01, 0xD8) or 0xD0 <= m <= 0xD7:  # markers with no length after them
                i += 2
                continue
            i += 2 + int.from_bytes(data[i + 2 : i + 4], "big")
    return None


def find(img_bgr, want=None):
    """locate.locate(), but with both ways started at once, since SIFT almost never places a real
    in-game screenshot and the edge match takes a few seconds: SIFT's answer wins when it has one."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    sift_job = POOL.submit(locate.best_map, gray, want)
    edge_job = POOL.submit(locate.match_edges, gray, want)
    mid, A, inl = sift_job.result()[0]
    if A is not None and inl >= locate.MIN_INLIERS:
        mpp = float(np.hypot(*A[:, 0]) * arty.GAME["maps"][mid]["worldW"])
        return dict(ok=True, map=mid, A=A, method="sift", inliers=inl, m_per_px=mpp)
    e = edge_job.result()
    if e and e["ok"]:
        return dict(ok=True, method="edges", **{k: v for k, v in e.items() if k != "ok"})
    return dict(ok=False, map=e["map"] if e else mid, method="none", inliers=inl, edges=e)


def describe_fit(found):
    mp = arty.GAME["maps"][found["map"]]
    if found["method"] == "sift":
        how = f"{found['inliers']} matching features"
    else:
        how = f"edge directions, score {found['score']:.2f} (best elsewhere {found['next_best']:.2f})"
    return f"{mp['name']}, matched by {how}, {found['m_per_px']:.2f} m per screenshot pixel"


def mortar_marks(mils):
    """Where the L81's middle line goes on its MIL column, which is labelled every 50."""
    lo = math.floor(mils / MORTAR_MARK) * MORTAR_MARK
    frac = (mils - lo) / MORTAR_MARK
    if frac < 0.1:
        return f"on the {lo} mark"
    if frac > 0.9:
        return f"on the {lo + MORTAR_MARK} mark"
    words = [(0.25, "a quarter"), (1 / 3, "a third"), (0.5, "halfway"), (2 / 3, "two thirds"), (0.75, "three quarters")]
    share, word = min(words, key=lambda w: abs(w[0] - frac))
    way = "" if word == "halfway" else " of the way"
    return f"{word}{way} from {lo} to {lo + MORTAR_MARK}"


def solve(req):
    mid = arty.ALIASES.get(str(req["map"]).lower(), str(req["map"]).lower())
    if mid not in arty.GAME["maps"]:
        raise ValueError(f"unknown map {req['map']!r}")
    weapon = req.get("weapon", "sph2")
    if weapon not in arty.GAME["guns"]:
        raise ValueError(f"unknown gun {weapon!r}")
    if req.get("A") is not None:
        A = np.array(req["A"], float).reshape(2, 3)
        g, t = locate.px_to_game(A, mid, req["gun"]), locate.px_to_game(A, mid, req["target"])
    else:
        g, t = (tuple(float(v) for v in req[k]) for k in ("gun", "target"))
    out = arty.run(mid, g, t, weapon)
    out["gun_xy"] = [round(g[0], 2), round(g[1], 2)]
    out["target_xy"] = [round(t[0], 2), round(t[1], 2)]
    if weapon == "l81":
        for a in out["arcs"].values():
            a["sight_mark"] = mortar_marks(a["mils"])
    name = arty.GAME["maps"][mid]["name"].lower()
    out["command"] = f'python3 arty.py {name} "x{g[0]:.2f}, y{g[1]:.2f}" "x{t[0]:.2f}, y{t[1]:.2f}" --gun {weapon}'
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "wardogs-arty"

    def log_message(self, fmt, *args):  # one short line per request, no bodies
        sys.stderr.write("%s %s\n" % (self.command, self.path.split("?")[0]))

    def reply(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        """True when the request comes from this page on this machine. The address asked for must be
        this machine's own (so another site cannot point its own name here), and a browser must be
        sending from this page, not from some other site that happens to be open."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if self.headers.get("Host", "") not in hosts:
            return False
        origin = self.headers.get("Origin")
        if origin is not None and origin not in {f"http://{h}" for h in hosts}:
            return False
        return self.headers.get("Sec-Fetch-Site", "same-origin") in ("same-origin", "none")

    def do_GET(self):
        if not self.local():
            return self.reply(403, dict(error="this page only answers itself"))
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/info":
            maps = [dict(id=k, name=m["name"]) for k, m in arty.GAME["maps"].items()]
            guns = [dict(id=k, name=g["name"]) for k, g in arty.GAME["guns"].items()]
            return self.reply(200, dict(maps=maps, guns=guns))
        self.reply(404, dict(error="not found"))

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAX_UPLOAD:
            raise ValueError("send the screenshot as the request body (at most 40 MB)")
        return self.rfile.read(n)

    def do_POST(self):
        if not self.local():
            return self.reply(403, dict(ok=False, message="this page only answers itself"))
        url = urlparse(self.path)
        try:
            if url.path == "/api/locate":
                want = (parse_qs(url.query).get("map") or [None])[0] or None
                want = locate.map_ids(want)[0] if want else None  # an unknown map name is refused here
                unreadable = dict(ok=False, message="That is not an image this can read (PNG, JPEG, WebP or BMP).")
                data = self.body()
                size = image_size(data)
                if size is None:
                    return self.reply(400, unreadable)
                if max(size) > MAX_SIDE or min(size) < 1:
                    return self.reply(
                        400,
                        dict(
                            ok=False, message=f"That picture is {size[0]} by {size[1]}; the limit is {MAX_SIDE} a side."
                        ),
                    )
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is None or max(img.shape[:2]) > MAX_SIDE:
                    return self.reply(400, unreadable)
                found = find(img, want)
                h, w = img.shape[:2]
                if not found["ok"]:
                    return self.reply(
                        200,
                        dict(
                            ok=False,
                            width=w,
                            height=h,
                            message="Could not place this screenshot on "
                            + (arty.GAME["maps"][want]["name"] if want else "any map")
                            + ". Zoom the map out a little and try again, or type the two positions below.",
                        ),
                    )
                return self.reply(
                    200,
                    dict(
                        ok=True,
                        map=found["map"],
                        map_name=arty.GAME["maps"][found["map"]]["name"],
                        method=found["method"],
                        A=np.asarray(found["A"], float).tolist(),
                        m_per_px=found["m_per_px"],
                        detail=describe_fit(found),
                        width=w,
                        height=h,
                    ),
                )
            if url.path == "/api/solve":
                return self.reply(200, solve(json.loads(self.body())))
            self.reply(404, dict(error="not found"))
        except (ValueError, KeyError, TypeError, cv2.error) as e:
            self.reply(400, dict(ok=False, message=str(e)))


def serve(port=8765, host="127.0.0.1"):
    return ThreadingHTTPServer((host, port), Handler)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    a = ap.parse_args()
    httpd = serve(a.port)
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"War Dogs artillery: open {url}  (Ctrl+C stops it)", flush=True)
    if a.open:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
