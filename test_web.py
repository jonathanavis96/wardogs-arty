"""The way in from a screenshot: the edge-direction locator and web.py's three addresses.

.venv/bin/python -m pytest -q
"""

import json
import threading
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

import arty
import locate
import web
from test_locate import synthetic_shot, truth_of

ZOOMED = ("russia", 0.50, 0.48, 0.03, 900)  # about 0.9 m per pixel, zoomed in like a real tactical map


@pytest.fixture(scope="module")
def server():
    httpd = web.serve(port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def post(url, data, ctype):
    req = urllib.request.Request(url, data=data, headers={"Content-Type": ctype}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def as_game_looks(shot):
    """Closer to how the game draws its map: grey, darker, softer, with a green range tint over half."""
    g = cv2.cvtColor(cv2.cvtColor(shot, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    g = cv2.GaussianBlur(cv2.convertScaleAbs(g, alpha=0.6, beta=20), (0, 0), 1.2)
    tint = g.copy()
    tint[:, : g.shape[1] // 2] = (0.6 * tint[:, : g.shape[1] // 2] + 0.4 * np.array([60, 140, 70])).astype(np.uint8)
    return tint


def test_edges_place_a_zoomed_screenshot():
    shot, origin, sc, S = synthetic_shot(*ZOOMED)
    e = locate.match_edges(cv2.cvtColor(as_game_looks(shot), cv2.COLOR_BGR2GRAY))
    assert e["ok"] and e["map"] == "russia"
    for px in [(200, 150), (700, 420)]:
        got, truth = locate.px_to_game(e["A"], "russia", px), truth_of("russia", origin, sc, S, px)
        assert 100 * np.hypot(got[0] - truth[0], got[1] - truth[1]) < 6  # metres


def test_edges_refuse_noise():
    noise = cv2.GaussianBlur((np.random.default_rng(3).random((700, 900)) * 255).astype(np.uint8), (0, 0), 2)
    assert not locate.match_edges(noise)["ok"]


def test_mortar_marks():
    assert web.mortar_marks(601.8) == "on the 600 mark"
    assert web.mortar_marks(648.0) == "on the 650 mark"
    assert web.mortar_marks(616.0) == "a third of the way from 600 to 650"
    assert web.mortar_marks(625.0) == "halfway from 600 to 650"


def test_info(server):
    with urllib.request.urlopen(server + "/api/info") as r:
        info = json.loads(r.read())
    assert {m["name"] for m in info["maps"]} == {"Bakurani", "Ozeti", "Zestafona", "Sabatulo"}
    assert {g["id"] for g in info["guns"]} == set(arty.GAME["guns"])
    with urllib.request.urlopen(server + "/") as r:
        assert b"Paste a map screenshot" in r.read()


def test_paste_then_arrow(server):
    shot, origin, sc, S = synthetic_shot(*ZOOMED)
    png = cv2.imencode(".png", as_game_looks(shot))[1].tobytes()
    code, found = post(server + "/api/locate", png, "image/png")
    assert code == 200 and found["ok"] and found["map"] == "russia" and found["method"] in ("sift", "edges")
    gun_px, tgt_px = (450, 400), (520, 120)
    code, res = post(
        server + "/api/solve",
        json.dumps(dict(map=found["map"], A=found["A"], gun=gun_px, target=tgt_px, weapon="l81")).encode(),
        "application/json",
    )
    assert code == 200
    want = arty.run(
        "russia", truth_of("russia", origin, sc, S, gun_px), truth_of("russia", origin, sc, S, tgt_px), "l81"
    )
    assert abs(res["azimuth_deg"] - want["azimuth_deg"]) < 1.0
    assert abs(res["distance_m"] - want["distance_m"]) < 8
    assert abs(res["arcs"]["high"]["mils"] - want["arcs"]["high"]["mils"]) < 10
    assert res["arcs"]["high"]["sight_mark"]


def test_typed_positions_match_the_command_line(server):
    body = json.dumps(dict(map="bakurani", gun=[83.64, 72.85], target=[85.10, 80.02], weapon="sph2")).encode()
    code, res = post(server + "/api/solve", body, "application/json")
    want = arty.run("bakurani", (83.64, 72.85), (85.10, 80.02), "sph2")
    assert code == 200 and res["arcs"] == want["arcs"] and res["azimuth_deg"] == want["azimuth_deg"]


def test_not_an_image(server):
    code, res = post(server + "/api/locate", b"hello", "text/plain")
    assert code == 400 and not res["ok"]
