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


def post(url, data, ctype, **headers):
    req = urllib.request.Request(url, data=data, headers={"Content-Type": ctype, **headers}, method="POST")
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


def full_screen(panel, w=1600, h=900):
    """A whole game screen: a busy, coloured world with crates and a pole in it, and the map as a
    square panel with the game's thin light border and soft shadow in the middle. Returns it and the panel's corner."""
    rng = np.random.default_rng(7)
    world = cv2.GaussianBlur((rng.random((h, w, 3)) * 255).astype(np.uint8), (0, 0), 6)
    world = cv2.convertScaleAbs(world, alpha=2.2, beta=-110)
    cv2.rectangle(world, (60, 480), (520, 860), (150, 90, 40), -1)  # a crate, with straight sides of its own
    cv2.rectangle(world, (1250, 300), (1560, 700), (60, 120, 70), -1)
    cv2.line(world, (1180, 0), (1180, h), (225, 225, 225), 3)  # a light pole, top to bottom
    side = panel.shape[0]
    x0, y0 = (w - side) // 2, (h - side) // 2
    around = world[y0 - 14 : y0 + side + 14, x0 - 14 : x0 + side + 14]
    around[:] = (around * 0.4).astype(np.uint8)  # the soft shadow the game puts round the panel
    cv2.rectangle(world, (x0 - 2, y0 - 2), (x0 + side + 1, y0 + side + 1), (150, 150, 150), 2)
    world[y0 : y0 + side, x0 : x0 + side] = panel
    return world, (x0, y0)


def test_a_full_screen_screenshot_is_cut_down_to_its_map_panel():
    shot, origin, sc, S = synthetic_shot(*ZOOMED)
    panel = as_game_looks(shot)[:540, :540]
    screen, (x0, y0) = full_screen(panel)
    found = locate.find_panel(cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY))
    assert found is not None
    assert max(abs(found[0] - x0), abs(found[1] - y0), abs(found[2] - x0 - 540), abs(found[3] - y0 - 540)) <= 4
    got = locate.locate(screen)
    assert got["ok"] and got["map"] == "russia" and got["panel"] == list(found)
    for px in [(150, 120), (430, 400)]:  # in the panel; the answer is asked for in whole-screen pixels
        at = locate.px_to_game(got["A"], "russia", (x0 + px[0], y0 + px[1]))
        truth = truth_of("russia", origin, sc, S, px)
        assert 100 * np.hypot(at[0] - truth[0], at[1] - truth[1]) < 6  # metres


def test_no_panel_in_a_screenshot_that_is_only_map():
    shot, *_ = synthetic_shot(*ZOOMED)
    game = as_game_looks(shot)
    cv2.line(game, (300, 0), (300, game.shape[0]), (235, 235, 235), 1)  # the game's crosshair lines
    cv2.line(game, (0, 200), (game.shape[1], 200), (235, 235, 235), 1)
    assert locate.find_panel(cv2.cvtColor(game, cv2.COLOR_BGR2GRAY)) is None


def test_a_fit_with_no_size_is_not_a_placement():
    flat = np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 0.5]])  # every pixel on one spot of the map
    assert locate.sift_result([("russia", flat, 40)]) is None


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


def test_unknown_map_is_refused(server):
    png = cv2.imencode(".png", np.zeros((40, 40, 3), np.uint8))[1].tobytes()
    code, res = post(server + "/api/locate?map=../../etc/passwd", png, "image/png")
    assert code == 400 and "unknown map" in res["message"]
    with pytest.raises(ValueError):
        locate.best_map(np.zeros((40, 40), np.uint8), "../x")
    with pytest.raises(ValueError):
        locate.match_edges(np.zeros((40, 40), np.uint8), "../x")
    assert locate.map_ids("Sabatulo") == ["russia"] and len(locate.map_ids()) == 4


def test_a_huge_picture_is_refused_before_decoding(server):
    wide = cv2.imencode(".png", np.zeros((8, web.MAX_SIDE + 1, 3), np.uint8))[1].tobytes()
    assert web.image_size(wide) == (web.MAX_SIDE + 1, 8)
    code, res = post(server + "/api/locate", wide, "image/png")
    assert code == 400 and "limit" in res["message"]
    for ext in (".png", ".jpg", ".webp", ".bmp"):
        assert web.image_size(cv2.imencode(ext, np.zeros((30, 50, 3), np.uint8))[1].tobytes()) == (50, 30)


def test_only_this_page_may_ask(server):
    body = json.dumps(dict(map="bakurani", gun=[83.64, 72.85], target=[85.10, 80.02], weapon="sph2")).encode()
    assert post(server + "/api/solve", body, "application/json", Origin="https://example.com")[0] == 403
    assert post(server + "/api/solve", body, "text/plain", **{"Sec-Fetch-Site": "cross-site"})[0] == 403
    assert post(server + "/api/solve", body, "application/json", Host="evil.example:80")[0] == 403
    assert post(server + "/api/solve", body, "application/json", Origin=server)[0] == 200
