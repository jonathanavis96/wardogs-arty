"""Synthetic check: crop + rescale a map image, paint UI boxes, recover known coordinates."""

import cv2
import numpy as np
import arty
import locate
from pathlib import Path

rng = np.random.default_rng(1)
cases = [
    ("kavkazi", 0.45, 0.62, 0.20, 1600),
    ("russia", 0.40, 0.45, 0.10, 1920),
    ("europe", 0.55, 0.60, 0.35, 1280),
    ("northamerica", 0.40, 0.40, 0.06, 1920),
]
worst = 0
for mid, cu, cv, span, outw in cases:
    src = cv2.imread(str(Path("data/maps") / f"{mid}.webp"))
    S = src.shape[0]
    x0, y0 = int((cu - span / 2) * S), int((cv - span / 2) * S)
    crop = src[y0 : y0 + int(span * S), x0 : x0 + int(span * 1.6 * S)]
    sc = outw / crop.shape[1]
    shot = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    shot = cv2.convertScaleAbs(shot, alpha=0.85, beta=12)
    cv2.rectangle(shot, (0, 0), (shot.shape[1], 60), (20, 20, 20), -1)  # top bar
    cv2.rectangle(shot, (20, shot.shape[0] - 220), (420, shot.shape[0] - 20), (30, 30, 30), -1)  # chat box
    cv2.circle(shot, (shot.shape[1] // 2, shot.shape[0] // 2), 12, (0, 200, 0), -1)  # player marker
    gray = cv2.cvtColor(shot, cv2.COLOR_BGR2GRAY)
    mid2, A, inl = locate.best_map(gray)[0]
    for px in [(shot.shape[1] * 0.3, shot.shape[0] * 0.4), (shot.shape[1] * 0.8, shot.shape[0] * 0.7)]:
        u = (x0 + px[0] / sc) / S
        v = (y0 + px[1] / sc) / S
        c = arty.GAME["maps"][mid]["coords"]
        truth = (c["x0"] + u * (c["x1"] - c["x0"]), c["y0"] + v * (c["y1"] - c["y0"]))
        got = locate.px_to_game(A, mid2, px)
        err_m = 100 * np.hypot(got[0] - truth[0], got[1] - truth[1])
        worst = max(worst, err_m if mid2 == mid else 1e9)
        print(f"{mid:13} span={span:.2f} found={mid2:13} inliers={inl:4}  error {err_m:6.1f} m")
print("WORST ERROR m:", round(worst, 1))
