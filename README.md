# wardogs-arty

A stripped-down War Dogs artillery calculator: your position + target → the bearing to
traverse to and the mils to set. A port of the solver in
<https://wardogs.zone/calculators/artillery>; the gun ballistics, map extents and terrain
heights come from that site's client bundle (`data/game.json`, fetched 2026-11-23).

## Use

```
./fetch_data.sh                                   # once: map images, heightmaps, OpenCV venv
python3 arty.py bakurani "x83.64, y72.85" "x85.10, y80.02"          # SPH-2 (default)
python3 arty.py sabatulo 61.2 40.5 63.0 41.7 --gun l81              # mortar
.venv/bin/python locate.py shot.png --gun 812,440 --target 1033,290 # from a screenshot
.venv/bin/python locate.py shot.png --grid        # draws game-coordinate lines to check the fit
```

Maps: Bakurani, Ozeti, Zestafona, Sabatulo (internal ids kavkazi, europe, northamerica, russia).
Coordinates are the game's own tactical-map X/Y (one unit = 100 m), the same as Mark Coordinates.

Output: azimuth (0° = north), low and high arc in the gun's own sight mils, flight time, the
rise between gun and target from the heightmap, a warning when an arc clips terrain, and
(Bakurani, SPH-2 only, as on the site) what the sight's RNG column should read once set.

## Checked

- `arty.py` solutions match the site's own JavaScript solver to 0.1 mil on 7 cases (SPH-2 and L81,
  near, far, uphill, downhill, high-only).
- Terrain heights match the site's survey anchors within 2 m on all four maps.
- `test_locate.py`: synthetic screenshots (crops at 4 zooms with fake UI) are placed on the right
  map to within 2.5 m. Not yet checked against a real in-game screenshot.

Not ported: hull tilt correction, the reachability scan, relay sharing.
