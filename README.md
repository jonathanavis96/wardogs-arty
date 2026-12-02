# wardogs-arty

A stripped-down War Dogs artillery calculator: your position + target → the bearing to
traverse to and the mils to set. A port of the solver in
<https://wardogs.zone/calculators/artillery>; the gun ballistics, map extents and terrain
heights come from that site's client bundle (`data/game.json`, fetched 2026-11-23).

## While playing: paste a screenshot, draw the arrow

```
.venv/bin/python web.py --open        # or open http://127.0.0.1:8765/ yourself
```

1. Pick your gun at the top (it remembers it).
2. Take a screenshot with the in-game map open, showing your gun and the target, and paste it into
   the page with Ctrl+V (or drop the file on it, or press Choose a screenshot). The whole screen is
   fine: the page finds the map panel in it. A screenshot cut down to the map works too.
3. The page finds which map it is and where the screenshot sits on it. This takes about
   5 to 10 seconds; picking the map at the top first makes it quicker.
4. Press on your gun and drag to the target. Drag either end to adjust it.

It then shows, in big type: the bearing to turn to, the arc to set in the gun's own sight mils
(the low arc unless it hits the ground on the way, then the high arc), where that is on the L81's
sight ("on the 600 mark", "a third of the way from 600 to 650"; its MIL column is labelled every
50), the flight time, distance, rise and the terrain warning, and on Bakurani with the SPH-2 what
the sight's RNG column should read. If a screenshot cannot be placed, open "No screenshot? Type
the positions" and type the two Mark Coordinates positions instead.

`web.py` uses only the standard library's `http.server` with `locate.py` and `arty.py`. It listens
on 127.0.0.1 only, and screenshots are read in memory and never saved.

## Command line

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
(Bakurani, SPH-2 only, as on the site) what the sight's RNG column should read.

## How a screenshot is placed

A whole-screen screenshot is cut down to the map first (`find_panel`): the game draws its map as a
square panel with a thin light border in the middle of the screen, and the four border lines are
looked for. A screenshot that is already only map has no such square and is used whole.

`locate.py` then tries two ways:

1. **SIFT + RANSAC** against the site's map images. Exact, but it only works when the screenshot
   looks like the site's painted map, for example a crop of it. On a real in-game screenshot it
   found 5 matching features, well short of the 15 it needs: the game draws its map as a grey
   satellite image with a green range overlay.
2. **Edge directions** (`match_edges`). Roads and buildings still run the same way in both
   pictures, so it compares the direction of the edges (light-or-dark either side counts the
   same) at every zoom from 0.35 to 25 m per screenshot pixel, on all four maps: a coarse pass at
   low resolution, the best 120 places again at full resolution, then a fine fit in half-percent
   zoom steps. It trusts the answer only when the best place scores at least 0.15 and beats the
   best place elsewhere by 0.07 and by 30% of its own score. North must be up, as on the in-game
   map.

### Edge data for a browser

```
.venv/bin/python build_edges.py OUT_DIR
```

writes what `match_edges` compares, without the map pictures, for a page that runs the edge match in
the browser: each map's edge-direction field at 640 and 1280 pixels across (25.6 and 12.8 m a
pixel), over the playable square and a margin, 4 bits a channel and zlib-compressed (2.74 MB for all
four maps), with `edges.json` saying where each file sits on its map. Run with this data (no 2560 or
5120 level, and the fine fit cutting its windows from the whole map's field), the edge match put the
real screenshot's gun and target 2 m from where it puts them with the pictures, the synthetic crops
0 to 5 m from it, every one on the right map, and still refused noise and a picture that is not a map.

## Checked

- `arty.py` solutions match the site's own JavaScript solver to 0.1 mil on 7 cases (SPH-2 and L81,
  near, far, uphill, downhill, high-only).
- Terrain heights match the site's survey anchors within 2 m on all four maps.
- `test_locate.py`: synthetic screenshots (crops at 4 zooms with fake UI) are placed by SIFT on the
  right map to within 2.5 m.
- One real in-game screenshot (Sabatulo, L81, 653 x 744 pixels, 23 November 2026): SIFT failed;
  the edge match placed it on Sabatulo at 0.66 m per pixel, score 0.47 against 0.16 for the best
  place elsewhere, in about 10 seconds. Gun and target came out within 2 m of a careful fit made
  by hand that day (x83.82, y81.54 and x83.52, y85.29 against x83.83, y81.56 and x83.52, y85.28),
  giving 355.4° and 597.9 mils against 355.2° and 601.8.
- 27 more real frames, whole screens at 1080p and 1440p from public gameplay footage and a guide
  (2 December 2026; not kept in this repository), covering the other three maps, grey, red-tinted
  and blue-tinted panels and a view through the mortar sight:
  - the map panel was found in all 27, and in none of 14 game pictures without one;
  - 26 were placed on the right map. The one refused was at the game's closest zoom (about 200 m
    across the panel, 0.3 m per pixel), which is finer than the map data: zoom out a step;
  - on the 16 frames where the game shows its own coordinates at the cursor, the tool's reading
    there was within 6 m north-south. East-west it read 4 to 15 m high at 0.7 to 4.4 m per pixel,
    always the same 3 to 6 screenshot pixels, so the bearing and distance between two points on
    one screenshot are not affected;
  - 13 game pictures with no map in them were all refused. Their best place led the next by 0.055
    at most; right places led by 0.08 to 0.51.
- The edge match on synthetic crops: right map every time, 0.3 to 2.5 m out when zoomed in, up
  to 11 m out on a wide view at 7 m per pixel; noise and a heightmap are refused.
- `test_web.py`: the edge match on a grey, tinted, blurred zoomed-in crop, a whole screen with the
  map panel in the middle of a busy scene, the page's three addresses, and typed positions giving
  exactly what `arty.py` gives.

```
uv pip install --python .venv/bin/python pytest   # once
.venv/bin/python -m pytest -q
```

Not ported: hull tilt correction, the reachability scan, relay sharing.
