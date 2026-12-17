# tetris-vision

Reads the game state from photos, screenshots and videos of **Tetris Effect: Connected, Classic Score Attack**, single player or head to head. For each player on screen it finds:

- the four corners of the 10x20 playfield (top-left, top-right, bottom-right, bottom-left, in image pixels),
- score, lines and speed level, each with a confidence and an `_ok` flag,
- a rectified image of the playfield, for a downstream model to encode the board,
- a 10x20 occupancy grid (`#` filled, `.` empty), split into the locked `board` and the falling `piece` (type and cells),
- each filled cell's block style and the colours of those styles (see [Colours](#colours)),
- the piece in the NEXT box.

Video adds a timeline (one JSON line per sample) and a summary: clears by type (single to tetris), tetris rate, and the score gained by each clear.

## Web app

**https://botreevo.github.io/tetris-vision/** runs the same detector in the browser, on your phone camera or on a photo or video file. Nothing is uploaded. Point the camera at the TV, press **Record**, and **Download recording** gives a small binary file (`.tvr`) of just the encoded state, every analysed frame of it. That's a few KB a minute, over 100 times smaller than the same thing as JSON. **Replay** plays the last recording back with its colours, and **Open recording** opens a `.tvr` or `.json` file to replay it. The replay view converts either way (**Save as JSON**, **Save as binary**).

As JSON:

```json
{
  "format": "tetris-vision/2",
  "started": "2026-12-15T05:50:00.000Z",
  "source": "camera",
  "frames": 448,
  "entries": [
    {"t": 1.75, "players": [
      {"score": 15636, "lines": 4, "level": 12, "next": "O",
       "board": ["..........", "...", "333211122."],
       "piece": {"type": "I", "cells": [[4, 9], [5, 9], [6, 9], [7, 9]]},
       "palette": {"1": [226, 215, 232], "2": [221, 44, 228], "3": [224, 202, 232]}}
    ]}
  ],
  "events": [{"t": 3.93, "type": "clear", "lines": 4, "total_lines": 8, "level": 12, "score_gain": 15704, "player": 1}]
}
```

There is an entry for every analysed frame with a board in it, about 30 a second. `board` is the locked board as seen (each cell debounced, cells vision couldn't call held at their last value), and `piece` is that frame's falling piece. The file keeps what vision saw rather than an interpretation of it, so replay can work out the placements again (see [Placements](#placements)). Score, lines, level and NEXT are the settled values: a value settles after it reads the same 3 frames running, and only confident digit reads count. Times are seconds from the start of the recording, taken from when a change first appeared on screen. Clears and the line count come from the pieces placed (see [Placements](#placements)), not the LINES digits. Each piece that fills rows is a clear of that many lines, and `lines` is the digits' first reading plus the lines cleared since. The digits are only a cross-check: if they stay ahead of the count for 3 seconds, a clear was missed, and it's recorded from them. Digits reading 0 while the board holds two pieces at most start a new game. `score_gain` is the score change within 1.5 seconds of the clear that fits it: the clear's points at that level plus up to 100 for soft drops. It is `null` when none fits. (The Python video tool still takes clears from the digits.)

`board` cells are `.` empty or a block style: `1` white centre (T, O, I), `2` solid colour A (J, S), `3` solid colour B (L, Z), or `#` filled with the style unsure. `palette` is each style's colour as the camera saw it (style 1's is its white centre; its rim is colour A). Styles are smoothed per cell over frames, and a piece seen landing gives its cells their style from its type. Treat them as approximate: a wrong style never changes filled or empty. Version 1 recordings (`#` cells, no palette) still open.

`web/recording.js` reads and writes both forms (`TVRecording.read`, `encode`, `decode`) and documents the binary layout. The binary form stores each frame as what changed since the last one. The app writes it as frames come in, and the replay view reads it in place (`TVRecording.open`, which keeps a keyframe every 256 frames for seeking), so long sessions stay small in memory too. A simulated hour of play is 512 KB, and replaying it in the page uses about 5 MB. Save as JSON writes it out in pieces, but an hour of it is around 100 MB of JSON. It runs in Node too: `node web/test/recording.cjs FILE` round-trips a recording and prints both sizes.

`web/vision.js` is a line-for-line port of the Python package onto [OpenCV.js](https://docs.opencv.org/) (vendored in `web/vendor`), run in a Web Worker. For a live stream (`TetrisVision.session`) it follows the HUDs instead of re-detecting them. Each box corner is matched against a small patch cut at the last re-find (after estimating the frame's shake from a 1/8-scale copy), and a homography through those corners moves that re-find's boxes. A re-find runs every second. A full detect runs every 2 s in a second worker, so it doesn't hold up the frames, and the tracking worker adopts any new board it finds. The tracking worker detects inline only before the first board is found, or when tracking fails. Each digit field is first read at last frame's alignment and only searched if that read is unsure, and the page sends the worker only the region around the HUDs. A frame costs about 15 ms in headless Chromium on a 4-core machine, so the 30 frames/s fake camera is the limit there. `web/test/bench.cjs` replays a video through the same loop, times each stage and checks the reads against known values. `web/test/parity.cjs` checks it against the Python results, and it currently agrees on every field. `web/test/browser.cjs` drives the page in headless Chromium with a fake camera, then replays, converts and reopens the recording.

### Debug log

Open the app with `?debug` (https://botreevo.github.io/tetris-vision/?debug) for a live timing panel and a **Download debug log** button. The log covers the whole page session: device and camera settings, every analysed frame's timings, tracking mode and reads (with confidences), camera vs analysed frames per second, clears and new games, errors, and JPEG snapshots of the analysed region with that frame's reads. Snapshots are taken every 30 s, at events, and when something looks wrong, at most one per 5 s and 200 in all. It is saved to the browser every 10 s, so if the tab is reloaded or killed, the next `?debug` visit offers the previous log. `node web/test/debug_report.cjs LOG [OUTDIR]` summarises one and extracts its snapshots. The snapshots are pictures of your screen, so look before sharing a log publicly.

### Placements

What matters for analysing a game is where each piece went. `web/placements.js` (`TVPlacements.extract(rec, player)`) turns a recording into chains of *board + piece placed → next board*:

```json
{"player": 0, "placements": 73, "sequences": [
  {"start": 3.14, "end": 127.71, "lines": 28,
   "board": ["..........", "...", "11111331.."],
   "placements": [{"t": 5.5, "type": "S", "cells": [[17,5],[18,4],[18,5],[19,4]], "lines": 0}, "..."]}]}
```

- It follows the locked board, each cell debounced over 3 frames, and looks at a change once the board has held still for 0.2 s.
- Each change must be one tetromino resting on the floor or the stack, followed by any rows it filled being cleared. Each candidate must match what was seen within 2 cells. Among those, the cheapest wins: each mismatched cell costs 1, a type other than the piece last seen falling costs 2, and the right type landing anywhere but straight below where it was seen costs 1. `mismatch` counts cells that differed, and `ambiguous` marks a tie.
- When nothing fits for 2.5 s (a new game, the camera knocked, a missed piece), the sequence ends. A new one starts from the first board after that point that holds still for 0.5 s.
- `TVPlacements.boards(seq)` replays a sequence to give the board before each placement.

The live view uses the same chain as a prior (`TVPlacements.Follow`). Vision marks cells it can't call: brightness within 15% of the empty-to-filled gap from the threshold, or a trail it just dropped. Those cells keep their last value. The board shown then changes only by a piece landing and the lines it clears. If vision clearly shows a board the chain can't explain for 2.5 s (a new game, say), the chain restarts from what vision sees and goes back over those 2.5 s. Recordings keep the board as seen rather than the chain's board, so a wrong guess live isn't baked into the file. The replay view shows the board the placements explain, and an "as seen" box shows the recorded one. Run through the chain, the latest laptop recording's board changes 73 times, once per piece, where it used to blink thousands of times.

On the same recording this gives exactly its 12 clears, with the line count going 8 → 36 in step with them. Taken from the digits instead, it had a 160-line clear, a 969-line clear and three phantom new games. `node web/test/track.cjs` plays two simulated games through the app's tracker with misread LINES digits (one-frame junk, 2 s of 0, 1 s of 187) and checks every clear, the totals and the single new game.

The replay view works these out whenever a recording is opened, so older recordings get them too. It outlines each piece as it lands, includes them in Save as JSON (`"placements"`, one entry per player), and saves them alone with Save placements.

On two real laptop-camera recordings, every change was explained in one unbroken sequence: 73 pieces with 28 lines, and 29 pieces with 13 lines, matching the game's LINES counter both times. The falling piece agreed with the placed type for 70 of 73 and 27 of 29. `node web/test/placements.cjs` checks a simulated noisy game with a break in it.

## Use (Python)

```
pip install -e .            # opencv-python-headless, numpy

python -m tetris_vision image photo.jpg --overlay check.jpg --boards boards/
python -m tetris_vision video capture.mp4 --timeline timeline.jsonl --out summary.json
python -m tetris_vision video phone.mp4 --moving     # handheld: re-detect every sample
```

Image output, one entry per player, left to right:

```json
{
  "board_corners": [[367.0, 185.1], [527.0, 185.0], [527.0, 505.0], [367.1, 505.1]],
  "boxes_seen": ["level", "lines", "next", "score", "time"],
  "fit_rms_px": 0.19,
  "score": 15636, "score_confidence": 0.027, "score_ok": true,
  "lines": 4, "lines_confidence": 0.178, "lines_ok": true,
  "level": 12, "level_confidence": 0.168, "level_ok": true,
  "next": "O",
  "cells": ["..........", "...", "#########."],
  "board": ["..........", "...", "#########."],
  "piece": {"type": "I", "cells": [[4, 9], [5, 9], [6, 9], [7, 9]]},
  "styles": ["..........", "...", "333211122."],
  "palette": {"1": [226, 215, 232], "2": [221, 44, 228], "3": [224, 202, 232]}
}
```

`styles` is `cells` with each filled cell's block style (see [Colours](#colours)), falling piece included.

## How it works

1. **Boxes** (`quads.py`). The HUD boxes (LINES, SCORE, NEXT, SPEED LV, TIME) have bright double borders on a dark fill. Thresholding at several global and local levels and keeping convex four-sided holes finds them, under any reasonable perspective. Corners are refined by fitting a line to each side.
2. **Layout fit** (`hud.py`, `layout.py`). Each box hypothesis gives a homography from a canonical one-player layout, which is scored by how many other boxes it predicts. The best one is refined on all matched corners, then the search repeats for the next player. If a player's boxes are all above the board (common in blurry photos, where the small lower boxes drop out), a full homography would extrapolate badly. Such a player takes the perspective of the other player's fit, since both are on the same screen. With no other player, it gets an affine fit plus step 3.
3. **Frame refinement** (`refine.py`). With no box below the board's middle, the bottom corners are rebuilt from the frame's inner strips, found by 1D template matching in a rectified view.
4. **Digits** (`read.py`, `font.py`). Each field is rectified through its own box quad and matched against templates of the game's pixel font. The search covers position, pitch and blur, scoring the whole field at once. Confidence is the weakest digit's margin over its runner-up.
5. **Cells**. The playfield is warped to 10x20 cells and each cell's centre brightness is thresholded. The threshold snaps to the widest gap in the values, because the well's glass sheen spreads out the empty cells.
6. **Colours** (`colours.py`). See below.

## Colours

Classic mode draws every block in one of three styles, and the style depends only on the piece type:

| style | look | pieces |
|---|---|---|
| `1` | white centre, colour-A rim | T, O, I |
| `2` | solid colour A | J, S |
| `3` | solid colour B | L, Z |

Colours A and B change with the level. So rather than recording raw colours, each filled cell gets a style, and each board a palette of what the three styles looked like.

- The falling piece's style comes from its shape.
- Each locked cell is described by the mean colour of its centre and of its rim. The cells are clustered into up to three groups. Two groups merge when they are closer than their own spread, because exposure shrinks both together.
- Style 1 is the group whose rim least looks like a dimmer copy of its centre. A solid block's rim is its own colour, darkened by blur, but style 1's rim is colour A around a white centre. That white can look any tint, depending on the camera's white balance. Colour A is the solid colour that, mixed with that white, best explains style 1's rim.
- What that leaves open, the falling piece's colour may settle. Groups with the same centre colour (their rims can differ, say at the board's edge) take the same style.
- In a stream, each board remembers its styles' colours at the current level, so a group the looks can't name (a board with only one solid colour on it, say) takes the style whose recent colour it matches.
- A group that is still unclear, or too spread out to be one style, is `#`.

The web app smooths the styles per cell over frames. A piece seen landing votes strongly for its cells' style, and the votes move down with the rows when lines clear.

On the reference frame every cell's style is right. On simulated phone photos, 89.6% of filled cells get the right style and 2.0% a wrong one at mild angles, and 92.5% and 1.9% at hard angles (60 photos each; the rest are `#`). Most wrong ones are in over-exposed photos, where white and the pale colour B both clip to white. In the live fake-camera test, the recorded boards' 2,200 styled cells were all right, with 2 left unsure. On snapshots from real phone sessions (levels 2 and 4: magenta, cyan and white), boards with all three styles on screen come out right. A lone frame with only one solid colour on the board stays `#`; in a stream, the remembered colours settle it.

## Accuracy

**Real footage: one frame.** The only real reference so far is a 1280x720 head-to-head frame: the thumbnail of an [official video on Classic Score Attack](https://www.youtube.com/watch?v=1iCX7Z9BZuU). It is the game's artwork, so it isn't in this repository; `tests/fetch_fixtures.sh` downloads it. On it, everything reads exactly: both boards' corners, all 400 cells, both scores, lines and levels. The font shapes were measured from this same frame, so it confirms consistency, not generality.

**Simulated phone photos** (`tests/synth.py`). The frame is shown on a TV in a cluttered room and shot by a pinhole camera, with:

- lens distortion,
- exposure, white balance and gamma shifts,
- glare and vignetting,
- moiré (the panel's RGB subpixels point-sampled by the sensor, which aliases),
- defocus and motion blur,
- noise and JPEG.

Photos are 2400-4000 px wide with the TV filling 50-95% of the width. "Mild" means yaw up to 15°, pitch 10° and roll 5°; "hard" means 35°, 25° and 12°.

| 60 photos each, 120 HUDs | mild angles | hard angles |
|---|---|---|
| HUDs found | 120/120 | 120/120 |
| corner error, median / 95th pct / max (cells) | 0.10 / 0.24 / 0.32 | 0.12 / 0.24 / 0.29 |
| cells correct | 99.7% | 99.6% |
| score, lines, level all right, mag ≥ 1.6 | 57/62 (92%) | 53/66 (80%) |
| same, mag 1.2-1.6 | 14/34 | 17/32 |
| same, mag 0.9-1.2 | 8/22 | 6/20 |
| lines right / level right (all mags) | 97 / 100 of 120 | 97 / 103 of 120 |
| time per photo | 0.4 s | 0.4 s |

Digit reading depends on resolution. *Mag* is photo pixels per pixel of the 720p frame (a font pixel is 1.25 frame pixels). A 12 MP phone photo with the TV filling 60% of the frame is about mag 1.9. Below mag 1.6 the simulated photos blur a 720p source that was already soft, so those rows are pessimistic for a real 1080p or 4K TV.

Run it (after `sh tests/fetch_fixtures.sh`): `python tests/eval_synth.py --n 60 [--hard] [--save DIR]`. Tests: `pytest tests`.

## Known gaps

- **One real frame.** Everything is calibrated on one versus frame at level 12, so these are untested:
  - single-player layout,
  - other level colours,
  - real moiré and glare.

  More captures are the next step.
- **3, 5, 8 and 9** are the usual misreads when blurry; at 720p from across a room a font pixel is about one camera pixel. Check `score_ok`. In video, a value only changes after it holds for 3 samples, and a change the game can't make (lines jumping by more than 4, the score going down or up by more than a tetris) must hold for 1.5 seconds. The 9 shape comes from two laptop-camera samples.
- **Colours** are checked on two levels' palettes only (12 and 2).
- **Occupancy** is brightness-only, so it is a stand-in for the downstream board model. The falling piece is split off as the topmost unsupported tetromino. Cameras that blend frames leave a fading copy of the piece where it just was; a 5-8 cell blob that is a tetromino plus such a copy above or beside it gives the piece, and the copy is dropped. A piece touching the stack from the side merges into it and stays in `board`. In the web app the recorded board follows the placement chain (see [Placements](#placements)).
- **Score gain per clear** assumes score and lines settle in the same samples.

Not affiliated with the makers of Tetris Effect: Connected. Tetris is a trademark of The Tetris Company.
