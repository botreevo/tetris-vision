"""Score the detector on simulated phone photos.

    python tests/eval_synth.py [--n 100] [--hard] [--save DIR]

For each photo: are both players found, how far are the detected board
corners from the truth (in cells), and are score, lines and level right.
Cells are counted per cell against the truth grid.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from synth import Shot, photograph  # noqa: E402
from truth import VS_FRAME, VS_PLAYERS  # noqa: E402
from tetris_vision.analyze import analyze, detect, overlay  # noqa: E402

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


def evaluate(shot: Shot, frame: np.ndarray) -> dict:
    photo, to_photo, mag = photograph(frame, shot)
    t0 = time.time()
    huds = detect(photo)
    res = analyze(photo, huds)
    dt = time.time() - t0
    out = {"found": len(res["players"]), "mag": mag, "secs": dt, "players": []}
    for truth in VS_PLAYERS:
        gt = to_photo(truth["board_corners"])
        cell = np.linalg.norm(gt[1] - gt[0]) / 10
        # Match the detected player whose board centre is closest.
        best = None
        for p in res["players"]:
            d = np.linalg.norm(np.mean(p["board_corners"], axis=0) - gt.mean(axis=0))
            if best is None or d < best[0]:
                best = (d, p)
        if best is None or best[0] > 3 * cell:
            out["players"].append(None)
            continue
        p = best[1]
        err = float(np.max(np.linalg.norm(np.array(p["board_corners"]) - gt, axis=1)) / cell)
        cells_ok = sum(a == b for ra, rb in zip(p["cells"], truth["cells"]) for a, b in zip(ra, rb))
        sty = [(a, b) for ra, rb in zip(p.get("styles") or p["cells"], truth["styles"]) for a, b in zip(ra, rb) if b != "."]
        out["players"].append(
            {
                "corner_err_cells": err,
                "score": p["score"] == truth["score"],
                "lines": p["lines"] == truth["lines"],
                "level": p["level"] == truth["level"],
                "cells": cells_ok / 200,
                "styles_right": sum(a == b for a, b in sty) / len(sty),
                "styles_wrong": sum(a in "123" and a != b for a, b in sty) / len(sty),
                "next": p["next"] == truth["next"],
                "piece": p["piece"] == truth["piece"],
                "read": (p["score"], p["lines"], p["level"]),
                "conf": (p["score_confidence"], p["lines_confidence"], p["level_confidence"]),
            }
        )
    return {"photo": photo, "huds": huds, "res": res, **out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--hard", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save", help="write photos with overlays here")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    frame = cv2.imread(os.path.join(FIXTURES, VS_FRAME))
    if frame is None:
        sys.exit("run tests/fetch_fixtures.sh to download the reference frame")
    rng = np.random.default_rng(args.seed)
    rows = []
    for i in range(args.n):
        shot = Shot.random(rng, hard=args.hard)
        r = evaluate(shot, frame)
        rows.append((shot, r))
        bad = [p for p in r["players"] if p is None or p["corner_err_cells"] > 0.25 or not (p["score"] and p["lines"] and p["level"])]
        if args.verbose or bad:
            desc = " | ".join(
                "missing" if p is None else f"err {p['corner_err_cells']:.2f} read {p['read']} conf {p['conf']} cells {p['cells']:.3f}"
                for p in r["players"]
            )
            print(f"#{i:03d} yaw {shot.yaw:5.1f} pitch {shot.pitch:5.1f} roll {shot.roll:5.1f} mag {r['mag']:.2f} blur {shot.blur:.1f} mo {shot.moire:.2f} motion {shot.motion:.1f} :: {desc}")
        if args.save and (bad or i < 6):
            os.makedirs(args.save, exist_ok=True)
            cv2.imwrite(os.path.join(args.save, f"{i:03d}.jpg"), overlay(r["photo"], r["huds"], r["res"]))

    ps = [p for _, r in rows for p in r["players"]]
    found = [p for p in ps if p is not None]
    n = len(ps)
    print(f"\n{len(rows)} photos, {n} player HUDs ({'hard' if args.hard else 'mild'} angles)")
    print(f"  found:            {len(found)}/{n}")
    if found:
        errs = np.array([p["corner_err_cells"] for p in found])
        print(f"  corner error:     median {np.median(errs):.3f} cells, 95th pct {np.percentile(errs, 95):.3f}, max {errs.max():.3f}")
        for k in ("score", "lines", "level"):
            print(f"  {k:6s} correct:   {sum(p[k] for p in found)}/{n}")
        print(f"  next correct:     {sum(p['next'] for p in found)}/{n}")
        print(f"  piece correct:    {sum(p['piece'] for p in found)}/{n}")
        print(f"  cells correct:    {np.mean([p['cells'] for p in found]) * 100:.2f}%")
        print(f"  styles right:     {np.mean([p['styles_right'] for p in found]) * 100:.1f}% of filled cells, wrong {np.mean([p['styles_wrong'] for p in found]) * 100:.1f}% (the rest unsure)")
        print("  by resolution (photo px per 720p frame px; a font pixel is 1.25 frame px):")
        for lo, hi in ((0, 0.9), (0.9, 1.2), (1.2, 1.6), (1.6, 9)):
            sel = [p for _, r in rows if lo <= r["mag"] < hi for p in r["players"]]
            if not sel:
                continue
            f = [p for p in sel if p is not None]
            allok = sum(p["score"] and p["lines"] and p["level"] for p in f)
            print(f"    {lo:.1f}-{hi:.1f}: {len(sel):3d} HUDs, found {len(f)}, score+lines+level all right {allok}")
    print(f"  time per photo:   {np.mean([r['secs'] for _, r in rows]):.2f}s")


if __name__ == "__main__":
    main()
