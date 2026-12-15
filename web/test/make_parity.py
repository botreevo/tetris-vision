"""Write test images as raw RGBA plus the Python results, for parity.mjs.

    python web/test/make_parity.py OUTDIR [N]
"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests"))
from synth import Shot, photograph  # noqa: E402
from truth import VS_FRAME, VS_PLAYERS  # noqa: E402
from tetris_vision.analyze import analyze  # noqa: E402

out, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8
os.makedirs(out, exist_ok=True)
frame = cv2.imread(os.path.join(HERE, "..", "..", "tests", "fixtures", VS_FRAME))
rng = np.random.default_rng(11)
cases = [("frame", frame, [p["board_corners"] for p in VS_PLAYERS])]
for i in range(n):
    img, to_photo, _ = photograph(frame, Shot.random(rng, hard=i % 2 == 1))
    cases.append((f"photo{i}", img, [to_photo(p["board_corners"]).tolist() for p in VS_PLAYERS]))
index = []
for name, img, gt in cases:
    rgba = cv2.cvtColor(img, cv2.COLOR_BGR2RGBA)
    rgba.tofile(os.path.join(out, name + ".rgba"))
    res = analyze(img)
    index.append({"name": name, "w": img.shape[1], "h": img.shape[0], "python": res, "truth_corners": gt,
                  "truth": [{k: p[k] for k in ("score", "lines", "level", "next", "piece", "cells", "styles")} for p in VS_PLAYERS]})
with open(os.path.join(out, "index.json"), "w") as f:
    json.dump(index, f)
print(f"wrote {len(cases)} cases to {out}")
