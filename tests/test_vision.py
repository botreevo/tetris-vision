import os
import sys

import cv2
import numpy as np
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

from eval_synth import evaluate  # noqa: E402
from synth import Shot  # noqa: E402
from truth import VS_FRAME, VS_PLAYERS  # noqa: E402
from tetris_vision.analyze import analyze  # noqa: E402
from tetris_vision.video import Stable  # noqa: E402

FRAME = cv2.imread(os.path.join(HERE, "fixtures", VS_FRAME))
pytestmark = pytest.mark.skipif(FRAME is None, reason="run tests/fetch_fixtures.sh to download the reference frame")


def test_clean_frame_reads_exactly():
    players = analyze(FRAME)["players"]
    assert len(players) == 2
    for p, t in zip(players, VS_PLAYERS):
        err = np.abs(np.array(p["board_corners"]) - t["board_corners"]).max()
        assert err < 2.5, err  # px; the right board sits 1-2 px off the layout (3D parallax)
        assert (p["score"], p["lines"], p["level"]) == (t["score"], t["lines"], t["level"])
        assert p["cells"] == t["cells"]
        assert p["styles"] == t["styles"]
        assert p["next"] == t["next"] and p["piece"] == t["piece"]
        piece = {tuple(c) for c in t["piece"]["cells"]}
        assert all((v == "#") == (t["cells"][r][c] == "#" and (r, c) not in piece) for r, row in enumerate(p["board"]) for c, v in enumerate(row))


SHOTS = [
    Shot(yaw=0, pitch=0, roll=0, photo_w=3200, coverage=0.8),
    Shot(yaw=30, pitch=-12, roll=6, coverage=0.75, photo_w=3200, distortion=0.06, moire=0.3, glare=80, blur=1.2, noise=5, jpeg=70, gain=0.9, wb=(1.1, 1.0, 0.9), seed=3),
    Shot(yaw=-25, pitch=15, roll=-8, coverage=0.9, photo_w=4000, distortion=-0.03, moire=0.2, blur=0.8, noise=4, jpeg=80, gain=1.2, seed=4),
    Shot(yaw=10, pitch=20, roll=3, coverage=0.6, photo_w=4000, distortion=0.08, moire=0.35, glare=110, blur=1.0, noise=6, jpeg=65, gamma=1.2, seed=5),
    Shot(yaw=-35, pitch=-5, roll=10, coverage=0.85, photo_w=3200, moire=0.1, motion=4, blur=0.5, noise=3, jpeg=85, gain=0.7, seed=6),
]


@pytest.mark.parametrize("shot", SHOTS, ids=lambda s: f"yaw{s.yaw:+.0f}_pitch{s.pitch:+.0f}")
def test_simulated_phone_photo(shot):
    r = evaluate(shot, FRAME)
    assert r["found"] == 2
    for p in r["players"]:
        assert p is not None
        assert p["corner_err_cells"] < 0.3
        assert p["cells"] >= 0.99
        assert p["styles_wrong"] <= 0.05
        assert p["lines"] and p["level"] and p["next"] and p["piece"]


def test_stable_needs_repeats():
    s = Stable(hold=3)
    assert not s.update(5) and not s.update(5)
    assert s.update(5) and s.value == 5
    assert not s.update(9) and not s.update(5)  # a one-off misread is ignored
    assert s.value == 5


def test_video_finds_tetris(tmp_path):
    from make_video import make
    from tetris_vision.video import run

    path = str(tmp_path / "v.mp4")
    make(path, seconds=2.0, fps=8, width=1600)
    summary = run(path, fps=8, moving=True, cells=False)
    left = summary["players"][0]
    assert left["final_lines"] == 8 and left["final_score"] == 31340
    assert left["clears"]["tetris"] == 1
    assert [e for e in left["events"] if e["type"] == "clear"][0]["score_gain"] == 15704
    assert summary["players"][1]["events"] == []
