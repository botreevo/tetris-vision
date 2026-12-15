"""Build a short synthetic phone video in which the left player scores a tetris.

The camera pans slowly with hand shake. Halfway through, the left player's
LINES and SCORE digits are replaced by the right player's (copied pixel for
pixel from the same frame), so lines go 4 -> 8 and score 15636 -> 31340.
"""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from synth import Shot, photograph  # noqa: E402

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


def tetris_frame(frame: np.ndarray) -> np.ndarray:
    f = frame.copy()
    # Right player's HUD sits 384 px (LINES) and 387 px (SCORE) to the right.
    f[146:164, 462:497] = frame[146:164, 846:881]
    f[161:176, 557:634] = frame[161:176, 944:1021]
    return f


def make(path: str, seconds: float = 4.0, fps: int = 10, width: int = 1600) -> None:
    frame = cv2.imread(os.path.join(FIXTURES, "vs_1280x720.jpg"))
    after = tetris_frame(frame)
    n = int(seconds * fps)
    rng = np.random.default_rng(5)
    writer = None
    for i in range(n):
        u = i / max(1, n - 1)
        shot = Shot(
            yaw=-10 + 20 * u + float(rng.normal(0, 0.4)),
            pitch=4 + float(rng.normal(0, 0.4)),
            roll=2 * np.sin(3 * u) + float(rng.normal(0, 0.3)),
            coverage=0.9,
            photo_w=width,
            aspect=16 / 9,
            distortion=0.03,
            moire=0.15,
            blur=0.8,
            noise=3,
            jpeg=90,
            seed=i,
        )
        img, _, _ = photograph(after if i >= n // 2 else frame, shot)
        if writer is None:
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (img.shape[1], img.shape[0]))
        writer.write(img)
    writer.release()


if __name__ == "__main__":
    make(sys.argv[1] if len(sys.argv) > 1 else "synthetic.mp4")
