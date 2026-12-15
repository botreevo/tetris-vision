"""Digit templates for the pixel font used by Classic Score Attack.

The font is close to the NES Tetris one, but zero has a thick slash and the
bars of 4, 5 and 6 sit at different heights. Shapes were measured from 720p
footage, where one font pixel is about 1.25 image pixels; '+' marks pixels
that footage could not resolve (rendered half-lit). 2 and 7 were checked
against fewer samples, and 9 is unconfirmed.

Each glyph is 7x7 font pixels in an 8x8 tile (one blank column on the right
and one blank row below). Templates are rendered at `scale` samples per font
pixel and blurred a little so they compare well against camera images.
"""

from __future__ import annotations

import cv2
import numpy as np

GLYPHS = {
    "0": [".#####.", "##..###", "##.####", "##.#.##", "####.##", "###..##", ".#####."],
    "1": ["...##..", "..###..", "...##..", "...##..", "...##..", "...##..", ".######"],
    "2": [".#####.", "##...##", ".....##", "..####.", ".##....", "##.....", "#######"],
    "3": [".#####.", "##...##", "++...##", "...###.", "++...##", "##...##", ".#####."],
    "4": ["...###.", "..####.", ".##.##.", "##..##.", "##..##.", "#######", "....##."],
    "5": ["######.", "##.....", "######.", ".....##", "++...##", "##...##", ".#####."],
    "6": ["..####.", ".##....", "######.", "##...##", "##...##", "##...##", ".#####."],
    "7": ["#######", "##...##", "....##.", "...##..", "..##...", "..##...", "..##..."],
    "8": [".#####.", "##...##", "##...##", ".#####.", "##...##", "##...##", ".#####."],
    # 9 has not been seen yet; drawn as 6 turned upside down.
    "9": [".#####.", "##...##", "##...##", "##...##", ".######", "....##.", ".####.."],
}

DIGITS = "0123456789"


def bitmap(ch: str) -> np.ndarray:
    """The glyph as an 8x8 float array (1 = lit)."""
    tile = np.zeros((8, 8), dtype=np.float32)
    for r, row in enumerate(GLYPHS[ch]):
        for c, px in enumerate(row):
            if px == "#":
                tile[r, c] = 1.0
            elif px == "+":
                tile[r, c] = 0.5
    return tile


def templates(scale: int = 4, blur: float = 0.6) -> np.ndarray:
    """(10, 8*scale, 8*scale) normalised templates for 0-9."""
    out = []
    for ch in DIGITS:
        t = cv2.resize(bitmap(ch), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        if blur > 0:
            t = cv2.GaussianBlur(t, (0, 0), blur * scale)
        out.append(normalise(t))
    return np.array(out)


def normalise(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32) - float(a.mean())
    n = float(np.linalg.norm(a))
    return a / n if n > 1e-6 else a
