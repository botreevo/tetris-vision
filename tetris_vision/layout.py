"""Canonical geometry of one player's HUD in Classic Score Attack.

Units are pixels of a 1280x720 frame, measured from the official versus-mode
footage, with the origin at the top-left corner of the 10x20 playfield. One
cell is 16 units. Box rectangles are the dark interiors of the HUD boxes, as
`quads.find_quads` detects them.

Each player has the same layout. The game renders the HUD in 3D, so between
the two versus players the boxes shift by 384-388 px rather than one exact
offset. Reading each box through its own detected quad absorbs that.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CELL = 16.0
GRID_W, GRID_H = 10, 20
GRID = (0.0, 0.0, CELL * GRID_W, CELL * GRID_H)  # x0, y0, x1, y1

# name -> (x0, y0, x1, y1) of the box interior.
BOXES: dict[str, tuple[float, float, float, float]] = {
    "lines": (15.0, -47.0, 150.0, -13.0),
    "score": (185.0, -45.0, 272.0, 13.0),
    "next": (187.0, 113.0, 269.5, 193.5),
    "level": (185.0, 207.0, 272.0, 246.0),
    "time": (185.0, 283.0, 240.0, 317.0),
}


@dataclass(frozen=True)
class Field:
    """A run of fixed-pitch digits inside a box, in box-local units."""

    box: str
    x0: float  # left edge of the first glyph tile
    y0: float  # top edge of the glyph
    count: int
    pitch: float  # tile width; a glyph is 7 font pixels in an 8-pixel tile


FIELDS: dict[str, Field] = {
    "score": Field("score", 8.0, 24.0, 7, 10.0),
    "lines": Field("lines", 82.0, 12.0, 3, 10.0),
    "level": Field("level", 31.0, 21.0, 2, 14.0),
}


def rect_corners(r: tuple[float, float, float, float]) -> np.ndarray:
    x0, y0, x1, y1 = r
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def box_size(name: str) -> tuple[float, float]:
    x0, y0, x1, y1 = BOXES[name]
    return x1 - x0, y1 - y0
