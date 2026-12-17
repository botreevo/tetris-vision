"""Tetromino shapes: split the falling piece off the board, read NEXT."""

from __future__ import annotations

import cv2
import numpy as np

from . import layout

BASE = {
    "I": ["####"],
    "O": ["##", "##"],
    "T": ["###", ".#."],
    "S": [".##", "##."],
    "Z": ["##.", ".##"],
    "J": ["###", "..#"],
    "L": ["###", "#.."],
}


def _cells(rows: list[str]) -> frozenset[tuple[int, int]]:
    return frozenset((r, c) for r, row in enumerate(rows) for c, v in enumerate(row) if v == "#")


def _norm(cells) -> frozenset[tuple[int, int]]:
    r0 = min(r for r, _ in cells)
    c0 = min(c for _, c in cells)
    return frozenset((r - r0, c - c0) for r, c in cells)


def _rotations(cells) -> set[frozenset[tuple[int, int]]]:
    out, cur = set(), cells
    for _ in range(4):
        cur = _norm({(c, -r) for r, c in cur})
        out.add(cur)
    return out


SHAPES: dict[frozenset[tuple[int, int]], str] = {}
for _name, _rows in BASE.items():
    for _shape in _rotations(_cells(_rows)):
        SHAPES[_shape] = _name


# Where a trail can sit relative to the piece: the piece only moves down and
# sideways, so its earlier positions are above or beside it.
TRAIL = ((-1, 0), (-2, 0), (0, -1), (0, 1), (-1, -1), (-1, 1))


def _components(filled: set[tuple[int, int]]) -> list[set[tuple[int, int]]]:
    seen: set[tuple[int, int]] = set()
    out = []
    for start in sorted(filled):
        if start in seen:
            continue
        comp, stack = set(), [start]
        while stack:
            p = stack.pop()
            if p in comp:
                continue
            comp.add(p)
            r, c = p
            for q in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if q in filled and q not in comp:
                    stack.append(q)
        seen |= comp
        out.append(comp)
    return out


def _unsupported(cells, filled, ignore) -> bool:
    return not any(r + 1 >= layout.GRID_H or ((r + 1, c) in filled and (r + 1, c) not in ignore) for r, c in cells)


def _in_trail(comp, filled, vals) -> tuple[float, int, frozenset] | None:
    """The falling piece inside a smeared blob: a camera that blends frames
    leaves a fading copy where the piece just was. Returns (brightness, row,
    cells) for the best tetromino whose leftover cells are one earlier
    position, or None."""
    best = None
    for shape in SHAPES:
        a0, b0 = min(shape)  # anchor the shape's first cell on each blob cell
        for r0, c0 in comp:
            cells = frozenset((r0 + r - a0, c0 + c - b0) for r, c in shape)
            if not cells <= comp:
                continue
            rest = comp - cells
            if not any(rest <= {(r + dr, c + dc) for r, c in cells} for dr, dc in TRAIL):
                continue
            if not _unsupported(cells, filled, comp):
                continue
            # Brightest, then lowest, then leftmost.
            key = (float(np.mean([vals[r, c] for r, c in cells])), max(r for r, _ in cells), -min(c for _, c in cells), cells)
            if best is None or key[:3] > best[:3]:
                best = key
    return best


def split_piece(rows: list[str], vals: np.ndarray | None = None) -> tuple[list[str], dict | None]:
    """Separate the falling piece from the locked board.

    The falling piece is a 4-cell tetromino with no filled cell or floor
    directly below any of its cells; a piece with support would have locked
    already (there is no lock delay in this mode). When several qualify, the
    topmost wins. Returns (board without the piece, piece or None), where the
    piece is {"type": "T", "cells": [[row, col], ...]}.

    Given `vals` (cell brightness from board_cells), a blob of 5-8 cells that
    is a tetromino plus a fading copy of it just above or beside it (see
    _in_trail) gives the piece too, and the copy is dropped from the board.
    """
    filled = {(r, c) for r, row in enumerate(rows) for c, v in enumerate(row) if v == "#"}
    comps = _components(filled)
    best = None
    for comp in comps:
        if len(comp) != 4 or _norm(comp) not in SHAPES:
            continue
        if not _unsupported(comp, filled, comp):
            continue
        top = min(r for r, _ in comp)
        if best is None or top < best[0]:
            best = (top, comp)
    drop: set[tuple[int, int]] = set()
    if best is None and vals is not None:
        found = None
        for comp in comps:
            if 5 <= len(comp) <= 8:
                hit = _in_trail(comp, filled, vals)
                if hit and (found is None or hit[0] > found[0][0]):
                    found = (hit, comp)
        if found:
            best = (0, set(found[0][3]))
            drop = found[1]
    if best is None:
        return rows, None
    comp = best[1]
    drop = drop | comp
    board = ["".join("." if (r, c) in drop else v for c, v in enumerate(row)) for r, row in enumerate(rows)]
    return board, {"type": SHAPES[_norm(comp)], "cells": sorted([r, c] for r, c in comp)}


def with_piece(board: list[str], piece: dict | None) -> list[str]:
    """The board with the piece's cells filled in again."""
    if not piece:
        return board
    cells = {(r, c) for r, c in piece["cells"]}
    return ["".join("#" if (r, c) in cells else v for c, v in enumerate(row)) for r, row in enumerate(board)]


# NEXT preview: piece area inside the box, below the label, in box units.
NEXT_AREA = (4.0, 20.0, 78.5, 78.0)
NEXT_PATTERNS = {}  # 3x2 occupancy (row-major) -> type, both 180-degree turns
for _name in "TSZJL":
    for _shape in _rotations(_cells(BASE[_name])):
        if max(r for r, _ in _shape) == 1:  # lying flat, 2 rows by 3 columns
            NEXT_PATTERNS["".join("#" if (r, c) in _shape else "." for r in range(2) for c in range(3))] = _name


def read_next(image: np.ndarray, quad: np.ndarray) -> str | None:
    """The piece in the NEXT box, as a letter, or None if unclear."""
    s = 2.0
    x0, y0, x1, y1 = NEXT_AREA
    w, h = layout.box_size("next")
    dst = layout.rect_corners((0, 0, w, h)) * s
    M = cv2.getPerspectiveTransform(quad.astype(np.float32), dst.astype(np.float32))
    view = cv2.warpPerspective(image, M, (int(w * s), int(h * s)), flags=cv2.INTER_AREA)
    v = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)[int(y0 * s) : int(y1 * s), int(x0 * s) : int(x1 * s), 2]
    if float(v.max()) - float(np.median(v)) < 40:
        return None
    t, mask = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return None
    bx0, bx1 = np.percentile(xs, 1), np.percentile(xs, 99) + 1
    by0, by1 = np.percentile(ys, 1), np.percentile(ys, 99) + 1
    bw, bh = bx1 - bx0, by1 - by0
    aspect = bw / max(bh, 1)
    if aspect > 2.8:
        return "I"
    if aspect < 1.25:
        return "O"
    pattern = ""
    for r in range(2):
        for c in range(3):
            cy0, cy1 = by0 + bh * (r + 0.3) / 2, by0 + bh * (r + 0.7) / 2
            cx0, cx1 = bx0 + bw * (c + 0.3) / 3, bx0 + bw * (c + 0.7) / 3
            cell = mask[int(cy0) : int(np.ceil(cy1)), int(cx0) : int(np.ceil(cx1))]
            pattern += "#" if cell.size and cell.mean() > 127 else "."
    return NEXT_PATTERNS.get(pattern)
