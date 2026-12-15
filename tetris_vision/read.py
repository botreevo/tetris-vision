"""Read digit fields and sample the playfield from a fitted HUD."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import font, layout
from .hud import Hud

SPF = 4  # samples per font pixel when reading glyphs
# Templates at several blurs (in font pixels); each field picks the blur that
# fits it best, since all its glyphs went through the same optics.
BLURS = (0.35, 0.6, 0.9, 1.3)
_TEMPLATES = np.stack([font.templates(SPF, b).reshape(10, -1) for b in BLURS])  # (B, 10, D)


@dataclass
class Reading:
    value: int | None
    digits: str
    confidence: float  # weakest per-digit margin, 0..1 (higher is surer)
    detected_box: bool  # False if the box was placed from the layout, not seen


def _box_homography(quad: np.ndarray, name: str, scale: float, margin: float) -> np.ndarray:
    """Map image -> box-local canonical units * scale, with a margin."""
    w, h = layout.box_size(name)
    src = quad.astype(np.float32)
    dst = (layout.rect_corners((0, 0, w, h)) + margin) * scale
    return cv2.getPerspectiveTransform(src, dst.astype(np.float32))


def read_field(image: np.ndarray, hud: Hud, key: str, search: float = 3.0) -> Reading:
    f = layout.FIELDS[key]
    quad, detected = hud.box_quad(f.box)
    k = 8 * SPF / f.pitch  # warped px per canonical unit
    margin = search + 1
    M = _box_homography(quad, f.box, k, margin)
    w, h = layout.box_size(f.box)
    size = (int(np.ceil((w + 2 * margin) * k)), int(np.ceil((h + 2 * margin) * k)))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    warped = cv2.warpPerspective(gray.astype(np.float32), M, size, flags=cv2.INTER_AREA if k < 2 else cv2.INTER_LINEAR)

    tile = 8 * SPF
    steps = int(search * k)
    y_base = int(round((f.y0 + margin) * k))
    x_base = (f.x0 + margin) * k
    best = None  # (total, scores (count, 10))
    for dy in range(-steps, steps + 1):
        y = y_base + dy
        if y < 0 or y + tile > warped.shape[0]:
            continue
        # Every tile-sized window along this row, normalised, scored against
        # every template at once: (B, windows, 10). Pitch and x offset then
        # only choose which windows to add up.
        win = np.lib.stride_tricks.sliding_window_view(warped[y : y + tile], (tile, tile))[0]
        win = win.reshape(win.shape[0], -1)
        win = win - win.mean(axis=1, keepdims=True)
        win /= np.maximum(np.linalg.norm(win, axis=1, keepdims=True), 1e-6)
        sc = np.einsum("wd,btd->bwt", win, _TEMPLATES)
        best_digit = sc.max(axis=2)  # (B, windows)
        nwin = win.shape[0]
        for ps in (0.97, 1.0, 1.03, 1.06):
            pitch_px = f.pitch * k * ps
            offs = np.round(np.arange(f.count) * pitch_px).astype(int)
            xs = np.round(x_base + np.arange(-steps, steps + 1)).astype(int)
            pos = xs[:, None] + offs[None, :]  # (dx, count)
            ok = (pos[:, 0] >= 0) & (pos[:, -1] < nwin)
            if not ok.any():
                continue
            pos = pos[ok]
            totals = best_digit[:, pos].sum(axis=2)  # (B, dx)
            b, j = np.unravel_index(int(np.argmax(totals)), totals.shape)
            if best is None or totals[b, j] > best[0]:
                best = (float(totals[b, j]), sc[b, pos[j]])
    if best is None:
        return Reading(None, "", 0.0, detected)
    scores = best[1]
    order = np.argsort(-scores, axis=1)
    digits = "".join(font.DIGITS[i] for i in order[:, 0])
    top = scores[np.arange(len(scores)), order[:, 0]]
    second = scores[np.arange(len(scores)), order[:, 1]]
    conf = float(np.min(np.clip(top - second, 0, 1) * np.clip(top, 0, 1)))
    return Reading(int(digits), digits, round(conf, 3), detected)


def rectify_board(image: np.ndarray, hud: Hud, px_per_cell: int = 16) -> np.ndarray:
    """The playfield warped to a (20*px, 10*px) image, row 0 at the top."""
    s = px_per_cell / layout.CELL
    dst = layout.rect_corners(layout.GRID) * s
    M = cv2.getPerspectiveTransform(hud.board_corners().astype(np.float32), dst.astype(np.float32))
    return cv2.warpPerspective(image, M, (layout.GRID_W * px_per_cell, layout.GRID_H * px_per_cell), flags=cv2.INTER_AREA)


def board_cells(board: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Provisional occupancy: '#' filled, '.' empty, from a rectified board.

    Uses the brightness (HSV value) of each cell's centre. Filled cells in
    every level palette are much brighter than the dark well behind them.
    The falling piece counts as filled.
    """
    h, w = board.shape[:2]
    ch, cw = h / layout.GRID_H, w / layout.GRID_W
    v = cv2.cvtColor(board, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32)
    vals = np.zeros((layout.GRID_H, layout.GRID_W), dtype=np.float32)
    for r in range(layout.GRID_H):
        for c in range(layout.GRID_W):
            y0, y1 = int(r * ch + ch * 0.25), int((r + 1) * ch - ch * 0.25)
            x0, x1 = int(c * cw + cw * 0.25), int((c + 1) * cw - cw * 0.25)
            vals[r, c] = float(np.median(v[y0:y1, x0:x1]))
    thr = _threshold(vals.ravel())
    rows = ["".join("#" if vals[r, c] > thr else "." for c in range(layout.GRID_W)) for r in range(layout.GRID_H)]
    return rows, vals


def _threshold(vals: np.ndarray) -> float:
    """Otsu split of cell brightness, guarded for all-empty or all-full boards."""
    lo, hi = float(np.percentile(vals, 5)), float(np.percentile(vals, 95))
    if hi - lo < 40:  # one population only
        return 128.0 if hi < 128 else lo - 1
    v8 = np.clip(vals, 0, 255).astype(np.uint8).reshape(-1, 1)
    t, _ = cv2.threshold(v8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Otsu lands inside the empty population when the well's glass sheen
    # spreads it out. Snap to the widest gap in the values near Otsu's pick.
    s = np.sort(vals)
    gaps = np.diff(s)
    mids = (s[1:] + s[:-1]) / 2
    # A gap counts if any of it is near Otsu's pick: a wide clean gap can
    # have its midpoint well away from a low Otsu value.
    near = (s[:-1] < t + 60) & (s[1:] > t - 60)
    if near.any():
        i = int(np.argmax(np.where(near, gaps, -1)))
        return float(mids[i])
    return float(t)
