"""Fix the bottom of the playfield against the board frame.

When only the boxes above the board (LINES, SCORE) are found, the HUD fit
puts the top corners in the right place but cannot see perspective lower
down, so the bottom corners can drift by up to a cell. The frame fixes that:
on the left, right and bottom it has a bright inner strip 7 units wide,
separated from the grid by a one-unit dark gap. We find those strips in a
view rectified by the current estimate, then rebuild the bottom corners.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import layout

S = 2.0  # rectified px per unit
MARGIN = 24.0  # units around the grid
PASSES = (20.0, 6.0, 3.0)  # search half-widths, units, for successive passes
# From the grid edge outward: gap, strip, dark. The grid side is left out
# because stacked cells there may be bright or dark.
PATTERN = [(0, 1, -1.0), (1, 8, 1.0), (8, 10, -1.0)]
_XS = np.arange(0, 10, 1 / S)
TEMPLATE = sum(np.where((_XS >= a) & (_XS < b), v, 0.0) for a, b, v in PATTERN)
TEMPLATE = TEMPLATE - TEMPLATE.mean()


def _locate(profile: np.ndarray, first_out: int, outward: int, search: float) -> tuple[float, float]:
    """(offset in units, + = outward; correlation) of the frame strip.

    first_out is the expected index of the first pixel outside the grid.
    """
    if outward < 0:
        profile = profile[::-1]
        first_out = len(profile) - 1 - first_out
    n = len(TEMPLATE)
    best = (0.0, -1.0)
    for d in np.arange(-search, search + 1e-9, 1 / S):
        start = int(round(first_out + d * S))
        if start < 0 or start + n > len(profile):
            continue
        seg = profile[start : start + n] - profile[start : start + n].mean()
        den = np.linalg.norm(seg) * np.linalg.norm(TEMPLATE)
        if den > 1e-6:
            c = float(seg @ TEMPLATE / den)
            if c > best[1]:
                best = (float(d), c)
    return best


def _meet(p1, q1, p2, q2) -> np.ndarray:
    d1, d2 = q1 - p1, q2 - p2
    s = np.linalg.solve(np.array([d1, -d2]).T, p2 - p1)
    return p1 + s[0] * d1


def refine_bottom(image: np.ndarray, corners: np.ndarray, min_score: float = 0.6) -> tuple[np.ndarray, float]:
    """Return corners with BR and BL rebuilt from the frame, and the match score.

    Runs a wide search first, then narrower ones on the corrected view. The
    input corners come back unchanged if any strip matches poorly.
    """
    out = corners
    score = 0.0
    for search in PASSES:
        new, score = _pass(image, out, search)
        if score < min_score:
            return corners, score
        out = new
    return out, score


def _pass(image: np.ndarray, corners: np.ndarray, search: float) -> tuple[np.ndarray, float]:
    gw, gh = layout.CELL * layout.GRID_W, layout.CELL * layout.GRID_H
    dst = (layout.rect_corners((0, 0, gw, gh)) + MARGIN) * S
    M = cv2.getPerspectiveTransform(corners.astype(np.float32), dst.astype(np.float32))
    size = (int((gw + 2 * MARGIN) * S), int((gh + 2 * MARGIN) * S))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    view = cv2.warpPerspective(gray, M, size, flags=cv2.INTER_AREA).astype(np.float32)

    def px(u: float) -> int:
        return int(round((u + MARGIN) * S))

    # Side strips over the lower half of the board.
    band = np.median(view[px(gh * 0.55) : px(gh * 0.95), :], axis=0)
    dl, sl = _locate(band, px(0) - 1, -1, search)
    dr, sr = _locate(band, px(gw), +1, search)
    # Bottom strip, measured under the left and right halves.
    bottoms = []
    scores = [sl, sr]
    for a, b in ((0.05, 0.5), (0.5, 0.95)):
        prof = np.median(view[:, px(gw * a) : px(gw * b)], axis=1)
        db, sb = _locate(prof, px(gh), +1, search)
        bottoms.append(np.array([gw * (a + b) / 2, gh + db]))
        scores.append(sb)
    score = float(min(scores))

    tl, tr = np.array([0.0, 0.0]), np.array([gw, 0.0])
    yc = gh * 0.75
    left_pt, right_pt = np.array([-dl, yc]), np.array([gw + dr, yc])
    bl = _meet(tl, left_pt, bottoms[0], bottoms[1])
    br = _meet(tr, right_pt, bottoms[0], bottoms[1])
    units = np.array([tl, tr, br, bl])
    out = cv2.perspectiveTransform(((units + MARGIN) * S).reshape(-1, 1, 2), np.linalg.inv(M)).reshape(-1, 2)
    out[:2] = corners[:2]
    return out, score
