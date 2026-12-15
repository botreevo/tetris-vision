"""Find bright rectangular outlines (the HUD boxes) as quadrilaterals.

The HUD boxes in Classic Score Attack are drawn with a bright double border on
a dark fill. Thresholding at a few levels and taking the convex four-sided
holes finds them reliably, including under perspective. Corners are refined
by fitting a line to each side of the contour and intersecting neighbours.
"""

from __future__ import annotations

import cv2
import numpy as np


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left.

    Assumes the camera is roughly upright (rotation well under 45 degrees).
    """
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]  # clockwise in image coords, starting near -pi (left)
    # Rotate so the first point is the one with the smallest x+y (top-left).
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)


def _refine(contour: np.ndarray, approx: np.ndarray) -> np.ndarray | None:
    """Fit a line to each side of the contour and intersect adjacent sides."""
    pts = contour.reshape(-1, 2).astype(np.float64)
    corners = order_corners(approx)
    lines = []
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        d = b - a
        length = np.hypot(*d)
        if length < 4:
            return None
        n = np.array([-d[1], d[0]]) / length
        # Points close to this side and away from its ends.
        rel = pts - a
        t = rel @ d / (length * length)
        dist = np.abs(rel @ n)
        sel = pts[(t > 0.1) & (t < 0.9) & (dist < max(2.0, 0.05 * length))]
        if len(sel) < 3:
            sel = np.array([a, b])
        vx, vy, x0, y0 = cv2.fitLine(sel.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        m = np.array([d1, -d2]).T
        if abs(np.linalg.det(m)) < 1e-6:
            return None
        s = np.linalg.solve(m, p2 - p1)
        out.append(p1 + s[0] * d1)
    out = np.array(out)
    # Reject refinements that moved a corner implausibly far.
    if np.max(np.linalg.norm(out - corners, axis=1)) > 0.25 * np.min(
        np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
    ):
        return corners
    return out


def find_quads(image: np.ndarray, min_area: float = 120.0) -> list[np.ndarray]:
    """Return candidate box interiors as ordered (4, 2) corner arrays."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape
    max_area = 0.25 * h * w
    masks = []
    hi = float(np.percentile(gray, 99.5))
    for frac in (0.45, 0.6, 0.75, 0.88):
        masks.append((gray > frac * hi).astype(np.uint8) * 255)
    # Local thresholds survive glare and bright objects elsewhere in a photo.
    for div in (60, 25):
        block = max(15, (min(h, w) // div) | 1)
        for c in (-8, -20):
            masks.append(cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block, c))

    found: list[np.ndarray] = []
    for m in masks:
        contours, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hier is None:
            continue
        for i, c in enumerate(contours):
            if hier[0][i][3] < 0:  # only holes: the dark interior of a box
                continue
            area = cv2.contourArea(c)
            if area < min_area or area > max_area:
                continue
            approx = cv2.approxPolyDP(c, 0.03 * cv2.arcLength(c, True), True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            # The hole should fill most of its quad (rules out ragged shapes).
            if area < 0.85 * cv2.contourArea(approx):
                continue
            q = _refine(c, approx)
            if q is not None:
                found.append(q)
    return _dedupe(found)


def _dedupe(quads: list[np.ndarray]) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    groups: list[list[np.ndarray]] = []
    for q in quads:
        size = np.sqrt(cv2.contourArea(q.astype(np.float32)))
        for g in groups:
            if np.max(np.linalg.norm(g[0] - q, axis=1)) < 0.08 * size:
                g.append(q)
                break
        else:
            groups.append([q])
    for g in groups:
        out.append(np.median(np.array(g), axis=0))
    return out
