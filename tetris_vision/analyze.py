"""Whole-frame analysis: find every player's HUD and read it."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .hud import BOTTOM, Hud, fit_huds
from .quads import find_quads
from .read import board_cells, read_field, rectify_board
from .pieces import read_next, split_piece, with_piece
from .colours import cell_features, cell_styles, palette_colours, remember
from .refine import refine_bottom

MAX_SIDE = 1920  # larger photos are downscaled for box detection
# Readings with confidence below these are flagged not ok. On simulated
# phone photos, readings above them were right 90% (score) and 96-100%
# (lines, level) of the time.
CONFIDENT = {"score": 0.02, "lines": 0.05, "level": 0.05}


def detect(image: np.ndarray) -> list[Hud]:
    """Find player HUDs. Detection runs on a downscaled copy of big photos."""
    h, w = image.shape[:2]
    s = min(1.0, MAX_SIDE / max(h, w))
    small = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else image
    huds = fit_huds(find_quads(small))
    if s < 1:
        S = np.diag([1 / s, 1 / s, 1.0])
        for hud in huds:
            hud.H = S @ hud.H
            hud.boxes = {k: q / s for k, q in hud.boxes.items()}
            hud.rms /= s
    for hud in huds:
        # With no box below the middle of the board, the fit cannot see
        # perspective down there; use the frame to fix the bottom corners.
        if not set(hud.boxes) & BOTTOM:
            hud.board, hud.frame_score = refine_bottom(image, hud.board_corners())
    return huds


def analyze(image: np.ndarray, huds: list[Hud] | None = None, cells: bool = True, memories: list | None = None) -> dict[str, Any]:
    """`memories`: per player, colour memory carried between video frames
    (see colours.remember); updated in place."""
    if huds is None:
        huds = detect(image)
    players = []
    for hud in huds:
        p: dict[str, Any] = {
            "board_corners": np.round(hud.board_corners(), 1).tolist(),
            "boxes_seen": sorted(hud.boxes),
            "fit_rms_px": round(hud.rms, 2),
        }
        for key in ("score", "lines", "level"):
            r = read_field(image, hud, key)
            p[key] = r.value
            p[f"{key}_confidence"] = r.confidence
            p[f"{key}_ok"] = r.confidence >= CONFIDENT[key]
        p["next"] = read_next(image, hud.box_quad("next")[0])
        if cells:
            img = rectify_board(image, hud)
            rows, vals = board_cells(img)
            board, piece = split_piece(rows, vals)
            rows = with_piece(board, piece)  # less any trail the piece left
            feats = cell_features(img, rows)
            p["cells"] = rows  # everything filled, falling piece included
            p["board"] = board  # locked cells only
            p["piece"] = piece  # falling piece, or None
            i = len(players)
            mem = memories[i] if memories is not None and i < len(memories) else None
            p["styles"] = cell_styles(feats, rows, piece, mem and mem["colours"])  # cells as 1/2/3, '#' unsure
            p["palette"] = palette_colours(p["styles"], feats)  # style -> RGB
            if memories is not None:
                while len(memories) <= i:
                    memories.append(None)
                memories[i] = remember(mem, p["palette"], p["level"] if p["level_ok"] else None)
        players.append(p)
    return {"width": image.shape[1], "height": image.shape[0], "players": players}


def overlay(image: np.ndarray, huds: list[Hud], result: dict[str, Any]) -> np.ndarray:
    """Draw board outlines, seen/assumed boxes and readings for checking."""
    out = image.copy()
    t = max(1, round(max(image.shape[:2]) / 700))
    for hud, p in zip(huds, result["players"]):
        from . import layout

        for name in layout.BOXES:
            q, seen = hud.box_quad(name)
            col = (0, 220, 0) if seen else (0, 160, 255)
            cv2.polylines(out, [np.round(q).astype(np.int32)], True, col, t)
        g = hud.board_corners()
        cv2.polylines(out, [np.round(g).astype(np.int32)], True, (255, 80, 255), t + 1)
        for pt in g:
            cv2.circle(out, tuple(int(v) for v in np.round(pt)), 3 * t, (0, 255, 255), -1)
        label = f"score {p['score']}  lines {p['lines']}  lv {p['level']}"
        org = (int(g[3][0]), int(g[3][1] + 22 * t))
        cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, (0, 0, 0), 3 * t)
        cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, (255, 255, 255), t)
    return out
