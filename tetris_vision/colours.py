"""Approximate cell colours: which of the level's three block styles each
filled cell is, and the colours of those styles as the camera saw them.

Classic mode draws every block in one of three styles, and which one depends
only on the piece type (as on the NES):

    1  white centre with a colour-A rim   T, O, I
    2  solid colour A                     J, S
    3  solid colour B                     L, Z

Colours A and B change with the level. The falling piece's style comes from
its shape. The locked cells are clustered (up to three groups) and the groups
named by their look: style 1 is the one whose centre is greyer than its rim,
and colour A is the solid colour that, mixed with that white, best explains
its rim. A group close in colour to the falling piece takes its style first.

A label that is not clear is '#': filled, style unknown. This is per frame;
the web app smooths it over time, and a piece that locks carries its style
with it. The aim is to be roughly right and cheap; a wrong style never
changes filled/empty.
"""

from __future__ import annotations

from typing import Any

import numpy as np

STYLE_OF = {"T": "1", "O": "1", "I": "1", "J": "2", "S": "2", "L": "3", "Z": "3"}
MERGE_FLOOR = 15.0  # groups closer than this (6-value feature distance) are one style
MERGE_SPREAD = 1.0  # ... or closer than this many times their spreads
SPREAD_MAX = 30.0  # a group more spread out than this is a mix of styles: not named
PIECE_NEAR = 50.0  # a cluster whose centre colour is this close to the falling piece's
TWIN = 20.0  # groups whose centre colours are this close are the same style
MEMORY_NEAR = 35.0  # a group this close to a style's recent colour is that style
MEMORY_RATE = 0.2
HOLLOW_CHROMA = 100.0  # style 1's centre is never more colourful than this
HOLLOW_SHIFT = 14.0  # style 1's rim is at least this far from its centre's colour (see _rim_shift)
HOLLOW_RATIO = 1.5  # ... and this many times further than any other group's
MIX_MARGIN = 8.0  # how much better colour A must explain style 1's rim than B
SOLID_FIT = 40.0  # a lone solid colour is A only if it explains style 1's rim this well


def _chroma(rgb: np.ndarray) -> float:
    return float(rgb.max() - rgb.min())


def cell_features(board: np.ndarray, rows: list[str]) -> dict[tuple[int, int], np.ndarray]:
    """Per filled cell: mean RGB of its centre and of its rim (6 values).

    `board` is a rectified BGR board at 16 px per cell. The centre is the
    middle 6x6 pixels; the rim is the band 2-4 px in from the cell's edge,
    without its corners (the solid blocks' shine is in the top-left one).
    """
    px = board.shape[1] // len(rows[0])
    s = px / 16
    a = lambda v: int(round(v * s))  # noqa: E731
    out = {}
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch != "#":
                continue
            cell = board[r * px:(r + 1) * px, c * px:(c + 1) * px, ::-1].astype(np.float64)
            cen = cell[a(5):a(11), a(5):a(11)].reshape(-1, 3).mean(0)
            rim = np.concatenate([
                cell[a(2):a(4), a(4):a(12)].reshape(-1, 3), cell[a(12):a(14), a(4):a(12)].reshape(-1, 3),
                cell[a(4):a(12), a(2):a(4)].reshape(-1, 3), cell[a(4):a(12), a(12):a(14)].reshape(-1, 3),
            ]).mean(0)
            out[(r, c)] = np.concatenate([cen, rim])
    return out


def _lloyd(X: np.ndarray, seeds: list[int], iters: int = 8) -> tuple[np.ndarray, np.ndarray, float]:
    C = X[seeds].copy()
    lab = np.zeros(len(X), dtype=int)
    for _ in range(iters):
        lab = np.argmin(np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2), axis=1)
        C = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(len(C))])
    lab = np.argmin(np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2), axis=1)
    return lab, C, float(np.sum((X - C[lab]) ** 2))


def _kmeans(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """k-means, deterministic: a few seedings, each a start point and then
    the point farthest from the seeds so far; the tightest result wins."""
    starts = [
        int(np.argmin(X[:, :3].max(1) - X[:, :3].min(1))),  # greyest centre
        int(np.argmax(X[:, :3].max(1) - X[:, :3].min(1))),  # most colourful centre
        int(np.argmax(X[:, 3:].max(1) - X[:, 3:].min(1))),  # most colourful rim
        int(np.argmin(X[:, 3:].sum(1))),  # darkest rim
    ]
    best = None
    for s0 in starts:
        seeds = [s0]
        while len(seeds) < min(k, len(X)):
            d = np.min([np.linalg.norm(X - X[s], axis=1) for s in seeds], axis=0)
            seeds.append(int(np.argmax(d)))
        lab, C, inertia = _lloyd(X, seeds)
        if best is None or inertia < best[2] - 1e-6:
            best = (lab, C, inertia)
    return best[0], best[1]


def _clusters(X: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[float]]:
    """k-means with k up to 3, then merging groups that aren't well apart:
    closer than MERGE_FLOOR, or than MERGE_SPREAD times their spreads (RMS
    distance to their centres) added up. Exposure squeezes the gap between
    styles, but squeezes the spread within a style with it.

    Returns labels, centres and spreads."""
    lab, _ = _kmeans(X, 3)
    groups = [[j] for j in range(int(lab.max()) + 1)]
    while len(groups) > 1:
        stats = []
        for g in groups:
            m = np.isin(lab, g)
            c = X[m].mean(0)
            stats.append((c, float(np.sqrt(np.mean(np.sum((X[m] - c) ** 2, axis=1))))))
        best = None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                d = float(np.linalg.norm(stats[i][0] - stats[j][0]))
                if (d < MERGE_FLOOR or d < MERGE_SPREAD * (stats[i][1] + stats[j][1])) and (best is None or d < best[0]):
                    best = (d, i, j)
        if not best:
            break
        _, i, j = best
        groups[i] += groups.pop(j)
    out = np.zeros(len(X), dtype=int)
    for gi, g in enumerate(groups):
        out[np.isin(lab, g)] = gi
    cents = [X[out == gi].mean(0) for gi in range(len(groups))]
    spreads = [float(np.sqrt(np.mean(np.sum((X[out == gi] - cents[gi]) ** 2, axis=1)))) for gi in range(len(groups))]
    return out, cents, spreads


def _rim_shift(c: np.ndarray) -> float:
    """How far a group's rim is from its centre's colour scaled to fit."""
    cen, rim = c[:3], c[3:]
    t = float(cen @ rim) / max(float(cen @ cen), 1e-9)
    return float(np.linalg.norm(rim - t * cen))


def _mix_residual(rim: np.ndarray, white: np.ndarray, colour: np.ndarray) -> float:
    """How badly rim = a*colour + b*white fits, with a, b >= 0."""
    A = np.stack([colour, white], axis=1)
    coef, *_ = np.linalg.lstsq(A, rim, rcond=None)
    if coef[0] >= 0 and coef[1] >= 0:
        return float(np.linalg.norm(rim - A @ coef))
    # The best fit is on an edge: one term alone.
    best = float(np.linalg.norm(rim))
    for v in (colour, white):
        t = max(0.0, float(v @ rim) / max(float(v @ v), 1e-9))
        best = min(best, float(np.linalg.norm(rim - t * v)))
    return best


def _name_clusters(cents: list[np.ndarray], hint: tuple[np.ndarray, str] | None, memory: dict | None = None) -> list[str]:
    """Style for each cluster of locked cells ('#' if unclear). `hint`: the
    falling piece's mean centre colour and its style. `memory`: style -> the
    centre colour it had in recent frames at this level, if known."""
    names = ["#"] * len(cents)
    # Style 1 is the group whose rim least looks like a darker copy of its
    # centre: a solid block's rim is its own colour dimmed by blur, but style
    # 1's rim is colour A around a white centre. (Its centre may look any
    # tint of white, as the camera's white balance has it.)
    shift = [_rim_shift(c) for c in cents]
    g = int(np.argmax(shift))
    second = max((shift[i] for i in range(len(cents)) if i != g), default=0.0)
    if shift[g] >= HOLLOW_SHIFT and shift[g] >= HOLLOW_RATIO * second and _chroma(cents[g][:3]) < HOLLOW_CHROMA:
        names[g] = "1"
    rest = [i for i, n in enumerate(names) if n == "#"]
    if "1" in names and rest:
        hollow = cents[names.index("1")]
        res = {i: _mix_residual(hollow[3:], hollow[:3], cents[i][:3]) for i in rest}
        order = sorted(rest, key=lambda i: res[i])
        if len(order) > 1:
            # Only if one explains the rim clearly better.
            if res[order[1]] - res[order[0]] > MIX_MARGIN:
                names[order[0]], names[order[1]] = "2", "3"
        elif res[order[0]] < SOLID_FIT:
            names[order[0]] = "2"
    # What the looks leave open, the falling piece may settle: the nearest
    # unnamed group by centre colour, if its style is still free.
    # (Several groups can share a centre colour when their rims differ, say
    # at the board's edge: they all take it, if they are the only ones near.)
    ctr = lambda i, j: float(np.linalg.norm(cents[i][:3] - cents[j][:3]))  # noqa: E731
    if hint is not None and "#" in names and hint[1] not in names:
        near = [i for i, c in enumerate(cents) if float(np.linalg.norm(c[:3] - hint[0])) < PIECE_NEAR]
        if near and all(names[i] == "#" for i in near) and all(ctr(i, j) < TWIN for i in near for j in near):
            for i in near:
                names[i] = hint[1]
    # A group whose centre matches one named group's (and no other's) is that
    # style too.
    for i in range(len(cents)):
        if names[i] != "#":
            continue
        close = {names[j] for j in range(len(cents)) if names[j] != "#" and ctr(i, j) < TWIN}
        far = all(ctr(i, j) > 2 * TWIN for j in range(len(cents)) if names[j] != "#" and names[j] not in close)
        if len(close) == 1 and far:
            names[i] = close.pop()
    # What recent frames saw: a group close to one remembered style's colour
    # and clearly closer to it than to the others.
    for i in range(len(cents)):
        if names[i] != "#" or not memory:
            continue
        d = sorted((float(np.linalg.norm(cents[i][:3] - np.asarray(v))), st) for st, v in memory.items())
        if d[0][0] < MEMORY_NEAR and (len(d) == 1 or d[1][0] - d[0][0] > 15):
            names[i] = d[0][1]
    # One solid style named and one group left that doesn't look like style
    # 1: the other solid style.
    rest = [i for i, n in enumerate(names) if n == "#"]
    free = [s for s in ("2", "3") if s not in names]
    if len(rest) == 1 and len(free) == 1 and ("1" in names or shift[rest[0]] < HOLLOW_SHIFT):
        names[rest[0]] = free[0]
    return names


def cell_styles(feats: dict[tuple[int, int], np.ndarray], rows: list[str], piece: dict | None = None, memory: dict | None = None) -> list[str]:
    """Board rows with each filled cell as '1', '2', '3' or '#' (unknown).
    `memory`: style -> recent centre colour (see remember)."""
    style = {}
    pcells = set()
    hint = None
    if piece:
        pcells = {tuple(c) for c in piece["cells"]}
        st = STYLE_OF[piece["type"]]
        for k in pcells:
            style[k] = st
        f = [feats[k][:3] for k in pcells if k in feats]
        if f:
            hint = (np.mean(f, axis=0), st)
    left = [k for k in sorted(feats) if k not in pcells]
    if left:
        X = np.array([feats[k] for k in left])
        lab, cents, spreads = _clusters(X)
        names = _name_clusters(cents, hint, memory)
        names = [n if sp <= SPREAD_MAX else "#" for n, sp in zip(names, spreads)]
        for i, k in enumerate(left):
            style[k] = names[lab[i]]
    return ["".join(style.get((r, c), "#") if ch == "#" else "." for c, ch in enumerate(row)) for r, row in enumerate(rows)]


def palette_colours(styles: list[str], feats: dict) -> dict[str, list[int]]:
    """Mean centre colour (RGB) of each style seen in this frame."""
    out = {}
    for s in ("1", "2", "3"):
        f = [feats[(r, c)][:3] for r, row in enumerate(styles) for c, ch in enumerate(row) if ch == s and (r, c) in feats]
        if f:
            out[s] = [int(round(v)) for v in np.mean(f, axis=0)]
    return out


def remember(memory: dict | None, palette: dict[str, list[int]], level: int | None) -> dict:
    """Update a board's colour memory ({"level": ..., "colours": style ->
    RGB}) from this frame's palette. A new level (read with confidence)
    starts it afresh, since the colours change with the level."""
    if memory is None or (level is not None and memory.get("level") not in (None, level)):
        memory = {"level": level, "colours": {}}
    if level is not None:
        memory["level"] = level
    cols = memory["colours"]
    for st, rgb in palette.items():
        old = cols.get(st)
        cols[st] = list(rgb) if old is None else [o + (n - o) * MEMORY_RATE for o, n in zip(old, rgb)]
    return memory
