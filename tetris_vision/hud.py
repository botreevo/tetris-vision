"""Fit the canonical HUD layout to detected box quads, once per player."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import layout


@dataclass(eq=False)
class Hud:
    H: np.ndarray  # canonical layout -> image
    boxes: dict[str, np.ndarray] = field(default_factory=dict)  # detected quads by box name
    rms: float = 0.0  # corner residual of the fit, image px
    board: np.ndarray | None = None  # refined playfield corners, if refined
    frame_score: float = 0.0  # how well the frame matched during refinement

    def project(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def board_corners(self) -> np.ndarray:
        """Playfield corners in the image: TL, TR, BR, BL."""
        if self.board is not None:
            return self.board
        return self.project(layout.rect_corners(layout.GRID))

    def box_quad(self, name: str) -> tuple[np.ndarray, bool]:
        """The box's image quad: detected if available, else projected."""
        if name in self.boxes:
            return self.boxes[name], True
        return self.project(layout.rect_corners(layout.BOXES[name])), False


def _aspect(q: np.ndarray) -> float:
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    return w / max(h, 1e-6)


def _min_side(q: np.ndarray) -> float:
    return float(np.min(np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)))


def _match(H: np.ndarray, quads: list[np.ndarray], used: set[int]) -> dict[str, tuple[int, float]]:
    """For each layout box, the closest unused quad within tolerance."""
    out: dict[str, tuple[int, float]] = {}
    taken: set[int] = set()
    for name, rect in layout.BOXES.items():
        p = cv2.perspectiveTransform(layout.rect_corners(rect).reshape(-1, 1, 2), H).reshape(-1, 2)
        tol = max(2.0, 0.18 * _min_side(p))
        best = None
        for i, q in enumerate(quads):
            if i in used or i in taken:
                continue
            err = float(np.max(np.linalg.norm(q - p, axis=1)))
            if err < tol and (best is None or err < best[1]):
                best = (i, err)
        if best is not None:
            out[name] = best
            taken.add(best[0])
    return out


def _sane(H: np.ndarray) -> bool:
    g = cv2.perspectiveTransform(layout.rect_corners(layout.GRID).reshape(-1, 1, 2), H).reshape(-1, 2)
    if not cv2.isContourConvex(g.astype(np.float32)):
        return False
    return cv2.contourArea(g.astype(np.float32)) > 400


TOP = {"lines", "score"}
BOTTOM = {"level", "time"}


def _refit(matches: dict[str, tuple[int, float]], quads: list[np.ndarray]) -> np.ndarray | None:
    """Least-squares fit to every matched corner.

    A full homography needs boxes both above and below the middle of the
    board; boxes on one side only leave its perspective unconstrained, and it
    extrapolates badly down the board. In that case fit an affine map.
    """
    src = np.concatenate([layout.rect_corners(layout.BOXES[n]) for n in matches])
    dst = np.concatenate([quads[i] for i, _ in matches.values()])
    names = set(matches)
    if names & TOP and names & BOTTOM:
        H, _ = cv2.findHomography(src, dst, 0)
        return H
    X = np.c_[src, np.ones(len(src))]
    A, *_ = np.linalg.lstsq(X, dst, rcond=None)
    return np.vstack([A.T, [0, 0, 1]])


def fit_huds(quads: list[np.ndarray], min_boxes: int = 2, max_players: int = 4) -> list[Hud]:
    huds: list[Hud] = []
    used: set[int] = set()
    for _ in range(max_players):
        best = None  # (score, -err, H, matches)
        for i, q in enumerate(quads):
            if i in used:
                continue
            a = _aspect(q)
            for name, rect in layout.BOXES.items():
                model = layout.rect_corners(rect)
                ratio = a / _aspect(model)
                if not 0.6 < ratio < 1.6:
                    continue
                H = cv2.getPerspectiveTransform(model.astype(np.float32), q.astype(np.float32))
                if not _sane(H):
                    continue
                m = _match(H, quads, used)
                if name not in m:
                    continue
                key = (len(m), -sum(e for _, e in m.values()))
                if best is None or key > best[0]:
                    best = (key, H, m)
        if best is None or best[0][0] < min_boxes:
            break
        _, H, m = best
        for _ in range(3):
            H2 = _refit(m, quads)
            if H2 is None or not _sane(H2):
                break
            m2 = _match(H2, quads, used)
            if len(m2) < len(m):
                break
            H, m = H2, m2
        src = np.concatenate([layout.rect_corners(layout.BOXES[n]) for n in m])
        dst = np.concatenate([quads[i] for i, _ in m.values()])
        proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
        rms = float(np.sqrt(np.mean(np.sum((proj - dst) ** 2, axis=1))))
        huds.append(Hud(H=H, boxes={n: quads[i] for n, (i, _) in m.items()}, rms=rms))
        used |= {i for i, _ in m.values()}
    huds = _merge_overlapping(huds)
    huds.sort(key=lambda h: float(h.board_corners()[:, 0].mean()))
    _share_perspective(huds)
    return huds


def _merge_overlapping(huds: list[Hud]) -> list[Hud]:
    """Join HUDs that are one player's, fitted from different boxes.

    With small or blurry boxes the first fit can match only some of a
    player's boxes (say lines and score), and a later round fits the rest
    (level, next, time) as a second player in the same place. Two boards
    can't overlap, so pool their boxes and fit once.
    """
    out: list[Hud] = []
    for h in huds:
        c = h.board_corners().mean(axis=0)
        for i, o in enumerate(out):
            oc = o.board_corners().mean(axis=0)
            inside = cv2.pointPolygonTest(o.board_corners().astype(np.float32), (float(c[0]), float(c[1])), False) >= 0
            inside |= cv2.pointPolygonTest(h.board_corners().astype(np.float32), (float(oc[0]), float(oc[1])), False) >= 0
            if inside:
                merged = _fit_boxes({**h.boxes, **o.boxes})
                if merged is not None:
                    out[i] = merged
                break
        else:
            out.append(h)
    return out


def _fit_boxes(boxes: dict[str, np.ndarray]) -> Hud | None:
    names = list(boxes)
    quads = [boxes[n] for n in names]
    m = {n: (i, 0.0) for i, n in enumerate(names)}
    H = _refit(m, quads)
    if H is None or not _sane(H):
        return None
    src = np.concatenate([layout.rect_corners(layout.BOXES[n]) for n in names])
    dst = np.concatenate(quads)
    proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((proj - dst) ** 2, axis=1))))
    return Hud(H=H, boxes=dict(boxes), rms=rms)


def _translate(d: np.ndarray) -> np.ndarray:
    return np.array([[1, 0, d[0]], [0, 1, d[1]], [0, 0, 1]], dtype=np.float64)


def _share_perspective(huds: list[Hud]) -> None:
    """Give players with too few boxes the perspective of the others.

    All players' HUDs lie on the same screen, so one homography maps the
    whole screen, with each player's layout translated within it. A player
    whose own boxes are all above (or all below) the board gets their H
    from that joint fit instead of an affine guess.
    """
    weak = [h for h in huds if not (set(h.boxes) & TOP and set(h.boxes) & BOTTOM)]
    strong = [h for h in huds if all(h is not w for w in weak)]
    if not weak or not strong:
        return
    ref = max(strong, key=lambda h: (len(h.boxes), -h.rms))
    Hj = ref.H
    offsets = {id(h): np.zeros(2) for h in huds}
    for _ in range(3):
        Hinv = np.linalg.inv(Hj)
        src, dst = [], []
        for h in huds:
            canon = np.concatenate([layout.rect_corners(layout.BOXES[n]) for n in h.boxes])
            img = np.concatenate([h.boxes[n] for n in h.boxes])
            back = cv2.perspectiveTransform(img.reshape(-1, 1, 2), Hinv).reshape(-1, 2)
            d = np.mean(back - canon, axis=0) if h is not ref else np.zeros(2)
            offsets[id(h)] = d
            src.append(canon + d)
            dst.append(img)
        H2, _ = cv2.findHomography(np.concatenate(src), np.concatenate(dst), 0)
        if H2 is None:
            return
        Hj = H2
    for h in weak:
        h.H = Hj @ _translate(offsets[id(h)])
