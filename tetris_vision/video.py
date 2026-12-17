"""Run the frame analyser over a video and turn readings into game events."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import cv2
import numpy as np

from .analyze import analyze, detect


def frames(path: str, fps: float) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (seconds, frame) sampled at about `fps`."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise OSError(f"cannot open video {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(src_fps / fps)))
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            yield i / src_fps, frame
        i += 1
    cap.release()


@dataclass
class Stable:
    """Accept a new value only after it has been read `hold` times in a row.

    `since` is when the accepted value first appeared.
    """

    hold: int = 3
    value: Any = None
    since: float | None = None
    _cand: Any = None
    _count: int = 0
    _cand_since: float | None = None

    def update(self, v: Any, t: float = 0.0, plausible: Callable[[Any, Any], bool] | None = None) -> bool:
        """Feed a reading; return True if the accepted value changed.

        A change `plausible(old, new)` rejects must also be read for DOUBT
        seconds running, so a misread digit doesn't become an event.
        """
        if v is None:
            return False
        if v == self.value:
            self._cand, self._count = None, 0
            return False
        if v == self._cand:
            self._count += 1
        else:
            self._cand, self._count, self._cand_since = v, 1, t
        doubtful = self.value is not None and plausible is not None and not plausible(self.value, v)
        if self._count >= self.hold and not (doubtful and t - self._cand_since < DOUBT):
            self.value, self.since = v, self._cand_since
            self._cand, self._count = None, 0
            return True
        return False


DOUBT = 1.5  # seconds; see Stable

GAIN_WINDOW = 2.0  # seconds; see PlayerTrack
EARLY = 0.5


def lines_ok(old: int, v: int) -> bool:
    """Lines go up by 1-4, or back to 0 in a new game."""
    return 0 < v - old <= 4 or v == 0


def score_ok(level: int | None):
    """The score goes up by at most a tetris at this level plus soft drops, or restarts near 0."""
    return lambda old, v: 0 < v - old <= 1200 * ((29 if level is None else level) + 1) + 1000 or v < 1000


def level_ok(lines: int | None):
    """The level goes up by one, or anywhere early in a game."""
    return lambda old, v: v == old + 1 or (lines or 0) < 10


@dataclass
class PlayerTrack:
    """Stable readings and clear events for one player.

    A clear's score gain is the first score change that appeared on screen
    from EARLY seconds before the lines changed to GAIN_WINDOW after, minus
    the score before it. Event times are when changes first appeared.
    """

    score: Stable = field(default_factory=Stable)
    lines: Stable = field(default_factory=Stable)
    level: Stable = field(default_factory=Stable)
    events: list[dict[str, Any]] = field(default_factory=list)
    _last_lines: int | None = None
    _score_hist: list[tuple[float, int]] = field(default_factory=list)
    _pending: dict[str, Any] | None = None

    def _fill(self, ev: dict[str, Any]) -> bool:
        h = self._score_hist
        for i, (t, _) in enumerate(h):
            if ev["t"] - EARLY <= t <= ev["t"] + GAIN_WINDOW:
                if i == 0:
                    return False
                ev["score_gain"] = h[i][1] - h[i - 1][1]
                return True
        return False

    def update(self, t: float, p: dict[str, Any]) -> None:
        if self.score.update(p.get("score"), t, score_ok(self.level.value)):
            self._score_hist = (self._score_hist + [(self.score.since, self.score.value)])[-64:]
            if self._pending is not None and self._fill(self._pending):
                self._pending = None
        if self._pending is not None and t - self._pending["t"] > GAIN_WINDOW:
            self._pending = None
        self.level.update(p.get("level"), t, level_ok(self.lines.value))
        if self.lines.update(p.get("lines"), t, lines_ok):
            new, old, at = self.lines.value, self._last_lines, round(self.lines.since, 2)
            if old is not None and new < old:
                self.events.append({"t": at, "type": "new_game"})
            elif old is not None and new > old:
                ev = {"t": at, "type": "clear", "lines": new - old, "total_lines": new, "level": self.level.value, "score_gain": None}
                if not self._fill(ev):
                    self._pending = ev
                self.events.append(ev)
            self._last_lines = new

    def summary(self) -> dict[str, Any]:
        clears = [e for e in self.events if e["type"] == "clear"]
        # Only the last game, if the video holds several.
        starts = [i for i, e in enumerate(self.events) if e["type"] == "new_game"]
        if starts:
            last = self.events[starts[-1] + 1 :]
            clears = [e for e in last if e["type"] == "clear"]
        counts = {k: sum(1 for e in clears if e["lines"] == k) for k in (1, 2, 3, 4)}
        total = sum(e["lines"] for e in clears)
        return {
            "final_score": self.score.value,
            "final_lines": self.lines.value,
            "final_level": self.level.value,
            "clears": {"single": counts[1], "double": counts[2], "triple": counts[3], "tetris": counts[4]},
            "tetris_rate": round(4 * counts[4] / total, 3) if total else None,
            "events": self.events,
        }


def run(
    path: str,
    fps: float = 10.0,
    redetect_every: float = 2.0,
    moving: bool = False,
    out=None,
    cells: bool = True,
) -> dict[str, Any]:
    """Analyse a video. Writes one JSON line per sample to `out` if given."""
    huds = None
    last_detect = -1e9
    tracks: list[PlayerTrack] = []
    memories: list = []  # per player: recent block colours (colours.remember)
    for t, frame in frames(path, fps):
        if huds is None or moving or t - last_detect >= redetect_every or not huds:
            new = detect(frame)
            # Keep the previous fit if this frame lost a player (e.g. a flash).
            if new and (huds is None or len(new) >= len(huds)):
                huds = new
            last_detect = t
        if not huds:
            continue
        res = analyze(frame, huds, cells=cells, memories=memories)
        while len(tracks) < len(res["players"]):
            tracks.append(PlayerTrack())
        for tr, p in zip(tracks, res["players"]):
            tr.update(t, p)
        if out is not None:
            out.write(json.dumps({"t": round(t, 3), **res}) + "\n")
    return {"players": [tr.summary() for tr in tracks]}
