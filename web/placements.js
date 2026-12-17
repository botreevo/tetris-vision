// Piece placements from a recording: each locked board, the piece placed on
// it, and the board after (with any lines that piece cleared). Where a change
// can't be explained by one piece, the chain breaks and a new sequence starts
// from the next board that holds still.
//
//   TVPlacements.extract(rec, player = 0) -> { sequences: [...], frames, ... }
//
// rec is TVRecording.open(bytes) (or anything with count, times, entry(i)).
// Works in browsers (window.TVPlacements) and Node (require).
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.TVPlacements = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const W = 10, H = 20;
  const HOLD = 3; // frames a cell must read the other way before the board changes
  const STILL = 0.5; // seconds a board must hold still to start a sequence
  const LOST = 2.5; // seconds without an explanation before the chain breaks
  const SLACK = 2; // cells an explained board may differ from what was seen
  const SETTLE = 0.2; // seconds a changed board must hold still before it is explained

  // Every orientation of every tetromino, as cell lists with top-left at 0,0.
  const BASE = { I: ["####"], O: ["##", "##"], T: ["###", ".#."], S: [".##", "##."], Z: ["##.", ".##"], J: ["###", "..#"], L: ["###", "#.."] };
  const SHAPES = [];
  {
    const seen = new Set();
    for (const [type, rows] of Object.entries(BASE)) {
      let cur = [];
      rows.forEach((row, r) => [...row].forEach((v, c) => v === "#" && cur.push([r, c])));
      for (let i = 0; i < 4; i++) {
        cur = cur.map(([r, c]) => [c, -r]);
        const r0 = Math.min(...cur.map((p) => p[0])), c0 = Math.min(...cur.map((p) => p[1]));
        cur = cur.map(([r, c]) => [r - r0, c - c0]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
        const key = type + JSON.stringify(cur);
        if (!seen.has(key)) { seen.add(key); SHAPES.push({ type, cells: cur }); }
      }
    }
  }

  // Boards here are Uint8Array(200) of 0/1, index r * 10 + c.
  const toBits = (rows) => Uint8Array.from(rows.join(""), (ch) => (ch === "." ? 0 : 1));
  const toRows = (b) => Array.from({ length: H }, (_, r) => Array.from(b.subarray(r * W, r * W + W), (v) => (v ? "#" : ".")).join(""));
  const diff = (a, b) => { let n = 0; for (let i = 0; i < 200; i++) n += a[i] !== b[i]; return n; };
  const count = (a) => a.reduce((s, v) => s + v, 0);

  // Remove full rows; returns [board, rows cleared].
  function clearRows(b) {
    const keep = [];
    let cleared = 0;
    for (let r = 0; r < H; r++) {
      const row = b.subarray(r * W, r * W + W);
      if (row.every((v) => v)) cleared++;
      else keep.push(row);
    }
    if (!cleared) return [b, 0];
    const out = new Uint8Array(200);
    keep.forEach((row, i) => out.set(row, (i + cleared) * W));
    return [out, cleared];
  }

  // The placements of one piece on `from` that best explain `seen`: each
  // piece must sit on the floor or the stack (pieces lock when they land),
  // after which full rows clear. Returns the best fits, cheapest first.
  function explain(from, seen, hint) {
    const fits = [];
    for (const s of SHAPES)
      for (let r0 = 0; r0 < H; r0++)
        for (let c0 = 0; c0 < W; c0++) {
          const cells = s.cells.map(([r, c]) => [r + r0, c + c0]);
          if (cells.some(([r, c]) => r >= H || c >= W || from[r * W + c])) continue;
          if (!cells.some(([r, c]) => r + 1 >= H || from[(r + 1) * W + c])) continue;
          const b = from.slice();
          for (const [r, c] of cells) b[r * W + c] = 1;
          const [after, lines] = clearRows(b);
          const d = diff(after, seen);
          if (d > SLACK) continue;
          // The piece last seen falling is good evidence: a different type
          // costs as much as two mismatched cells, and landing somewhere
          // other than straight below where it was seen costs one.
          const miss = hint ? (hint.type !== s.type ? 2 : below(hint.cells, cells) ? 0 : 1) : 0;
          fits.push({ type: s.type, cells, lines, after, d, miss, cost: d + miss });
        }
    fits.sort((a, b) => a.cost - b.cost || a.d - b.d);
    return fits;
  }

  // Whether `cells` are `seen` moved straight down (0 or more rows).
  function below(seen, cells) {
    const key = (cs) => cs.map(([r, c]) => r * W + c).sort((a, b) => a - b).join();
    const want = key(cells);
    for (let k = 0; k < H; k++) {
      const moved = seen.map(([r, c]) => [r + k, c]);
      if (moved.some(([r]) => r >= H)) return false;
      if (key(moved) === want) return true;
    }
    return false;
  }

  // Follows one player's boards frame by frame. push({ t, board, unsure,
  // piece }) returns the board to show: while a sequence holds, the board
  // its placements explain, so vision noise can't change it; otherwise the
  // seen board, debounced. `unsure` lists cells (r * 10 + c) vision couldn't
  // call; they keep their last value. When the seen board stops matching
  // and nothing explains it for LOST seconds, the sequence ends and the
  // frames since it stopped matching are gone through again to start the
  // next one. (A shorter wait for big changes broke chains at tetrises.)
  class Follow {
    // onPlace(placement), if set, is called as each placement is found (after a
    // restart, possibly for frames already pushed).
    constructor(onPlace = null) { this.sequences = []; this.onPlace = onPlace; this.reset(); }
    reset() {
      this.seq = null; // the sequence being built
      this.board = null; // its current board (as explained, not as seen)
      this.shown = null; this.flip = new Uint8Array(200); // debounced seen cells
      this.last = null; this.stillSince = null; this.stillBoard = null;
      this.lostSince = null; this.buf = []; // frames since the board stopped matching
      this.hint = null; this.hintT = null; // the piece last seen falling
      this.tried = null; // stillSince of the last board we tried to explain
    }
    push(f) {
      this.step(f);
      return this.seq ? toRows(this.board) : this.shown ? toRows(this.shown) : f.board;
    }
    // The board as seen: debounced, unsure cells held.
    seen() { return this.shown ? toRows(this.shown) : null; }
    step(f) {
      const t = f.t;
      if (this.lostSince !== null) this.buf.push(f);
      if (f.piece) { this.hint = f.piece; this.hintT = t; }
      const raw = toBits(f.board), unsure = new Set(f.unsure || []);
      if (!this.shown) this.shown = raw.slice();
      else
        for (let k = 0; k < 200; k++) {
          if (raw[k] === this.shown[k] || unsure.has(k)) { this.flip[k] = 0; continue; }
          if (++this.flip[k] >= HOLD) { this.shown[k] = raw[k]; this.flip[k] = 0; }
        }
      const shown = this.shown;
      const changed = !this.last || diff(this.last, shown) > 0;
      this.last = shown.slice();
      if (changed) { this.stillSince = t; this.stillBoard = shown.slice(); }

      if (this.seq) {
        const d = diff(this.board, shown);
        if (d === 0) { this.found(); return; }
        // Look at a changed board once it has held still: a locking piece's
        // cells settle a frame or two apart.
        if (t - this.stillSince >= SETTLE && this.tried !== this.stillSince) {
          this.tried = this.stillSince;
          const hint = this.hint && t - this.hintT < 3 ? this.hint : null;
          const fits = explain(this.board, shown, hint);
          if (fits.length && fits[0].d < d) {
            const fit = fits[0];
            const pl = { t: this.stillSince, type: fit.type, cells: fit.cells, lines: fit.lines };
            if (fit.d) pl.mismatch = fit.d;
            if (fits.length > 1 && fits[1].cost === fit.cost && fits[1].d === fit.d) pl.ambiguous = true;
            this.seq.placements.push(pl);
            if (this.onPlace) this.onPlace(pl);
            this.board = fit.after;
            this.hint = null;
            this.found();
            return;
          }
          if (d <= 1) { this.found(); return; } // a stray cell
        }
        if (this.lostSince === null) { this.lostSince = t; this.buf = [f]; }
        if (t - this.lostSince < LOST) return;
        // Lost: close this sequence and go through the frames since the board
        // stopped matching again, starting from the first that holds still
        // (a new game's first pieces would otherwise be missed).
        this.seq.end = this.lostSince;
        const frames = this.buf;
        this.reset();
        for (const g of frames) this.step(g);
        return;
      }
      if (this.stillBoard && t - this.stillSince >= STILL) {
        this.seq = { start: this.stillSince, board: toRows(this.stillBoard), placements: [] };
        this.sequences.push(this.seq);
        this.board = this.stillBoard.slice();
        this.found();
      }
    }
    found() { this.lostSince = null; this.buf = []; }
    finish(end) {
      if (this.seq && this.seq.end === undefined) this.seq.end = end;
      for (const s of this.sequences) s.lines = s.placements.reduce((n, p) => n + p.lines, 0);
      return this.sequences;
    }
  }

  function extract(rec, player = 0) {
    const follow = new Follow();
    for (let i = 0; i < rec.count; i++) {
      const p = rec.entry(i).players[player];
      if (p && p.board) follow.push({ t: rec.times[i], board: p.board, piece: p.piece });
    }
    const sequences = follow.finish(rec.count ? rec.times[rec.count - 1] : 0);
    const placed = sequences.reduce((n, s) => n + s.placements.length, 0);
    return { player, sequences, placements: placed };
  }

  // Replay a sequence's placements: the board before each one.
  function boards(seq) {
    let b = toBits(seq.board);
    const out = [];
    for (const p of seq.placements) {
      out.push(toRows(b));
      b = b.slice();
      for (const [r, c] of p.cells) b[r * W + c] = 1;
      b = clearRows(b)[0];
    }
    out.push(toRows(b));
    return out;
  }

  // For showing a recording: [t, board rows] from each sequence's start and
  // each placement, in time order, plus [t, null] where a sequence ends (show
  // the recorded board there).
  function timeline(result) {
    const out = [];
    for (const s of result.sequences) {
      const bs = boards(s);
      out.push([s.start, bs[0]]);
      s.placements.forEach((p, i) => out.push([p.t, bs[i + 1]]));
      out.push([s.end, null]);
    }
    return out.sort((a, b) => a[0] - b[0]);
  }

  return { extract, boards, timeline, count, Follow };
});
