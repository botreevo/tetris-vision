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
  // after which full rows clear. Returns the best fits, fewest mismatched
  // cells first.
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
          // Prefer the piece that was last seen falling, then fewer misses.
          const miss = hint && hint.type !== s.type ? 1 : 0;
          fits.push({ type: s.type, cells, lines, after, d, miss });
        }
    fits.sort((a, b) => a.d - b.d || a.miss - b.miss);
    return fits;
  }

  function extract(rec, player = 0) {
    const sequences = [];
    let seq = null; // the sequence being built
    let board = null; // its current board (as explained, not as seen)
    let shown = null, flip = new Uint8Array(200); // debounced locked cells
    let stillSince = null, stillBoard = null; // for starting a sequence
    let lostSince = null, lostIdx = 0; // when (and at which entry) the seen board stopped matching `board`
    let hint = null, hintT = null; // the piece last seen falling
    let last = null; // last debounced board we looked at
    let tried = null; // stillSince of the last board we tried to explain
    for (let i = 0; i < rec.count; i++) {
      const t = rec.times[i];
      const p = rec.entry(i).players[player];
      if (!p || !p.board) continue;
      if (p.piece) { hint = p.piece; hintT = t; }
      const raw = toBits(p.board);
      if (!shown) shown = raw.slice();
      else
        for (let k = 0; k < 200; k++) {
          if (raw[k] === shown[k]) { flip[k] = 0; continue; }
          if (++flip[k] >= HOLD) { shown[k] = raw[k]; flip[k] = 0; }
        }
      const changed = !last || diff(last, shown) > 0;
      last = shown.slice();
      if (changed) { stillSince = t; stillBoard = shown.slice(); }

      if (seq) {
        const d = diff(board, shown);
        if (d === 0) { lostSince = null; continue; }
        // Look at a changed board once it has held still: a locking piece's
        // cells settle a frame or two apart.
        if (t - stillSince >= SETTLE && tried !== stillSince) {
          tried = stillSince;
          const fits = explain(board, shown, hint && t - hintT < 3 ? hint : null);
          if (fits.length && fits[0].d < d) {
            const f = fits[0];
            const pl = { t: stillSince, type: f.type, cells: f.cells, lines: f.lines };
            if (f.d) pl.mismatch = f.d;
            if (fits.length > 1 && fits[1].d === f.d && fits[1].miss === f.miss) pl.ambiguous = true;
            seq.placements.push(pl);
            board = f.after;
            lostSince = null;
            hint = null;
            continue;
          }
          if (d <= 1) { lostSince = null; continue; } // a stray cell
        }
        if (lostSince === null) { lostSince = t; lostIdx = i; }
        if (t - lostSince < LOST) continue;
        // Lost: close this sequence, go back to where the board stopped
        // matching, and start again from the first board that holds still
        // after that (a new game's first pieces would otherwise be missed).
        seq.end = lostSince;
        seq = null;
        i = lostIdx - 1;
        shown = null; last = null; stillBoard = null; stillSince = null; flip.fill(0); hint = null; tried = null;
        continue;
      }
      if (!seq && stillBoard && t - stillSince >= STILL) {
        seq = { start: stillSince, board: toRows(stillBoard), placements: [] };
        sequences.push(seq);
        board = stillBoard.slice();
        lostSince = null;
      }
    }
    if (seq) seq.end = rec.count ? rec.times[rec.count - 1] : 0;
    for (const s of sequences) {
      s.lines = s.placements.reduce((n, p) => n + p.lines, 0);
    }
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

  return { extract, boards, count };
});
