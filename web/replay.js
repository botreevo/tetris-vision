/* Drawing boards in their colours, and replaying a recording (see recording.js).
 *   BoardArt.draw(ctx, x, y, cell, board, palette, piece)
 *   Replay.open(rec)   show the replay view for a recording (TVRecording.open)
 */
"use strict";

const BoardArt = (() => {
  const STYLE_OF = { T: "1", O: "1", I: "1", J: "2", S: "2", L: "3", Z: "3" };
  // Used for a style the recording has no colour for.
  const DEFAULTS = { 1: [240, 240, 240], 2: [120, 130, 190], 3: [170, 175, 200] };

  // Colours as the camera saw them, white-balanced on style 1's centre
  // (which is white on screen) so a warm or dim picture draws true.
  function displayPalette(palette) {
    const p = Object.assign({}, DEFAULTS, palette || {});
    const w = palette && palette[1];
    const gain = w ? w.map((v) => Math.max(0.8, Math.min(2.5, 245 / Math.max(v, 1)))) : [1, 1, 1];
    const out = {};
    for (const s of ["1", "2", "3"]) out[s] = `rgb(${p[s].map((v, i) => Math.min(255, Math.round(v * gain[i]))).join(",")})`;
    return out;
  }

  function block(ctx, x, y, cell, style, pal) {
    const g = Math.max(1, Math.round(cell / 10)); // gap between blocks
    const s = cell - g;
    if (style === "#") {
      // Filled, colour unsure: a plain grey block.
      ctx.fillStyle = "#8a8f99"; ctx.fillRect(x, y, s, s);
      return;
    }
    if (style === "1") {
      ctx.fillStyle = pal[2]; ctx.fillRect(x, y, s, s);
      const m = Math.max(1, Math.round(cell / 8));
      ctx.fillStyle = pal[1]; ctx.fillRect(x + m, y + m, s - 2 * m, s - 2 * m);
    } else {
      ctx.fillStyle = pal[style]; ctx.fillRect(x, y, s, s);
    }
    // The little shine in the top-left corner.
    const d = Math.max(1, Math.round(cell / 8));
    ctx.fillStyle = "rgba(255,255,255,0.85)"; ctx.fillRect(x, y, d, d);
  }

  // board: 20 rows of '.', '1', '2', '3', '#' (or a version 1 board of '#').
  function draw(ctx, x0, y0, cell, board, palette, piece) {
    const pal = displayPalette(palette);
    ctx.fillStyle = "#000"; ctx.fillRect(x0, y0, 10 * cell, 20 * cell);
    (board || []).forEach((row, r) => [...row].forEach((ch, c) => { if (ch !== ".") block(ctx, x0 + c * cell, y0 + r * cell, cell, ch, pal); }));
    if (piece) for (const [r, c] of piece.cells) block(ctx, x0 + c * cell, y0 + r * cell, cell, STYLE_OF[piece.type], pal);
  }

  // A piece on its own (for NEXT), 4 cells wide by 2 high.
  const SHAPES = { I: [[0, 0], [0, 1], [0, 2], [0, 3]], O: [[0, 1], [0, 2], [1, 1], [1, 2]], T: [[0, 0], [0, 1], [0, 2], [1, 1]], S: [[0, 1], [0, 2], [1, 0], [1, 1]], Z: [[0, 0], [0, 1], [1, 1], [1, 2]], J: [[0, 0], [0, 1], [0, 2], [1, 2]], L: [[0, 0], [0, 1], [0, 2], [1, 0]] };
  function drawPiece(ctx, x0, y0, cell, type, palette) {
    if (!SHAPES[type]) return;
    const pal = displayPalette(palette);
    for (const [r, c] of SHAPES[type]) block(ctx, x0 + c * cell, y0 + r * cell, cell, STYLE_OF[type], pal);
  }

  return { draw, drawPiece, displayPalette };
})();

const Replay = (() => {
  const $ = (id) => document.getElementById(id);
  const CELL = 16, BOARD_W = 10 * CELL, BOARD_H = 20 * CELL, INFO_W = 120, GAP = 24;
  // rec: an opened recording (TVRecording.open), read an entry at a time, so
  // an hour-long one doesn't have to be held as objects.
  let rec = null, t = 0, playing = false, last = 0, end = 0, name = "recording", placed = [], timelines = [];
  const fmtTime = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}.${Math.floor((s % 1) * 10)}`;
  const CLEARS = ["", "single", "double", "triple", "tetris"];

  function entryAt(time) {
    // The last entry at or before `time` (entries are in time order).
    let lo = 0, hi = rec.count - 1, best = -1;
    while (lo <= hi) { const m = (lo + hi) >> 1; if (rec.times[m] <= time + 1e-9) { best = m; lo = m + 1; } else hi = m - 1; }
    return best;
  }

  // The board the placements explain at time t (placements.js), styled from
  // the recorded board where it has that cell; the recorded board as seen
  // where no sequence holds, or with "as seen" ticked.
  function shownBoard(k, recorded) {
    const tl = timelines[k];
    if (!tl || !recorded || $("rp-seen").checked) return recorded;
    let lo = 0, hi = tl.length - 1, at = -1;
    while (lo <= hi) { const m = (lo + hi) >> 1; if (tl[m][0] <= t + 1e-9) { at = m; lo = m + 1; } else hi = m - 1; }
    const model = at >= 0 ? tl[at][1] : null;
    if (!model) return recorded;
    return model.map((row, r) => [...row].map((ch, c) => (ch === "." ? "." : recorded[r][c] !== "." ? recorded[r][c] : "#")).join(""));
  }

  function render() {
    const view = $("rp-view"), ctx = view.getContext("2d");
    const i = entryAt(t);
    const players = i >= 0 ? rec.entry(i).players : rec.count ? rec.entry(0).players.map(() => null) : [];
    const n = Math.max(1, players.length);
    const w = n * (BOARD_W + INFO_W) + (n - 1) * GAP, h = BOARD_H;
    if (view.width !== w || view.height !== h) { view.width = w; view.height = h; }
    ctx.fillStyle = "#111317"; ctx.fillRect(0, 0, w, h);
    players.forEach((p, k) => {
      const x = k * (BOARD_W + INFO_W + GAP);
      BoardArt.draw(ctx, x, 0, CELL, p ? shownBoard(k, p.board) : null, p && p.palette, p && p.piece);
      const ix = x + BOARD_W + 12;
      ctx.fillStyle = "#9aa0a6"; ctx.font = "12px system-ui, sans-serif";
      const rows = [["Player", String(k + 1)], ["Score", p && p.score !== null ? String(p.score) : "?"], ["Lines", p && p.lines !== null ? String(p.lines) : "?"], ["Level", p && p.level !== null ? String(p.level) : "?"]];
      rows.forEach(([a, b], j) => {
        ctx.fillStyle = "#9aa0a6"; ctx.fillText(a, ix, 16 + j * 36);
        ctx.fillStyle = "#e8e8e8"; ctx.font = "bold 16px system-ui, sans-serif"; ctx.fillText(b, ix, 33 + j * 36); ctx.font = "12px system-ui, sans-serif";
      });
      ctx.fillStyle = "#9aa0a6"; ctx.fillText("Next", ix, 16 + 4 * 36);
      if (p && p.next) BoardArt.drawPiece(ctx, ix, 24 + 4 * 36, 12, p.next, p.palette);
      // The last piece placed so far (placements.js): outlined for a second,
      // and counted within its sequence.
      const pp = placed[k];
      if (pp) {
        let seqNo = 0, pl = null, num = 0;
        pp.sequences.forEach((sq, si) => sq.placements.forEach((q, qi) => { if (q.t <= t) { seqNo = si + 1; pl = q; num = qi + 1; } }));
        if (pl) {
          ctx.fillStyle = "#9aa0a6"; ctx.fillText(`Piece ${num}${pp.sequences.length > 1 ? ` (seq ${seqNo})` : ""}`, ix, 284);
          ctx.fillStyle = "#e8e8e8"; ctx.font = "bold 16px system-ui, sans-serif"; ctx.fillText(pl.type + (pl.lines ? ` ×${pl.lines}` : ""), ix, 302); ctx.font = "12px system-ui, sans-serif";
          if (!pl.lines && t - pl.t < 1) {
            ctx.strokeStyle = "#ffd54a"; ctx.lineWidth = 2;
            for (const [r, c] of pl.cells) ctx.strokeRect(x + c * CELL + 1, r * CELL + 1, CELL - 2, CELL - 2);
          }
        }
      }
      // The last clear this player made, up to now.
      const ev = rec.events.filter((e) => e.player === k + 1 && e.t <= t).pop();
      if (ev) {
        ctx.fillStyle = "#9aa0a6"; ctx.fillText(ev.type === "clear" ? `${CLEARS[ev.lines] || ev.lines + " lines"}` : "new game", ix, 16 + 6 * 36);
        if (ev.type === "clear" && ev.score_gain !== null) { ctx.fillStyle = "#e8e8e8"; ctx.fillText(`${ev.score_gain >= 0 ? "+" : ""}${ev.score_gain}`, ix, 32 + 6 * 36); }
        ctx.fillStyle = "#9aa0a6"; ctx.fillText(`at ${fmtTime(ev.t)}`, ix, 48 + 6 * 36);
      }
    });
    $("rp-time").textContent = `${fmtTime(Math.max(0, t))} / ${fmtTime(end)}`;
    $("rp-seek").value = end ? Math.round((t / end) * 1000) : 0;
  }

  function frame(now) {
    if (!playing) return;
    t += ((now - last) / 1000) * +$("rp-speed").value;
    last = now;
    if (t >= end) { t = end; setPlaying(false); }
    render();
    if (playing) requestAnimationFrame(frame);
  }

  function setPlaying(on) {
    playing = on;
    $("rp-play").textContent = on ? "Pause" : "Play";
    if (on) { if (t >= end) t = 0; last = performance.now(); requestAnimationFrame(frame); }
  }

  function save(parts, ext, type) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob(parts, { type }));
    a.download = `${name}.${ext}`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  // The JSON, in pieces of about 1 MB (an hour is ~100 MB of it).
  function jsonBlobParts() {
    const out = [];
    let buf = [], size = 0;
    for (const part of TVRecording.jsonParts(rec)) {
      buf.push(part); size += part.length;
      if (size > 1 << 20) { out.push(buf.join("")); buf = []; size = 0; }
    }
    out.push(buf.join(""));
    // The pieces placed, per player (see placements.js), before the closing brace.
    out[out.length - 1] = out[out.length - 1].replace(/}$/, ',"placements":' + JSON.stringify(placed) + "}");
    return out;
  }

  // Each player's placements: the board, the piece placed on it, the board after.
  function placementsOf(r) {
    let players = 0;
    for (let i = 0; i < Math.min(r.count, 300); i++) players = Math.max(players, r.entry(i).players.length);
    return Array.from({ length: players }, (_, i) => TVPlacements.extract(r, i));
  }

  function open(r, fileName) {
    rec = r;
    const started = rec.meta.started;
    name = (fileName || `tetris-${(started || "recording").replace(/[:.]/g, "-")}`).replace(/\.(tvr|json)$/i, "");
    end = Math.max(0, rec.count ? rec.times[rec.count - 1] : 0, ...rec.events.map((e) => e.t));
    t = rec.count ? rec.times[0] : 0;
    $("replay").hidden = false;
    const mins = end / 60;
    placed = placementsOf(rec);
    timelines = placed.map((p) => TVPlacements.timeline(p));
    const pieces = placed.map((p) => `${p.placements} pieces placed in ${p.sequences.length} sequence${p.sequences.length === 1 ? "" : "s"}`).join(" and ");
    $("rp-info").textContent = `${rec.count} frames (${mins >= 1 ? `${mins.toFixed(1)} min` : `${Math.round(end)} s`}, ${Math.ceil(rec.bytes.length / 1024)} KB), ${rec.events.filter((e) => e.type === "clear").length} clears` +
      (pieces ? `; ${pieces}` : "") + (started ? `; recorded ${new Date(started).toLocaleString()}` : "");
    setPlaying(false);
    render();
    $("replay").scrollIntoView({ block: "nearest" });
  }

  function close() { setPlaying(false); rec = null; $("replay").hidden = true; }

  $("rp-play").onclick = () => setPlaying(!playing);
  $("rp-seek").oninput = (e) => { t = (e.target.value / 1000) * end; render(); };
  $("rp-close").onclick = close;
  $("rp-seen").onchange = () => render();
  $("rp-json").onclick = () => save(jsonBlobParts(), "json", "application/json");
  $("rp-tvr").onclick = () => save([rec.bytes], "tvr", "application/octet-stream");
  $("rp-pieces").onclick = () => save([JSON.stringify({ format: "tetris-vision-placements/1", started: rec.meta.started, players: placed }, null, 1)], "placements.json", "application/json");

  return { open, close, render, get rec() { return rec; }, seek(s) { t = s; render(); } };
})();
