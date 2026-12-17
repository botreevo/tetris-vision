/* tetris-vision web app: camera or file in, overlay and a recording of the encoded state out. */
"use strict";

const $ = (id) => document.getElementById(id);
const view = $("view"), ctx = view.getContext("2d");
const video = $("video");
const CAPTURE_MAX = 1920; // longest side of frames sent to the worker
const IN_FLIGHT = 2; // frames queued at the worker, so it never waits for the next
const RETRY_EVERY = 1.0; // seconds between full digit searches when unsure
// Hand frames over as ImageBitmaps where the worker can read them itself;
// otherwise read the pixels here.
const BITMAPS = typeof createImageBitmap === "function" && typeof OffscreenCanvas === "function";
const HOLD = 3; // a value must be read this many frames running to count
const GAIN_WINDOW = 1.5; // seconds; see Track
const LINES_TRUST = 3; // seconds the LINES digits must disagree with the placements to be believed
const CLEAR_BASE = [0, 40, 100, 300, 1200]; // points per clear, times (level + 1)

const worker = new Worker("worker.js");
// A second worker finds HUDs in a whole frame now and then (a new player,
// or to check the tracked ones), so that slow detect never holds up the
// per-frame work. It hands what it finds to the first (adopt).
const detector = new Worker("worker.js");
const BG_DETECT_EVERY = 2; // seconds
let detectorReady = false, detectorBusy = false, lastBgDetect = 0;
detector.onmessage = (e) => {
  const m = e.data;
  if (m.type === "ready") { detectorReady = true; return; }
  detectorBusy = false;
  if (m.id < firstId || !source || source === "image") return; // stale
  if (m.result) worker.postMessage({ adopt: m.result });
  if (DEBUG) DebugLog.note("detect", { ms: m.ms, found: m.result ? m.result.length : null, error: m.error });
};

function backgroundDetect(pic, r) {
  const now = performance.now() / 1000;
  if (!detectorReady || detectorBusy || !pic || !r.players.length || now - lastBgDetect < BG_DETECT_EVERY) return;
  lastBgDetect = now;
  detectorBusy = true;
  const id = nextId++;
  if (pic instanceof ImageBitmap) {
    createImageBitmap(pic).then((b) => detector.postMessage({ id, detect: true, bitmap: b }, [b]), () => (detectorBusy = false));
  } else {
    const buffer = pic.getContext("2d").getImageData(0, 0, pic.width, pic.height).data.buffer;
    detector.postMessage({ id, detect: true, buffer, width: pic.width, height: pic.height }, [buffer]);
  }
}
let ready = false, inFlight = 0, source = null, stream = null, nextId = 1, firstId = 1, still = null;
let lastRetry = 0, frames = 0, fpsT = performance.now(), fpsN = 0, fpsMs = 0;
let tracks = [], recording = null, lastRecording = null, wakeLock = null;
let want = null; // the crop the worker asked for, in frame pixels
const DEBUG = new URLSearchParams(location.search).has("debug");
const grab = document.createElement("canvas");
const gctx = grab.getContext("2d", { willReadFrequently: true });

// ---------- stable values and events (see tetris_vision/video.py) ----------
class Stable {
  // Accepts a value once read `hold` times running; `from` is when it first
  // appeared. A change the game can't make (see plausible) must also be read
  // for DOUBT seconds running, so a misread digit doesn't become an event.
  constructor(hold = HOLD) { this.hold = hold; this.value = null; this.from = null; this.cand = null; this.count = 0; this.since = null; }
  update(v, t, plausible = () => true) {
    if (v === null || v === undefined) return false;
    if (v === this.value) { this.cand = null; this.count = 0; return false; }
    if (v === this.cand) this.count++;
    else { this.cand = v; this.count = 1; this.since = t; }
    if (this.count >= this.hold && (this.value === null || t - this.since >= DOUBT || plausible(this.value, v))) {
      this.value = v; this.from = this.since; this.cand = null; this.count = 0; return true;
    }
    return false;
  }
}

// Changes the game can make (see video.py): lines go up by 1-4 or back to 0
// (a new game); the score goes up by at most a tetris at this level plus soft
// drops, or back near 0; the level goes up by one, or anywhere in a new game.
const DOUBT = 1.5;
const linesOk = (old, v) => (v > old && v - old <= 4) || v === 0;
const scoreOk = (level) => (old, v) => (v > old && v - old <= 1200 * ((level ?? 29) + 1) + 1000) || v < 1000;
const levelOk = (lines) => (old, v) => v === old + 1 || (lines ?? 0) < 10;

// Block styles: '1' white centre (T, O, I), '2' solid colour A (J, S),
// '3' solid colour B (L, Z), '#' filled but unsure (see vision.js).
const STYLE_OF = { T: "1", O: "1", I: "1", J: "2", S: "2", L: "3", Z: "3" };
const VOTE_DECAY = 0.97; // per frame: old sightings of a cell fade
const LOCK_VOTE = 20; // a piece seen locking settles its cells' style this firmly
const PALETTE_RATE = 0.1;
const PALETTE_STEP = 6; // a recorded palette colour changes once it has drifted this far

class Track {
  // Clears come from the pieces placed (placements.js): a piece that fills
  // rows is a clear of that many lines. The line count is the LINES digits'
  // first reading plus the lines cleared since; digits ahead of it for
  // LINES_TRUST seconds win (a clear the placements missed, recorded as one
  // if it is 1-4 lines), and digits going
  // to 0 with the board empty start a new game. A clear's score gain is the score change seen
  // within GAIN_WINDOW seconds of it that fits the clear: the points for it
  // at this level plus up to 100 for soft drops. Times are when values first
  // appeared, not when they settled.
  constructor() {
    this.score = new Stable(); this.lines = new Stable(); this.level = new Stable();
    this.next = new Stable(); this.board = new Stable();
    this.piece = null; this.scoreHist = []; this.pending = [];
    this.total = null; this.linesOff = null; this.placed = [];
    this.votes = new Map(); // r * 10 + c -> [_, v1, v2, v3] for locked cells
    this.lastPiece = null; this.lastBoard = null; this.clearSnap = null;
    this.shown = new Map(); // r * 10 + c -> the style last shown for a locked cell
    // The locked board as the placements explain it (see placements.js): it
    // changes only by a piece landing and the lines it clears, unless vision
    // clearly shows another board for a while. Clears come from it and the
    // live view shows it. Recordings keep the board as seen (seenBoard:
    // debounced, unsure cells held), so a wrong guess here is never baked
    // in; replay works the placements out again.
    this.locked = null; this.seenBoard = null; this.follow = new TVPlacements.Follow((pl) => this.placed.push(pl));
    this.palette = {}; this.paletteLevel = null;
  }
  fill(ev) {
    const h = this.scoreHist, base = CLEAR_BASE[ev.lines] * ((ev.level ?? 0) + 1);
    for (let i = 1; i < h.length; i++) {
      const gain = h[i][1] - h[i - 1][1];
      if (Math.abs(h[i][0] - ev.t) <= GAIN_WINDOW && gain >= base && gain <= base + 100) { ev.score_gain = gain; return true; }
    }
    return false;
  }
  // Line clears: while full rows are on screen, keep a copy of the votes;
  // once a frame shows the board with those rows gone and the rest dropped,
  // move the copied votes down with their cells.
  watchClears(t, board) {
    const full = board.flatMap((row, r) => (row.includes(".") ? [] : [r]));
    if (full.length) {
      this.clearSnap = { t, full, board, votes: new Map([...this.votes].map(([k, v]) => [k, v.slice()])), shown: new Map(this.shown) };
      return;
    }
    const snap = this.clearSnap;
    if (!snap) return;
    if (t - snap.t > 3) { this.clearSnap = null; return; }
    const kept = snap.board.filter((_, r) => !snap.full.includes(r));
    const want = [...Array(snap.full.length).fill(".........."), ...kept];
    let diff = 0;
    for (let r = 0; r < 20; r++) for (let c = 0; c < 10; c++) diff += (want[r][c] === "#") !== (board[r][c] === "#");
    if (diff > 4) return;
    const moved = new Map();
    for (const [k, v] of snap.votes) {
      const r = Math.floor(k / 10);
      if (!snap.full.includes(r)) moved.set(k + 10 * snap.full.filter((f) => f > r).length, v);
    }
    this.votes = moved;
    const shown = new Map();
    for (const [k, v] of snap.shown) {
      const r = Math.floor(k / 10);
      if (!snap.full.includes(r)) shown.set(k + 10 * snap.full.filter((f) => f > r).length, v);
    }
    this.shown = shown;
    this.lastPiece = null;
    this.clearSnap = null;
  }
  colours(t, p) {
    if (!p.board || !p.styles) return;
    this.watchClears(t, p.board);
    for (const [k, v] of this.votes) v.forEach((x, i) => (v[i] = x * VOTE_DECAY));
    // The piece last seen falling landed if its cells, dropped by 0-3 rows,
    // have just become locked. (One resting on the stack already counts as
    // locked, so it is usually seen last a row or more up.)
    const lp = this.lastPiece, prev = this.lastBoard;
    if (lp && prev) {
      for (let d = 0; d <= 3; d++) {
        const cells = lp.cells.map(([r, c]) => [r + d, c]);
        if (cells.some(([r]) => r >= 20)) break;
        if (cells.every(([r, c]) => p.board[r][c] === "#" && prev[r][c] !== "#")) {
          for (const [r, c] of cells) {
            const v = this.votes.get(r * 10 + c) || [0, 0, 0, 0];
            v[+STYLE_OF[lp.type]] += LOCK_VOTE;
            this.votes.set(r * 10 + c, v);
          }
          this.lastPiece = null;
          break;
        }
      }
    }
    if (p.piece) this.lastPiece = p.piece;
    this.lastBoard = p.board;
    for (let r = 0; r < 20; r++)
      for (let c = 0; c < 10; c++) {
        const k = r * 10 + c;
        if (p.board[r][c] !== "#") { this.votes.delete(k); continue; }
        const s = p.styles[r][c];
        const v = this.votes.get(k) || [0, 0, 0, 0];
        if (s >= "1" && s <= "3") v[+s] += 1;
        this.votes.set(k, v);
      }
    this.locked = this.follow.push({ t, board: p.board, unsure: p.unsure, piece: p.piece });
    this.seenBoard = this.follow.seen();
    // A cell keeps the style it shows until another clearly outvotes it, so
    // a close vote doesn't flicker between styles.
    for (const [k, v] of this.votes) {
      let best = 1;
      for (let i = 2; i <= 3; i++) if (v[i] > v[best]) best = i;
      const second = Math.max(...[1, 2, 3].filter((i) => i !== best).map((i) => v[i]));
      const was = this.shown.get(k);
      if (v[best] >= 2 && v[best] > 1.5 * (was ? v[was] : second)) this.shown.set(k, best);
    }
    const filled = (b, k) => b && b[Math.floor(k / 10)][k % 10] === "#";
    for (const k of [...this.shown.keys()]) if (!filled(this.locked, k) && !filled(this.seenBoard, k)) this.shown.delete(k);
    if (this.level.value !== null && this.level.value !== this.paletteLevel) { this.palette = {}; this.paletteLevel = this.level.value; }
    for (const [s, rgb] of Object.entries(p.palette || {})) {
      const old = this.palette[s];
      this.palette[s] = old ? old.map((x, i) => x + (rgb[i] - x) * PALETTE_RATE) : rgb.slice();
    }
  }
  // A board ('#' rows) with each locked cell's style, '#' where unsure.
  styled(rows) {
    return rows.map((row, r) => [...row].map((ch, c) => (ch !== "#" ? "." : String(this.shown.get(r * 10 + c) || "#"))).join(""));
  }
  styledBoard() { return this.locked ? this.styled(this.locked) : null; }
  // The palette as recorded: it only moves once a colour has drifted, so the
  // recording doesn't change it every frame.
  recordedPalette() {
    const now = this.state().palette, old = this.recPalette || {};
    const moved = Object.keys(now).length !== Object.keys(old).length ||
      Object.entries(now).some(([s, rgb]) => !old[s] || rgb.some((v, i) => Math.abs(v - old[s][i]) >= PALETTE_STEP));
    if (moved) this.recPalette = now;
    return this.recPalette || {};
  }
  // What one analysed frame records: the settled numbers and NEXT, the
  // locked board as seen (with the smoothed styles) and this frame's falling
  // piece.
  frameState(p) {
    return {
      score: this.score.value, lines: this.total ?? this.lines.value, level: this.level.value, next: this.next.value,
      board: this.seenBoard ? this.styled(this.seenBoard) : null, piece: p.piece || null, palette: this.recordedPalette(),
    };
  }
  update(t, p) {
    let changed = false;
    const events = [];
    if (this.score.update(p.score_ok ? p.score : null, t, scoreOk(this.level.value))) {
      changed = true;
      this.scoreHist.push([this.score.from, this.score.value]);
      if (this.scoreHist.length > 64) this.scoreHist.shift();
    }
    changed = this.level.update(p.level_ok ? p.level : null, t, levelOk(this.lines.value)) || changed;
    changed = this.next.update(p.next, t) || changed;
    if (p.board) changed = this.board.update(p.board.join("/"), t) || changed;
    this.colours(t, p); // feeds the placements
    this.piece = p.piece || null;
    for (const pl of this.placed.splice(0)) {
      if (!pl.lines) continue;
      if (this.total !== null) this.total += pl.lines;
      const ev = { t: pl.t, type: "clear", lines: pl.lines, total_lines: this.total, level: this.level.value, score_gain: null };
      events.push(ev);
      this.pending.push(ev);
      changed = true;
    }
    // LINES digits: a reading that matches the count, or 0 with the board
    // vision sees holding two pieces at most, a new game, is taken at once;
    // any other must hold DOUBT seconds. (The recorded board keeps showing
    // the last game for a while, so it can't tell.)
    const was = this.lines.value;
    const fresh = p.board && p.board.join("").replace(/\./g, "").length <= 8;
    if (this.lines.update(p.lines_ok ? p.lines : null, t, (old, v) => v === this.total || (v === 0 && fresh) || (this.total === null && linesOk(old, v)))) {
      changed = true;
      const now = this.lines.value;
      if (now === 0 && was && fresh) { events.push({ t: this.lines.from, type: "new_game" }); this.total = 0; }
      else if (this.total === null) this.total = now;
    }
    // Digits ahead of the count for a while: a clear the placements missed.
    // (Behind it is a misread, short of a new game.)
    if (this.lines.value !== null && this.total !== null && this.lines.value > this.total) {
      if (this.linesOff === null) this.linesOff = t;
      else if (t - this.linesOff >= LINES_TRUST) {
        const ev = { t: this.lines.from, type: "clear", lines: this.lines.value - this.total, total_lines: this.lines.value, level: this.level.value, score_gain: null };
        if (ev.lines <= 4) { events.push(ev); this.pending.push(ev); }
        this.total = this.lines.value; this.linesOff = null; changed = true;
      }
    } else this.linesOff = null;
    // Score gains, once the score has settled (it can change before or after
    // the clear is seen).
    this.pending = this.pending.filter((ev) => !this.fill(ev) && t - ev.t <= GAIN_WINDOW + 1);
    return { changed, events };
  }
  state() {
    const palette = {};
    for (const [s, rgb] of Object.entries(this.palette)) palette[s] = rgb.map(Math.round);
    return {
      score: this.score.value, lines: this.total ?? this.lines.value, level: this.level.value, next: this.next.value,
      board: this.styledBoard(), piece: this.piece, palette,
    };
  }
}

// ---------- worker ----------
worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === "ready") {
    ready = true;
    $("status").textContent = "Ready.";
    $("camera").disabled = false;
    return;
  }
  inFlight = Math.max(0, inFlight - 1);
  const pic = pictures.get(m.id);
  pictures.delete(m.id);
  if (m.id < firstId) { if (pic && pic.close) pic.close(); return; } // from before the last reset
  if (pic) { if (shown && shown.close) shown.close(); shown = pic; }
  if (m.error) {
    $("status").textContent = "Error: " + m.error;
    if (DEBUG) DebugLog.note("worker error", { message: m.error });
    return;
  }
  if (DEBUG) { debugAdd(m); if (source !== "image") DebugLog.frame(m, pic, inFlight); }
  if (source === "camera" || source === "video") backgroundDetect(pic, m.result);
  onResult(m.result, m.ms, m.t);
};
worker.onerror = (e) => {
  $("status").textContent = "Worker failed: " + e.message;
  if (DEBUG) DebugLog.note("worker failed", { message: e.message });
};

function frameSize(w, h) {
  const s = Math.min(1, CAPTURE_MAX / Math.max(w, h));
  return [Math.round(w * s), Math.round(h * s)];
}

// A frame of the live video: t in seconds (video time, or wall clock).
async function sendFrame(t) {
  const [w, h] = frameSize(video.videoWidth, video.videoHeight);
  const now = performance.now() / 1000;
  const retry = now - lastRetry > RETRY_EVERY;
  if (retry) lastRetry = now;
  inFlight++;
  // Once the boards are found, only the part of the frame around them goes
  // to the worker; the whole frame is kept here to draw.
  const crop = want && want[0] + want[2] <= w && want[1] + want[3] <= h ? want : [0, 0, w, h];
  const msg = { id: nextId++, t, retry, offset: [crop[0], crop[1]], size: [w, h], width: crop[2], height: crop[3], sent: performance.now() };
  try {
    if (BITMAPS) {
      const pic = await createImageBitmap(video, { resizeWidth: w, resizeHeight: h, resizeQuality: "medium" });
      msg.bitmap = await createImageBitmap(pic, ...crop);
      pictures.set(msg.id, pic);
      msg.capture = performance.now() - msg.sent;
      worker.postMessage(msg, [msg.bitmap]);
    } else {
      msg.buffer = grabPixels(video, w, h, crop);
      pictures.set(msg.id, copyCanvas(grab));
      msg.capture = performance.now() - msg.sent;
      worker.postMessage(msg, [msg.buffer]);
    }
  } catch (e) {
    inFlight--;
  }
}

// The picture each result was read from, so the overlay matches it exactly
// (the live video runs a frame or two ahead of the analysis).
const pictures = new Map();
let shown = null;
function copyCanvas(c) {
  const k = document.createElement("canvas");
  k.width = c.width; k.height = c.height;
  k.getContext("2d").drawImage(c, 0, 0);
  return k;
}

function grabPixels(el, w, h, [x, y, cw, ch] = [0, 0, w, h]) {
  grab.width = w; grab.height = h;
  gctx.drawImage(el, 0, 0, w, h);
  return gctx.getImageData(x, y, cw, ch).data.buffer;
}

// Only send each video frame once, where the browser says when there's a new one.
const RVFC = "requestVideoFrameCallback" in HTMLVideoElement.prototype;
let fresh = !RVFC;
function onVideoFrame() {
  fresh = true;
  if (DEBUG) DebugLog.videoFrame();
  video.requestVideoFrameCallback(onVideoFrame);
}
if (RVFC) video.requestVideoFrameCallback(onVideoFrame);

function tick() {
  if (source === "camera" || source === "video") {
    if (ready && fresh && inFlight < IN_FLIGHT && video.readyState >= 2 && video.videoWidth && !video.ended) {
      fresh = !RVFC;
      sendFrame(source === "video" ? video.currentTime : performance.now() / 1000);
    }
    if (source === "video" && video.ended && !inFlight) stopSource();
  }
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);

// ---------- results ----------
function onResult(r, ms, t) {
  frames++; fpsN++; fpsMs += ms;
  const now = performance.now();
  if (now - fpsT > 1000) {
    $("fps").textContent = `${(fpsN * 1000 / (now - fpsT)).toFixed(1)} frames/s, ${Math.round(fpsMs / fpsN)} ms each`;
    fpsT = now; fpsN = 0; fpsMs = 0;
  }
  if (source !== "image" && source !== "camera" && source !== "video") return; // stopped meanwhile
  want = r.want || null;
  draw(r);
  t = t || 0;
  while (tracks.length < r.players.length) tracks.push(new Track());
  let changed = false;
  r.players.forEach((p, i) => {
    const u = tracks[i].update(t, p);
    changed = changed || u.changed;
    for (const ev of u.events) {
      if (DEBUG) DebugLog.event(ev, i + 1);
      if (recording) { ev.player = i + 1; recording.events.push(ev); } // times made relative at download
    }
  });
  if (recording) {
    // Every analysed frame with a board in it is recorded.
    recording.frames++;
    if (r.players.length) {
      try {
        recording.stream.add({ t: Math.round((t - recording.t0) * 100) / 100, players: r.players.map((p, i) => tracks[i].frameState(p)) });
      } catch (e) {
        console.error("recording frame failed:", e);
        if (DEBUG) DebugLog.note("recording error", { message: e.message });
      }
    }
    updateRec();
  }
  renderPlayers(r);
  $("status").textContent = r.players.length ? `${r.players.length} board${r.players.length > 1 ? "s" : ""} found.` : "No board found yet.";
  if (source === "image") { $("hint").textContent = "Photo analysed. Open another or start the camera."; }
}


function draw(r) {
  if (view.width !== r.width || view.height !== r.height) { view.width = r.width; view.height = r.height; }
  const pic = source === "image" ? still : shown;
  if (pic) ctx.drawImage(pic, 0, 0, r.width, r.height);
  const lw = Math.max(2, r.width / 600);
  r.huds.forEach((h, i) => {
    for (const [name, [q, seen]] of Object.entries(h.boxes)) {
      poly(q, seen ? "#3ddc84" : "#ffa000", lw);
    }
    poly(h.corners, "#ff4dff", lw * 1.5);
    const p = r.players[i];
    const bl = h.corners[3];
    const label = `${fmt(p.score, p.score_ok)}  L${fmt(p.lines, p.lines_ok)}  Lv${fmt(p.level, p.level_ok)}  next ${p.next || "?"}`;
    ctx.font = `${Math.round(lw * 9)}px system-ui, sans-serif`;
    ctx.lineWidth = lw * 2; ctx.strokeStyle = "#000"; ctx.fillStyle = "#fff";
    ctx.strokeText(label, bl[0], bl[1] + lw * 12);
    ctx.fillText(label, bl[0], bl[1] + lw * 12);
  });
}

function poly(q, color, lw) {
  ctx.beginPath();
  q.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.closePath();
  ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.stroke();
}

const fmt = (v, ok) => (v === null || v === undefined ? "?" : ok ? String(v) : `${v}?`);
// This frame's styles, without the falling piece (drawn on its own).
const splitStyles = (p) => p.styles.map((row, r) => [...row].map((ch, c) => (p.board[r][c] === "#" ? ch : ".")).join(""));

function renderPlayers(r) {
  const aside = $("players");
  while (aside.children.length > r.players.length) aside.lastChild.remove();
  r.players.forEach((p, i) => {
    let el = aside.children[i];
    if (!el) {
      el = document.createElement("div");
      el.className = "player";
      el.innerHTML = `<canvas width="80" height="160"></canvas><dl></dl>`;
      aside.appendChild(el);
    }
    const st = tracks[i] ? tracks[i].state() : {};
    const c = el.querySelector("canvas").getContext("2d");
    // A photo shows this frame's styles; a stream, the smoothed ones.
    const board = source === "image" || !st.board ? p.styles && splitStyles(p) : st.board;
    BoardArt.draw(c, 0, 0, 8, board, source === "image" ? p.palette : st.palette, p.piece);
    const cls = (ok) => (ok ? "" : ' class="unsure"');
    el.querySelector("dl").innerHTML =
      `<dt>Player</dt><dd>${i + 1}</dd>` +
      `<dt>Score</dt><dd${cls(p.score_ok)}>${fmt(p.score, true)}</dd>` +
      `<dt>Lines</dt><dd${cls(p.lines_ok)}>${fmt(p.lines, true)}</dd>` +
      `<dt>Level</dt><dd${cls(p.level_ok)}>${fmt(p.level, true)}</dd>` +
      `<dt>Next</dt><dd>${p.next || "?"}</dd>` +
      `<dt>Piece</dt><dd>${p.piece ? p.piece.type : "–"}</dd>` +
      (source !== "image" ? `<dt>Settled</dt><dd>${st.score ?? "?"} / ${st.lines ?? "?"}</dd>` : "");
  });
}

// ---------- sources ----------
async function startCamera() {
  stopSource();
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 } },
    });
  } catch (e) {
    $("status").textContent = "Camera unavailable: " + e.message;
    if (DEBUG) DebugLog.note("camera unavailable", { message: e.message });
    return;
  }
  if (DEBUG) DebugLog.camera(stream);
  video.srcObject = stream;
  await video.play();
  source = "camera";
  resetTracking();
  $("camera").textContent = "Stop camera";
  $("record").disabled = false;
  $("status").textContent = "Looking for boards…";
}

function stopSource() {
  if (DEBUG && source) DebugLog.note("stop", { source });
  if (recording) stopRecording();
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
  if (source === "video") { video.pause(); URL.revokeObjectURL(video.src); }
  video.removeAttribute("src"); video.srcObject = null;
  source = null;
  $("camera").textContent = "Start camera";
  $("record").disabled = true;
}

function resetTracking() { tracks = []; lastRetry = 0; want = null; firstId = nextId; worker.postMessage({ reset: true }); }

$("camera").onclick = () => (source === "camera" ? stopSource() : startCamera());

$("file").onchange = async (e) => {
  const f = e.target.files[0];
  e.target.value = "";
  if (!f || !ready) return;
  stopSource();
  resetTracking();
  if (DEBUG) DebugLog.note("file", { type: f.type, bytes: f.size });
  if (f.type.startsWith("video/")) {
    video.src = URL.createObjectURL(f);
    await video.play().catch(() => {});
    source = "video";
    $("record").disabled = false;
    startRecording(); // a file is always recorded; download when it ends
    $("status").textContent = "Analysing video…";
  } else {
    const img = new Image();
    img.onload = () => {
      source = "image";
      const [w, h] = frameSize(img.naturalWidth, img.naturalHeight);
      const buffer = grabPixels(img, w, h);
      still = document.createElement("canvas");
      still.width = w; still.height = h;
      still.getContext("2d").drawImage(grab, 0, 0);
      inFlight++;
      worker.postMessage({ id: nextId++, t: 0, still: true, width: w, height: h, buffer }, [buffer]);
      URL.revokeObjectURL(img.src);
    };
    img.src = URL.createObjectURL(f);
    $("status").textContent = "Analysing photo…";
  }
};

// ---------- recording ----------
async function startRecording() {
  if (DEBUG) DebugLog.note("record start");
  recording = { t0: source === "video" ? 0 : performance.now() / 1000, started: new Date().toISOString(), source, stream: TVRecording.stream(), events: [], frames: 0 };
  tracks = [];
  $("record").textContent = "Stop recording";
  $("record").classList.add("on");
  $("download").disabled = true;
  try { wakeLock = await navigator.wakeLock?.request("screen"); } catch (_) { wakeLock = null; }
  updateRec();
}

function stopRecording() {
  if (!recording) return;
  if (DEBUG) DebugLog.note("record stop");
  lastRecording = recording;
  recording = null;
  $("record").textContent = "Record";
  $("record").classList.remove("on");
  $("download").disabled = $("replay-last").disabled = !lastRecording.stream.count;
  if (wakeLock) { wakeLock.release().catch(() => {}); wakeLock = null; }
  updateRec();
}

function updateRec() {
  const el = $("rec");
  if (recording) {
    el.className = "on";
    el.textContent = `● recording: ${recording.stream.count} frames (${Math.ceil(recording.stream.bytes / 1024)} KB), ${recording.events.filter((e) => e.type === "clear").length} clears`;
  } else if (lastRecording) {
    el.className = "";
    el.textContent = `Recorded ${lastRecording.stream.count} frames.`;
  }
}

$("record").onclick = () => (recording ? stopRecording() : startRecording());

// The recording in binary form (see recording.js), times from its start.
function recordingBytes(rec) {
  const r2 = (t) => Math.round((t - rec.t0) * 100) / 100;
  return rec.stream.finish({ started: rec.started, source: rec.source, frames: rec.frames }, rec.events.map((e) => ({ ...e, t: r2(e.t) })));
}

// Downloads the compact binary form; Replay converts it to JSON.
$("download").onclick = () => {
  if (!lastRecording) return;
  let bytes;
  try { bytes = recordingBytes(lastRecording); } catch (e) {
    console.error("saving the recording failed:", e);
    $("status").textContent = `Couldn't save the recording: ${e.message}`;
    return;
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([bytes], { type: "application/octet-stream" }));
  a.download = `tetris-${lastRecording.started.replace(/[:.]/g, "-")}.tvr`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};

$("replay-last").onclick = () => { if (lastRecording) Replay.open(TVRecording.open(recordingBytes(lastRecording))); };

$("open-rec").onchange = async (e) => {
  const f = e.target.files[0];
  e.target.value = "";
  if (!f) return;
  try {
    Replay.open(TVRecording.openAny(new Uint8Array(await f.arrayBuffer())), f.name);
    $("status").textContent = `Opened ${f.name}.`;
  } catch (err) {
    $("status").textContent = `Couldn't open ${f.name}: ${err.message}`;
  }
};

window.addEventListener("beforeunload", (e) => { if (recording && recording.stream.count) { e.preventDefault(); e.returnValue = ""; } });

// ---------- ?debug: where the time goes, averaged over each second ----------
// (and a log of the whole session to download: see debug.js)
if (DEBUG) DebugLog.begin();
let dbg = null;
const DEBUG_ROWS = ["capture (page)", "round trip", "worker", ...["gray", "shift", "track", "digits", "retry", "next", "board"].map((k) => "  " + k), "pixels sent %", "quick reads"];
function debugAdd(m) {
  const r = m.result, now = performance.now();
  if (!dbg) {
    const el = document.createElement("pre");
    el.id = "debug";
    $("stage").appendChild(el);
    dbg = { el, t0: now, n: 0, sum: {}, modes: {} };
  }
  if (!dbg.n) for (const k of DEBUG_ROWS) dbg.sum[k] = 0; // row order
  const add = (k, v) => (dbg.sum[k] = (dbg.sum[k] || 0) + (v || 0));
  dbg.n++;
  add("capture (page)", m.capture);
  add("round trip", now - m.sent);
  add("worker", m.ms);
  for (const [k, v] of Object.entries(r.timing || {})) if (k !== "total") add("  " + k, v);
  add("pixels sent %", (100 * (r.crop ? r.crop[2] * r.crop[3] : r.width * r.height)) / (r.width * r.height));
  add("quick reads", r.quick);
  if (r.mode) dbg.modes[r.mode] = (dbg.modes[r.mode] || 0) + 1;
  if (now - dbg.t0 < 1000) return;
  const rows = [
    `${(dbg.n * 1000 / (now - dbg.t0)).toFixed(1)} frames/s   frame ${r.width}x${r.height} of video ${video.videoWidth}x${video.videoHeight}   in flight ${inFlight}`,
    `modes ${Object.entries(dbg.modes).map(([k, v]) => `${k} ${v}`).join(", ")}`,
    ...Object.entries(dbg.sum).map(([k, v]) => `${k.padEnd(16)} ${(v / dbg.n).toFixed(1)}${/%|reads/.test(k) ? "" : " ms"}`),
  ];
  dbg.el.textContent = rows.join("\n");
  Object.assign(dbg, { t0: now, n: 0, sum: {}, modes: {} });
}
