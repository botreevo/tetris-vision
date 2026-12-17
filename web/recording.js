/* tetris-vision recordings: the JSON document the app records, and a compact
 * binary form of it (.tvr). Works in the page, in workers and in Node.
 *
 *   TVRecording.encode(doc) -> Uint8Array    JSON document -> binary
 *   TVRecording.decode(bytes) -> doc         binary -> the same JSON document
 *   TVRecording.read(bytes) -> doc           either form, by its first bytes
 *   TVRecording.stream()                     build the binary form an entry
 *                                            at a time (see stream)
 *   TVRecording.open(bytes) -> rec           read entries on demand (see open):
 *                                            for long recordings
 *   TVRecording.jsonParts(rec)               the JSON text in pieces
 *
 * The JSON document ("format": "tetris-vision/2"):
 *   {format, started, source, frames,
 *    entries: [{t, players: [{score, lines, level, next, board, piece, palette}]}],
 *    events: [{t, type: "clear", lines, total_lines, level, score_gain, player}
 *             | {t, type: "new_game", player}]}
 * Times are seconds, to 0.01. board is 20 rows of 10: '.' empty, '1' white
 * centre (T, O, I), '2' solid colour A (J, S), '3' solid colour B (L, Z),
 * '#' filled, style unsure. palette maps those styles to the RGB the camera
 * saw. Version 1 documents (board of '.' and '#', no palette) read the same.
 *
 * Binary layout. All numbers are unsigned LEB128 varints unless noted; "opt"
 * is a varint of value + 1, 0 for null; "zz" is a zigzag varint.
 *   "TVR" 0x03                    magic and version (0x02 also reads: the same,
 *                                 but score_gain was opt, so never negative)
 *   started, source               strings: varint byte length + UTF-8
 *   frames
 *   entries: count, then each:
 *     zz dt                       hundredths of a second since the last entry
 *     player count, then each player, against that player's previous entry
 *     (all fields null / empty board before the first):
 *       mask (1 byte)             which fields follow: 1 score, 2 lines, 4 level,
 *                                 8 next, 16 board, 32 piece, 64 palette
 *       score    zz (opt score - opt previous)
 *       lines    opt              level  opt
 *       next     1 byte: index in " IOTSZJL"
 *       board    n; n = 0: 100 bytes, two cells a byte (high nibble first);
 *                n > 0: n - 1 changed cells, each varint (gap * 5 + cell), gap =
 *                cells skipped since the last change. Cells: 0 '.', 1-3, 4 '#'.
 *       piece    1 byte type index (0 none); if a piece, 4 bytes r * 10 + c
 *       palette  1 byte mask (1 style 1, 2 style 2, 4 style 3), 3 bytes RGB each
 *   events: count, then each:
 *     zz dt (hundredths since the last event), type (0 clear, 1 new_game),
 *     player; a clear adds lines, opt total_lines, opt level, and score_gain:
 *     zz (value + 1), 0 for null. It can be negative: a misread score that
 *     settled and was then corrected.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.TVRecording = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const MAGIC = [0x54, 0x56, 0x52, 0x03]; // "TVR" 3; version 2 also reads
  const FORMAT = "tetris-vision/2";
  const PIECES = " IOTSZJL";
  const CELLS = ".123#";
  const STYLES = ["1", "2", "3"];
  const EMPTY = Array(20).fill("..........");

  class Writer {
    constructor() { this.buf = new Uint8Array(1024); this.n = 0; }
    byte(b) {
      if (this.n === this.buf.length) { const nb = new Uint8Array(this.buf.length * 2); nb.set(this.buf); this.buf = nb; }
      this.buf[this.n++] = b;
    }
    uint(v) {
      if (!Number.isSafeInteger(v) || v < 0) throw new Error("bad number " + v);
      while (v >= 0x80) { this.byte((v % 0x80) | 0x80); v = Math.floor(v / 0x80); }
      this.byte(v);
    }
    zz(v) { this.uint(v >= 0 ? v * 2 : -v * 2 - 1); }
    opt(v) { this.uint(v === null || v === undefined ? 0 : v + 1); }
    str(s) { const b = new TextEncoder().encode(s || ""); this.uint(b.length); b.forEach((x) => this.byte(x)); }
    bytes() { return this.buf.slice(0, this.n); }
  }

  class Reader {
    constructor(bytes) { this.b = bytes; this.i = 0; }
    byte() { if (this.i >= this.b.length) throw new Error("recording ends early"); return this.b[this.i++]; }
    uint() {
      let v = 0, m = 1, b;
      do { b = this.byte(); v += (b & 0x7f) * m; m *= 0x80; } while (b & 0x80);
      return v;
    }
    zz() { const v = this.uint(); return v % 2 ? -(v + 1) / 2 : v / 2; }
    opt() { const v = this.uint(); return v === 0 ? null : v - 1; }
    str() { const n = this.uint(); const s = new TextDecoder().decode(this.b.subarray(this.i, this.i + n)); this.i += n; return s; }
  }

  const cs = (t) => Math.round(t * 100); // seconds -> hundredths
  const cellCode = (ch) => { const i = CELLS.indexOf(ch); if (i < 0) throw new Error("bad board cell " + ch); return i; };
  const flat = (board) => (board || EMPTY).join("");
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const normPalette = (p) => {
    const out = {};
    for (const s of STYLES) if (p && p[s]) out[s] = p[s].map((v) => Math.max(0, Math.min(255, Math.round(v))));
    return out;
  };

  function writeBoard(w, prev, now) {
    const a = flat(prev), b = flat(now);
    const changes = [];
    for (let i = 0; i < 200; i++) if (a[i] !== b[i]) changes.push(i);
    if (changes.length > 50) {
      w.uint(0);
      for (let i = 0; i < 200; i += 2) w.byte((cellCode(b[i]) << 4) | cellCode(b[i + 1]));
      return;
    }
    w.uint(changes.length + 1);
    let last = -1;
    for (const i of changes) { w.uint((i - last - 1) * 5 + cellCode(b[i])); last = i; }
  }

  function readBoard(r, prev) {
    const cells = [...flat(prev)];
    const n = r.uint();
    if (n === 0) {
      for (let i = 0; i < 200; i += 2) { const b = r.byte(); cells[i] = CELLS[b >> 4]; cells[i + 1] = CELLS[b & 15]; }
    } else {
      let i = -1;
      for (let k = 0; k < n - 1; k++) { const v = r.uint(); i += Math.floor(v / 5) + 1; cells[i] = CELLS[v % 5]; }
    }
    if (cells.some((c) => c === undefined)) throw new Error("bad board");
    const rows = [];
    for (let i = 0; i < 20; i++) rows.push(cells.slice(i * 10, i * 10 + 10).join(""));
    return rows;
  }

  // A player state as the binary form keeps it (what decode gives back).
  function normPlayer(p) {
    return {
      score: p.score ?? null, lines: p.lines ?? null, level: p.level ?? null, next: p.next ?? null,
      board: p.board ? p.board.slice() : null,
      piece: p.piece ? { type: p.piece.type, cells: p.piece.cells.map((c) => c.slice()) } : null,
      palette: normPalette(p.palette),
    };
  }

  // Builds the binary form an entry at a time, so a long recording needn't
  // be kept as objects: stream.add(entry) per entry (in time order), then
  // stream.finish({started, source, frames}, events) gives the bytes.
  function stream() {
    const w = new Writer();
    let lastT = 0, count = 0;
    const prev = [];
    function add(e) {
      w.zz(cs(e.t) - lastT); lastT = cs(e.t);
      w.uint(e.players.length);
      e.players.forEach((p0, i) => {
        const p = normPlayer(p0);
        const q = prev[i] || normPlayer({});
        let mask = 0;
        if (p.score !== q.score) mask |= 1;
        if (p.lines !== q.lines) mask |= 2;
        if (p.level !== q.level) mask |= 4;
        if (p.next !== q.next) mask |= 8;
        if (!same(p.board, q.board)) mask |= 16;
        if (!same(p.piece, q.piece)) mask |= 32;
        if (!same(p.palette, q.palette)) mask |= 64;
        w.byte(mask);
        if (mask & 1) w.zz((p.score === null ? 0 : p.score + 1) - (q.score === null ? 0 : q.score + 1));
        if (mask & 2) w.opt(p.lines);
        if (mask & 4) w.opt(p.level);
        if (mask & 8) { const k = p.next === null ? 0 : PIECES.indexOf(p.next); if (k <= 0 && p.next !== null) throw new Error("bad piece " + p.next); w.byte(k); }
        if (mask & 16) writeBoard(w, q.board, p.board); // a null board is stored as empty
        if (mask & 32) {
          if (!p.piece) w.byte(0);
          else {
            const k = PIECES.indexOf(p.piece.type);
            if (k <= 0 || p.piece.cells.length !== 4) throw new Error("bad piece");
            w.byte(k);
            p.piece.cells.forEach(([r, c]) => w.byte(r * 10 + c));
          }
        }
        if (mask & 64) {
          let m = 0;
          STYLES.forEach((s, j) => p.palette[s] && (m |= 1 << j));
          w.byte(m);
          STYLES.forEach((s) => p.palette[s] && p.palette[s].forEach((v) => w.byte(v)));
        }
        if (p.board === null) p.board = EMPTY.slice();
        prev[i] = p;
      });
      count++;
    }
    function finish(meta, events) {
      const h = new Writer();
      MAGIC.forEach((b) => h.byte(b));
      h.str(meta.started); h.str(meta.source); h.uint(meta.frames || 0);
      h.uint(count);
      const ev = new Writer();
      ev.uint((events || []).length);
      let lt = 0;
      for (const x of events || []) {
        ev.zz(cs(x.t) - lt); lt = cs(x.t);
        if (x.type === "clear") {
          ev.uint(0); ev.uint(x.player || 0);
          ev.uint(x.lines); ev.opt(x.total_lines); ev.opt(x.level);
          ev.zz(x.score_gain === null || x.score_gain === undefined ? 0 : x.score_gain >= 0 ? x.score_gain + 1 : x.score_gain);
        } else if (x.type === "new_game") {
          ev.uint(1); ev.uint(x.player || 0);
        } else throw new Error("unknown event " + x.type);
      }
      const a = h.bytes(), b = w.bytes(), c = ev.bytes();
      const out = new Uint8Array(a.length + b.length + c.length);
      out.set(a); out.set(b, a.length); out.set(c, a.length + b.length);
      return out;
    }
    return { add, finish, get count() { return count; }, get bytes() { return w.n; } };
  }

  function encode(doc) {
    const st = stream();
    (doc.entries || []).forEach(st.add);
    return st.finish(doc, doc.events);
  }

  // The binary version (2 or 3) if these bytes are a binary recording, else 0.
  function isRecording(bytes) {
    if (bytes.length < 4 || bytes[0] !== MAGIC[0] || bytes[1] !== MAGIC[1] || bytes[2] !== MAGIC[2]) return 0;
    return bytes[3] === 2 || bytes[3] === 3 ? bytes[3] : 0;
  }

  // One entry's players, read on from the previous entry's (prev, updated).
  function readPlayers(r, prev) {
    const players = [];
    for (let np = r.uint(), i = 0; i < np; i++) {
      const q = prev[i] || normPlayer({ board: EMPTY });
      const p = normPlayer(q);
      const mask = r.byte();
      if (mask & 1) { const v = r.zz() + (q.score === null ? 0 : q.score + 1); p.score = v === 0 ? null : v - 1; }
      if (mask & 2) p.lines = r.opt();
      if (mask & 4) p.level = r.opt();
      if (mask & 8) { const c = r.byte(); p.next = c ? PIECES[c] : null; }
      if (mask & 16) p.board = readBoard(r, q.board);
      if (mask & 32) {
        const c = r.byte();
        p.piece = c ? { type: PIECES[c], cells: [0, 1, 2, 3].map(() => { const v = r.byte(); return [Math.floor(v / 10), v % 10]; }) } : null;
      }
      if (mask & 64) {
        const m = r.byte();
        p.palette = {};
        STYLES.forEach((s, j) => { if (m & (1 << j)) p.palette[s] = [r.byte(), r.byte(), r.byte()]; });
      }
      prev[i] = p;
      players.push(p);
    }
    return players;
  }

  const KEY_EVERY = 256; // entries between the keyframes open() keeps

  // A binary recording, read without turning it all into objects (an hour
  // is ~100,000 entries). One pass notes each entry's time and keeps the
  // decoder's state every KEY_EVERY entries, so entry(i) decodes at most that
  // many. Reading entries in order is cheapest.
  //   rec.meta {format, started, source, frames}, rec.count, rec.times
  //   (seconds, per entry), rec.events, rec.entry(i) -> {t, players}
  function open(bytes) {
    const version = isRecording(bytes);
    if (!version) throw new Error("not a tetris-vision recording (or a newer version)");
    const r = new Reader(bytes);
    r.i = 4;
    const meta = { format: FORMAT, started: r.str(), source: r.str(), frames: r.uint() };
    const count = r.uint();
    const times = new Float64Array(count);
    const keys = [];
    let t = 0, prev = [];
    for (let k = 0; k < count; k++) {
      if (k % KEY_EVERY === 0) keys.push({ off: r.i, t, prev: prev.map(normPlayer) });
      t += r.zz();
      times[k] = t / 100;
      readPlayers(r, prev);
    }
    const events = [];
    t = 0;
    for (let n = r.uint(), k = 0; k < n; k++) {
      t += r.zz();
      const type = r.uint(), player = r.uint();
      if (type === 0) {
        const lines = r.uint(), total_lines = r.opt(), level = r.opt();
        let score_gain;
        if (version === 2) score_gain = r.opt();
        else { const v = r.zz(); score_gain = v === 0 ? null : v > 0 ? v - 1 : v; }
        events.push({ t: t / 100, type: "clear", lines, total_lines, level, score_gain, player });
      } else if (type === 1) events.push({ t: t / 100, type: "new_game", player });
      else throw new Error("unknown event type " + type);
    }
    // The decoder's place: the next entry it would read is `next`.
    let cur = null;
    function entry(i) {
      if (i < 0 || i >= count) throw new Error("no entry " + i);
      if (cur && cur.next === i + 1 && cur.last) return cur.last;
      if (!cur || cur.next > i || Math.floor(i / KEY_EVERY) > Math.floor(cur.next / KEY_EVERY)) {
        const key = keys[Math.floor(i / KEY_EVERY)];
        const rr = new Reader(bytes);
        rr.i = key.off;
        cur = { r: rr, next: Math.floor(i / KEY_EVERY) * KEY_EVERY, t: key.t, prev: key.prev.map(normPlayer), last: null };
      }
      while (cur.next <= i) {
        cur.t += cur.r.zz();
        const players = readPlayers(cur.r, cur.prev);
        cur.last = { t: cur.t / 100, players: players.map(normPlayer) };
        cur.next++;
      }
      return cur.last;
    }
    return { meta, count, times, events, entry, bytes };
  }

  function decode(bytes) {
    const rec = open(bytes);
    const entries = [];
    for (let i = 0; i < rec.count; i++) entries.push(rec.entry(i));
    return { ...rec.meta, entries, events: rec.events };
  }

  // The JSON document in pieces (for a Blob), without one huge string.
  function* jsonParts(rec) {
    const { format, started, source, frames } = rec.meta;
    yield JSON.stringify({ format, started, source, frames }).slice(0, -1) + ',"entries":[';
    for (let i = 0; i < rec.count; i++) yield (i ? "," : "") + JSON.stringify(rec.entry(i));
    yield '],"events":' + JSON.stringify(rec.events) + "}";
  }

  // The JSON document in the shape decode gives: what a round trip keeps.
  function normalise(doc) {
    const b = (p) => { const q = normPlayer(p); if (!q.board) q.board = EMPTY.slice(); return q; };
    return {
      format: FORMAT, started: doc.started || "", source: doc.source || "", frames: doc.frames || 0,
      entries: (doc.entries || []).map((e) => ({ t: cs(e.t) / 100, players: e.players.map(b) })),
      events: (doc.events || []).map((ev) => ev.type === "clear"
        ? { t: cs(ev.t) / 100, type: "clear", lines: ev.lines, total_lines: ev.total_lines ?? null, level: ev.level ?? null, score_gain: ev.score_gain ?? null, player: ev.player || 0 }
        : { t: cs(ev.t) / 100, type: ev.type, player: ev.player || 0 }),
    };
  }

  function read(bytes) {
    if (isRecording(bytes)) return decode(bytes);
    const doc = JSON.parse(new TextDecoder().decode(bytes));
    if (!doc || !Array.isArray(doc.entries) || !/^tetris-vision\/[12]$/.test(doc.format || "")) throw new Error("not a tetris-vision recording");
    return normalise(doc);
  }

  // Either form, opened for reading on demand (a JSON document is converted).
  function openAny(bytes) {
    return open(isRecording(bytes) ? bytes : encode(read(bytes)));
  }

  return { encode, decode, read, open, openAny, jsonParts, normalise, stream, FORMAT };
});
