// Placements from simulated recordings: random games drawn frame by frame
// with the noise a camera adds (cells settling a frame apart, one-frame
// sparkles, the clear animation), plus a break in the middle.
//   node web/test/placements.cjs
const assert = require("assert");
const R = require("../recording.js");
const P = require("../placements.js");

let seed = 7;
const rand = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
const pick = (a) => a[Math.floor(rand() * a.length)];
const BASE = { I: [[0, 0], [0, 1], [0, 2], [0, 3]], O: [[0, 0], [0, 1], [1, 0], [1, 1]], T: [[0, 0], [0, 1], [0, 2], [1, 1]], S: [[0, 1], [0, 2], [1, 0], [1, 1]], Z: [[0, 0], [0, 1], [1, 1], [1, 2]], J: [[0, 0], [0, 1], [0, 2], [1, 2]], L: [[0, 0], [0, 1], [0, 2], [1, 0]] };
const rot = (cells) => { const c = cells.map(([r, q]) => [q, -r]); const r0 = Math.min(...c.map((p) => p[0])), c0 = Math.min(...c.map((p) => p[1])); return c.map(([r, q]) => [r - r0, q - c0]); };
const empty = () => Array.from({ length: 20 }, () => Array(10).fill("."));
const rowsOf = (b) => b.map((r) => r.join(""));

// Drop a random piece onto b; returns its cells (or null if it doesn't fit).
function drop(b, type) {
  let cells = BASE[type];
  for (let k = Math.floor(rand() * 4); k > 0; k--) cells = rot(cells);
  const w = Math.max(...cells.map((p) => p[1])) + 1;
  // Prefer columns that keep the stack low, so games last.
  let best = null;
  for (let c0 = 0; c0 + w <= 10; c0++) {
    let r0 = 0;
    while (cells.every(([r, c]) => r + r0 + 1 < 20 && b[r + r0 + 1][c + c0] === ".")) r0++;
    if (!cells.every(([r, c]) => b[r + r0][c + c0] === ".")) continue;
    const score = r0 + rand() * 3;
    if (!best || score > best.score) best = { score, cells: cells.map(([r, c]) => [r + r0, c + c0]) };
  }
  return best && best.cells;
}

function game(stream, t, n, truth) {
  let b = empty();
  const fr = (board, piece, dt = 1 / 30) => { t += dt; stream.add({ t: Math.round(t * 100) / 100, players: [{ score: 0, lines: 0, level: 4, next: null, board: rowsOf(board), piece, palette: {} }] }); };
  for (let i = 0; i < 20; i++) fr(b, null);
  for (let k = 0; k < n; k++) {
    const type = pick(Object.keys(BASE));
    const cells = drop(b, type);
    if (!cells) break;
    // Falling: the piece above its landing spot, a few frames, with a sparkle.
    for (let f = 0; f < 25; f++) {
      const up = Math.max(0, 6 - Math.floor(f / 4));
      const pc = cells.map(([r, c]) => [Math.max(0, r - up), c]);
      const noisy = b.map((r) => r.slice());
      if (rand() < 0.05) noisy[Math.floor(rand() * 20)][Math.floor(rand() * 10)] = "#";
      fr(noisy, up ? { type, cells: pc } : null);
    }
    // Lock: cells appear a frame apart.
    for (const [r, c] of cells) { b[r][c] = "#"; fr(b, null); }
    const full = b.map((r, i) => (r.every((v) => v !== ".") ? i : -1)).filter((i) => i >= 0);
    if (full.length) {
      // Clear animation: full rows empty from the middle out.
      for (let s = 0; s < 5; s++) {
        for (const r of full) { b[r][4 - s] = "."; b[r][5 + s] = "."; }
        fr(b, null); fr(b, null);
      }
      const kept = b.filter((_, i) => !full.includes(i));
      b = [...Array.from({ length: full.length }, () => Array(10).fill(".")), ...kept];
    }
    truth.push({ type, cells, lines: full.length });
    for (let i = 0; i < 6; i++) fr(b, null);
  }
  for (let i = 0; i < 20; i++) fr(b, null);
  return t;
}

const stream = R.stream();
const truth1 = [], truth2 = [];
let t = game(stream, 0, 60, truth1);
// Camera lost for 4 s (nothing recorded), then a different game.
t += 4;
game(stream, t, 40, truth2);
const rec = R.open(stream.finish({ started: "", source: "test" }, []));
const out = P.extract(rec);
const got = out.sequences.map((s) => s.placements.map((p) => ({ type: p.type, cells: p.cells.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]), lines: p.lines })));
const norm = (ps) => ps.map((p) => ({ ...p, cells: p.cells.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]) }));
console.log(`truth ${truth1.length} + ${truth2.length} pieces; got ${out.sequences.map((s) => s.placements.length).join(" + ")} in ${out.sequences.length} sequences`);
assert.strictEqual(out.sequences.length, 2);
assert.deepStrictEqual(got[0], norm(truth1));
assert.deepStrictEqual(got[1], norm(truth2));
// boards() replays a sequence to its last board.
const last = P.boards(out.sequences[0]);
assert.strictEqual(last.length, truth1.length + 1);
console.log("ok");
