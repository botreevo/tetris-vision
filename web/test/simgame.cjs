// A simulated game, frame by frame, with the noise a camera adds: cells
// settling a frame apart, one-frame sparkles, the clear animation.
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
    // Lower is better, and much better if it fills rows.
    const placed = cells.map(([r, c]) => [r + r0, c + c0]);
    const fills = new Set(placed.map(([r]) => r));
    let full = 0;
    for (const r of fills) if (b[r].every((v, c) => v !== "." || placed.some(([pr, pc]) => pr === r && pc === c))) full++;
    // Avoid covering empty cells.
    let holes = 0;
    for (const [r, c] of placed) for (let rr = r + 1; rr < 20 && b[rr][c] === "." && !placed.some(([pr, pc]) => pr === rr && pc === c); rr++) holes++;
    const score = r0 + 6 * full - 3 * holes + rand() * 2;
    if (!best || score > best.score) best = { score, cells: cells.map(([r, c]) => [r + r0, c + c0]) };
  }
  return best && best.cells;
}

// Adds frames of a game of n random pieces to sink (anything with add(entry)),
// from time t; pushes { type, cells, lines } per piece to truth. The frames'
// score and lines are what the HUD would show (state carries them between
// games). Returns the time of the last frame.
function game(sink, t, n, truth, state = { score: 0, lines: 0 }) {
  let b = empty();
  const fr = (board, piece, dt = 1 / 30) => { t += dt; sink.add({ t: Math.round(t * 100) / 100, players: [{ score: state.score, lines: state.lines, level: 4, next: null, board: rowsOf(board), piece, palette: {} }] }); };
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
    state.lines += full.length;
    state.score += [0, 40, 100, 300, 1200][full.length] * 5 + Math.floor(rand() * 20);
    for (let i = 0; i < 6; i++) fr(b, null);
  }
  for (let i = 0; i < 20; i++) fr(b, null);
  return t;
}


module.exports = { game };
