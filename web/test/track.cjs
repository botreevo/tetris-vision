// The app's Track (app.js) on simulated games whose LINES digits misread:
// clears must come from the pieces placed, one per clearing piece, and the
// line count must match the game, with one new game where the second starts.
//   node web/test/track.cjs
const assert = require("assert");
const fs = require("fs");
const path = require("path");
const TVPlacements = require("../placements.js");
const { game } = require("./simgame.cjs");

// Track and what it needs, out of app.js (which is a page script).
const src = fs.readFileSync(path.join(__dirname, "..", "app.js"), "utf8");
const head = src.slice(0, src.indexOf("// ---------- worker"));
const consts = head.split("\n").filter((l) => /^const (HOLD|GAIN_WINDOW|LINES_TRUST|CLEAR_BASE) /.test(l)).join("\n");
const Track = new Function("TVPlacements", consts + "\n" + head.slice(head.indexOf("// ---------- stable values")) + "\nreturn Track;")(TVPlacements);

const frames = [], truth1 = [], truth2 = [];
const sink = { add: (e) => frames.push(e) };
let t = game(sink, 0, 60, truth1, { score: 7100, lines: 8 });
t = game(sink, t + 4, 40, truth2, { score: 0, lines: 0 });

// Misreads: one-frame junk, a 2 s run of 0 mid-game, a 1 s run of 187.
let seed = 3;
const rand = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
frames.forEach((e, i) => {
  const p = e.players[0];
  if (rand() < 0.03) p.lines = Math.floor(rand() * 200);
  if (i >= 600 && i < 660) p.lines = 0;
  if (i >= 900 && i < 930) p.lines = 187;
});

const tr = new Track(), events = [];
for (const e of frames) {
  const q = e.players[0];
  const cells = q.board.slice();
  if (q.piece) for (const [r, c] of q.piece.cells) cells[r] = cells[r].slice(0, c) + "#" + cells[r].slice(c + 1);
  const p = { board: q.board, piece: q.piece, styles: cells.map((r) => r.replace(/#/g, "1")), palette: {}, unsure: [],
    score: q.score, score_ok: true, lines: q.lines, lines_ok: true, level: 4, level_ok: true, next: null };
  events.push(...tr.update(e.t, p).events);
}
const clears = events.filter((e) => e.type === "clear");
const want = [...truth1, ...truth2].filter((p) => p.lines);
console.log(`${clears.length} clears (want ${want.length}), new games: ${events.filter((e) => e.type === "new_game").length}, final lines ${tr.state().lines}`);
assert.deepStrictEqual(clears.map((e) => e.lines), want.map((p) => p.lines));
assert.strictEqual(events.filter((e) => e.type === "new_game").length, 1);
const lines2 = truth2.reduce((n, p) => n + p.lines, 0);
assert.strictEqual(tr.state().lines, lines2);
// Each clear's total and score gain (base at level 4 plus up to 19 soft drop).
const firstGame = clears.slice(0, truth1.filter((p) => p.lines).length);
assert.strictEqual(firstGame[firstGame.length - 1].total_lines, 8 + truth1.reduce((n, p) => n + p.lines, 0));
for (const e of clears) assert.ok(e.score_gain === null || (e.score_gain >= [0, 40, 100, 300, 1200][e.lines] * 5 && e.score_gain < [0, 40, 100, 300, 1200][e.lines] * 5 + 20), JSON.stringify(e));
console.log(`score gains found for ${clears.filter((e) => e.score_gain !== null).length} of ${clears.length}`);
console.log("ok");
