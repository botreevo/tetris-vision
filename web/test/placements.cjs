// Placements from simulated recordings: random games drawn frame by frame
// with the noise a camera adds (cells settling a frame apart, one-frame
// sparkles, the clear animation), plus a break in the middle.
//   node web/test/placements.cjs
const assert = require("assert");
const R = require("../recording.js");
const P = require("../placements.js");

const { game } = require("./simgame.cjs");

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
