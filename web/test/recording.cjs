// Round trips recordings through the binary form and checks nothing changes.
//   node web/test/recording.cjs [RECORDING.json|.tvr ...]
// With no files, uses random recordings.
const fs = require("fs");
const assert = require("assert");
const R = require("../recording.js");

let seed = 1;
const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31);
const pick = (a) => a[Math.floor(rnd() * a.length)];

function randomDoc(nEntries, players) {
  const doc = { format: "tetris-vision/2", started: new Date(0).toISOString(), source: "camera", frames: nEntries * 7, entries: [], events: [] };
  const state = Array.from({ length: players }, () => ({ score: null, lines: null, level: null, next: null, board: null, piece: null, palette: {} }));
  let t = 0;
  for (let k = 0; k < nEntries; k++) {
    t += Math.round(rnd() * 300) / 100;
    for (const p of state) {
      if (rnd() < 0.5) p.score = (p.score || 0) + Math.floor(rnd() * 2000);
      if (rnd() < 0.2) p.lines = (p.lines || 0) + 1;
      if (rnd() < 0.05) p.level = Math.floor(rnd() * 30);
      if (rnd() < 0.5) p.next = pick([..."IOTSZJL"]);
      if (rnd() < 0.6) {
        const cells = [...(p.board || Array(20).fill("..........")).join("")];
        const n = rnd() < 0.1 ? 120 : 4;
        for (let i = 0; i < n; i++) cells[Math.floor(rnd() * 200)] = pick([..."..123#"]);
        p.board = Array.from({ length: 20 }, (_, r) => cells.slice(r * 10, r * 10 + 10).join(""));
      }
      p.piece = rnd() < 0.7 ? { type: pick([..."IOTSZJL"]), cells: [[0, 4], [0, 5], [1, 4], [1, 5]].map(([r, c]) => [r + Math.floor(rnd() * 18), c]) } : null;
      if (rnd() < 0.3) p.palette = { 1: [230, 225, 240], 2: [Math.floor(rnd() * 256), 40, 220], ...(rnd() < 0.5 ? { 3: [100, 250, 250] } : {}) };
    }
    doc.entries.push({ t, players: state.map((p) => JSON.parse(JSON.stringify(p))) });
    if (rnd() < 0.2) doc.events.push({ t: t - 0.4, type: "clear", lines: 1 + Math.floor(rnd() * 4), total_lines: 8, level: 12, score_gain: rnd() < 0.2 ? null : pick([15704, 0, -2000, -1, 1]), player: 1 });
    if (rnd() < 0.02) doc.events.push({ t, type: "new_game", player: 2 });
  }
  return doc;
}

function check(doc, name) {
  const bin = R.encode(doc);
  const back = R.decode(bin);
  assert.deepStrictEqual(back, R.normalise(doc), name + ": round trip changed the recording");
  assert.deepStrictEqual(R.decode(R.encode(back)), back, name + ": second round trip");
  const json = JSON.stringify(doc).length;
  console.log(`${name}: ${doc.entries.length} entries, JSON ${json} bytes, binary ${bin.length} bytes (${(json / bin.length).toFixed(1)}x smaller)`);
}

const files = process.argv.slice(2);
if (files.length) for (const f of files) check(R.read(fs.readFileSync(f)), f);
else {
  check(randomDoc(0, 1), "empty");
  check(randomDoc(200, 1), "random 1p");
  check(randomDoc(500, 2), "random 2p");
  // A version 1 document reads as version 2 with no colours.
  const v1 = { format: "tetris-vision/1", started: "x", source: "video", frames: 3, entries: [{ t: 0.5, players: [{ score: 1, lines: 0, level: 0, next: "T", board: Array(20).fill("#........."), piece: null }] }], events: [] };
  const d = R.read(Buffer.from(JSON.stringify(v1)));
  assert.strictEqual(d.entries[0].players[0].board[0], "#.........");
  check(v1, "version 1");
  // Version 2 binaries (score_gain stored as opt) still read.
  const v2 = Uint8Array.from([0x54, 0x56, 0x52, 0x02, 0, 0, 0, 0, 1, 0, 0, 1, 4, 9, 13, 15705 % 128 + 128, 15705 >> 7]);
  assert.deepStrictEqual(R.read(v2).events, [{ t: 0, type: "clear", lines: 4, total_lines: 8, level: 12, score_gain: 15704, player: 1 }]);
}
if (!files.length) {
  // open(): any entry, in any order, as decode has it.
  const doc = randomDoc(1000, 2), bin = R.encode(doc), all = R.decode(bin).entries, rec = R.open(bin);
  for (let k = 0; k < 400; k++) { const i = Math.floor(rnd() * all.length); assert.deepStrictEqual(rec.entry(i), all[i], "entry " + i); }
  for (let i = all.length - 1; i >= 0; i -= 7) assert.deepStrictEqual(rec.entry(i), all[i]);
  assert.deepStrictEqual(JSON.parse([...R.jsonParts(rec)].join("")), R.decode(bin), "jsonParts");
  // An hour of one player at 31 frames/s: the piece falls a row every 3
  // frames, locks every 1.5 s, and the board changes then.
  const st = R.stream();
  let board = Array(20).fill(".........."), t0 = Date.now();
  const n = 31 * 3600;
  for (let f = 0; f < n; f++) {
    const lock = f % 46 === 45, y = Math.floor((f % 46) / 3) % 18, x = (f * 7) % 7;
    if (lock) { const cells = [...board.join("")]; for (let k = 0; k < 4; k++) cells[(19 - (f / 46) % 6 | 0) * 10 + (x + k) % 10] = "123"[f % 3]; board = Array.from({ length: 20 }, (_, r) => cells.slice(r * 10, r * 10 + 10).join("")); }
    st.add({ t: f / 31, players: [{ score: Math.floor(f / 46) * 40, lines: Math.floor(f / 460), level: 4, next: "IOTSZJL"[Math.floor(f / 46) % 7], board, piece: lock ? null : { type: "T", cells: [[y, x], [y, x + 1], [y, x + 2], [y + 1, x + 1]] }, palette: { 1: [230, 230, 240], 2: [200, 80, 210] } }] });
  }
  const bytes = st.finish({ started: "x", source: "camera", frames: n }, []);
  const enc = Date.now() - t0; t0 = Date.now();
  const hr = R.open(bytes);
  const opened = Date.now() - t0; t0 = Date.now();
  for (let k = 0; k < 1000; k++) hr.entry(Math.floor(rnd() * n));
  console.log(`an hour (${n} frames): ${(bytes.length / 1024).toFixed(0)} KB; encode ${enc} ms, open ${opened} ms, 1000 random entries ${Date.now() - t0} ms`);
}
console.log("ok");
