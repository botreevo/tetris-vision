// Run the JS port on the cases written by make_parity.py and compare with
// the Python results and the truth.   node web/test/parity.cjs DIR
const fs = require("fs");
const path = require("path");
const dir = process.argv[2];
const cvp = require("../vendor/opencv.js");

(async () => {
  const cv = cvp instanceof Promise ? await cvp : await new Promise((r) => (cvp.Mat ? r(cvp) : (cvp.onRuntimeInitialized = () => r(cvp))));
  const tv = require("../vision.js")(cv);
  const index = JSON.parse(fs.readFileSync(path.join(dir, "index.json")));
  let bad = 0;
  const tally = { found: 0, players: 0, score: 0, lines: 0, level: 0, next: 0, piece: 0, cells: 0, agreePy: 0, fields: 0, filled: 0, styleRight: 0, styleWrong: 0, styleAgree: 0 };
  for (const c of index) {
    const buf = fs.readFileSync(path.join(dir, c.name + ".rgba"));
    const img = cv.matFromArray(c.h, c.w, cv.CV_8UC4, buf);
    const t0 = Date.now();
    const r = tv.analyze(img);
    const ms = Date.now() - t0;
    img.delete();
    const line = [];
    c.truth.forEach((t, i) => {
      tally.players++;
      const gt = c.truth_corners[i];
      const cell = Math.hypot(gt[1][0] - gt[0][0], gt[1][1] - gt[0][1]) / 10;
      const p = r.players.find((p) => Math.hypot(p.board_corners[0][0] - gt[0][0], p.board_corners[0][1] - gt[0][1]) < 3 * cell);
      const py = c.python.players[i];
      if (!p) { line.push("MISSING"); bad++; return; }
      tally.found++;
      const err = Math.max(...p.board_corners.map((q, k) => Math.hypot(q[0] - gt[k][0], q[1] - gt[k][1]))) / cell;
      for (const k of ["score", "lines", "level", "next"]) {
        if (p[k] === t[k]) tally[k]++;
        tally.fields++;
        if (py && p[k] === py[k]) tally.agreePy++;
      }
      if (JSON.stringify(p.piece) === JSON.stringify(t.piece)) tally.piece++;
      tally.cells += p.cells.reduce((s, row, r) => s + [...row].filter((v, k) => v === t.cells[r][k]).length, 0) / 200;
      // Block styles, over the cells that are filled in the truth.
      t.styles.forEach((row, r) => [...row].forEach((v, k) => {
        if (v === ".") return;
        const js = p.styles[r][k];
        tally.filled++;
        if (js === v) tally.styleRight++;
        else if ("123".includes(js)) tally.styleWrong++;
        if (py && py.styles && py.styles[r][k] === js) tally.styleAgree++;
      }));
      if (err > 0.35) bad++;
      line.push(`err ${err.toFixed(2)} js ${p.score}/${p.lines}/${p.level}/${p.next}/${p.piece && p.piece.type} py ${py && [py.score, py.lines, py.level, py.next, py.piece && py.piece.type].join("/")}`);
    });
    console.log(`${c.name.padEnd(8)} ${String(ms).padStart(5)}ms  ${line.join(" | ")}`);
  }
  const n = tally.players;
  console.log(`\nfound ${tally.found}/${n}; right: score ${tally.score}, lines ${tally.lines}, level ${tally.level}, next ${tally.next}, piece ${tally.piece}; cells ${(100 * tally.cells / tally.found).toFixed(2)}%; agrees with Python on ${tally.agreePy}/${tally.fields} fields`);
  const pc = (v) => (100 * v / tally.filled).toFixed(1) + "%";
  console.log(`styles of filled cells: right ${pc(tally.styleRight)}, wrong ${pc(tally.styleWrong)}, same as Python ${pc(tally.styleAgree)}`);
  process.exit(bad ? 1 : 0);
})();
