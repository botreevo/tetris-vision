// Replay the app's per-frame loop over raw RGBA frames and time it.
//   node web/test/bench.cjs FRAMES.rgba WIDTH HEIGHT
// Mirrors worker.js: tracking state carried between frames.
const fs = require("fs");
const [file, W, H] = [process.argv[2], +process.argv[3], +process.argv[4]];
const cvp = require("../vendor/opencv.js");
(async () => {
  const cv = cvp instanceof Promise ? await cvp : await new Promise((r) => (cvp.Mat ? r(cvp) : (cvp.onRuntimeInitialized = () => r(cvp))));
  const tv = require("../vision.js")(cv);
  const buf = fs.readFileSync(file), size = W * H * 4, n = Math.floor(buf.length / size);
  const session = tv.session ? tv.session() : null;
  let aligns = null, times = [], reads = [], modes = [];
  for (let i = 0; i < n; i++) {
    const img = cv.matFromArray(H, W, cv.CV_8UC4, buf.subarray(i * size, (i + 1) * size));
    const t0 = process.hrtime.bigint();
    const r = session ? session.step(img, { t: i / 10, retry: i % 10 === 0 }) : tv.analyze(img, { maxSide: 1280, aligns, retry: i % 10 === 0 });
    times.push(Number(process.hrtime.bigint() - t0) / 1e6);
    aligns = r.aligns;
    modes.push(r.mode); reads.push(r.players.map((p) => `${p.score}/${p.lines}/${p.level}`).join(" "));
    img.delete();
  }
  const s = times.slice(1).sort((a, b) => a - b);
  console.log(`${n} frames ${W}x${H}: first ${times[0].toFixed(0)} ms, then median ${s[s.length >> 1].toFixed(0)} ms, p90 ${s[Math.floor(s.length * 0.9)].toFixed(0)} ms, max ${s[s.length - 1].toFixed(0)} ms`);
  console.log("modes:", modes.map((m) => (m === "detect" ? "D" : m === "track" ? "." : "-")).join(""));
  console.log("reads:", [...new Set(reads)].join(" | "));
})();
