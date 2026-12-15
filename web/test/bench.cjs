// Replay the web app's per-frame loop (TetrisVision.session) and time it.
//   node web/test/bench.cjs VIDEO [--fps N] [--expect JSON]
//   node web/test/bench.cjs FRAMES.rgba WIDTH HEIGHT [--fps N] [--expect JSON]
// A video is decoded with ffmpeg. --expect lists, from a frame index on, each
// player's [score, lines, level], e.g. for tests/make_video.py's clip:
//   '[[0, [[15636,4,12],[31340,8,12]]], [40, [[31340,8,12],[31340,8,12]]]]'
// Reports per-stage times, how often each value was sure, and any sure but
// wrong reads (there should be none).
const fs = require("fs");
const { spawn } = require("child_process");

const args = process.argv.slice(2);
const opt = (name, def) => {
  const i = args.indexOf(name);
  if (i < 0) return def;
  const v = args[i + 1];
  args.splice(i, 2);
  return v;
};
const fps = Number(opt("--fps", "10"));
const verbose = args.includes("-v") && args.splice(args.indexOf("-v"), 1);
const expect = JSON.parse(opt("--expect", "[]"));
const cfg = JSON.parse(opt("--cfg", "{}")); // passed to session()
const [file, W0, H0] = args;

function probe(f) {
  return new Promise((resolve, reject) => {
    const p = spawn("ffprobe", ["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", f]);
    let out = "";
    p.stdout.on("data", (d) => (out += d));
    p.on("close", (c) => (c ? reject(new Error("ffprobe failed")) : resolve(out.trim().split(",").map(Number))));
  });
}

// Yields frames as Buffers of W*H*4 bytes.
async function* frames(f, W, H) {
  const size = W * H * 4;
  if (f.endsWith(".rgba")) {
    const buf = fs.readFileSync(f);
    for (let i = 0; i + size <= buf.length; i += size) yield buf.subarray(i, i + size);
    return;
  }
  const p = spawn("ffmpeg", ["-v", "error", "-i", f, "-f", "rawvideo", "-pix_fmt", "rgba", "-"]);
  let acc = Buffer.alloc(0);
  for await (const chunk of p.stdout) {
    acc = Buffer.concat([acc, chunk]);
    while (acc.length >= size) {
      yield Buffer.from(acc.subarray(0, size));
      acc = acc.subarray(size);
    }
  }
}

(async () => {
  const [W, H] = file.endsWith(".rgba") ? [+W0, +H0] : await probe(file);
  const cvp = require("../vendor/opencv.js");
  const cv = cvp instanceof Promise ? await cvp : await new Promise((r) => (cvp.Mat ? r(cvp) : (cvp.onRuntimeInitialized = () => r(cvp))));
  const tv = require("../vision.js")(cv);
  const session = tv.session(cfg);
  const times = [], stages = {}, modes = {}, sure = {}, wrong = [];
  let i = 0, crop = null, cropPx = 0;
  for await (const buf of frames(file, W, H)) {
    const full = cv.matFromArray(H, W, cv.CV_8UC4, buf);
    // Send what the app would: the region the session asked for, if any.
    let img = full, offset = [0, 0];
    if (crop) {
      img = full.roi(new cv.Rect(...crop)).clone();
      offset = [crop[0], crop[1]];
    }
    cropPx += img.cols * img.rows;
    const t0 = process.hrtime.bigint();
    const r = session.step(img, { t: i / fps, retry: i % fps === 0, offset, size: [W, H] });
    times.push(Number(process.hrtime.bigint() - t0) / 1e6);
    crop = r.want || null;
    if (img !== full) img.delete();
    full.delete();
    modes[r.mode] = (modes[r.mode] || 0) + 1;
    for (const [k, v] of Object.entries(r.timing || {})) stages[k] = (stages[k] || 0) + v;
    const ex = expect.filter(([from]) => i >= from).pop();
    r.players.forEach((p, j) => {
      ["score", "lines", "level"].forEach((k, q) => {
        const key = `p${j + 1}.${k}`;
        sure[key] = (sure[key] || 0) + (p[k + "_ok"] ? 1 : 0);
        if (ex && p[k + "_ok"] && p[k] !== ex[1][j][q]) wrong.push(`frame ${i} ${key} ${p[k]} (want ${ex[1][j][q]})`);
      });
    });
    if (verbose)
      console.log(String(i).padStart(3), (r.mode || "").padEnd(6), `quick ${r.quick}`, r.players.map((p) => ["score", "lines", "level"].map((k) => `${p[k]}${p[k + "_ok"] ? "" : "?"}(${p[k + "_confidence"]})`).join(" ")).join(" | "), `${times[times.length - 1].toFixed(0)} ms`);
    i++;
  }
  const s = times.slice(1).sort((a, b) => a - b);
  const q = (f) => s[Math.min(s.length - 1, Math.floor(s.length * f))].toFixed(1);
  console.log(`${i} frames ${W}x${H}: first ${times[0].toFixed(0)} ms, then median ${q(0.5)}, p90 ${q(0.9)}, max ${q(1)} ms; mean ${(s.reduce((a, b) => a + b, 0) / s.length).toFixed(1)} ms`);
  console.log("stages (mean ms):", Object.entries(stages).map(([k, v]) => `${k} ${(v / i).toFixed(1)}`).join(", "));
  console.log("modes:", JSON.stringify(modes), `pixels sent ${(cropPx / i / (W * H) * 100).toFixed(0)}% of full`);
  console.log("sure:", Object.entries(sure).map(([k, v]) => `${k} ${v}/${i}`).join(", "));
  console.log(wrong.length ? `SURE BUT WRONG (${wrong.length}):\n  ` + wrong.join("\n  ") : "no sure-but-wrong reads");
  process.exitCode = wrong.length ? 1 : 0;
})();
