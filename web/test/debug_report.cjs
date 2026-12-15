// Summarise a debug log downloaded from the app with ?debug.
//   node web/test/debug_report.cjs tetris-debug-....json[.gz] [OUTDIR]
// With OUTDIR, also writes each snapshot there as NNN.jpg, plus NNN.json with
// why it was taken, that frame's reads and the boxes found (in the JPEG's
// pixels).
const fs = require("fs");
const zlib = require("zlib");
const path = require("path");

const [file, out] = process.argv.slice(2);
let raw = fs.readFileSync(file);
if (raw[0] === 0x1f && raw[1] === 0x8b) raw = zlib.gunzipSync(raw);
const log = JSON.parse(raw.toString("utf8"));
if (log.format !== "tetris-vision-debug/1") throw new Error("not a tetris-vision debug log: " + log.format);

const col = Object.fromEntries(log.frame_columns.map((c, i) => [c, i]));
const pcol = Object.fromEntries(log.player_columns.map((c, i) => [c, i]));
const F = log.frames;
const q = (a, f) => { const s = a.filter((v) => v !== null && v !== undefined).sort((x, y) => x - y); return s.length ? s[Math.min(s.length - 1, Math.floor(s.length * f))] : null; };
const stats = (a) => `p50 ${q(a, 0.5)}  p90 ${q(a, 0.9)}  p99 ${q(a, 0.99)}  max ${q(a, 1)}`;
const pct = (n, d) => (d ? `${((100 * n) / d).toFixed(1)}%` : "-");
const mins = (t) => `${Math.floor(t / 60)}:${String(Math.round(t % 60)).padStart(2, "0")}`;

console.log(`== ${file}`);
console.log(`started ${log.started}, version ${log.version}, ${F.length} frames over ${F.length ? mins(F[F.length - 1][col.t] - F[0][col.t]) : "0:00"}`);
console.log(`device: ${log.env.userAgent}`);
console.log(`  cores ${log.env.cores}, memory ${log.env.memory_gb} GB, screen ${log.env.screen.join("x")} @${log.env.pixel_ratio}, bitmaps ${log.env.image_bitmaps}, frame callback ${log.env.video_frame_callback}`);
for (const c of log.cameras) {
  const s = c.settings || {};
  console.log(`camera at ${mins(c.t)}: ${c.label || "?"} ${s.width}x${s.height} @${s.frameRate} fps, facing ${s.facingMode}` +
    (c.capabilities && c.capabilities.width ? ` (max ${c.capabilities.width.max}x${c.capabilities.height.max} @${c.capabilities.frameRate && c.capabilities.frameRate.max})` : ""));
}

console.log("\n-- speed");
const S = log.seconds;
console.log(`camera fps:   ${stats(S.map((s) => s.camera_fps))}`);
console.log(`analysed fps: ${stats(S.map((s) => s.analysed_fps))}`);
const behind = S.filter((s) => s.camera_fps > 0 && s.analysed_fps < 0.9 * s.camera_fps).length;
console.log(`seconds analysing < 90% of camera frames: ${behind}/${S.length} (${pct(behind, S.length)})`);
for (const k of ["worker_ms", "round_trip_ms", "capture_ms", ...log.frame_columns.filter((c) => c.endsWith("_ms") && !["worker_ms", "round_trip_ms", "capture_ms"].includes(c))])
  console.log(`${k.padEnd(14)} ${stats(F.map((f) => f[col[k]]))}`);
const modes = {};
for (const f of F) modes[f[col.mode]] = (modes[f[col.mode]] || 0) + 1;
console.log("modes:", Object.entries(modes).map(([k, v]) => `${k} ${pct(v, F.length)}`).join(", "));
const byMode = {};
for (const f of F) (byMode[f[col.mode]] = byMode[f[col.mode]] || []).push(f[col.worker_ms]);
for (const [k, a] of Object.entries(byMode)) console.log(`  worker_ms when ${k}: ${stats(a)}`);
console.log(`pixels sent %: ${stats(F.map((f) => f[col.crop_pct]))}`);

console.log("\n-- reads");
const counts = {};
for (const f of F) counts[f[col.players].length] = (counts[f[col.players].length] || 0) + 1;
console.log("boards found per frame:", Object.entries(counts).map(([k, v]) => `${k}: ${pct(v, F.length)}`).join(", "));
const CONF = { score: 0.02, lines: 0.05, level: 0.05 };
for (let p = 0; p < 4; p++) {
  const rows = F.map((f) => f[col.players][p]).filter(Boolean);
  if (!rows.length) continue;
  const parts = Object.entries(CONF).map(([k, c]) => `${k} sure ${pct(rows.filter((r) => r[pcol[k + "_conf"]] >= c).length, rows.length)}`);
  const nxt = pct(rows.filter((r) => r[pcol.next]).length, rows.length);
  const boxes = {};
  for (const r of rows) for (const b of r[pcol.boxes_seen]) boxes[b] = (boxes[b] || 0) + 1;
  console.log(`player ${p + 1} (${rows.length} frames): ${parts.join(", ")}, next read ${nxt}; boxes seen ${Object.entries(boxes).map(([b, n]) => `${b} ${pct(n, rows.length)}`).join(" ")}; fit rms ${q(rows.map((r) => r[pcol.fit_rms_px]), 0.5)} px`);
}

console.log(`\n-- events (${log.events.length})`);
for (const e of log.events) console.log(`  ${mins(e.t_session)} player ${e.player} ${e.type}${e.type === "clear" ? ` ${e.lines} -> ${e.total_lines} lines, score +${e.score_gain}, level ${e.level}` : ""}`);

const det = log.notes.filter((n) => n.kind === "detect");
if (det.length) {
  const found = {};
  for (const n of det) found[n.found] = (found[n.found] || 0) + 1;
  console.log(`\n-- background detects (${det.length}): ms ${stats(det.map((n) => n.ms))}; boards found ${Object.entries(found).map(([k, v]) => `${k}: ${v}`).join(", ")}`);
}
const bat = log.notes.filter((n) => n.kind === "battery");
if (bat.length > 1) {
  const a = bat[0], b = bat[bat.length - 1];
  console.log(`battery ${Math.round(a.level * 100)}% -> ${Math.round(b.level * 100)}% over ${mins(b.t - a.t)}${b.charging ? " (charging)" : ""}`);
}
const other = log.notes.filter((n) => n.kind !== "detect" && n.kind !== "battery");
console.log(`\n-- notes (${other.length})`);
for (const n of other) { const { t, kind, ...rest } = n; console.log(`  ${mins(t)} ${kind} ${Object.keys(rest).length ? JSON.stringify(rest) : ""}`); }

console.log(`\n-- snapshots (${log.snapshots.length})`);
const reasons = {};
for (const s of log.snapshots) reasons[s.reason.replace(/[\d.]+ ms/, "N ms")] = (reasons[s.reason.replace(/[\d.]+ ms/, "N ms")] || 0) + 1;
for (const [k, v] of Object.entries(reasons)) console.log(`  ${v} x ${k}`);
if (out) {
  fs.mkdirSync(out, { recursive: true });
  log.snapshots.forEach((s, i) => {
    const n = String(i).padStart(3, "0");
    fs.writeFileSync(path.join(out, `${n}.jpg`), Buffer.from(s.jpeg.split(",")[1], "base64"));
    const { jpeg, ...rest } = s;
    fs.writeFileSync(path.join(out, `${n}.json`), JSON.stringify(rest, null, 1));
  });
  console.log(`  written to ${out}/NNN.jpg and NNN.json`);
}
