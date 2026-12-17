// Drive the web app in headless Chromium with a fake camera.
//   node web/test/browser.cjs URL CAMERA.mjpeg OUTDIR [seconds]
// (URL ending in ?debug also prints the page's timing readout)
// Starts the camera, records, stops, downloads the recording (.tvr) into
// OUTDIR, replays it, saves it as JSON from the replay view and opens both
// files again, and takes screenshots. Exits non-zero if nothing was recorded
// or the forms disagree.
const { chromium } = require("playwright");
const fs = require("fs");
const path = require("path");
const assert = require("assert");
const TVR = require("../recording.js");

(async () => {
  const [url, cam, out, secs = "12"] = process.argv.slice(2);
  fs.mkdirSync(out, { recursive: true });
  const browser = await chromium.launch({
    args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", `--use-file-for-fake-video-capture=${cam}`],
  });
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: 2, acceptDownloads: true });
  page.on("console", (m) => m.type() === "error" && console.log("console:", m.text()));
  page.on("pageerror", (e) => console.log("pageerror:", e.message));
  await page.goto(url);
  await page.waitForFunction(() => document.getElementById("status").textContent.startsWith("Ready"), null, { timeout: 120000 });
  console.log("opencv ready");
  await page.click("#camera");
  await page.waitForFunction(() => /board/.test(document.getElementById("status").textContent) && !/No board/.test(document.getElementById("status").textContent), null, { timeout: 60000 });
  await page.click("#record");
  await page.waitForTimeout(Number(secs) * 1000);
  await page.screenshot({ path: path.join(out, "camera.png") });
  await page.click("#record");
  const [dl] = await Promise.all([page.waitForEvent("download"), page.click("#download")]);
  const file = path.join(out, "recording.tvr");
  await dl.saveAs(file);
  const rec = TVR.read(fs.readFileSync(file));
  console.log(`binary recording ${fs.statSync(file).size} bytes, ${JSON.stringify(rec).length} as JSON`);
  // Replay it, part way through.
  await page.click("#replay-last");
  await page.waitForSelector("#replay:not([hidden])");
  if (rec.entries.length) await page.evaluate((t) => Replay.seek(t), rec.entries[Math.floor(rec.entries.length * 0.6)].t);
  await (await page.$("#replay")).screenshot({ path: path.join(out, "replay.png") });
  // The JSON the replay view saves is the same recording.
  const [dlj] = await Promise.all([page.waitForEvent("download"), page.click("#rp-json")]);
  const jfile = path.join(out, "recording.json");
  await dlj.saveAs(jfile);
  assert.deepStrictEqual(TVR.read(fs.readFileSync(jfile)), rec, "JSON from the replay view differs from the binary");
  assert.ok(Array.isArray(JSON.parse(fs.readFileSync(jfile, "utf8")).placements), "JSON has placements");
  // Placements save on their own too.
  const [dlp] = await Promise.all([page.waitForEvent("download"), page.click("#rp-pieces")]);
  const pfile = path.join(out, "placements.json");
  await dlp.saveAs(pfile);
  const pl = JSON.parse(fs.readFileSync(pfile, "utf8"));
  assert.strictEqual(pl.format, "tetris-vision-placements/1");
  console.log("placements:", pl.players.map((p) => `${p.placements} in ${p.sequences.length} sequences`).join(", "), "|", await page.textContent("#rp-info"));
  // Both files open again.
  for (const f of [file, jfile]) {
    await page.click("#rp-close");
    await page.setInputFiles("#open-rec", f);
    await page.waitForSelector("#replay:not([hidden])");
    const n = await page.evaluate(() => Replay.rec.count);
    assert.strictEqual(n, rec.entries.length, "reopened " + f);
  }
  console.log("replay, JSON conversion and reopening ok");
  console.log(await page.textContent("#fps"));
  const dbg = await page.$("#debug"); // with ?debug in URL
  if (dbg) {
    console.log(await dbg.textContent());
    const [dl2] = await Promise.all([page.waitForEvent("download"), page.click("#debuglog")]);
    const f2 = path.join(out, dl2.suggestedFilename());
    await dl2.saveAs(f2);
    console.log("debug log:", f2, fs.statSync(f2).size, "bytes");
  }
  console.log(`recorded ${rec.entries.length} states over ${rec.frames} frames; events:`, JSON.stringify(rec.events));
  const last = rec.entries[rec.entries.length - 1];
  console.log("last state:", JSON.stringify(last && last.players.map((p) => ({ score: p.score, lines: p.lines, level: p.level, next: p.next, piece: p.piece && p.piece.type }))));
  await browser.close();
  process.exit(rec.entries.length ? 0 : 1);
})();
