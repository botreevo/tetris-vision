// Drive the web app in headless Chromium with a fake camera.
//   node web/test/browser.cjs URL CAMERA.mjpeg OUTDIR [seconds]
// (URL ending in ?debug also prints the page's timing readout)
// Starts the camera, records, stops, downloads the recording into OUTDIR and
// takes screenshots. Exits non-zero if nothing was recorded.
const { chromium } = require("playwright");
const fs = require("fs");
const path = require("path");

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
  const file = path.join(out, "recording.json");
  await dl.saveAs(file);
  const rec = JSON.parse(fs.readFileSync(file));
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
