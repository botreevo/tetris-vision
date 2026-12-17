/* ?debug: a log of the whole session to download and send back.
 *
 * Kept in memory and saved as it goes, in chunks, to IndexedDB, so a tab
 * that's killed or reloaded mid-session still has its log: the page then
 * offers the previous one for download. Format "tetris-vision-debug/1":
 *   env, cameras, notes   what ran where, and anything odd (errors, the tab
 *                         hidden, camera started or stopped)
 *   frames                one row per analysed frame, columns in frame_columns
 *   seconds               per second: camera frames vs analysed frames
 *   events                clears and new games, as the recording has them
 *   snapshots             JPEGs of the analysed picture with that frame's reads
 * web/test/debug_report.cjs summarises one.
 */
"use strict";

const DebugLog = (() => {
  const FORMAT = "tetris-vision-debug/1";
  const SNAP_EVERY = 30, SNAP_GAP = 5, SNAP_MAX = 200, SNAP_QUALITY = 0.92;
  const UNSURE_FOR = 1.5, SLOW_MS = 150, SAVE_EVERY = 10, KEEP_SESSIONS = 3;
  const STAGES = ["gray", "shift", "track", "digits", "retry", "next", "board"];
  const COLUMNS = ["t", "video_t", "worker_ms", "round_trip_ms", "capture_ms", "in_flight", "mode", "crop_pct", "quick_reads", ...STAGES.map((s) => s + "_ms"), "players"];
  // boxes_seen: which HUD boxes were found that frame, as letters
  // (L lines, S score, N next, V level, T time).
  const PLAYER_COLUMNS = ["score", "score_conf", "lines", "lines_conf", "level", "level_conf", "next", "piece", "boxes_seen", "fit_rms_px"];
  const BOX_LETTER = { lines: "L", score: "S", next: "N", level: "V", time: "T" };
  const T0 = performance.now();
  const now = () => Math.round(performance.now() - T0) / 1000;
  const r1 = (v) => (v === undefined || v === null ? null : Math.round(v * 10) / 10);

  let log = null, saved = null, lastSnap = -Infinity, lastSnapAny = -Infinity, lastPlayers = 0;
  let unsureSince = {}, unsureSnapped = {}, sec = null, camFrames = 0;
  const id = new Date().toISOString().replace(/[:.]/g, "-");

  function begin() {
    log = {
      format: FORMAT, id, started: new Date().toISOString(), version: null,
      env: {
        userAgent: navigator.userAgent, platform: navigator.userAgentData?.platform ?? navigator.platform,
        cores: navigator.hardwareConcurrency ?? null, memory_gb: navigator.deviceMemory ?? null,
        screen: [screen.width, screen.height], pixel_ratio: devicePixelRatio,
        image_bitmaps: typeof createImageBitmap === "function" && typeof OffscreenCanvas === "function",
        video_frame_callback: "requestVideoFrameCallback" in HTMLVideoElement.prototype,
      },
      frame_columns: COLUMNS, player_columns: PLAYER_COLUMNS,
      cameras: [], notes: [], frames: [], seconds: [], events: [], snapshots: [],
    };
    saved = { frames: 0, seconds: 0, events: 0, notes: 0, snapshots: 0, seq: 0 };
    versionHash().then((v) => (log.version = v));
    addEventListener("error", (e) => note("error", { message: e.message, at: `${e.filename}:${e.lineno}` }));
    addEventListener("unhandledrejection", (e) => note("error", { message: String(e.reason) }));
    document.addEventListener("visibilitychange", () => { note("visibility", { state: document.visibilityState }); save(); });
    addEventListener("pagehide", () => save());
    setInterval(save, SAVE_EVERY * 1000);
    setInterval(sampleBattery, 60 * 1000);
    sampleBattery();
    ui();
    offerPrevious();
  }

  // A short hash of the app's own files, to know which version ran.
  async function versionHash() {
    try {
      const texts = await Promise.all(["app.js", "vision.js", "worker.js", "debug.js", "recording.js", "placements.js", "replay.js"].map((f) => fetch(f).then((r) => r.text())));
      const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(texts.join("\0")));
      return [...new Uint8Array(buf)].slice(0, 6).map((b) => b.toString(16).padStart(2, "0")).join("");
    } catch (e) { return null; }
  }

  async function sampleBattery() {
    try {
      const b = await navigator.getBattery?.();
      if (b) note("battery", { level: b.level, charging: b.charging });
    } catch (_) {}
  }

  function note(kind, data = {}) {
    if (log) log.notes.push({ t: now(), kind, ...data });
  }

  function camera(stream) {
    const tr = stream.getVideoTracks()[0];
    if (!tr) return;
    log.cameras.push({ t: now(), label: tr.label, settings: tr.getSettings?.() ?? null, capabilities: tr.getCapabilities?.() ?? null });
  }

  function videoFrame() { camFrames++; }

  // ev is the tracker's own object: a clear's score_gain is filled in up to
  // GAIN_WINDOW s later, so it's copied only when saved or downloaded.
  const EVENT_SETTLE = 3;
  function event(ev, player) {
    log.events.push({ t_session: now(), player, ev });
    pendingSnap = pendingSnap || `event: ${ev.type}${ev.lines ? " " + ev.lines : ""} (player ${player})`;
  }
  let pendingSnap = null;

  // m: the worker's message for one frame; pic: the picture it was read from.
  function frame(m, pic, inFlight) {
    const r = m.result, t = now();
    const full = r.width * r.height, sent = r.crop ? r.crop[2] * r.crop[3] : full;
    const tm = r.timing || {};
    const players = r.players.map((p) => [
      p.score, p.score_confidence, p.lines, p.lines_confidence, p.level, p.level_confidence,
      p.next ?? null, p.piece ? p.piece.type : null, p.boxes_seen.map((b) => BOX_LETTER[b] || "?").join(""), p.fit_rms_px,
    ]);
    log.frames.push([
      t, m.t ?? null, m.ms, r1(performance.now() - m.sent), r1(m.capture), inFlight, r.mode ?? null,
      Math.round((100 * sent) / full), r.quick ?? null, ...STAGES.map((s) => r1(tm[s] || 0)), players,
    ]);
    perSecond(t, m);

    // Snapshots: now and then, and whenever something looks wrong.
    let why = pendingSnap;
    pendingSnap = null;
    if (!why && r.players.length !== lastPlayers) why = `boards: ${lastPlayers} -> ${r.players.length}`;
    lastPlayers = r.players.length;
    if (!why && m.ms > SLOW_MS) why = `slow frame: ${m.ms} ms (${r.mode})`;
    r.players.forEach((p, i) => {
      for (const k of ["score", "lines", "level"]) {
        const key = i + k;
        if (p[k + "_ok"]) { delete unsureSince[key]; delete unsureSnapped[key]; continue; }
        unsureSince[key] = unsureSince[key] ?? t;
        if (!why && !unsureSnapped[key] && t - unsureSince[key] >= UNSURE_FOR) { why = `unsure ${k} (player ${i + 1}) for ${UNSURE_FOR} s`; unsureSnapped[key] = true; }
      }
    });
    if (!why && t - lastSnap >= SNAP_EVERY) why = "periodic";
    if (why && pic && log.snapshots.length < SNAP_MAX && (why === "periodic" || t - lastSnapAny >= SNAP_GAP)) {
      snapshot(why, pic, r, t);
      lastSnapAny = t;
      if (why === "periodic") lastSnap = t;
    }
    if (dl) dl.textContent = `Download debug log (${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}, ${log.frames.length} frames, ${log.snapshots.length} pictures)`;
  }

  function perSecond(t, m) {
    if (!sec) sec = { t, n: 0, ms: 0, cam: camFrames };
    sec.n++; sec.ms += m.ms;
    if (t - sec.t < 1) return;
    const dt = t - sec.t;
    log.seconds.push({ t: sec.t, camera_fps: r1((camFrames - sec.cam) / dt), analysed_fps: r1(sec.n / dt), worker_ms: r1(sec.ms / sec.n) });
    sec = { t, n: 0, ms: 0, cam: camFrames };
  }

  const snapCanvas = document.createElement("canvas");
  function snapshot(reason, pic, r, t) {
    // The part that was analysed (the HUDs, once found), at full resolution.
    const [x, y, w, h] = r.crop || [0, 0, r.width, r.height];
    snapCanvas.width = w; snapCanvas.height = h;
    const c = snapCanvas.getContext("2d");
    c.drawImage(pic, x, y, w, h, 0, 0, w, h);
    let jpeg;
    try { jpeg = snapCanvas.toDataURL("image/jpeg", SNAP_QUALITY); } catch (_) { return; }
    const mv = (q) => q.map(([px, py]) => [Math.round((px - x) * 10) / 10, Math.round((py - y) * 10) / 10]);
    log.snapshots.push({
      t, reason, frame: log.frames.length - 1, crop: [x, y, w, h], jpeg,
      players: r.players.map((p) => ({
        score: p.score, score_conf: p.score_confidence, lines: p.lines, lines_conf: p.lines_confidence,
        level: p.level, level_conf: p.level_confidence, next: p.next, piece: p.piece, cells: p.cells, boxes_seen: p.boxes_seen,
      })),
      huds: r.huds.map((hd) => ({ corners: mv(hd.corners), boxes: Object.fromEntries(Object.entries(hd.boxes).map(([n, [q, seen]]) => [n, [mv(q), seen]])) })),
    });
  }

  // ---------- saving as we go (IndexedDB) ----------
  let dbp = null;
  function db() {
    if (!dbp) dbp = new Promise((res, rej) => {
      const rq = indexedDB.open("tetris-vision-debug", 1);
      rq.onupgradeneeded = () => {
        rq.result.createObjectStore("sessions", { keyPath: "id" });
        rq.result.createObjectStore("chunks", { keyPath: ["id", "seq"] });
      };
      rq.onsuccess = () => res(rq.result);
      rq.onerror = () => rej(rq.error);
    });
    return dbp;
  }
  const done = (tx) => new Promise((res, rej) => { tx.oncomplete = res; tx.onerror = () => rej(tx.error); });

  async function save() {
    if (!log || !log.frames.length) return;
    try {
      const d = await db();
      const chunk = { id, seq: saved.seq };
      for (const k of ["frames", "seconds", "notes", "snapshots"]) { chunk[k] = log[k].slice(saved[k]); }
      let ne = log.events.length;
      while (ne > saved.events && log.events[ne - 1].t_session > now() - EVENT_SETTLE) ne--;
      chunk.events = log.events.slice(saved.events, ne).map(flatEvent);
      const tx = d.transaction(["sessions", "chunks"], "readwrite");
      const { frames, seconds, events, notes, snapshots, ...meta } = log;
      tx.objectStore("sessions").put({ ...meta, frames_saved: frames.length });
      tx.objectStore("chunks").put(chunk);
      await done(tx);
      for (const k of ["frames", "seconds", "events", "notes", "snapshots"]) saved[k] += chunk[k].length;
      saved.seq++;
    } catch (e) { /* private mode or quota: the in-memory log still downloads */ }
  }

  async function load(sid) {
    const d = await db();
    const tx = d.transaction(["sessions", "chunks"]);
    const meta = await req(tx.objectStore("sessions").get(sid));
    const chunks = await req(tx.objectStore("chunks").getAll(IDBKeyRange.bound([sid, 0], [sid, Infinity])));
    const out = { ...meta, frames: [], seconds: [], events: [], notes: [], snapshots: [] };
    chunks.sort((a, b) => a.seq - b.seq).forEach((c) => { for (const k of ["frames", "seconds", "events", "notes", "snapshots"]) out[k].push(...c[k]); });
    delete out.frames_saved;
    return out;
  }
  const req = (r) => new Promise((res, rej) => { r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });

  async function offerPrevious() {
    try {
      const d = await db();
      const all = (await req(d.transaction("sessions").objectStore("sessions").getAll())).filter((s) => s.id !== id).sort((a, b) => (a.id < b.id ? 1 : -1));
      // Keep the last few; forget older ones.
      for (const s of all.slice(KEEP_SESSIONS)) {
        const tx = d.transaction(["sessions", "chunks"], "readwrite");
        tx.objectStore("sessions").delete(s.id);
        tx.objectStore("chunks").delete(IDBKeyRange.bound([s.id, 0], [s.id, Infinity]));
        await done(tx);
      }
      const prev = all[0];
      if (!prev) return;
      const b = button(`Download previous debug log (${prev.started.slice(0, 16).replace("T", " ")}, ${prev.frames_saved} frames)`);
      b.onclick = async () => download(await load(prev.id));
    } catch (_) {}
  }

  const flatEvent = (e) => (e.ev ? { ...e.ev, t_session: e.t_session, player: e.player } : e);

  // ---------- download ----------
  async function download(doc) {
    doc = { ...doc, events: doc.events.map(flatEvent) };
    const json = new Blob([JSON.stringify(doc)], { type: "application/json" });
    let blob = json, name = `tetris-debug-${doc.id}.json`;
    if (typeof CompressionStream === "function") {
      blob = await new Response(json.stream().pipeThrough(new CompressionStream("gzip"))).blob();
      name += ".gz";
    }
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  }

  let dl = null;
  function button(text) {
    const b = document.createElement("button");
    b.textContent = text;
    $("controls").appendChild(b);
    return b;
  }
  function ui() {
    dl = button("Download debug log");
    dl.id = "debuglog";
    dl.onclick = () => { save(); download(log); };
  }

  return { begin, note, camera, videoFrame, event, frame };
})();
