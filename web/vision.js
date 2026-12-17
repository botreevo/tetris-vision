/* tetris-vision in JavaScript: a port of the Python package in ../tetris_vision.
 *
 * Load after OpenCV.js. In a worker: importScripts('opencv.js', 'vision.js'),
 * then `const tv = TetrisVision(cv)`. In Node: require('./vision.js')(cv).
 * Images are OpenCV.js Mats in RGBA (as cv.matFromImageData gives them).
 * Geometry (homographies, line fits) is done here in plain JS; OpenCV does
 * thresholds, contours and warps.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory;
  else root.TetrisVision = factory;
})(typeof self !== "undefined" ? self : this, function (cv) {
  "use strict";

  // ---------- layout (see layout.py) ----------
  const CELL = 16, GRID_W = 10, GRID_H = 20;
  const GRID = [0, 0, CELL * GRID_W, CELL * GRID_H];
  const BOXES = {
    lines: [15, -47, 150, -13],
    score: [185, -45, 272, 13],
    next: [187, 113, 269.5, 193.5],
    level: [185, 207, 272, 246],
    time: [185, 283, 240, 317],
  };
  const BOX_NAMES = Object.keys(BOXES);
  const FIELDS = {
    score: { box: "score", x0: 8, y0: 24, count: 7, pitch: 10 },
    lines: { box: "lines", x0: 82, y0: 12, count: 3, pitch: 10 },
    level: { box: "level", x0: 31, y0: 21, count: 2, pitch: 14 },
  };
  const CONFIDENT = { score: 0.02, lines: 0.05, level: 0.05 };
  const TOP = ["lines", "score"], BOTTOM = ["level", "time"];
  const rectCorners = ([x0, y0, x1, y1]) => [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
  const boxSize = (n) => [BOXES[n][2] - BOXES[n][0], BOXES[n][3] - BOXES[n][1]];

  // ---------- font (see font.py) ----------
  const GLYPHS = {
    0: [".#####.", "##..###", "##.####", "##.#.##", "####.##", "###..##", ".#####."],
    1: ["...##..", "..###..", "...##..", "...##..", "...##..", "...##..", ".######"],
    2: [".#####.", "##...##", ".....##", "..####.", ".##....", "##.....", "#######"],
    3: [".#####.", "##...##", "++...##", "...###.", "++...##", "##...##", ".#####."],
    4: ["...###.", "..####.", ".##.##.", "##..##.", "##..##.", "#######", "....##."],
    5: ["######.", "##.....", "######.", ".....##", "++...##", "##...##", ".#####."],
    6: ["..####.", ".##....", "######.", "##...##", "##...##", "##...##", ".#####."],
    7: ["#######", "##...##", "....##.", "...##..", "..##...", "..##...", "..##..."],
    8: [".#####.", "##...##", "##...##", ".#####.", "##...##", "##...##", ".#####."],
    9: [".#####.", "##...##", "##...##", ".######", ".....##", "##...##", ".#####."],
  };
  const SPF = 4, TILE = 8 * SPF, D = TILE * TILE;
  const BLURS = [0.35, 0.6, 0.9, 1.3];

  function makeTemplates() {
    // (B, 10, D) as one Float32Array, each template zero-mean unit-norm.
    const out = new Float32Array(BLURS.length * 10 * D);
    for (let b = 0; b < BLURS.length; b++) {
      for (let d = 0; d < 10; d++) {
        const big = new Float32Array(D);
        const rows = GLYPHS[d];
        for (let y = 0; y < TILE; y++)
          for (let x = 0; x < TILE; x++) {
            const r = Math.floor(y / SPF), c = Math.floor(x / SPF);
            const ch = r < 7 && c < 7 ? rows[r][c] : ".";
            big[y * TILE + x] = ch === "#" ? 1 : ch === "+" ? 0.5 : 0;
          }
        const m = cv.matFromArray(TILE, TILE, cv.CV_32F, Array.from(big));
        const blurred = new cv.Mat();
        cv.GaussianBlur(m, blurred, new cv.Size(0, 0), BLURS[b] * SPF);
        const v = blurred.data32F;
        let mean = 0;
        for (let i = 0; i < D; i++) mean += v[i];
        mean /= D;
        let n = 0;
        for (let i = 0; i < D; i++) n += (v[i] - mean) ** 2;
        n = Math.sqrt(n) || 1;
        const off = (b * 10 + d) * D;
        for (let i = 0; i < D; i++) out[off + i] = (v[i] - mean) / n;
        m.delete();
        blurred.delete();
      }
    }
    return out;
  }
  const TEMPLATES = makeTemplates();

  // ---------- small linear algebra ----------
  function solve(A, b) {
    // Gaussian elimination with partial pivoting; A is n x n (array of rows).
    const n = b.length;
    const M = A.map((row, i) => row.concat([b[i]]));
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      if (Math.abs(M[p][c]) < 1e-12) return null;
      [M[c], M[p]] = [M[p], M[c]];
      for (let r = 0; r < n; r++) {
        if (r === c) continue;
        const f = M[r][c] / M[c][c];
        if (f !== 0) for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
      }
    }
    return M.map((row, i) => row[n] / row[i]);
  }

  function normaliser(pts) {
    let mx = 0, my = 0;
    for (const [x, y] of pts) { mx += x; my += y; }
    mx /= pts.length; my /= pts.length;
    let d = 0;
    for (const [x, y] of pts) d += Math.hypot(x - mx, y - my);
    const s = Math.SQRT2 / (d / pts.length || 1);
    return [[s, 0, -s * mx], [0, s, -s * my], [0, 0, 1]];
  }

  function mul3(A, B) {
    const C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) C[i][j] += A[i][k] * B[k][j];
    return C;
  }

  function inv3(m) {
    const [[a, b, c], [d, e, f], [g, h, i]] = m;
    const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
    const det = a * A + b * B + c * C;
    if (Math.abs(det) < 1e-15) return null;
    return [
      [A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
      [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
      [C / det, -(a * h - b * g) / det, (a * e - b * d) / det],
    ];
  }

  function homography(src, dst) {
    // Least squares (DLT with h33 = 1) on Hartley-normalised points; exact for 4.
    const Ts = normaliser(src), Td = normaliser(dst);
    const s = apply(Ts, src), d = apply(Td, dst);
    const ATA = Array.from({ length: 8 }, () => new Array(8).fill(0));
    const ATb = new Array(8).fill(0);
    for (let i = 0; i < s.length; i++) {
      const [x, y] = s[i], [u, v] = d[i];
      const rows = [
        [[x, y, 1, 0, 0, 0, -u * x, -u * y], u],
        [[0, 0, 0, x, y, 1, -v * x, -v * y], v],
      ];
      for (const [r, t] of rows) {
        for (let a = 0; a < 8; a++) {
          ATb[a] += r[a] * t;
          for (let b = 0; b < 8; b++) ATA[a][b] += r[a] * r[b];
        }
      }
    }
    const h = solve(ATA, ATb);
    if (!h) return null;
    const Hn = [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]];
    const H = mul3(inv3(Td), mul3(Hn, Ts));
    const k = H[2][2];
    return H.map((r) => r.map((v) => v / k));
  }

  function affine(src, dst) {
    const ATA = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], bx = [0, 0, 0], by = [0, 0, 0];
    for (let i = 0; i < src.length; i++) {
      const r = [src[i][0], src[i][1], 1];
      for (let a = 0; a < 3; a++) {
        bx[a] += r[a] * dst[i][0];
        by[a] += r[a] * dst[i][1];
        for (let b = 0; b < 3; b++) ATA[a][b] += r[a] * r[b];
      }
    }
    const px = solve(ATA, bx), py = solve(ATA, by);
    if (!px || !py) return null;
    return [px, py, [0, 0, 1]];
  }

  function apply(H, pts) {
    return pts.map(([x, y]) => {
      const w = H[2][0] * x + H[2][1] * y + H[2][2];
      return [(H[0][0] * x + H[0][1] * y + H[0][2]) / w, (H[1][0] * x + H[1][1] * y + H[1][2]) / w];
    });
  }

  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const mean2 = (pts) => [pts.reduce((s, p) => s + p[0], 0) / pts.length, pts.reduce((s, p) => s + p[1], 0) / pts.length];

  function polyArea(q) {
    let a = 0;
    for (let i = 0; i < q.length; i++) {
      const [x1, y1] = q[i], [x2, y2] = q[(i + 1) % q.length];
      a += x1 * y2 - x2 * y1;
    }
    return Math.abs(a) / 2;
  }

  function isConvex(q) {
    let sign = 0;
    for (let i = 0; i < q.length; i++) {
      const a = q[i], b = q[(i + 1) % q.length], c = q[(i + 2) % q.length];
      const z = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
      if (Math.abs(z) < 1e-9) continue;
      const s = Math.sign(z);
      if (sign && s !== sign) return false;
      sign = s;
    }
    return sign !== 0;
  }

  function orderCorners(pts) {
    const c = mean2(pts);
    const sorted = pts.slice().sort((p, q) => Math.atan2(p[1] - c[1], p[0] - c[0]) - Math.atan2(q[1] - c[1], q[0] - c[0]));
    let start = 0;
    for (let i = 1; i < 4; i++) if (sorted[i][0] + sorted[i][1] < sorted[start][0] + sorted[start][1]) start = i;
    return [0, 1, 2, 3].map((i) => sorted[(start + i) % 4]);
  }

  // A Mat with a homography, for warpPerspective.
  const hMat = (H) => cv.matFromArray(3, 3, cv.CV_64F, H.flat());

  function warp(src, H, w, h) {
    const out = new cv.Mat();
    const M = hMat(H);
    cv.warpPerspective(src, out, M, new cv.Size(w, h), cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar());
    M.delete();
    return out;
  }

  // ---------- quads (see quads.py) ----------
  function fitLine(pts) {
    const c = mean2(pts);
    let sxx = 0, sxy = 0, syy = 0;
    for (const [x, y] of pts) {
      sxx += (x - c[0]) ** 2; sxy += (x - c[0]) * (y - c[1]); syy += (y - c[1]) ** 2;
    }
    const ang = 0.5 * Math.atan2(2 * sxy, sxx - syy);
    return [c, [Math.cos(ang), Math.sin(ang)]];
  }

  function meet(l1, l2) {
    const [p1, d1] = l1, [p2, d2] = l2;
    const det = d1[0] * -d2[1] - -d2[0] * d1[1];
    if (Math.abs(det) < 1e-9) return null;
    const rx = p2[0] - p1[0], ry = p2[1] - p1[1];
    const s = (rx * -d2[1] - -d2[0] * ry) / det;
    return [p1[0] + s * d1[0], p1[1] + s * d1[1]];
  }

  function refineQuad(pts, approx) {
    const corners = orderCorners(approx);
    const lines = [];
    for (let i = 0; i < 4; i++) {
      const a = corners[i], b = corners[(i + 1) % 4];
      const dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy);
      if (len < 4) return null;
      const n = [-dy / len, dx / len];
      const tol = Math.max(2, 0.05 * len);
      const sel = [];
      for (const p of pts) {
        const rx = p[0] - a[0], ry = p[1] - a[1];
        const t = (rx * dx + ry * dy) / (len * len);
        if (t > 0.1 && t < 0.9 && Math.abs(rx * n[0] + ry * n[1]) < tol) sel.push(p);
      }
      lines.push(fitLine(sel.length >= 3 ? sel : [a, b]));
    }
    const out = [];
    for (let i = 0; i < 4; i++) {
      const p = meet(lines[(i + 3) % 4], lines[i]);
      if (!p) return null;
      out.push(p);
    }
    let minSide = Infinity;
    for (let i = 0; i < 4; i++) minSide = Math.min(minSide, dist(corners[i], corners[(i + 3) % 4]));
    for (let i = 0; i < 4; i++) if (dist(out[i], corners[i]) > 0.25 * minSide) return corners;
    return out;
  }

  function percentile8(gray, p) {
    const hist = new Uint32Array(256);
    const d = gray.data;
    for (let i = 0; i < d.length; i++) hist[d[i]]++;
    const target = (p / 100) * d.length;
    let acc = 0;
    for (let v = 0; v < 256; v++) {
      acc += hist[v];
      if (acc >= target) return v;
    }
    return 255;
  }

  function findQuads(gray, minArea = 120, maxFrac = 0.25) {
    const h = gray.rows, w = gray.cols, maxArea = maxFrac * h * w;
    const hi = percentile8(gray, 99.5);
    const masks = [];
    for (const frac of [0.45, 0.6, 0.75, 0.88]) {
      const m = new cv.Mat();
      cv.threshold(gray, m, frac * hi, 255, cv.THRESH_BINARY);
      masks.push(m);
    }
    for (const div of [60, 25]) {
      const block = Math.max(15, Math.floor(Math.min(h, w) / div) | 1);
      for (const c of [-8, -20]) {
        const m = new cv.Mat();
        cv.adaptiveThreshold(gray, m, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, block, c);
        masks.push(m);
      }
    }
    const found = [];
    for (const m of masks) {
      const contours = new cv.MatVector(), hier = new cv.Mat();
      cv.findContours(m, contours, hier, cv.RETR_CCOMP, cv.CHAIN_APPROX_NONE);
      for (let i = 0; i < contours.size(); i++) {
        if (hier.data32S[i * 4 + 3] < 0) continue; // holes only
        const c = contours.get(i);
        const area = cv.contourArea(c);
        if (area < minArea || area > maxArea) { c.delete(); continue; }
        const approx = new cv.Mat();
        cv.approxPolyDP(c, approx, 0.03 * cv.arcLength(c, true), true);
        if (approx.rows === 4 && cv.isContourConvex(approx) && area >= 0.85 * cv.contourArea(approx)) {
          const a = [], p = [];
          for (let k = 0; k < 4; k++) a.push([approx.data32S[2 * k], approx.data32S[2 * k + 1]]);
          const cd = c.data32S;
          for (let k = 0; k < cd.length; k += 2) p.push([cd[k], cd[k + 1]]);
          const q = refineQuad(p, a);
          if (q) found.push(q);
        }
        approx.delete();
        c.delete();
      }
      contours.delete(); hier.delete(); m.delete();
    }
    return dedupe(found);
  }

  function median(a) {
    const s = Float64Array.from(a).sort();
    const n = s.length;
    return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
  }

  function dedupe(quads) {
    const groups = [];
    for (const q of quads) {
      const size = Math.sqrt(polyArea(q));
      const g = groups.find((g) => Math.max(...g[0].map((p, i) => dist(p, q[i]))) < 0.08 * size);
      if (g) g.push(q);
      else groups.push([q]);
    }
    return groups.map((g) => [0, 1, 2, 3].map((i) => [median(g.map((q) => q[i][0])), median(g.map((q) => q[i][1]))]));
  }

  // ---------- HUD fit (see hud.py) ----------
  function aspect(q) {
    const w = (dist(q[1], q[0]) + dist(q[2], q[3])) / 2, h = (dist(q[3], q[0]) + dist(q[2], q[1])) / 2;
    return w / Math.max(h, 1e-6);
  }
  function minSide(q) {
    let m = Infinity;
    for (let i = 0; i < 4; i++) m = Math.min(m, dist(q[i], q[(i + 3) % 4]));
    return m;
  }

  function match(H, quads, used) {
    const out = {}, taken = new Set();
    for (const name of BOX_NAMES) {
      const p = apply(H, rectCorners(BOXES[name]));
      const tol = Math.max(2, 0.18 * minSide(p));
      let best = null;
      quads.forEach((q, i) => {
        if (used.has(i) || taken.has(i)) return;
        const err = Math.max(...q.map((c, k) => dist(c, p[k])));
        if (err < tol && (!best || err < best[1])) best = [i, err];
      });
      if (best) { out[name] = best; taken.add(best[0]); }
    }
    return out;
  }

  function sane(H) {
    const g = apply(H, rectCorners(GRID));
    return g.every((p) => isFinite(p[0]) && isFinite(p[1])) && isConvex(g) && polyArea(g) > 400;
  }

  function refit(m, quads) {
    const names = Object.keys(m);
    const src = names.flatMap((n) => rectCorners(BOXES[n]));
    const dst = names.flatMap((n) => quads[m[n][0]]);
    const hasTop = names.some((n) => TOP.includes(n)), hasBot = names.some((n) => BOTTOM.includes(n));
    if (hasTop && hasBot) return homography(src, dst);
    return affine(src, dst);
  }

  function makeHud(H, boxes, rms) {
    return { H, boxes, rms, board: null, frameScore: 0, boardCanon: null };
  }
  function boardCorners(hud) { return hud.board || apply(hud.H, rectCorners(GRID)); }
  function boxQuad(hud, name) {
    return hud.boxes[name] ? [hud.boxes[name], true] : [apply(hud.H, rectCorners(BOXES[name])), false];
  }

  function finishHud(H, m, quads) {
    const names = Object.keys(m);
    const src = names.flatMap((n) => rectCorners(BOXES[n]));
    const dst = names.flatMap((n) => quads[m[n][0]]);
    const proj = apply(H, src);
    const rms = Math.sqrt(proj.reduce((s, p, i) => s + dist(p, dst[i]) ** 2, 0) / proj.length);
    const boxes = {};
    for (const n of names) boxes[n] = quads[m[n][0]];
    return makeHud(H, boxes, rms);
  }

  function fitHuds(quads, minBoxes = 2, maxPlayers = 4) {
    const huds = [], used = new Set();
    for (let round = 0; round < maxPlayers; round++) {
      let best = null;
      quads.forEach((q, i) => {
        if (used.has(i)) return;
        const a = aspect(q);
        for (const name of BOX_NAMES) {
          const model = rectCorners(BOXES[name]);
          const ratio = a / aspect(model);
          if (!(ratio > 0.6 && ratio < 1.6)) continue;
          const H = homography(model, q);
          if (!H || !sane(H)) continue;
          const m = match(H, quads, used);
          if (!m[name]) continue;
          const vals = Object.values(m);
          const key = [vals.length, -vals.reduce((s, v) => s + v[1], 0)];
          if (!best || key[0] > best.key[0] || (key[0] === best.key[0] && key[1] > best.key[1])) best = { key, H, m };
        }
      });
      if (!best || best.key[0] < minBoxes) break;
      let { H, m } = best;
      for (let it = 0; it < 3; it++) {
        const H2 = refit(m, quads);
        if (!H2 || !sane(H2)) break;
        const m2 = match(H2, quads, used);
        if (Object.keys(m2).length < Object.keys(m).length) break;
        H = H2; m = m2;
      }
      huds.push(finishHud(H, m, quads));
      for (const n of Object.keys(m)) used.add(m[n][0]);
    }
    const merged = mergeOverlapping(huds);
    merged.sort((a, b) => mean2(boardCorners(a))[0] - mean2(boardCorners(b))[0]);
    sharePerspective(merged);
    return merged;
  }

  // One player's HUD fitted twice from different boxes (lines and score in
  // one round, the rest in another) shows up as two boards in one place.
  // Boards can't overlap, so pool their boxes and fit once (see hud.py).
  function mergeOverlapping(huds) {
    const out = [];
    for (const h of huds) {
      const c = mean2(boardCorners(h));
      const i = out.findIndex((o) => inQuad(boardCorners(o), c) || inQuad(boardCorners(h), mean2(boardCorners(o))));
      if (i < 0) { out.push(h); continue; }
      const merged = fitBoxes({ ...h.boxes, ...out[i].boxes });
      if (merged) out[i] = merged;
    }
    return out;
  }
  function inQuad(q, p) {
    let sign = 0;
    for (let i = 0; i < 4; i++) {
      const a = q[i], b = q[(i + 1) % 4];
      const z = Math.sign((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]));
      if (z && sign && z !== sign) return false;
      if (z) sign = z;
    }
    return true;
  }
  function fitBoxes(boxes) {
    const names = Object.keys(boxes), quads = names.map((n) => boxes[n]);
    const m = Object.fromEntries(names.map((n, i) => [n, [i, 0]]));
    const H = refit(m, quads);
    if (!H || !sane(H)) return null;
    return finishHud(H, m, quads);
  }

  function sharePerspective(huds) {
    const has = (h, set) => Object.keys(h.boxes).some((n) => set.includes(n));
    const weak = huds.filter((h) => !(has(h, TOP) && has(h, BOTTOM)));
    const strong = huds.filter((h) => !weak.includes(h));
    if (!weak.length || !strong.length) return;
    const ref = strong.reduce((a, b) => (Object.keys(b.boxes).length > Object.keys(a.boxes).length || (Object.keys(b.boxes).length === Object.keys(a.boxes).length && b.rms < a.rms) ? b : a));
    let Hj = ref.H;
    const offsets = new Map();
    for (let it = 0; it < 3; it++) {
      const Hinv = inv3(Hj);
      const src = [], dst = [];
      for (const h of huds) {
        const names = Object.keys(h.boxes);
        const canon = names.flatMap((n) => rectCorners(BOXES[n]));
        const img = names.flatMap((n) => h.boxes[n]);
        let d = [0, 0];
        if (h !== ref) {
          const back = apply(Hinv, img);
          d = mean2(back.map((p, i) => [p[0] - canon[i][0], p[1] - canon[i][1]]));
        }
        offsets.set(h, d);
        canon.forEach((p) => src.push([p[0] + d[0], p[1] + d[1]]));
        img.forEach((p) => dst.push(p));
      }
      const H2 = homography(src, dst);
      if (!H2) return;
      Hj = H2;
    }
    for (const h of weak) {
      const d = offsets.get(h);
      h.H = mul3(Hj, [[1, 0, d[0]], [0, 1, d[1]], [0, 0, 1]]);
    }
  }

  // ---------- tracking between frames (web only) ----------
  // Re-find each box in a small window around where it was last frame, then
  // refit. Much cheaper than findQuads on the whole frame. Returns null if a
  // HUD can't be followed, and the caller falls back to detect().
  const TRACK_MARGIN = 0.4, TRACK_PX = 120, SHIFT_W = 240, SHIFT_INSET = 0.2;

  // The whole picture's shift since the last frame, from a 1/8-scale frame:
  // phones shake by tens of pixels a frame, more than the box windows allow.
  // fullW: the whole frame's width when gray is a crop of it, so crops of
  // different sizes shrink to the same scale.
  function shrink(gray, fullW = gray.cols) {
    const k = SHIFT_W / fullW, out = new cv.Mat();
    cv.resize(gray, out, new cv.Size(Math.max(8, Math.round(gray.cols * k)), Math.max(8, Math.round(gray.rows * k))), 0, 0, cv.INTER_AREA);
    return [out, k];
  }
  // Image motion between two shrunk frames, in full-frame pixels. Each is a
  // crop (or all) of the frame with its top-left at prevOff / curOff. The
  // template is the previous frame under the middle of the current crop.
  function frameShift(prev, prevOff, cur, curOff, k) {
    const px = (prevOff[0] - curOff[0]) * k, py = (prevOff[1] - curOff[1]) * k; // prev's origin in cur
    let x0 = Math.round(cur.cols * SHIFT_INSET), y0 = Math.round(cur.rows * SHIFT_INSET);
    let x1 = cur.cols - x0, y1 = cur.rows - y0;
    // ... and inside prev
    x0 = Math.max(x0, Math.ceil(px)); y0 = Math.max(y0, Math.ceil(py));
    x1 = Math.min(x1, Math.floor(px + prev.cols)); y1 = Math.min(y1, Math.floor(py + prev.rows));
    if (x1 - x0 < 16 || y1 - y0 < 16) return null;
    const tx = Math.round(x0 - px), ty = Math.round(y0 - py);
    const tw = Math.min(x1 - x0, prev.cols - tx), th = Math.min(y1 - y0, prev.rows - ty);
    if (tx < 0 || ty < 0 || tw < 16 || th < 16) return null;
    const tmpl = prev.roi(new cv.Rect(tx, ty, tw, th));
    const res = new cv.Mat();
    cv.matchTemplate(cur, tmpl, res, cv.TM_CCOEFF_NORMED);
    const [x, y, score] = peak(res);
    tmpl.delete(); res.delete();
    if (score < 0.4) return null;
    // With no motion the template would be at (tx + px, ty + py).
    return [(x - tx - px) / k, (y - ty - py) / k];
  }

  function trackHud(gray, hud, shift) {
    const quads = [], m = {};
    for (const name of BOX_NAMES) {
      const p = boxQuad(hud, name)[0].map(([x, y]) => [x + shift[0], y + shift[1]]);
      const xs = p.map((q) => q[0]), ys = p.map((q) => q[1]);
      const bw = Math.max(...xs) - Math.min(...xs), bh = Math.max(...ys) - Math.min(...ys);
      const mg = TRACK_MARGIN * Math.max(bw, bh);
      const x0 = Math.max(0, Math.floor(Math.min(...xs) - mg)), y0 = Math.max(0, Math.floor(Math.min(...ys) - mg));
      const x1 = Math.min(gray.cols, Math.ceil(Math.max(...xs) + mg)), y1 = Math.min(gray.rows, Math.ceil(Math.max(...ys) + mg));
      if (x1 - x0 < 16 || y1 - y0 < 16) continue;
      const s = Math.min(1, TRACK_PX / Math.max(bw, bh, 1));
      const view = gray.roi(new cv.Rect(x0, y0, x1 - x0, y1 - y0));
      const roi = new cv.Mat();
      if (s < 1) cv.resize(view, roi, new cv.Size(Math.round((x1 - x0) * s), Math.round((y1 - y0) * s)), 0, 0, cv.INTER_AREA);
      else view.copyTo(roi); // continuous, so .data is the window
      view.delete();
      const found = findQuads(roi, 60, 0.95).map((q) => q.map(([x, y]) => [x / s + x0, y / s + y0]));
      roi.delete();
      const tol = Math.max(3, 0.35 * minSide(p));
      let best = null;
      for (const q of found) {
        const err = Math.max(...q.map((c, k) => dist(c, p[k])));
        if (err < tol && (!best || err < best[1])) best = [q, err];
      }
      if (best) { m[name] = [quads.length, best[1]]; quads.push(best[0]); }
    }
    return fitTracked(m, quads, hud, 2);
  }

  // A HUD from boxes found this frame (m: name -> [index into quads, err]).
  function fitTracked(m, quads, hud, minBoxes) {
    if (Object.keys(m).length < minBoxes) return null;
    let H = refit(m, quads);
    if (!H || !sane(H)) return null;
    let mm = match(H, quads, new Set());
    if (Object.keys(mm).length < minBoxes) return null;
    const H2 = refit(mm, quads);
    if (H2 && sane(H2)) H = H2;
    const out = finishHud(H, mm, quads);
    if (out.rms > 0.06 * minSide(apply(H, rectCorners(BOXES.score)))) return null;
    out.boardCanon = hud.boardCanon;
    return out;
  }

  function trackHuds(gray, huds, shift, follow = trackHud) {
    const out = [];
    for (let i = 0; i < huds.length; i++) {
      const t = follow(gray, huds[i], shift, i);
      if (!t) return null;
      out.push(t);
    }
    return finishTracked(out);
  }

  function finishTracked(out) {
    sharePerspective(out);
    for (const h of out) {
      // Without a lower box the frame bottom came from refineBottom at the
      // last full detect; carry it over in canonical units.
      if (h.boardCanon && !Object.keys(h.boxes).some((n) => BOTTOM.includes(n))) h.board = apply(h.H, h.boardCanon);
    }
    return out;
  }

  // Nudging: between re-finds, follow each box corner by matching a small
  // patch around it cut at the last re-find. A homography through all the
  // corners (motion since the re-find) then moves that re-find's precise
  // boxes and fit, so zoom and tilt are followed, not just shake.
  const NUDGE_PX = 24, NUDGE_FRAC = 0.4, NUDGE_SEARCH = 6, NUDGE_MIN = 0.7;
  function cutPatches(gray, hud, off) {
    const toFull = [[1, 0, off[0]], [0, 1, off[1]], [0, 0, 1]];
    const out = { H: mul3(toFull, hud.H), board: hud.board && hud.board.map(([x, y]) => [x + off[0], y + off[1]]), list: [] };
    for (const [name, q] of Object.entries(hud.boxes)) {
      const half = Math.max(6, (NUDGE_FRAC * minSide(q)) / 2), s = Math.min(1, NUDGE_PX / (2 * half));
      const corners = [];
      for (const [cx, cy] of q) {
        const x0 = Math.round(cx - half), y0 = Math.round(cy - half), n = Math.round(2 * half);
        if (x0 < 0 || y0 < 0 || x0 + n > gray.cols || y0 + n > gray.rows) { corners.push(null); continue; }
        const tmpl = new cv.Mat(), view = gray.roi(new cv.Rect(x0, y0, n, n));
        cv.resize(view, tmpl, new cv.Size(Math.round(n * s), Math.round(n * s)), 0, 0, cv.INTER_AREA);
        view.delete();
        // Where the corner sits in the patch, and the patch in full-frame pixels.
        corners.push({ tmpl, n, dx: cx - x0, dy: cy - y0 });
      }
      out.list.push({ name, s, half, corners, quad: q.map(([x, y]) => [x + off[0], y + off[1]]) });
    }
    return out;
  }
  function freePatches(all) { for (const ps of all || []) for (const p of ps.list) for (const c of p.corners) if (c) c.tmpl.delete(); }

  // hud and gray in crop coordinates, off the crop's offset.
  function nudgeHud(gray, hud, shift, patches, off) {
    const src = [], dst = [], names = [];
    for (const pt of patches.list) {
      const cur = boxQuad(hud, pt.name)[0];
      const found = [];
      for (let k = 0; k < 4; k++) {
        const c = pt.corners[k];
        if (!c) break;
        // The patch's top-left, predicted from last frame and the shift.
        const ex = cur[k][0] + shift[0] - c.dx, ey = cur[k][1] + shift[1] - c.dy;
        const r = NUDGE_SEARCH / pt.s;
        const x0 = Math.max(0, Math.floor(ex - r)), y0 = Math.max(0, Math.floor(ey - r));
        const x1 = Math.min(gray.cols, Math.ceil(ex + c.n + r)), y1 = Math.min(gray.rows, Math.ceil(ey + c.n + r));
        const w = Math.round((x1 - x0) * pt.s), h = Math.round((y1 - y0) * pt.s);
        if (w <= c.tmpl.cols + 2 || h <= c.tmpl.rows + 2) break;
        const win = new cv.Mat(), view = gray.roi(new cv.Rect(x0, y0, x1 - x0, y1 - y0));
        cv.resize(view, win, new cv.Size(w, h), 0, 0, cv.INTER_AREA);
        view.delete();
        const res = new cv.Mat();
        cv.matchTemplate(win, c.tmpl, res, cv.TM_CCOEFF_NORMED);
        const [px, py, score] = peak(res);
        win.delete(); res.delete();
        if (score < NUDGE_MIN) break;
        found.push([x0 + (px * (x1 - x0)) / w + c.dx, y0 + (py * (y1 - y0)) / h + c.dy]);
      }
      if (found.length < 4 || !isConvex(found)) continue;
      names.push(pt.name);
      pt.quad.forEach(([x, y]) => src.push([x - off[0], y - off[1]]));
      found.forEach((p) => dst.push(p));
    }
    if (names.length < 3) return null;
    const M = homography(src, dst);
    if (!M) return null;
    const proj = apply(M, src);
    const rms = Math.sqrt(proj.reduce((a, p, i) => a + dist(p, dst[i]) ** 2, 0) / proj.length);
    if (rms > 0.06 * minSide(src.slice(0, 4))) return null;
    const toLocal = [[1, 0, -off[0]], [0, 1, -off[1]], [0, 0, 1]];
    const out = makeHud(mul3(M, mul3(toLocal, patches.H)), {}, rms);
    if (!sane(out.H)) return null;
    for (const pt of patches.list) if (names.includes(pt.name)) out.boxes[pt.name] = apply(M, pt.quad.map(([x, y]) => [x - off[0], y - off[1]]));
    if (patches.board) out.board = apply(M, patches.board.map(([x, y]) => [x - off[0], y - off[1]]));
    out.boardCanon = hud.boardCanon;
    return out;
  }

  // Best match in a matchTemplate result, to a fraction of a pixel.
  function peak(res) {
    const mm = cv.minMaxLoc(res);
    const R = res.data32F, W = res.cols, { x, y } = mm.maxLoc;
    const sub = (a, b, c) => { const d = a - 2 * b + c; return d < 0 ? (a - c) / (2 * d) : 0; };
    const fx = x > 0 && x < W - 1 ? sub(R[y * W + x - 1], R[y * W + x], R[y * W + x + 1]) : 0;
    const fy = y > 0 && y < res.rows - 1 ? sub(R[(y - 1) * W + x], R[y * W + x], R[(y + 1) * W + x]) : 0;
    return [x + fx, y + fy, mm.maxVal];
  }

  // A HUD moved by (dx, dy): crop <-> full-frame coordinates.
  function shiftHud(h, dx, dy) {
    const mv = (q) => q.map(([x, y]) => [x + dx, y + dy]);
    const out = makeHud(mul3([[1, 0, dx], [0, 1, dy], [0, 0, 1]], h.H), {}, h.rms);
    for (const [n, q] of Object.entries(h.boxes)) out.boxes[n] = mv(q);
    out.board = h.board && mv(h.board);
    out.frameScore = h.frameScore;
    out.boardCanon = h.boardCanon;
    out.missed = h.missed;
    return out;
  }

  // ---------- bottom refinement (see refine.py) ----------
  const RS = 2, RMARGIN = 24, PASSES = [20, 6, 3];
  const RTEMPLATE = (() => {
    const t = [];
    for (let x = 0; x < 10; x += 1 / RS) t.push(x < 1 ? -1 : x < 8 ? 1 : -1);
    const m = t.reduce((s, v) => s + v, 0) / t.length;
    return t.map((v) => v - m);
  })();
  const RTNORM = Math.sqrt(RTEMPLATE.reduce((s, v) => s + v * v, 0));

  function locate(profile, firstOut, outward, search) {
    if (outward < 0) {
      profile = profile.slice().reverse();
      firstOut = profile.length - 1 - firstOut;
    }
    const n = RTEMPLATE.length;
    let best = [0, -1];
    for (let d = -search; d <= search + 1e-9; d += 1 / RS) {
      const start = Math.round(firstOut + d * RS);
      if (start < 0 || start + n > profile.length) continue;
      let m = 0;
      for (let i = 0; i < n; i++) m += profile[start + i];
      m /= n;
      let dot = 0, nn = 0;
      for (let i = 0; i < n; i++) {
        const v = profile[start + i] - m;
        dot += v * RTEMPLATE[i];
        nn += v * v;
      }
      const den = Math.sqrt(nn) * RTNORM;
      if (den > 1e-6 && dot / den > best[1]) best = [d, dot / den];
    }
    return best;
  }

  function refinePass(gray, corners, search) {
    const gw = CELL * GRID_W, gh = CELL * GRID_H;
    const dst = rectCorners([0, 0, gw, gh]).map(([x, y]) => [(x + RMARGIN) * RS, (y + RMARGIN) * RS]);
    const M = homography(corners, dst);
    const W = Math.round((gw + 2 * RMARGIN) * RS), Hh = Math.round((gh + 2 * RMARGIN) * RS);
    const view = warp(gray, M, W, Hh);
    const v = view.data;
    const px = (u) => Math.round((u + RMARGIN) * RS);
    const colMedian = (y0, y1) => {
      const out = new Array(W);
      for (let x = 0; x < W; x++) {
        const col = [];
        for (let y = y0; y < y1; y++) col.push(v[y * W + x]);
        out[x] = median(col);
      }
      return out;
    };
    const rowMedian = (x0, x1) => {
      const out = new Array(Hh);
      for (let y = 0; y < Hh; y++) {
        const row = [];
        for (let x = x0; x < x1; x++) row.push(v[y * W + x]);
        out[y] = median(row);
      }
      return out;
    };
    const band = colMedian(px(gh * 0.55), px(gh * 0.95));
    const [dl, sl] = locate(band, px(0) - 1, -1, search);
    const [dr, sr] = locate(band, px(gw), 1, search);
    const scores = [sl, sr], bottoms = [];
    for (const [a, b] of [[0.05, 0.5], [0.5, 0.95]]) {
      const prof = rowMedian(px(gw * a), px(gw * b));
      const [db, sb] = locate(prof, px(gh), 1, search);
      bottoms.push([(gw * (a + b)) / 2, gh + db]);
      scores.push(sb);
    }
    view.delete();
    const score = Math.min(...scores);
    const yc = gh * 0.75;
    const L = [[0, 0], [-dl, yc - 0]], R = [[gw, 0], [gw + dr - gw, yc]];
    const B = [bottoms[0], [bottoms[1][0] - bottoms[0][0], bottoms[1][1] - bottoms[0][1]]];
    const bl = meet(L, B), br = meet(R, B);
    if (!bl || !br) return [corners, -1];
    const Minv = inv3(M);
    const units = [[0, 0], [gw, 0], br, bl].map(([x, y]) => [(x + RMARGIN) * RS, (y + RMARGIN) * RS]);
    const out = apply(Minv, units);
    out[0] = corners[0]; out[1] = corners[1];
    return [out, score];
  }

  function refineBottom(gray, corners, minScore = 0.6) {
    let out = corners, score = 0;
    for (const s of PASSES) {
      const [n, sc] = refinePass(gray, out, s);
      score = sc;
      if (sc < minScore) return [corners, sc];
      out = n;
    }
    return [out, score];
  }

  // ---------- digits (see read.py) ----------
  // align: optional {dy, dx, ps, b} from an earlier read of the same field,
  // in warped pixels; then only a small neighbourhood is searched.
  // coarse: a full search on a 2 px grid then ±1 px around the best, about
  // 3x faster than the exhaustive one.
  function readField(gray, hud, key, align = null, search = 3, coarse = false) {
    const f = FIELDS[key];
    const [quad, detected] = boxQuad(hud, f.box);
    const k = (8 * SPF) / f.pitch;
    const margin = search + 1;
    const [bw, bh] = boxSize(f.box);
    // Only the band the digits can be in, moved by whole pixels so the
    // samples fall where a warp of the whole box would put them.
    const ox = Math.floor(f.x0 * k), oy = Math.floor(f.y0 * k);
    const dst = rectCorners([0, 0, bw, bh]).map(([x, y]) => [(x + margin) * k - ox, (y + margin) * k - oy]);
    const M = homography(quad, dst);
    const ww = Math.min(Math.ceil((bw + 2 * margin) * k) - ox, Math.ceil((f.count * f.pitch * 1.06 + 2 * margin + 1) * k) + 2);
    const wh = Math.min(Math.ceil((bh + 2 * margin) * k) - oy, Math.ceil((f.pitch + 2 * margin) * k) + 2);
    const wm = warp(gray, M, ww, wh);
    const W = wm.data;
    const steps = Math.floor(search * k);
    const yBase = Math.round((f.y0 + margin) * k) - oy, xBase = (f.x0 + margin) * k - ox;
    const ALL_B = BLURS.map((_, i) => i), ALL_PS = [0.97, 1.0, 1.03, 1.06];
    const range = (r, step) => { const out = []; for (let d = -r; d <= r; d += step) out.push(d); return out; };
    const cache = new Map();
    const nwin = ww - TILE + 1;
    const vec = new Float32Array(D);
    // Correlations of the window at (y, x) with blur b's ten templates,
    // computed per blur as needed.
    function scores(y, x, b) {
      const key = y * ww + x;
      let e = cache.get(key);
      if (!e) { e = new Float32Array(BLURS.length * 10).fill(NaN); cache.set(key, e); }
      if (!isNaN(e[b * 10])) return e;
      let mean = 0;
      for (let r = 0; r < TILE; r++) {
        const o = (y + r) * ww + x;
        for (let c = 0; c < TILE; c++) { const v = W[o + c]; vec[r * TILE + c] = v; mean += v; }
      }
      mean /= D;
      let nn = 0;
      for (let i = 0; i < D; i++) { vec[i] -= mean; nn += vec[i] * vec[i]; }
      const inv = 1 / Math.max(Math.sqrt(nn), 1e-6);
      for (let d = 0; d < 10; d++) {
        const off = (b * 10 + d) * D;
        let dot = 0;
        for (let i = 0; i < D; i++) dot += vec[i] * TEMPLATES[off + i];
        e[b * 10 + d] = dot * inv;
      }
      return e;
    }
    let best = null;
    function searchGrid(dys, dxs, pss, blurs) {
      for (const dy of dys) {
        if (Math.abs(dy) > steps) continue;
        const y = yBase + dy;
        if (y < 0 || y + TILE > wh) continue;
        for (const ps of pss) {
          const pitchPx = f.pitch * k * ps;
          for (const dx of dxs) {
            if (Math.abs(dx) > steps) continue;
            const xs = [];
            let ok = true;
            for (let i = 0; i < f.count; i++) {
              const x = Math.round(Math.round(xBase + dx) + Math.round(i * pitchPx));
              if (x < 0 || x >= nwin) { ok = false; break; }
              xs.push(x);
            }
            if (!ok) continue;
            for (const b of blurs) {
              const sc = xs.map((x) => scores(y, x, b));
              let total = 0;
              for (const s of sc) {
                let m = -2;
                for (let d = 0; d < 10; d++) m = Math.max(m, s[b * 10 + d]);
                total += m;
              }
              if (!best || total > best.total) best = { total, sc, b, dy, dx, ps };
            }
          }
        }
      }
    }
    const near = (v) => [v - 1, v, v + 1];
    function climb(pss, blurs) {
      for (let i = 0; best && i < 4; i++) {
        const was = best;
        searchGrid(near(best.dy), near(best.dx), pss, blurs);
        if (best === was) break;
      }
    }
    let out = null;
    if (align) {
      // Tracking: first the last alignment alone; if that reads surely, done.
      searchGrid([align.dy], [align.dx], [align.ps], [align.b]);
      out = result();
      if (out.confidence < CONFIDENT[key]) { climb([align.ps], [align.b]); out = result(); }
      else out.quick = true;
    } else if (coarse) {
      // A 2 px grid with one pitch and blur, then everything near the best.
      searchGrid(range(steps, 2), range(steps, 2), [1.0], [1]);
      if (best) { searchGrid(near(best.dy), near(best.dx), ALL_PS, ALL_B); climb(ALL_PS, ALL_B); }
      out = result();
    } else {
      searchGrid(range(steps, 1), range(steps, 1), ALL_PS, ALL_B);
      out = result();
    }
    wm.delete();
    return out;

    function result() {
      if (!best) return { value: null, digits: "", confidence: 0, detected, align: null };
      let digits = "", conf = Infinity;
      for (const s of best.sc) {
        let i1 = 0, i2 = 1;
        const row = Array.from({ length: 10 }, (_, d) => s[best.b * 10 + d]);
        for (let d = 0; d < 10; d++) if (row[d] > row[i1]) i1 = d;
        i2 = i1 === 0 ? 1 : 0;
        for (let d = 0; d < 10; d++) if (d !== i1 && row[d] > row[i2]) i2 = d;
        digits += String(i1);
        const c = Math.min(1, Math.max(0, row[i1] - row[i2])) * Math.min(1, Math.max(0, row[i1]));
        conf = Math.min(conf, c);
      }
      return {
        value: parseInt(digits, 10),
        digits,
        confidence: Math.round(conf * 1000) / 1000,
        detected,
        align: { dy: best.dy, dx: best.dx, ps: best.ps, b: best.b },
      };
    }
  }

  // ---------- board cells and pieces (see read.py, pieces.py) ----------
  function warpRect(img, corners, w, h) {
    const dst = [[0, 0], [w, 0], [w, h], [0, h]];
    return warp(img, homography(corners, dst), w, h);
  }

  function otsu(vals) {
    const hist = new Array(256).fill(0);
    for (const v of vals) hist[Math.max(0, Math.min(255, Math.floor(v)))]++;
    const total = vals.length;
    let sum = 0;
    for (let i = 0; i < 256; i++) sum += i * hist[i];
    let sumB = 0, wB = 0, best = 0, thr = 0;
    for (let t = 0; t < 256; t++) {
      wB += hist[t];
      if (!wB) continue;
      const wF = total - wB;
      if (!wF) break;
      sumB += t * hist[t];
      const mB = sumB / wB, mF = (sum - sumB) / wF;
      const between = wB * wF * (mB - mF) ** 2;
      if (between > best) { best = between; thr = t; }
    }
    return thr;
  }

  function histMedian(hist, n) {
    // median() of the values a 256-bin histogram counts
    const at = (k) => { let acc = 0; for (let v = 0; v < 256; v++) { acc += hist[v]; if (acc > k) return v; } return 255; };
    return n % 2 ? at((n - 1) / 2) : (at(n / 2 - 1) + at(n / 2)) / 2;
  }

  function pct(vals, p) {
    const s = Float64Array.from(vals).sort();
    const i = (p / 100) * (s.length - 1), lo = Math.floor(i), hi = Math.ceil(i);
    return s[lo] + (s[hi] - s[lo]) * (i - lo);
  }

  function cellThreshold(vals) {
    const lo = pct(vals, 5), hi = pct(vals, 95);
    if (hi - lo < 40) return hi < 128 ? 128 : lo - 1;
    const t = otsu(vals);
    const s = vals.slice().sort((a, b) => a - b);
    let bestGap = -1, mid = t;
    for (let i = 0; i + 1 < s.length; i++) {
      // A gap counts if any of it is near Otsu's pick: a wide clean gap can
      // have its midpoint well away from a low Otsu value.
      const near = s[i] < t + 60 && s[i + 1] > t - 60;
      if (near && s[i + 1] - s[i] > bestGap) { bestGap = s[i + 1] - s[i]; mid = (s[i] + s[i + 1]) / 2; }
    }
    return mid;
  }

  function boardImage(rgba, hud, px = 16) {
    return warpRect(rgba, boardCorners(hud), GRID_W * px, GRID_H * px);
  }

  // boardCells(boardImage(rgba, hud, px)) without warping the whole board:
  // samples only the middle of each cell, the same way warpPerspective would
  // (bilinear, through the inverse map).
  function boardCellsAt(rgba, corners, px = 16) {
    const w = GRID_W * px, h = GRID_H * px;
    const Minv = inv3(homography(corners, [[0, 0], [w, 0], [w, h], [0, h]]));
    const d = rgba.data, W = rgba.cols, H = rgba.rows;
    const at = (x, y, c) => (x < 0 || y < 0 || x >= W || y >= H ? 0 : d[(y * W + x) * 4 + c]);
    const vals = [];
    for (let r = 0; r < GRID_H; r++)
      for (let c = 0; c < GRID_W; c++) {
        const ys = Math.floor(r * px + px * 0.25), ye = Math.floor((r + 1) * px - px * 0.25);
        const xs = Math.floor(c * px + px * 0.25), xe = Math.floor((c + 1) * px - px * 0.25);
        const v = [];
        for (let y = ys; y < ye; y++)
          for (let x = xs; x < xe; x++) {
            const z = Minv[2][0] * x + Minv[2][1] * y + Minv[2][2];
            const sx = (Minv[0][0] * x + Minv[0][1] * y + Minv[0][2]) / z, sy = (Minv[1][0] * x + Minv[1][1] * y + Minv[1][2]) / z;
            const x0 = Math.floor(sx), y0 = Math.floor(sy), fx = sx - x0, fy = sy - y0;
            let m = 0;
            for (let ch = 0; ch < 3; ch++) {
              const top = at(x0, y0, ch) * (1 - fx) + at(x0 + 1, y0, ch) * fx;
              const bot = at(x0, y0 + 1, ch) * (1 - fx) + at(x0 + 1, y0 + 1, ch) * fx;
              m = Math.max(m, Math.round(top * (1 - fy) + bot * fy));
            }
            v.push(m);
          }
        vals.push(median(v));
      }
    return cellRows(vals);
  }

  function boardCells(boardRgba) {
    const px = boardRgba.cols / GRID_W, d = boardRgba.data, W = boardRgba.cols;
    const vals = [];
    for (let r = 0; r < GRID_H; r++)
      for (let c = 0; c < GRID_W; c++) {
        const ys = Math.floor(r * px + px * 0.25), ye = Math.floor((r + 1) * px - px * 0.25);
        const xs = Math.floor(c * px + px * 0.25), xe = Math.floor((c + 1) * px - px * 0.25);
        const v = [];
        for (let y = ys; y < ye; y++)
          for (let x = xs; x < xe; x++) {
            const o = (y * W + x) * 4;
            v.push(Math.max(d[o], d[o + 1], d[o + 2]));
          }
        vals.push(median(v));
      }
    return cellRows(vals);
  }

  // Rows of '#'/'.'; rows.vals keeps each cell's brightness for splitPiece.
  function cellRows(vals) {
    const thr = cellThreshold(vals);
    const rows = [];
    for (let r = 0; r < GRID_H; r++) {
      let s = "";
      for (let c = 0; c < GRID_W; c++) s += vals[r * GRID_W + c] > thr ? "#" : ".";
      rows.push(s);
    }
    rows.vals = vals;
    // Cells too close to the threshold to call: within UNSURE of the gap
    // between typical empty and filled brightness.
    const lo = median(vals.filter((v) => v <= thr)), hiVals = vals.filter((v) => v > thr);
    const hi = hiVals.length ? median(hiVals) : thr + 60;
    rows.unsure = [];
    vals.forEach((v, k) => { if (Math.abs(v - thr) < UNSURE * (hi - lo)) rows.unsure.push(Math.floor(k / GRID_W) * 10 + (k % GRID_W)); });
    return rows;
  }
  const UNSURE = 0.15;

  // ---------- block styles (see colours.py) ----------
  // Each filled cell is '1' white centre (T, O, I), '2' solid colour A
  // (J, S), '3' solid colour B (L, Z) or '#' unsure.
  const STYLE_OF = { T: "1", O: "1", I: "1", J: "2", S: "2", L: "3", Z: "3" };
  const MERGE_FLOOR = 15, MERGE_SPREAD = 1.0, SPREAD_MAX = 30, PIECE_NEAR = 50, TWIN = 20;
  const MEMORY_NEAR = 35, MEMORY_RATE = 0.2;
  const HOLLOW_CHROMA = 100, HOLLOW_SHIFT = 14, HOLLOW_RATIO = 1.5, MIX_MARGIN = 8, SOLID_FIT = 40;

  // Per filled cell (key r * 10 + c): mean RGB of its centre (middle 6x6 of
  // 16 px) and of its rim (the band 2-4 px in, without its corners), sampled
  // like boardCellsAt.
  function boardFeatures(rgba, corners, rows, px = 16) {
    const w = GRID_W * px, h = GRID_H * px;
    const Minv = inv3(homography(corners, [[0, 0], [w, 0], [w, h], [0, h]]));
    const d = rgba.data, W = rgba.cols, H = rgba.rows;
    const at = (x, y, c) => (x < 0 || y < 0 || x >= W || y >= H ? 0 : d[(y * W + x) * 4 + c]);
    const s = px / 16, a = (v) => Math.round(v * s);
    const add = (acc, x, y) => {
      const z = Minv[2][0] * x + Minv[2][1] * y + Minv[2][2];
      const sx = (Minv[0][0] * x + Minv[0][1] * y + Minv[0][2]) / z, sy = (Minv[1][0] * x + Minv[1][1] * y + Minv[1][2]) / z;
      const x0 = Math.floor(sx), y0 = Math.floor(sy), fx = sx - x0, fy = sy - y0;
      for (let ch = 0; ch < 3; ch++) {
        const top = at(x0, y0, ch) * (1 - fx) + at(x0 + 1, y0, ch) * fx;
        const bot = at(x0, y0 + 1, ch) * (1 - fx) + at(x0 + 1, y0 + 1, ch) * fx;
        acc[ch] += top * (1 - fy) + bot * fy;
      }
      acc[3]++;
    };
    const area = (acc, X, Y, ys, ye, xs, xe) => { for (let y = Y + a(ys); y < Y + a(ye); y++) for (let x = X + a(xs); x < X + a(xe); x++) add(acc, x, y); };
    const feats = new Map();
    for (let r = 0; r < GRID_H; r++)
      for (let c = 0; c < GRID_W; c++) {
        if (rows[r][c] !== "#") continue;
        const X = c * px, Y = r * px, cen = [0, 0, 0, 0], rim = [0, 0, 0, 0];
        area(cen, X, Y, 5, 11, 5, 11);
        area(rim, X, Y, 2, 4, 4, 12); area(rim, X, Y, 12, 14, 4, 12);
        area(rim, X, Y, 4, 12, 2, 4); area(rim, X, Y, 4, 12, 12, 14);
        feats.set(r * 10 + c, [cen[0] / cen[3], cen[1] / cen[3], cen[2] / cen[3], rim[0] / rim[3], rim[1] / rim[3], rim[2] / rim[3]]);
      }
    return feats;
  }

  const chroma = (v, o = 0) => Math.max(v[o], v[o + 1], v[o + 2]) - Math.min(v[o], v[o + 1], v[o + 2]);
  const fdist = (p, q) => { let t = 0; for (let i = 0; i < p.length; i++) t += (p[i] - q[i]) ** 2; return Math.sqrt(t); };
  const meanOf = (X, idx, n = 6) => { const m = new Array(n).fill(0); for (const i of idx) for (let k = 0; k < n; k++) m[k] += X[i][k]; return m.map((v) => v / idx.length); };
  const argBest = (n, f, better) => { let b = 0; for (let i = 1; i < n; i++) if (better(f(i), f(b))) b = i; return b; };

  function lloyd(X, seeds, iters = 8) {
    let C = seeds.map((i) => X[i].slice());
    const label = () => X.map((x) => argBest(C.length, (j) => fdist(x, C[j]), (u, v) => u < v));
    let lab = null;
    for (let it = 0; it < iters; it++) {
      lab = label();
      C = C.map((c, j) => { const idx = []; lab.forEach((l, i) => l === j && idx.push(i)); return idx.length ? meanOf(X, idx) : c; });
    }
    lab = label();
    let inertia = 0;
    X.forEach((x, i) => (inertia += fdist(x, C[lab[i]]) ** 2));
    return [lab, C, inertia];
  }

  function kmeans(X, k) {
    const cen = (i) => chroma(X[i]), rimC = (i) => chroma(X[i], 3), rimSum = (i) => X[i][3] + X[i][4] + X[i][5];
    const lt = (u, v) => u < v, gt = (u, v) => u > v;
    const starts = [argBest(X.length, cen, lt), argBest(X.length, cen, gt), argBest(X.length, rimC, gt), argBest(X.length, rimSum, lt)];
    let best = null;
    for (const s0 of starts) {
      const seeds = [s0];
      while (seeds.length < Math.min(k, X.length)) seeds.push(argBest(X.length, (i) => Math.min(...seeds.map((s) => fdist(X[i], X[s]))), gt));
      const r = lloyd(X, seeds);
      if (!best || r[2] < best[2] - 1e-6) best = r;
    }
    return best[0];
  }

  function styleClusters(X) {
    const lab = kmeans(X, 3);
    const groups = [];
    for (let j = 0; j <= Math.max(...lab); j++) groups.push([j]);
    const stat = (g) => {
      const idx = []; lab.forEach((l, i) => g.includes(l) && idx.push(i));
      const c = meanOf(X, idx);
      return [c, Math.sqrt(idx.reduce((t, i) => t + fdist(X[i], c) ** 2, 0) / idx.length)];
    };
    while (groups.length > 1) {
      const st = groups.map(stat);
      let best = null;
      for (let i = 0; i < groups.length; i++)
        for (let j = i + 1; j < groups.length; j++) {
          const d = fdist(st[i][0], st[j][0]);
          if ((d < MERGE_FLOOR || d < MERGE_SPREAD * (st[i][1] + st[j][1])) && (!best || d < best[0])) best = [d, i, j];
        }
      if (!best) break;
      groups[best[1]].push(...groups.splice(best[2], 1)[0]);
    }
    const out = lab.map((l) => groups.findIndex((g) => g.includes(l)));
    const st = groups.map((g, gi) => { const idx = []; out.forEach((o, i) => o === gi && idx.push(i)); const c = meanOf(X, idx); return [c, Math.sqrt(idx.reduce((t, i) => t + fdist(X[i], c) ** 2, 0) / idx.length)]; });
    return [out, st.map((x) => x[0]), st.map((x) => x[1])];
  }

  // How far a group's rim is from its centre's colour scaled to fit.
  function rimShift(c) {
    const t = (c[0] * c[3] + c[1] * c[4] + c[2] * c[5]) / Math.max(c[0] * c[0] + c[1] * c[1] + c[2] * c[2], 1e-9);
    return Math.hypot(c[3] - t * c[0], c[4] - t * c[1], c[5] - t * c[2]);
  }

  // How badly rim = a*colour + b*white fits, with a, b >= 0.
  function mixResidual(rim, white, colour) {
    const dot = (p, q) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
    const cc = dot(colour, colour), ww = dot(white, white), cw = dot(colour, white), cr = dot(colour, rim), wr = dot(white, rim);
    const det = cc * ww - cw * cw;
    const res = (a, b) => Math.hypot(rim[0] - a * colour[0] - b * white[0], rim[1] - a * colour[1] - b * white[1], rim[2] - a * colour[2] - b * white[2]);
    if (Math.abs(det) > 1e-9) {
      const a = (cr * ww - wr * cw) / det, b = (wr * cc - cr * cw) / det;
      if (a >= 0 && b >= 0) return res(a, b);
    }
    let best = Math.hypot(rim[0], rim[1], rim[2]);
    best = Math.min(best, res(Math.max(0, cr / Math.max(cc, 1e-9)), 0), res(0, Math.max(0, wr / Math.max(ww, 1e-9))));
    return best;
  }

  // memory: style -> the centre colour it had in recent frames, or null.
  function nameClusters(cents, hint, memory) {
    const names = cents.map(() => "#");
    // Style 1: the group whose rim least looks like a dimmer copy of its centre.
    const shift = cents.map(rimShift);
    const g = argBest(cents.length, (i) => shift[i], (u, v) => u > v);
    const second = Math.max(0, ...shift.filter((_, i) => i !== g));
    if (shift[g] >= HOLLOW_SHIFT && shift[g] >= HOLLOW_RATIO * second && chroma(cents[g]) < HOLLOW_CHROMA) names[g] = "1";
    let rest = names.flatMap((n, i) => (n === "#" ? [i] : []));
    if (names.includes("1") && rest.length) {
      const hollow = cents[names.indexOf("1")];
      const res = new Map(rest.map((i) => [i, mixResidual(hollow.slice(3), hollow.slice(0, 3), cents[i].slice(0, 3))]));
      const order = rest.slice().sort((a, b) => res.get(a) - res.get(b));
      if (order.length > 1) {
        if (res.get(order[1]) - res.get(order[0]) > MIX_MARGIN) { names[order[0]] = "2"; names[order[1]] = "3"; }
      } else if (res.get(order[0]) < SOLID_FIT) names[order[0]] = "2";
    }
    const ctr = (i, j) => fdist(cents[i].slice(0, 3), cents[j].slice(0, 3));
    if (hint && names.includes("#") && !names.includes(hint[1])) {
      const near = cents.flatMap((c, i) => (fdist(c.slice(0, 3), hint[0]) < PIECE_NEAR ? [i] : []));
      if (near.length && near.every((i) => names[i] === "#") && near.every((i) => near.every((j) => ctr(i, j) < TWIN))) near.forEach((i) => (names[i] = hint[1]));
    }
    // A group whose centre matches one named group's (and no other's).
    for (let i = 0; i < cents.length; i++) {
      if (names[i] !== "#") continue;
      const named = cents.map((_, j) => j).filter((j) => names[j] !== "#");
      const close = new Set(named.filter((j) => ctr(i, j) < TWIN).map((j) => names[j]));
      const far = named.filter((j) => !close.has(names[j])).every((j) => ctr(i, j) > 2 * TWIN);
      if (close.size === 1 && far) names[i] = [...close][0];
    }
    // What recent frames saw.
    if (memory) {
      const ms = Object.entries(memory);
      for (let i = 0; i < cents.length; i++) {
        if (names[i] !== "#" || !ms.length) continue;
        const d = ms.map(([st, v]) => [fdist(cents[i].slice(0, 3), v), st]).sort((a, b) => a[0] - b[0]);
        if (d[0][0] < MEMORY_NEAR && (d.length === 1 || d[1][0] - d[0][0] > 15)) names[i] = d[0][1];
      }
    }
    rest = names.flatMap((n, i) => (n === "#" ? [i] : []));
    const free = ["2", "3"].filter((s) => !names.includes(s));
    if (rest.length === 1 && free.length === 1 && (names.includes("1") || shift[rest[0]] < HOLLOW_SHIFT)) names[rest[0]] = free[0];
    return names;
  }

  // rows: cells ('#' filled); piece: from splitPiece. Returns rows of
  // '.', '1', '2', '3', '#'.
  function cellStyles(feats, rows, piece, memory) {
    const style = new Map(), pcells = new Set();
    let hint = null;
    if (piece) {
      const st = STYLE_OF[piece.type];
      for (const [r, c] of piece.cells) { pcells.add(r * 10 + c); style.set(r * 10 + c, st); }
      const f = [...pcells].filter((k) => feats.has(k)).map((k) => feats.get(k));
      if (f.length) hint = [[0, 1, 2].map((ch) => f.reduce((t, v) => t + v[ch], 0) / f.length), st];
    }
    const left = [...feats.keys()].filter((k) => !pcells.has(k)).sort((a, b) => a - b);
    if (left.length) {
      const X = left.map((k) => feats.get(k));
      const [lab, cents, spreads] = styleClusters(X);
      const names = nameClusters(cents, hint, memory).map((n, i) => (spreads[i] <= SPREAD_MAX ? n : "#"));
      left.forEach((k, i) => style.set(k, names[lab[i]]));
    }
    return rows.map((row, r) => [...row].map((ch, c) => (ch === "#" ? style.get(r * 10 + c) || "#" : ".")).join(""));
  }

  // A board's colour memory ({level, colours: style -> RGB}) after this
  // frame; a new level (read with confidence) starts it afresh.
  function remember(memory, palette, level) {
    if (!memory || (level !== null && memory.level !== null && memory.level !== level)) memory = { level, colours: {} };
    else memory = { level: memory.level, colours: { ...memory.colours } };
    if (level !== null) memory.level = level;
    for (const [st, rgb] of Object.entries(palette)) {
      const old = memory.colours[st];
      memory.colours[st] = old ? old.map((o, i) => o + (rgb[i] - o) * MEMORY_RATE) : rgb.slice();
    }
    return memory;
  }

  // Mean centre colour (RGB) of each style seen.
  function paletteColours(styles, feats) {
    const out = {};
    for (const s of ["1", "2", "3"]) {
      const f = [];
      styles.forEach((row, r) => [...row].forEach((ch, c) => ch === s && feats.has(r * 10 + c) && f.push(feats.get(r * 10 + c))));
      if (f.length) out[s] = [0, 1, 2].map((ch) => Math.round(f.reduce((t, v) => t + v[ch], 0) / f.length));
    }
    return out;
  }

  const BASE = { I: ["####"], O: ["##", "##"], T: ["###", ".#."], S: [".##", "##."], Z: ["##.", ".##"], J: ["###", "..#"], L: ["###", "#.."] };
  const normCells = (cells) => {
    const r0 = Math.min(...cells.map((p) => p[0])), c0 = Math.min(...cells.map((p) => p[1]));
    return cells.map(([r, c]) => [r - r0, c - c0]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  };
  const cellKey = (cells) => normCells(cells).map((p) => p.join(",")).join(";");
  const SHAPES = new Map();
  const NEXT_PATTERNS = {};
  for (const [name, rows] of Object.entries(BASE)) {
    let cur = [];
    rows.forEach((row, r) => [...row].forEach((v, c) => v === "#" && cur.push([r, c])));
    for (let i = 0; i < 4; i++) {
      cur = normCells(cur.map(([r, c]) => [c, -r]));
      SHAPES.set(cellKey(cur), name);
      if ("TSZJL".includes(name) && Math.max(...cur.map((p) => p[0])) === 1) {
        let pat = "";
        for (let r = 0; r < 2; r++) for (let c = 0; c < 3; c++) pat += cur.some((p) => p[0] === r && p[1] === c) ? "#" : ".";
        NEXT_PATTERNS[pat] = name;
      }
    }
  }

  // Where a trail can sit relative to the piece (see pieces.py): above or beside it.
  const TRAIL = [[-1, 0], [-2, 0], [0, -1], [0, 1], [-1, -1], [-1, 1]];
  const SHAPE_CELLS = [...SHAPES.keys()].map((k) => k.split(";").map((p) => p.split(",").map(Number)));

  function components(filled) {
    const seen = new Set(), out = [];
    for (const start of [...filled].sort((a, b) => a - b)) {
      if (seen.has(start)) continue;
      const comp = new Set(), stack = [start];
      while (stack.length) {
        const p = stack.pop();
        if (comp.has(p)) continue;
        comp.add(p);
        const r = Math.floor(p / 10), c = p % 10;
        for (const [rr, cc] of [[r + 1, c], [r - 1, c], [r, c + 1], [r, c - 1]])
          if (rr >= 0 && rr < GRID_H && cc >= 0 && cc < GRID_W && filled.has(rr * 10 + cc) && !comp.has(rr * 10 + cc)) stack.push(rr * 10 + cc);
      }
      comp.forEach((p) => seen.add(p));
      out.push(comp);
    }
    return out;
  }

  const unsupported = (cells, filled, ignore) =>
    !cells.some(([r, c]) => r + 1 >= GRID_H || (filled.has((r + 1) * 10 + c) && !ignore.has((r + 1) * 10 + c)));

  // The falling piece inside a blob smeared by a camera that blends frames
  // (see pieces.py _in_trail): { bright, row, cells } or null.
  function inTrail(comp, filled, vals) {
    let best = null;
    for (const shape of SHAPE_CELLS)
      for (const p0 of comp) {
        // Anchor the shape's first cell (sorted) on each blob cell.
        const r0 = Math.floor(p0 / 10) - shape[0][0], c0 = (p0 % 10) - shape[0][1];
        const cells = shape.map(([r, c]) => [r0 + r, c0 + c]);
        if (!cells.every(([r, c]) => c >= 0 && c < GRID_W && r >= 0 && r < GRID_H && comp.has(r * 10 + c))) continue;
        const own = new Set(cells.map(([r, c]) => r * 10 + c));
        const rest = [...comp].filter((p) => !own.has(p));
        if (!TRAIL.some(([dr, dc]) => rest.every((p) => own.has(p - dr * 10 - dc) && (p % 10) - dc >= 0 && (p % 10) - dc < GRID_W))) continue;
        if (!unsupported(cells, filled, comp)) continue;
        const bright = cells.reduce((a, [r, c]) => a + vals[r * GRID_W + c], 0) / 4;
        const row = Math.max(...cells.map(([r]) => r)), col = Math.min(...cells.map(([, c]) => c));
        // Brightest, then lowest, then leftmost.
        if (!best || bright > best.bright || (bright === best.bright && (row > best.row || (row === best.row && col < best.col)))) best = { bright, row, col, cells };
      }
    return best;
  }

  // Separate the falling piece from the locked board (see pieces.py).
  function splitPiece(rows, vals = rows.vals) {
    const filled = new Set();
    rows.forEach((row, r) => [...row].forEach((v, c) => v === "#" && filled.add(r * 10 + c)));
    const comps = components(filled);
    let best = null, drop = new Set();
    for (const comp of comps) {
      if (comp.size !== 4) continue;
      const cells = [...comp].map((p) => [Math.floor(p / 10), p % 10]);
      const type = SHAPES.get(cellKey(cells));
      if (!type) continue;
      if (!unsupported(cells, filled, comp)) continue;
      const top = Math.min(...cells.map((p) => p[0]));
      if (!best || top < best.top) best = { top, cells, type };
    }
    if (!best && vals) {
      let found = null;
      for (const comp of comps) {
        if (comp.size < 5 || comp.size > 8) continue;
        const hit = inTrail(comp, filled, vals);
        if (hit && (!found || hit.bright > found.hit.bright)) found = { hit, comp };
      }
      if (found) {
        best = { cells: found.hit.cells, type: SHAPES.get(cellKey(found.hit.cells)) };
        drop = found.comp;
      }
    }
    if (!best) return [rows, null];
    best.cells.forEach(([r, c]) => drop.add(r * 10 + c));
    const board = rows.map((row, r) => [...row].map((v, c) => (drop.has(r * 10 + c) ? "." : v)).join(""));
    const cells = best.cells.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    return [board, { type: best.type, cells }];
  }

  // The board with the piece's cells filled in again.
  function withPiece(board, piece) {
    if (!piece) return board;
    const set = new Set(piece.cells.map(([r, c]) => r * 10 + c));
    return board.map((row, r) => [...row].map((v, c) => (set.has(r * 10 + c) ? "#" : v)).join(""));
  }

  const NEXT_AREA = [4, 20, 78.5, 78];
  function readNext(rgba, quad) {
    const s = 2, [w, h] = boxSize("next");
    const view = warpRect(rgba, quad, Math.floor(w * s), Math.floor(h * s));
    const [x0, y0, x1, y1] = NEXT_AREA.map((v) => Math.floor(v * s));
    const vw = x1 - x0, vh = y1 - y0;
    const v = new cv.Mat(vh, vw, cv.CV_8U);
    const d = view.data, W = view.cols, vd = v.data; // .data allocates a view per call
    let vmax = 0;
    const hist = new Uint32Array(256);
    for (let y = 0; y < vh; y++)
      for (let x = 0; x < vw; x++) {
        const o = ((y + y0) * W + (x + x0)) * 4;
        const val = Math.max(d[o], d[o + 1], d[o + 2]);
        vd[y * vw + x] = val;
        if (val > vmax) vmax = val;
        hist[val]++;
      }
    view.delete();
    if (vmax - histMedian(hist, vw * vh) < 40) { v.delete(); return null; }
    const mask = new cv.Mat();
    cv.threshold(v, mask, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU);
    const kern = cv.Mat.ones(3, 3, cv.CV_8U);
    cv.morphologyEx(mask, mask, cv.MORPH_OPEN, kern);
    kern.delete(); v.delete();
    const md = mask.data, xs = [], ys = [];
    for (let y = 0; y < vh; y++) for (let x = 0; x < vw; x++) if (md[y * vw + x]) { xs.push(x); ys.push(y); }
    if (xs.length < 20) { mask.delete(); return null; }
    const bx0 = pct(xs, 1), bx1 = pct(xs, 99) + 1, by0 = pct(ys, 1), by1 = pct(ys, 99) + 1;
    const bw = bx1 - bx0, bh = by1 - by0, a = bw / Math.max(bh, 1);
    let out = null;
    if (a > 2.8) out = "I";
    else if (a < 1.25) out = "O";
    else {
      let pat = "";
      for (let r = 0; r < 2; r++)
        for (let c = 0; c < 3; c++) {
          const cy0 = Math.floor(by0 + (bh * (r + 0.3)) / 2), cy1 = Math.ceil(by0 + (bh * (r + 0.7)) / 2);
          const cx0 = Math.floor(bx0 + (bw * (c + 0.3)) / 3), cx1 = Math.ceil(bx0 + (bw * (c + 0.7)) / 3);
          let sum = 0, n = 0;
          for (let y = cy0; y < cy1; y++) for (let x = cx0; x < cx1; x++) { sum += md[y * vw + x]; n++; }
          pat += n && sum / n > 127 ? "#" : ".";
        }
      out = NEXT_PATTERNS[pat] || null;
    }
    mask.delete();
    return out;
  }

  // ---------- whole frame (see analyze.py) ----------
  function detect(rgba, gray, maxSide = 1920) {
    const s = Math.min(1, maxSide / Math.max(gray.rows, gray.cols));
    let small = gray;
    if (s < 1) {
      small = new cv.Mat();
      cv.resize(gray, small, new cv.Size(Math.round(gray.cols * s), Math.round(gray.rows * s)), 0, 0, cv.INTER_AREA);
    }
    const huds = fitHuds(findQuads(small));
    if (s < 1) {
      small.delete();
      const S = [[1 / s, 0, 0], [0, 1 / s, 0], [0, 0, 1]];
      for (const h of huds) {
        h.H = mul3(S, h.H);
        for (const n of Object.keys(h.boxes)) h.boxes[n] = h.boxes[n].map(([x, y]) => [x / s, y / s]);
        h.rms /= s;
      }
    }
    for (const h of huds) {
      if (!Object.keys(h.boxes).some((n) => BOTTOM.includes(n))) {
        const [b, sc] = refineBottom(gray, boardCorners(h));
        h.board = b;
        h.frameScore = sc;
        h.boardCanon = apply(inv3(h.H), b);
      }
    }
    return huds;
  }

  const r1 = (v) => Math.round(v * 10) / 10;

  // opts.aligns: per player, per field alignments from a previous call, to
  // read in tracking mode. opts.retry: if a tracked read is unsure, redo it
  // with a full search (slow; the app allows it now and then); "one" redoes
  // only the least sure field. opts.coarse: coarse-to-fine full searches.
  // Returns {players, huds, aligns}.
  function analyze(rgba, opts = {}) {
    const gray = new cv.Mat();
    cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY);
    const huds = opts.huds || detect(rgba, gray, opts.maxSide || 1920);
    const r = readAll(rgba, gray, huds, opts);
    gray.delete();
    return r;
  }

  // opts.timing: an object to add ms per stage to.
  function readAll(rgba, gray, huds, opts) {
    const players = [], aligns = [], unsure = [], tm = opts.timing || {};
    let quick = 0;
    const clock = (k, t0) => (tm[k] = (tm[k] || 0) + performance.now() - t0);
    huds.forEach((hud, i) => {
      const prev = (opts.aligns && opts.aligns[i]) || {};
      const p = {
        board_corners: boardCorners(hud).map(([x, y]) => [r1(x), r1(y)]),
        boxes_seen: Object.keys(hud.boxes).sort(),
        fit_rms_px: Math.round(hud.rms * 100) / 100,
      };
      const al = {};
      let t0 = performance.now();
      for (const key of ["score", "lines", "level"]) {
        let r = readField(gray, hud, key, prev[key] || null, 3, opts.coarse);
        if (r.quick) quick++;
        // A tracked read that loses confidence gets a full search.
        if (prev[key] && r.confidence < CONFIDENT[key]) {
          if (opts.retry === "one") unsure.push([r.confidence / CONFIDENT[key], hud, p, al, key]);
          else if (opts.retry) {
            const full = readField(gray, hud, key, null, 3, opts.coarse);
            if (full.confidence > r.confidence) r = full;
          }
        }
        setField(p, al, key, r);
      }
      aligns.push(al);
      clock("digits", t0);
      t0 = performance.now();
      p.next = readNext(rgba, boxQuad(hud, "next")[0]);
      clock("next", t0);
      t0 = performance.now();
      if (opts.cells !== false) {
        const corners = boardCorners(hud);
        const seen = boardCellsAt(rgba, corners);
        const [board, piece] = splitPiece(seen);
        const rows = withPiece(board, piece); // less any trail the piece left
        // Cells vision can't call: near the threshold, or a trail just dropped.
        const unsure = new Set(seen.unsure);
        seen.forEach((row, r) => [...row].forEach((v, c) => { if (v !== rows[r][c]) unsure.add(r * 10 + c); }));
        p.unsure = [...unsure].sort((a, b) => a - b);
        const feats = boardFeatures(rgba, corners, rows);
        p.cells = rows;
        p.board = board;
        p.piece = piece;
        const mem = prev.colours || null; // carried from the last frame, in a stream
        p.styles = cellStyles(feats, rows, piece, mem && mem.colours); // filled cells as 1/2/3, '#' unsure
        p.palette = paletteColours(p.styles, feats); // style -> RGB
        al.colours = remember(mem, p.palette, p.level_ok ? p.level : null);
      }
      clock("board", t0);
      players.push(p);
    });
    if (unsure.length) {
      const t0 = performance.now();
      const [, hud, p, al, key] = unsure.reduce((a, b) => (b[0] < a[0] ? b : a));
      const full = readField(gray, hud, key, null, 3, opts.coarse);
      if (full.confidence > p[key + "_confidence"]) setField(p, al, key, full);
      clock("retry", t0);
    }
    return {
      width: rgba.cols,
      height: rgba.rows,
      players,
      aligns,
      quick,
      huds: huds.map((h) => ({
        corners: boardCorners(h),
        boxes: Object.fromEntries(BOX_NAMES.map((n) => [n, boxQuad(h, n)])),
      })),
    };
  }

  function setField(p, al, key, r) {
    p[key] = r.value;
    p[key + "_confidence"] = r.confidence;
    p[key + "_ok"] = r.confidence >= CONFIDENT[key];
    al[key] = r.align;
  }

  // Per-stream state for video. Each frame the HUDs are followed in the
  // cheapest way that works: nudge (patch matching), else re-find (findQuads
  // in a window per box), else a full detect. A re-find runs at least every
  // cfg.refindEvery seconds and a detect every cfg.detectEvery.
  //
  // step(rgba, o) takes a frame or a crop of one: o.offset is the crop's
  // top-left and o.size the full frame's size. Everything returned is in
  // full-frame coordinates. result.want is the crop to send next (null: the
  // whole frame), result.mode how the HUDs were followed, result.timing ms
  // per stage, result.quick how many digit fields read surely at last frame's
  // alignment, without searching.
  // o.t: seconds; o.retry: allow one full digit search for an unsure field.
  const WANT_LEAD = 0.3, WANT_GRID = 32;
  function session(cfg = {}) {
    const detectEvery = cfg.detectEvery ?? 2, refindEvery = cfg.refindEvery ?? 1, maxSide = cfg.maxSide ?? 1280;
    let huds = [], aligns = null, patches = null, prev = null, prevK = 0, prevOff = [0, 0], want = null;
    let lastDetect = -Infinity, lastRefind = -Infinity;
    return {
      step(rgba, o = {}) {
        const T0 = performance.now(), timing = {};
        const lap = (k, t0) => (timing[k] = (timing[k] || 0) + performance.now() - t0);
        const t = o.t ?? 0, off = o.offset || [0, 0];
        const size = o.size || [rgba.cols + off[0], rgba.rows + off[1]];
        const whole = !off[0] && !off[1] && rgba.cols === size[0] && rgba.rows === size[1];

        let t0 = performance.now();
        const gray = new cv.Mat();
        cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY);
        lap("gray", t0);

        t0 = performance.now();
        const [small, k] = shrink(gray, size[0]);
        // Image motion in full-frame pixels, across a change of crop too.
        const shift = prev && prevK === k ? frameShift(prev, prevOff, small, off, k) : null;
        if (prev) prev.delete();
        prev = small; prevK = k; prevOff = off;
        lap("shift", t0);

        t0 = performance.now();
        const local = huds.map((h) => shiftHud(h, -off[0], -off[1]));
        const due = t < lastDetect || t - lastDetect >= detectEvery;
        let next = null, mode = null;
        if (huds.length && !(due && whole)) {
          const sh = shift || [0, 0];
          if (patches && t >= lastRefind && t - lastRefind < refindEvery) {
            next = trackHuds(gray, local, sh, (g, h, s, i) => nudgeHud(g, h, s, patches[i], off));
            if (next) mode = "nudge";
          }
          if (!next) {
            next = trackHuds(gray, local, sh);
            if (next) mode = "refind";
          }
        }
        if (!next) {
          next = detect(rgba, gray, maxSide);
          mode = "detect";
          lastDetect = t;
          if (next.length !== huds.length) aligns = null;
        }
        if (mode !== "nudge") {
          freePatches(patches);
          patches = next.map((h) => cutPatches(gray, h, off));
          lastRefind = t;
        }
        lap("track", t0);

        const r = readAll(rgba, gray, next, { aligns, retry: o.retry ? "one" : false, coarse: true, cells: o.cells, timing });
        gray.delete();

        huds = next.map((h) => shiftHud(h, off[0], off[1]));
        aligns = huds.length ? r.aligns : null;
        const mv = (q) => q.map(([x, y]) => [x + off[0], y + off[1]]);
        r.players.forEach((p) => (p.board_corners = mv(p.board_corners).map(([x, y]) => [r1(x), r1(y)])));
        r.huds = r.huds.map((h) => ({ corners: mv(h.corners), boxes: Object.fromEntries(Object.entries(h.boxes).map(([n, [q, seen]]) => [n, [mv(q), seen]])) }));
        r.width = size[0]; r.height = size[1];
        r.crop = whole ? null : [off[0], off[1], rgba.cols, rgba.rows];
        want = huds.length && t - lastDetect < detectEvery - WANT_LEAD ? wantRect(huds, size, want) : null;
        r.want = want;
        r.mode = mode;
        timing.total = performance.now() - T0;
        r.timing = timing;
        return r;
      },
      // HUDs from a detect run elsewhere (detectFrame, in another worker) on
      // a recent whole frame: boards not tracked yet are added. A tracked
      // board that two such detects in a row don't find is dropped.
      adopt(found) {
        const next = [], al = [];
        huds.forEach((h, i) => {
          const hit = found.some((f) => sameBoard(f, h));
          h.missed = hit ? 0 : (h.missed || 0) + 1;
          if (h.missed < 2) { next.push(h); al.push(aligns ? aligns[i] : null); }
        });
        let added = false;
        for (const f of found) {
          if (next.some((h) => sameBoard(f, h))) continue;
          next.push(Object.assign(makeHud(f.H, f.boxes, f.rms), { board: f.board, frameScore: f.frameScore, boardCanon: f.boardCanon }));
          al.push(null);
          added = true;
        }
        if (added || next.length !== huds.length) {
          const order = next.map((h, i) => i).sort((a, b) => mean2(boardCorners(next[a]))[0] - mean2(boardCorners(next[b]))[0]);
          huds = order.map((i) => next[i]);
          aligns = order.map((i) => al[i]);
          lastRefind = -Infinity; // cut patches for the new ones
        }
        return huds.length;
      },
      reset() {
        huds = []; aligns = null; want = null; prevK = 0;
        freePatches(patches); patches = null;
        if (prev) prev.delete();
        prev = null;
        lastDetect = lastRefind = -Infinity;
      },
    };
  }

  function sameBoard(a, b) {
    const qa = boardCorners(a), qb = boardCorners(b);
    return inQuad(qa, mean2(qb)) || inQuad(qb, mean2(qa));
  }

  // detect() on a whole frame, as plain data for another worker's
  // session.adopt().
  function detectFrame(rgba, maxSide = 1280) {
    const gray = new cv.Mat();
    cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY);
    const huds = detect(rgba, gray, maxSide);
    gray.delete();
    return huds.map((h) => ({ H: h.H, boxes: h.boxes, rms: h.rms, board: h.board, frameScore: h.frameScore, boardCanon: h.boardCanon }));
  }

  // The part of the frame worth sending: every HUD with room for shake.
  // Sticky, so the crop (and the frame-shift estimate) stays put while the
  // HUDs stay well inside it.
  function wantRect(huds, [W, H], prev) {
    const pts = huds.flatMap((h) => [...BOX_NAMES.flatMap((n) => boxQuad(h, n)[0]), ...boardCorners(h)]);
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const pad = 0.15 * Math.max(x1 - x0, y1 - y0), keep = 0.05 * Math.max(x1 - x0, y1 - y0);
    if (prev && x0 - keep >= prev[0] && y0 - keep >= prev[1] && x1 + keep <= prev[0] + prev[2] && y1 + keep <= prev[1] + prev[3]) return prev;
    const g = WANT_GRID;
    const a = Math.max(0, Math.floor((x0 - pad) / g) * g), b = Math.max(0, Math.floor((y0 - pad) / g) * g);
    const c = Math.min(W, Math.ceil((x1 + pad) / g) * g), d = Math.min(H, Math.ceil((y1 + pad) / g) * g);
    if (c - a < 32 || d - b < 32 || (c - a) * (d - b) > 0.7 * W * H) return null;
    return [a, b, c - a, d - b];
  }

  return { analyze, session, detectFrame, detect, findQuads, fitHuds, readField, boardImage, boardCells, splitPiece, cellStyles, boardFeatures, readNext, homography, apply, layout: { BOXES, FIELDS, GRID } };
});
