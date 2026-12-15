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
    9: [".#####.", "##...##", "##...##", "##...##", ".######", "....##.", ".####.."],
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
    huds.sort((a, b) => mean2(boardCorners(a))[0] - mean2(boardCorners(b))[0]);
    sharePerspective(huds);
    return huds;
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
  function shrink(gray) {
    const k = SHIFT_W / gray.cols, out = new cv.Mat();
    cv.resize(gray, out, new cv.Size(SHIFT_W, Math.round(gray.rows * k)), 0, 0, cv.INTER_AREA);
    return [out, k];
  }
  function frameShift(prev, cur, k) {
    const ix = Math.round(prev.cols * SHIFT_INSET), iy = Math.round(prev.rows * SHIFT_INSET);
    const tmpl = prev.roi(new cv.Rect(ix, iy, prev.cols - 2 * ix, prev.rows - 2 * iy));
    const res = new cv.Mat();
    cv.matchTemplate(cur, tmpl, res, cv.TM_CCOEFF_NORMED);
    const mm = cv.minMaxLoc(res);
    // Sub-pixel peak from the neighbours, so the shift is good to ~2 px.
    const R = res.data32F, W = res.cols, { x, y } = mm.maxLoc;
    const sub = (a, b, c) => (a - c) / (2 * (a - 2 * b + c) || 1e9);
    const fx = x > 0 && x < W - 1 ? sub(R[y * W + x - 1], R[y * W + x], R[y * W + x + 1]) : 0;
    const fy = y > 0 && y < res.rows - 1 ? sub(R[(y - 1) * W + x], R[y * W + x], R[(y + 1) * W + x]) : 0;
    tmpl.delete(); res.delete();
    if (mm.maxVal < 0.4) return null;
    return [(x + fx - ix) / k, (y + fy - iy) / k];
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
    if (Object.keys(m).length < 2) return null;
    let H = refit(m, quads);
    if (!H || !sane(H)) return null;
    let mm = match(H, quads, new Set());
    if (Object.keys(mm).length < 2) return null;
    const H2 = refit(mm, quads);
    if (H2 && sane(H2)) H = H2;
    const out = finishHud(H, mm, quads);
    if (out.rms > 0.06 * minSide(apply(H, rectCorners(BOXES.score)))) return null;
    out.boardCanon = hud.boardCanon;
    return out;
  }

  function trackHuds(gray, huds, shift) {
    const out = [];
    for (const h of huds) {
      const t = trackHud(gray, h, shift);
      if (!t) return null;
      out.push(t);
    }
    sharePerspective(out);
    for (const h of out) {
      // Without a lower box the frame bottom came from refineBottom at the
      // last full detect; carry it over in canonical units.
      if (h.boardCanon && !Object.keys(h.boxes).some((n) => BOTTOM.includes(n))) h.board = apply(h.H, h.boardCanon);
    }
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
    const dst = rectCorners([0, 0, bw, bh]).map(([x, y]) => [(x + margin) * k, (y + margin) * k]);
    const M = homography(quad, dst);
    const ww = Math.ceil((bw + 2 * margin) * k), wh = Math.ceil((bh + 2 * margin) * k);
    const wm = warp(gray, M, ww, wh);
    const W = wm.data;
    const steps = Math.floor(search * k);
    const yBase = Math.round((f.y0 + margin) * k), xBase = (f.x0 + margin) * k;
    const blurs = align ? [align.b] : BLURS.map((_, i) => i);
    const pss = align ? [align.ps] : [0.97, 1.0, 1.03, 1.06];
    const dys = [], dxs = [];
    const r = align ? 1 : steps, step = !align && coarse ? 2 : 1;
    for (let d = -r; d <= r; d += step) {
      if (!align || Math.abs(align.dy + d) <= steps) dys.push(align ? align.dy + d : d);
      if (!align || Math.abs(align.dx + d) <= steps) dxs.push(align ? align.dx + d : d);
    }
    const cache = new Map();
    const nwin = ww - TILE + 1;
    const vec = new Float32Array(D);
    function scores(y, x) {
      const key = y * ww + x;
      let s = cache.get(key);
      if (s) return s;
      let mean = 0;
      for (let r = 0; r < TILE; r++) {
        const o = (y + r) * ww + x;
        for (let c = 0; c < TILE; c++) { const v = W[o + c]; vec[r * TILE + c] = v; mean += v; }
      }
      mean /= D;
      let nn = 0;
      for (let i = 0; i < D; i++) { vec[i] -= mean; nn += vec[i] * vec[i]; }
      const inv = 1 / Math.max(Math.sqrt(nn), 1e-6);
      s = new Float32Array(BLURS.length * 10).fill(-2);
      for (const b of blurs)
        for (let d = 0; d < 10; d++) {
          const off = (b * 10 + d) * D;
          let dot = 0;
          for (let i = 0; i < D; i++) dot += vec[i] * TEMPLATES[off + i];
          s[b * 10 + d] = dot * inv;
        }
      cache.set(key, s);
      return s;
    }
    let best = null;
    const searchGrid = (dys, dxs) => {
    for (const dy of dys) {
      const y = yBase + dy;
      if (y < 0 || y + TILE > wh) continue;
      for (const ps of pss) {
        const pitchPx = f.pitch * k * ps;
        for (const dx of dxs) {
          const xs = [];
          let ok = true;
          for (let i = 0; i < f.count; i++) {
            const x = Math.round(Math.round(xBase + dx) + Math.round(i * pitchPx));
            if (x < 0 || x >= nwin) { ok = false; break; }
            xs.push(x);
          }
          if (!ok) continue;
          const sc = xs.map((x) => scores(y, x));
          for (const b of blurs) {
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
    };
    searchGrid(dys, dxs);
    const near = (v) => [v - 1, v, v + 1].filter((u) => Math.abs(u) <= steps);
    if (best && step > 1) searchGrid(near(best.dy), near(best.dx));
    // Tracking: climb from the last alignment while the best keeps moving.
    for (let i = 0; align && best && i < 4; i++) {
      const was = best;
      searchGrid(near(best.dy), near(best.dx));
      if (best === was) break;
    }
    wm.delete();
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
    const thr = cellThreshold(vals);
    const rows = [];
    for (let r = 0; r < GRID_H; r++) {
      let s = "";
      for (let c = 0; c < GRID_W; c++) s += vals[r * GRID_W + c] > thr ? "#" : ".";
      rows.push(s);
    }
    return rows;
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

  function splitPiece(rows) {
    const filled = new Set();
    rows.forEach((row, r) => [...row].forEach((v, c) => v === "#" && filled.add(r * 10 + c)));
    const seen = new Set();
    let best = null;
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
      if (comp.size !== 4) continue;
      const cells = [...comp].map((p) => [Math.floor(p / 10), p % 10]);
      const type = SHAPES.get(cellKey(cells));
      if (!type) continue;
      const supported = cells.some(([r, c]) => r + 1 >= GRID_H || (filled.has((r + 1) * 10 + c) && !comp.has((r + 1) * 10 + c)));
      if (supported) continue;
      const top = Math.min(...cells.map((p) => p[0]));
      if (!best || top < best.top) best = { top, cells, type };
    }
    if (!best) return [rows, null];
    const set = new Set(best.cells.map(([r, c]) => r * 10 + c));
    const board = rows.map((row, r) => [...row].map((v, c) => (set.has(r * 10 + c) ? "." : v)).join(""));
    const cells = best.cells.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    return [board, { type: best.type, cells }];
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

  function readAll(rgba, gray, huds, opts) {
    const players = [], aligns = [], unsure = [];
    huds.forEach((hud, i) => {
      const prev = (opts.aligns && opts.aligns[i]) || {};
      const p = {
        board_corners: boardCorners(hud).map(([x, y]) => [r1(x), r1(y)]),
        boxes_seen: Object.keys(hud.boxes).sort(),
        fit_rms_px: Math.round(hud.rms * 100) / 100,
      };
      const al = {};
      for (const key of ["score", "lines", "level"]) {
        let r = readField(gray, hud, key, prev[key] || null, 3, opts.coarse);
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
      p.next = readNext(rgba, boxQuad(hud, "next")[0]);
      if (opts.cells !== false) {
        const b = boardImage(rgba, hud);
        const rows = boardCells(b);
        b.delete();
        const [board, piece] = splitPiece(rows);
        p.cells = rows;
        p.board = board;
        p.piece = piece;
      }
      players.push(p);
    });
    if (unsure.length) {
      const [, hud, p, al, key] = unsure.reduce((a, b) => (b[0] < a[0] ? b : a));
      const full = readField(gray, hud, key, null, 3, opts.coarse);
      if (full.confidence > p[key + "_confidence"]) setField(p, al, key, full);
    }
    return {
      width: rgba.cols,
      height: rgba.rows,
      players,
      aligns,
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

  // Per-stream state for video: boxes are tracked frame to frame and the full
  // detect runs every cfg.detectEvery seconds or when tracking loses a box.
  // step(rgba, {t, retry, cells}) returns what analyze() does, plus
  // mode: "detect" or "track".
  function session(cfg = {}) {
    const detectEvery = cfg.detectEvery ?? 2, maxSide = cfg.maxSide ?? 1280;
    let huds = [], aligns = null, lastDetect = -Infinity, prev = null;
    return {
      step(rgba, o = {}) {
        const t = o.t ?? 0;
        const gray = new cv.Mat();
        cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY);
        const [small, k] = shrink(gray);
        let next = null, mode = "track";
        if (huds.length && prev && prev.cols === small.cols && prev.rows === small.rows && t >= lastDetect && t - lastDetect < detectEvery) {
          const shift = frameShift(prev, small, k);
          if (shift) next = trackHuds(gray, huds, shift);
        }
        if (prev) prev.delete();
        prev = small;
        if (!next) {
          next = detect(rgba, gray, maxSide);
          mode = "detect";
          lastDetect = t;
          if (next.length !== huds.length) aligns = null;
        }
        huds = next;
        const r = readAll(rgba, gray, huds, { aligns, retry: o.retry ? "one" : false, coarse: true, cells: o.cells });
        gray.delete();
        aligns = huds.length ? r.aligns : null;
        r.mode = mode;
        return r;
      },
      reset() { huds = []; aligns = null; lastDetect = -Infinity; if (prev) prev.delete(); prev = null; },
    };
  }

  return { analyze, session, detect, findQuads, fitHuds, readField, boardImage, boardCells, splitPiece, readNext, homography, apply, layout: { BOXES, FIELDS, GRID } };
});
