/* Runs the detector off the main thread. Messages in:
 *   {id, bitmap (ImageBitmap) | buffer (RGBA) + width + height, t, retry, still,
 *    offset, size}
 *       still: a photo, analysed from scratch; otherwise a frame of a stream,
 *       tracked from the previous one (see TetrisVision.session). A frame may
 *       be a crop: offset is its top-left in the full frame of size `size`.
 *   {id, bitmap, detect: true}  just find the HUDs (for the second worker)
 *   {adopt: huds}  HUDs the second worker found, for the session
 *   {reset: true}  forget the stream (new camera or file)
 * Out: {type: "ready"} once OpenCV has loaded, then {id, result, ms, t} per frame.
 */
importScripts("vendor/opencv.js", "vision.js");

const DETECT_MAX = 1280; // boxes are found at this size
let tv = null, session = null, canvas = null, cctx = null;
const pending = [];

function pixels(msg) {
  if (!msg.bitmap) return { data: new Uint8ClampedArray(msg.buffer), width: msg.width, height: msg.height };
  const b = msg.bitmap;
  if (!canvas || canvas.width !== b.width || canvas.height !== b.height) {
    canvas = new OffscreenCanvas(b.width, b.height);
    cctx = canvas.getContext("2d", { willReadFrequently: true });
  }
  cctx.drawImage(b, 0, 0);
  b.close();
  return cctx.getImageData(0, 0, canvas.width, canvas.height);
}

function handle(msg) {
  if (msg.reset) { session.reset(); return; }
  if (msg.adopt) { session.adopt(msg.adopt); return; }
  const t0 = performance.now();
  const img = cv.matFromImageData(pixels(msg));
  let result, error;
  try {
    result = msg.detect
      ? tv.detectFrame(img, DETECT_MAX)
      : msg.still
      ? tv.analyze(img, { maxSide: DETECT_MAX })
      : session.step(img, { t: msg.t, retry: msg.retry, offset: msg.offset, size: msg.size });
  } catch (e) {
    error = String(e && e.message ? e.message : e);
  }
  img.delete();
  // sent and capture are the page's timings, echoed for its ?debug readout.
  postMessage({ id: msg.id, t: msg.t, result, error, ms: Math.round(performance.now() - t0), sent: msg.sent, capture: msg.capture });
}

function start(mod) {
  self.cv = mod;
  tv = TetrisVision(mod);
  // The page runs the periodic whole-frame detect in a second worker and
  // hands this one the results (adopt); this one detects only when it has
  // no boards or loses one.
  session = tv.session({ maxSide: DETECT_MAX, detectEvery: Infinity });
  postMessage({ type: "ready" });
  pending.splice(0).forEach(handle);
}

if (cv instanceof Promise) cv.then(start);
else if (cv.Mat) start(cv);
else cv.onRuntimeInitialized = () => start(cv);

onmessage = (e) => (tv ? handle(e.data) : pending.push(e.data));
