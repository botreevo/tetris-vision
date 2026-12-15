/* Runs the detector off the main thread. Messages in:
 *   {id, bitmap (ImageBitmap) | buffer (RGBA) + width + height, t, retry, still}
 *       still: a photo, analysed from scratch; otherwise a frame of a stream,
 *       tracked from the previous one (see TetrisVision.session).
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
  const t0 = performance.now();
  const img = cv.matFromImageData(pixels(msg));
  let result, error;
  try {
    result = msg.still
      ? tv.analyze(img, { maxSide: DETECT_MAX })
      : session.step(img, { t: msg.t, retry: msg.retry });
  } catch (e) {
    error = String(e && e.message ? e.message : e);
  }
  img.delete();
  postMessage({ id: msg.id, t: msg.t, result, error, ms: Math.round(performance.now() - t0) });
}

function start(mod) {
  self.cv = mod;
  tv = TetrisVision(mod);
  session = tv.session({ maxSide: DETECT_MAX });
  postMessage({ type: "ready" });
  pending.splice(0).forEach(handle);
}

if (cv instanceof Promise) cv.then(start);
else if (cv.Mat) start(cv);
else cv.onRuntimeInitialized = () => start(cv);

onmessage = (e) => (tv ? handle(e.data) : pending.push(e.data));
