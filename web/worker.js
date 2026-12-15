/* Runs the detector off the main thread. Messages:
 *   in:  {id, width, height, buffer (RGBA), opts}
 *   out: {type: "ready"} once OpenCV has loaded, then {id, result, ms} per frame
 */
importScripts("vendor/opencv.js", "vision.js");

let tv = null;
const pending = [];

function handle(msg) {
  const { id, width, height, buffer, opts } = msg;
  const t0 = performance.now();
  const img = cv.matFromImageData({ data: new Uint8ClampedArray(buffer), width, height });
  let result, error;
  try {
    result = tv.analyze(img, opts);
  } catch (e) {
    error = String(e && e.message ? e.message : e);
  }
  img.delete();
  postMessage({ id, result, error, ms: Math.round(performance.now() - t0) });
}

function start(mod) {
  self.cv = mod;
  tv = TetrisVision(mod);
  postMessage({ type: "ready" });
  pending.splice(0).forEach(handle);
}

if (cv instanceof Promise) cv.then(start);
else if (cv.Mat) start(cv);
else cv.onRuntimeInitialized = () => start(cv);

onmessage = (e) => (tv ? handle(e.data) : pending.push(e.data));
