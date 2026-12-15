"""Simulate phone photos of a TV showing a game frame, with ground truth.

The frame is shown on a TV (with bezel) in a cluttered room and photographed
by a pinhole camera at a random angle, then put through lens distortion,
exposure and white balance changes, glare, vignetting, moire from the
panel's RGB subpixels, blur, sensor noise and JPEG.

`photograph` returns the photo and a function mapping frame coordinates to
photo coordinates, so any ground-truth point can be carried across.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Shot:
    yaw: float = 0.0  # degrees
    pitch: float = 0.0
    roll: float = 0.0
    coverage: float = 0.7  # screen width as a fraction of photo width
    photo_w: int = 2400
    aspect: float = 4 / 3
    distortion: float = 0.0  # radial k1, + is barrel
    gain: float = 1.0
    gamma: float = 1.0
    wb: tuple[float, float, float] = (1.0, 1.0, 1.0)
    glare: float = 0.0  # peak added brightness
    moire: float = 0.0  # subpixel modulation depth
    blur: float = 0.0  # gaussian sigma, photo px
    motion: float = 0.0  # motion blur length, photo px
    noise: float = 0.0  # gaussian sigma
    jpeg: int = 92
    seed: int = 0

    @staticmethod
    def random(rng: np.random.Generator, hard: bool = False) -> "Shot":
        a = 35 if hard else 15
        return Shot(
            yaw=float(rng.uniform(-a, a)),
            pitch=float(rng.uniform(-0.7 * a, 0.7 * a)),
            roll=float(rng.uniform(-a / 3, a / 3)),
            coverage=float(rng.uniform(0.5, 0.95)),
            photo_w=int(rng.choice([2400, 3200, 4000])),  # phone photos are 12 MP and up
            aspect=float(rng.choice([4 / 3, 16 / 9])),
            distortion=float(rng.uniform(-0.04, 0.08)),
            gain=float(rng.uniform(0.6, 1.4)),
            gamma=float(rng.uniform(0.8, 1.25)),
            wb=tuple(float(x) for x in rng.uniform(0.85, 1.15, 3)),
            glare=float(rng.choice([0, 0, rng.uniform(30, 120)])),
            moire=float(rng.uniform(0, 0.35)),
            blur=float(rng.uniform(0, 2.5)),
            motion=float(rng.choice([0, 0, 0, rng.uniform(2, 8)])),
            noise=float(rng.uniform(1, 8)),
            jpeg=int(rng.integers(55, 96)),
            seed=int(rng.integers(1 << 30)),
        )


def _rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    y, p, r = np.radians([yaw, pitch, roll])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


def _room(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    base = rng.uniform(30, 160, 3)
    tint = rng.uniform(-60, 60, 3)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = (xx / w)[..., None] * tint[None, None, :] + base[None, None, :]
    img = grad + rng.normal(0, 6, (h, w, 3))
    for _ in range(int(rng.integers(3, 9))):  # furniture, posters, a lamp
        x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
        x1, y1 = x0 + int(rng.integers(w // 20, w // 3)), y0 + int(rng.integers(h // 20, h // 3))
        cv2.rectangle(img, (x0, y0), (x1, y1), tuple(float(v) for v in rng.uniform(0, 255, 3)), -1)
    return np.clip(img, 0, 255).astype(np.float32)


def photograph(frame: np.ndarray, shot: Shot):
    rng = np.random.default_rng(shot.seed)
    fh, fw = frame.shape[:2]
    pw, ph = shot.photo_w, int(round(shot.photo_w / shot.aspect))

    # Screen plane in frame pixels, with a bezel 4% of the width around it.
    bez = 0.04 * fw
    plane = np.array([[-bez, -bez], [fw + bez, -bez], [fw + bez, fh + bez], [-bez, fh + bez]], dtype=np.float64)

    # Pinhole camera looking at the screen centre; scale/translate afterwards.
    R = _rotation(shot.yaw, shot.pitch, shot.roll)
    f = 1.0
    pts3 = np.c_[plane - [fw / 2, fh / 2], np.zeros(4)] / fw
    cam = (R @ pts3.T).T + [0, 0, 1.6]
    proj = f * cam[:, :2] / cam[:, 2:3]
    H0 = cv2.getPerspectiveTransform(plane.astype(np.float32), proj.astype(np.float32))
    # Fit: screen (without bezel) spans `coverage` of the photo width, centred with jitter.
    scr = cv2.perspectiveTransform(np.array([[[0, 0]], [[fw, 0]], [[fw, fh]], [[0, fh]]], np.float64), H0).reshape(-1, 2)
    span = scr[:, 0].max() - scr[:, 0].min()
    s = shot.coverage * pw / span
    s = min(s, 0.95 * ph / (scr[:, 1].max() - scr[:, 1].min()))
    c = scr.mean(axis=0) * s
    jitter = rng.uniform(-0.05, 0.05, 2) * [pw, ph]
    T = np.array([[s, 0, pw / 2 - c[0] + jitter[0]], [0, s, ph / 2 - c[1] + jitter[1]], [0, 0, 1]])
    H = T @ H0  # frame px -> undistorted photo px
    Hinv = np.linalg.inv(H)

    # Lens distortion around the photo centre, radius normalised to the half-diagonal.
    cx, cy, rn = pw / 2, ph / 2, np.hypot(pw, ph) / 2
    k = shot.distortion

    def distort(pu: np.ndarray) -> np.ndarray:
        pu = np.asarray(pu, np.float64).reshape(-1, 2)
        q = (pu - [cx, cy]) / rn
        d = q.copy()
        for _ in range(20):  # solve q = d * (1 + k |d|^2)
            d = q / (1 + k * np.sum(d * d, axis=1, keepdims=True))
        return d * rn + [cx, cy]

    def to_photo(frame_pts) -> np.ndarray:
        p = cv2.perspectiveTransform(np.asarray(frame_pts, np.float64).reshape(-1, 1, 2), H).reshape(-1, 2)
        return distort(p)

    # Inverse map: photo px (distorted) -> undistorted -> frame px.
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    qx, qy = (xx - cx) / rn, (yy - cy) / rn
    fac = 1 + k * (qx * qx + qy * qy)
    ux, uy = qx * fac * rn + cx, qy * fac * rn + cy
    den = Hinv[2, 0] * ux + Hinv[2, 1] * uy + Hinv[2, 2]
    mx = ((Hinv[0, 0] * ux + Hinv[0, 1] * uy + Hinv[0, 2]) / den).astype(np.float32)
    my = ((Hinv[1, 0] * ux + Hinv[1, 1] * uy + Hinv[1, 2]) / den).astype(np.float32)

    # Pre-filter the frame like a lens would when it is shown smaller than 1:1.
    mag = s * np.linalg.norm(H0[:2, :2]) / np.sqrt(2)  # rough photo px per frame px
    src = frame.astype(np.float32)
    if mag < 1:
        src = cv2.GaussianBlur(src, (0, 0), 0.5 / mag)
    screen = cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    inside_screen = ((mx >= 0) & (mx < fw) & (my >= 0) & (my < fh)).astype(np.float32)
    inside_tv = ((mx >= -bez) & (mx < fw + bez) & (my >= -bez) & (my < fh + bez)).astype(np.float32)

    # Moire: the panel's RGB stripes (a 1080p panel showing the 720p frame),
    # point-sampled at each camera pixel, which aliases as it would on a sensor.
    if shot.moire > 0:
        panel = 1.5
        phase = 2 * np.pi * mx * panel
        rows = 0.5 + 0.5 * np.cos(2 * np.pi * my * panel)
        for ch, off in enumerate((2 / 3, 1 / 3, 0.0)):  # BGR order
            stripe = 0.5 + 0.5 * np.cos(phase - 2 * np.pi * off)
            screen[..., ch] *= 1 - shot.moire * (1 - stripe * (0.6 + 0.4 * rows))

    room = _room(ph, pw, rng)
    bezel_col = rng.uniform(8, 35)
    img = room * (1 - inside_tv[..., None]) + bezel_col * (inside_tv - inside_screen)[..., None] + screen * inside_screen[..., None]

    # Photometry.
    img = img * shot.gain * np.array(shot.wb)[None, None, :]
    if shot.glare > 0:
        gx, gy = rng.uniform(0.2, 0.8) * pw, rng.uniform(0.2, 0.8) * ph
        r = rng.uniform(0.05, 0.25) * pw
        img += shot.glare * np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * r * r))[..., None]
    vig = 1 - 0.35 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (rn * rn)
    img *= vig[..., None]
    img = 255 * (np.clip(img, 0, 255) / 255) ** shot.gamma
    if shot.blur > 0.3:
        img = cv2.GaussianBlur(img, (0, 0), shot.blur)
    if shot.motion > 1:
        L = int(round(shot.motion))
        kern = np.zeros((L, L), np.float32)
        kern[L // 2, :] = 1 / L
        M = cv2.getRotationMatrix2D((L / 2 - 0.5, L / 2 - 0.5), float(rng.uniform(0, 180)), 1)
        kern = cv2.warpAffine(kern, M, (L, L))
        img = cv2.filter2D(img, -1, kern / max(kern.sum(), 1e-6))
    img = img + rng.normal(0, shot.noise, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, shot.jpeg])
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img, to_photo, mag
