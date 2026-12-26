"""Level a tilted page and enlarge a small frame before it is read.

Old lecture recordings put a sheet of paper under a camera at whatever angle the lecturer wrote at,
and many are 600 x 480. Code decides the geometry here (how far to turn, how much to enlarge); the
model only reads the result. Whether this helps is measured, not assumed: see the evaluation's
"as recorded" versus "levelled and enlarged" rows.
"""
from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image


def _ink(im: Image.Image, width: int = 360) -> np.ndarray:
    """A small 0/1 picture of the pen strokes: pixels clearly darker than the paper around them."""
    g = np.asarray(im.convert("L"))
    scale = width / g.shape[1]
    g = cv2.resize(g, (width, max(1, int(g.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    # Local threshold, so a shadow or a hand does not count as one big stroke.
    mask = cv2.adaptiveThreshold(g, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 21, 12)
    return mask.astype(np.float32)


def tilt(im: Image.Image, limit: int = 40) -> tuple[float, float]:
    """How many degrees to turn the picture (counter-clockwise positive) so that lines of writing run level.

    Lines of writing leave rows of ink with gaps between them. Turn the ink picture through each
    angle and keep the one where the row totals are most uneven (the classic projection profile).
    Returns (angle, sharpness); sharpness near 1 means no angle stood out and the answer is a guess.
    """
    mask = _ink(im)
    h, w = mask.shape
    centre = (w / 2, h / 2)
    scores = {}
    for a in range(-limit, limit + 1):
        m = cv2.warpAffine(mask, cv2.getRotationMatrix2D(centre, a, 1.0), (w, h))
        rows = m.sum(axis=1)
        scores[a] = float(((rows[1:] - rows[:-1]) ** 2).sum())
    best = max(scores, key=scores.get)
    typical = float(np.median(list(scores.values()))) or 1.0
    return float(best), scores[best] / typical


def turned(im: Image.Image, angle: float) -> Image.Image:
    """The picture turned by `angle` degrees, corners filled with the paper's own colour."""
    if not angle:
        return im
    rgb = im.convert("RGB")
    paper = tuple(int(v) for v in np.median(np.asarray(rgb).reshape(-1, 3), axis=0))
    return rgb.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=paper)


def enlarged(im: Image.Image, factor: int = 2) -> Image.Image:
    """The picture `factor` times larger. No new detail; it gives the model more tiles over the same writing."""
    return im.resize((im.width * factor, im.height * factor), Image.LANCZOS)


# When to act. Chosen on development lectures: true slants there were 10 to 32 degrees with a sharpness
# of 4 or more, and every false alarm on a chalk board had a sharpness below 4.
MIN_TILT, MIN_SHARPNESS, SMALL_WIDTH = 10, 4.0, 1000


def prepare(im: Image.Image) -> tuple[bytes | None, dict]:
    """The picture to send to the reader instead of `im`, as JPEG bytes, and what was done to it.

    Returns (None, info) when the frame is already level and large enough and should be sent as it is.
    """
    angle, sharp = tilt(im)
    turn = angle if abs(angle) >= MIN_TILT and sharp >= MIN_SHARPNESS else 0.0
    factor = 2 if im.width < SMALL_WIDTH else 1
    info = {"angle": turn, "factor": factor, "sharpness": round(sharp, 2)}
    if not turn and factor == 1:
        return None, info
    out = turned(im, turn)
    if factor > 1:
        out = enlarged(out, factor)
    buf = io.BytesIO()
    out.convert("RGB").save(buf, "JPEG", quality=92)
    return buf.getvalue(), info
