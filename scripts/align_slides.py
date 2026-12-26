#!/usr/bin/env python3
"""Ground truth for slide lectures: which PDF page was on screen when.

No model is involved. NPTEL's slide PDF gives the typed text of each page; we
only have to find, by image matching, which page each frame shows.

1. Screen capture keeps the slide in the same place all lecture, so one
   page-to-frame transform is estimated from ORB matches on many keyframes.
2. Every page is warped into frame coordinates and compared with the frame by
   "ink" overlap. Overlap in both directions tells apart incremental builds,
   which feature matching alone cannot.
3. Ink overlap only shortlists pages: dense text overlaps by chance, and a
   published deck is sometimes a later revision of the one in the video. So a
   page is accepted only if the grey levels of nearly every small tile holding
   writing correlate with it. Re-worded or re-wrapped slides fail and are
   reported as matching no page, instead of being given the wrong text.
4. Each keyframe and each sampled second is assigned to its best page.

    python scripts/align_slides.py                      # all slide lectures
    python scripts/align_slides.py cs-software-engg
    python scripts/align_slides.py --spot-check 10      # side-by-side sheet to eyeball

Writes data/lectures/<id>/slide_truth.json and slide_align.json (per keyframe).
Run make_keyframes.py first (it leaves the per-second features this reads).
"""

from __future__ import annotations

import argparse
import html
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "4")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from shyampatt import keyframes as kf  # noqa: E402

cv2.setNumThreads(4)
LECTURES = ROOT / "data" / "lectures"

MIN_AGREE = 0.85       # share of the frame's writing that must correlate with the page
MIN_PRECISION = 0.55   # ...after a cheap ink-overlap shortlist
TILE = 16              # pixels in the 640-wide working image, about a short word


def render_pages(pdf: Path, width: int, workdir: Path) -> list[np.ndarray]:
    subprocess.run(["pdftoppm", "-png", "-scale-to-x", str(width), "-scale-to-y", "-1",
                    str(pdf), str(workdir / "p")], check=True)
    return [cv2.imread(str(p)) for p in sorted(workdir.glob("p-*.png"))]


def page_texts(pdf: Path, pages: int) -> list[str]:
    out = subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", str(pdf), "-"],
                         check=True, capture_output=True, text=True).stdout.split("\f")
    texts = []
    for raw in out[:pages]:
        lines = [line.rstrip() for line in raw.splitlines()]
        texts.append("\n".join(line for line in lines if line.strip()))
    return texts + [""] * (pages - len(texts))


def page_words(pdf: Path) -> list[tuple[float, list[tuple]]]:
    """Per page: (page width in points, [(x0, y0, x1, y1, word), ...])."""
    out = subprocess.run(["pdftotext", "-bbox", "-enc", "UTF-8", str(pdf), "-"],
                         check=True, capture_output=True, text=True, errors="replace").stdout
    pages = []
    for block in out.split("<page ")[1:]:
        width = float(re.match(r'width="([\d.]+)"', block).group(1))
        words = [(*map(float, m.groups()[:4]), html.unescape(m.group(5))) for m in re.finditer(
            r'<word xMin="([-\d.]+)" yMin="([-\d.]+)" xMax="([-\d.]+)" yMax="([-\d.]+)">(.*?)</word>',
            block)]
        pages.append((width, words))
    return pages


def visible_text(words, T: np.ndarray, page_ink: np.ndarray, frame_ink: np.ndarray,
                 hidden: np.ndarray) -> str:
    """The words of a page that can actually be seen in a frame.

    Animated builds are a single PDF page, so the page text alone would claim
    bullets that had not appeared yet. A word counts if most of its ink on the
    page is also ink in the frame and the inset window does not cover it.
    ``T`` takes PDF points to working frame pixels.
    """
    h, w = page_ink.shape
    seen = dil(frame_ink)
    lines: list[list] = []
    for x0, y0, x1, y1, word in words:
        left, top = T @ (x0, y0, 1)
        right, bottom = T @ (x1, y1, 1)
        box = (slice(max(0, int(top)), min(h, int(bottom) + 1)),
               slice(max(0, int(left)), min(w, int(right) + 1)))
        total = int(page_ink[box].sum())
        if total < 3 or hidden[box].mean() > 0.5 or (page_ink[box] & seen[box]).sum() < 0.6 * total:
            continue
        if lines and abs(lines[-1][0] - y0) < 0.5 * (y1 - y0):
            lines[-1][1].append(word)
        else:
            lines.append([y0, [word]])
    return "\n".join(" ".join(found) for _, found in lines)


def estimate_transform(frames: list[np.ndarray], pages: list[np.ndarray]) -> tuple[np.ndarray, int]:
    """One 2x3 matrix taking page-render pixels to video-frame pixels.

    Each keyframe votes with the transform of its best-matching page; the median
    over the confident votes is robust to the frames that match nothing.
    """
    orb = cv2.ORB_create(nfeatures=1500, fastThreshold=10)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    feats = [orb.detectAndCompute(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY), None) for p in pages]
    votes = []
    for frame in frames:
        kf_pts, kf_des = orb.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
        if kf_des is None or len(kf_pts) < 20:
            continue
        best = (0, None)
        for pts, des in feats:
            if des is None or len(pts) < 20:
                continue
            good = [m[0] for m in matcher.knnMatch(des, kf_des, k=2)
                    if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
            if len(good) <= max(12, best[0]):
                continue
            src = np.float32([pts[m.queryIdx].pt for m in good])
            dst = np.float32([kf_pts[m.trainIdx].pt for m in good])
            A, inliers = cv2.estimateAffine2D(src, dst, ransacReprojThreshold=2.0)
            if A is None or inliers.sum() <= best[0]:
                continue
            # A screen capture cannot rotate or shear the slide.
            if abs(A[0, 1]) > 0.02 or abs(A[1, 0]) > 0.02 or min(A[0, 0], A[1, 1]) < 0.4:
                continue
            best = (int(inliers.sum()), A)
        if best[0] >= 25:
            votes.append(best)
    if len(votes) < 3:
        raise RuntimeError(f"only {len(votes)} keyframes matched any page: wrong PDF?")
    votes.sort(key=lambda v: -v[0])
    top = np.array([A for _, A in votes[: max(3, len(votes) * 2 // 3)]])
    A = np.median(top, axis=0)
    A[0, 1] = A[1, 0] = 0.0
    return A, len(votes)


def inset_mask(features: kf.Features) -> np.ndarray:
    """True over a picture-in-picture lecturer window, found from where the small face sits."""
    h, w = features.shape
    face = features.face
    small = (face[:, 0] > 0.03) & (face[:, 0] < 0.19)
    mask = np.zeros((h, w), bool)
    if small.mean() < 0.35:
        return mask
    size, x, y = np.median(face[small], axis=0)
    half = 2.0 * size * h
    mask[max(0, int(y * h - 1.6 * size * h)):, max(0, int(x * w - half)):int(x * w + half)] = True
    return mask


def dil(mask: np.ndarray) -> np.ndarray:
    return cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)


class PageIndex:
    """All pages as packed ink bitmaps in frame coordinates, for fast scoring."""

    def __init__(self, inks: list[np.ndarray], keep: np.ndarray):
        self.keep = keep
        self.page_inks = inks
        self.ink = np.array([np.packbits(i & keep) for i in inks])
        self.near = np.array([np.packbits(dil(i & keep)) for i in inks])
        self.size = np.bitwise_count(self.ink).sum(axis=1).astype(float)

    def score(self, frame_ink: np.ndarray, pages: np.ndarray | None = None):
        """(f, precision, recall) against every page (or the listed ones).

        F with beta 0.5: what is on screen must be on the page (precision);
        a page may hold more than is shown yet (builds), so recall counts less.
        """
        rows = slice(None) if pages is None else pages
        ink = frame_ink & self.keep
        total = max(1, int(ink.sum()))
        precision = np.bitwise_count(self.near[rows] & np.packbits(ink)).sum(axis=1) / total
        recall = (np.bitwise_count(self.ink[rows] & np.packbits(dil(ink))).sum(axis=1)
                  / np.maximum(1, self.size[rows]))
        f = 1.25 * precision * recall / np.maximum(1e-9, 0.25 * precision + recall)
        return f, precision, recall


def _tiles(a: np.ndarray) -> np.ndarray:
    """(rows, cols, TILE*TILE) view of an image, padded to whole tiles."""
    h, w = a.shape
    rows, cols = -(-h // TILE), -(-w // TILE)
    padded = np.zeros((rows * TILE, cols * TILE), np.float32)
    padded[:h, :w] = a
    return padded.reshape(rows, TILE, cols, TILE).swapaxes(1, 2).reshape(rows, cols, -1)


def agreement(frame_gray: np.ndarray, page_gray: np.ndarray, ink: np.ndarray,
              page_ink: np.ndarray) -> float:
    """Share of the frame's ink lying in tiles that look like the same tile of the page.

    Lecturers draw on slides, and that ink is on no page. So a frame also passes
    if the places where *both* have writing agree almost perfectly and they make
    up most of the frame. Re-worded text fails this too: it puts different
    letters in the same places.
    """
    weight = _tiles(ink).sum(axis=2)
    weight[weight < 10] = 0                    # specks say nothing about identity
    if not weight.any():
        return 0.0
    inked = weight > 0                         # only these tiles need comparing
    a = _tiles(frame_gray)[inked]
    a = a - a.mean(axis=1, keepdims=True)
    norm_a = np.sqrt((a * a).sum(axis=1))
    score = np.zeros(len(a), np.float32)
    # A deck's PDF export can set a line a couple of pixels off the on-screen one.
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            b = _tiles(np.roll(page_gray, (dy, dx), axis=(0, 1)))[inked]
            b = b - b.mean(axis=1, keepdims=True)
            denom = norm_a * np.sqrt((b * b).sum(axis=1))
            np.maximum(score, (a * b).sum(axis=1) / np.maximum(denom, 1e-6), out=score)
    best = np.zeros(weight.shape, np.float32)
    best[inked] = score
    strict = float(weight[best >= 0.6].sum() / weight.sum())
    shared = np.where(_tiles(page_ink).sum(axis=2) >= 10, weight, 0)
    if shared.sum() >= 0.65 * weight.sum():
        overlap = float(shared[best >= 0.6].sum() / shared.sum())
        if overlap >= 0.95:
            return max(strict, overlap * float(shared.sum() / weight.sum()), MIN_AGREE)
    return strict


def best_page(index: "PageIndex", page_grays: list[np.ndarray], gray: np.ndarray,
              ink: np.ndarray, pages: np.ndarray, shortlist: int):
    """(page index, agreement, f, precision, recall, runner-up agreement)."""
    f, precision, recall = index.score(ink, pages)
    top = np.argsort(-f)[:shortlist]
    agree = [agreement(gray, page_grays[pages[j]], ink & index.keep,
                       index.page_inks[pages[j]] & index.keep) for j in top]
    # Among pages that verify about equally well (incremental builds all contain
    # a partial frame), the one with the best two-way ink overlap is the build shown.
    good = [n for n, a in enumerate(agree) if a >= max(agree) - 0.03]
    n = max(good, key=lambda n: f[top[n]])
    j = top[n]
    rival = next((agree[m] for m, i in enumerate(top) if m != n and np.bitwise_count(
        index.ink[pages[i]] ^ index.ink[pages[j]]).sum() > 0.05 * index.size[pages[j]]), 0.0)
    return int(pages[j]), agree[n], float(f[j]), float(precision[j]), float(recall[j]), rival


def remove_watermark(page_grays: list[np.ndarray]) -> list[np.ndarray]:
    """Subtract the faint mark that published decks print across every page.

    The video does not have it, so it would spoil matching under it. The median
    of many pages is what all pages share; only its faint part is removed, so
    logos and header bars (which are in the video too) stay.
    """
    step = max(1, len(page_grays) // 41)
    shared = np.median(np.stack(page_grays[::step]), axis=0).astype(np.int16)
    mark = shared - int(np.median(shared))
    mark[np.abs(mark) > 110] = 0
    return [np.clip(g.astype(np.int16) - mark, 0, 255).astype(np.uint8) for g in page_grays]


def warp_pages(pages: list[np.ndarray], T: np.ndarray, w: int, h: int, cfg: kf.Config):
    """Every page as (grey, ink) in the working frame coordinates."""
    # Areas outside the page are filled by repeating its edge, so that warping
    # does not draw a fake edge there.
    grays = remove_watermark([
        cv2.cvtColor(cv2.warpAffine(page, T, (w, h), flags=cv2.INTER_AREA,
                                    borderMode=cv2.BORDER_REPLICATE), cv2.COLOR_BGR2GRAY)
        for page in pages])
    return grays, [kf.ink_mask(g, cfg.ink_threshold, cfg.polarity) for g in grays]


def refine_transform(T: np.ndarray, frame_grays, frame_inks, page_grays, index: "PageIndex") -> np.ndarray:
    """Sub-pixel correction of the page-to-frame transform.

    The feature-match estimate can be 1% off in scale, which is several pixels
    at the bottom of a slide: enough to make identical text look different. The
    most confident frame/page pairs are registered on their grey levels (ECC)
    and the median correction applied.
    """
    pairs = []
    for gray, ink in zip(frame_grays, frame_inks):
        f = index.score(ink)[0]
        if f.max() >= 0.75:
            pairs.append((float(f.max()), gray, ink, page_grays[int(f.argmax())]))
    pairs.sort(key=lambda pair: -pair[0])
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-6)
    found = []
    for _, gray, ink, page in pairs[:8]:
        warp = np.eye(2, 3, dtype=np.float32)          # frame coords -> page coords
        mask = dil(ink & index.keep).astype(np.uint8)
        try:
            _, warp = cv2.findTransformECC(gray, page, warp, cv2.MOTION_AFFINE, criteria, mask, 1)
        except cv2.error:
            continue
        if np.abs(warp[:, :2] - np.eye(2)).max() < 0.03 and np.abs(warp[:, 2]).max() < 8:
            found.append(warp)
    if not found:
        return T
    warp = np.median(np.array(found), axis=0)
    warp[0, 1] = warp[1, 0] = 0.0
    inverse = cv2.invertAffineTransform(warp)
    return (np.vstack([inverse, [0, 0, 1]]) @ np.vstack([T, [0, 0, 1]]))[:2]


def intervals(seconds: list[int]) -> list[list[int]]:
    return [[int(a), int(b)] for a, b in kf._runs(seconds)]


def align(lec: dict, spot: int) -> None:
    folder = LECTURES / lec["lec_id"]
    pdf, cache = folder / "slides.pdf", folder / "frames_raw" / "features.npz"
    if not pdf.exists():
        raise FileNotFoundError("no slides.pdf")
    features = kf.Features.load(cache) if cache.exists() else None
    if features is None:
        raise FileNotFoundError("no current features.npz; run make_keyframes.py first")
    records = [r for r in json.loads((folder / "keyframes.json").read_text())
               if r["kind"] != "talking-head"]
    frames = [cv2.imread(str(folder / r["file"])) for r in records]
    height, width = frames[0].shape[:2]
    h, w = features.shape

    with tempfile.TemporaryDirectory(dir=folder / "frames_raw") as tmp:
        pages = render_pages(pdf, width, Path(tmp))
    texts = page_texts(pdf, len(pages))
    A, voters = estimate_transform(frames, pages)

    cfg = kf.Config.for_style("slides")
    to_work = np.diag([w / width, h / height, 1.0])[:2] @ np.vstack([A, [0, 0, 1]])
    page_grays, page_inks = warp_pages(pages, to_work, w, h, cfg)

    def work_gray(image):
        return cv2.cvtColor(cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    frame_grays = [work_gray(f) for f in frames]
    frame_inks = [kf.ink_mask(g, cfg.ink_threshold, cfg.polarity) for g in frame_grays]

    # Ignore furniture that is on nearly every page (header and footer bars) and
    # the lecturer's inset window: neither says which page this is.
    inset = inset_mask(features)
    keep = ~dil(np.mean(page_inks, axis=0) > 0.5) & ~inset
    to_work = refine_transform(to_work, frame_grays, frame_inks, page_grays, PageIndex(page_inks, keep))
    page_grays, page_inks = warp_pages(pages, to_work, w, h, cfg)
    keep = ~dil(np.mean(page_inks, axis=0) > 0.5) & ~inset
    index = PageIndex(page_inks, keep)

    # Second pass: overlays that exist only in the video (toolbar, logo) show up
    # as ink common to frames matched to *different* pages.
    first = {}
    for ink in frame_inks:
        f, p, _ = index.score(ink)
        best = int(f.argmax())
        if f[best] >= 0.6:
            first.setdefault(best, ink)
    if len(first) >= 6:
        keep &= ~dil(np.mean(list(first.values()), axis=0) > 0.7)
        index = PageIndex(page_inks, keep)

    everything = np.arange(len(pages))
    words = page_words(pdf)
    matches = []
    for record, gray, ink in zip(records, frame_grays, frame_inks):
        page, agree, f, precision, recall, rival = best_page(
            index, page_grays, gray, ink, everything, shortlist=12)
        ok = agree >= MIN_AGREE and precision >= MIN_PRECISION and (ink & keep).sum() > 60
        matches.append({"keyframe_idx": record["idx"], "t": record["t"], "file": record["file"],
                        "slide_page": page + 1 if ok else None,
                        "closest_page": page + 1, "score": round(agree, 3),
                        "ink_f": round(f, 3), "precision": round(precision, 3),
                        "recall": round(recall, 3), "margin": round(agree - rival, 3)})
        if ok:
            scale = width / words[page][0]             # PDF points -> render pixels
            points_to_work = to_work @ np.diag([scale, scale, 1.0])
            matches[-1]["visible_text"] = visible_text(
                words[page][1], points_to_work, page_inks[page], ink, inset)

    # Time ranges come from every sampled second, restricted to pages that the
    # keyframes established (and their neighbours, for brief build steps).
    anchored = {m["slide_page"] - 1 for m in matches if m["slide_page"]}
    candidates = np.array(sorted({p + d for p in anchored for d in (-2, -1, 0, 1, 2)
                                  if 0 <= p + d < len(pages)}))
    kinds = kf.classify(features, cfg)
    on_screen: dict[int, list[int]] = {}
    scores: dict[int, list[float]] = {}
    unmatched: list[int] = []
    content = 0
    previous, verdict = None, None
    for t, bgr in enumerate(kf.iter_frames(folder / "video.mp4", w)):
        if t >= features.n or kinds[t] == "talking-head" or not len(candidates):
            continue
        content += 1
        ink = features.mask(features.ink[t])
        if (ink & keep).sum() <= 60:
            continue
        # Most seconds look like the one before; reuse that answer.
        if previous is None or ((ink ^ previous) & keep).sum() > 0.02 * (ink & keep).sum():
            page, agree, _, precision, _, _ = best_page(
                index, page_grays, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), ink, candidates, shortlist=4)
            verdict = (page, agree) if agree >= MIN_AGREE and precision >= MIN_PRECISION else None
            previous = ink
        if verdict:
            on_screen.setdefault(verdict[0], []).append(t)
            scores.setdefault(verdict[0], []).append(verdict[1])
        else:
            unmatched.append(t)

    truth = []
    for page in sorted(set(on_screen) | anchored):
        mine = [m for m in matches if m["slide_page"] == page + 1]
        seconds = on_screen.get(page, [])
        if not mine and len(seconds) < 5:      # a one-off flicker, not a showing
            continue
        truth.append({
            "slide_page": page + 1,
            "text": texts[page],
            "shown": intervals(seconds),
            "keyframe_idx": [m["keyframe_idx"] for m in mine],
            # For builds: only the words that were on screen at each keyframe.
            "keyframe_text": {str(m["keyframe_idx"]): m["visible_text"] for m in mine},
            # With no keyframe of its own, a page rests on per-second matching only.
            "match_score": max((m["score"] for m in mine),
                               default=round(float(np.median(scores.get(page, [0.0]))), 3)),
        })
    (folder / "slide_truth.json").write_text(json.dumps(truth, indent=1, ensure_ascii=False) + "\n")
    summary = {"pages_in_pdf": len(pages), "transform_votes": voters,
               "transform": np.round(np.diag([width / w, height / h, 1.0])[:2]
                                     @ np.vstack([to_work, [0, 0, 1]]), 4).tolist(),
               "content_seconds": content, "seconds_matching_no_page": len(unmatched),
               "no_page_intervals": [r for r in intervals(unmatched) if r[1] - r[0] >= 10],
               "keyframes": len(matches),
               "keyframes_matched": sum(1 for m in matches if m["slide_page"]),
               "pages_matched": len(truth)}
    (folder / "slide_align.json").write_text(
        json.dumps({"summary": summary, "keyframes": matches}, indent=1) + "\n")
    print("   " + json.dumps({k: v for k, v in summary.items() if k != "transform"}))

    if spot:
        spot_check(folder, matches, pages, spot)


def spot_check(folder: Path, matches: list[dict], pages: list[np.ndarray], n: int) -> None:
    """Frame | matched page, for a random (seeded) sample of matched keyframes."""
    matched = [m for m in matches if m["slide_page"]]
    rows = []
    for m in sorted(random.Random(7).sample(matched, min(n, len(matched))), key=lambda m: m["t"]):
        frame = cv2.imread(str(folder / m["file"]))
        height = int(frame.shape[0] * 640 / frame.shape[1])
        left = cv2.resize(frame, (640, height), interpolation=cv2.INTER_AREA)
        right = cv2.resize(pages[m["slide_page"] - 1], (640, height), interpolation=cv2.INTER_AREA)
        bar = np.full((24, 1288, 3), 255, np.uint8)
        cv2.putText(bar, f"keyframe #{m['keyframe_idx']} t={m['t']}s  ->  PDF page {m['slide_page']}"
                    f"  agreement={m['score']} margin={m['margin']}", (6, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        rows.append(np.vstack([bar, np.hstack([left, np.full((height, 8, 3), (0, 0, 255), np.uint8), right])]))
    if rows:
        cv2.imwrite(str(folder / "align_check.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("lec_ids", nargs="*")
    parser.add_argument("--spot-check", type=int, default=0, metavar="N",
                        help="also write align_check.jpg with N random pairs per lecture")
    args = parser.parse_args()
    catalog = json.loads((LECTURES / "catalog.json").read_text())
    failed = []
    for lec in catalog:
        if lec["style"] != "slides" or (args.lec_ids and lec["lec_id"] not in args.lec_ids):
            continue
        print(f"== {lec['lec_id']}", flush=True)
        try:
            align(lec, args.spot_check)
        except Exception as exc:
            failed.append(f"{lec['lec_id']}: {exc}")
            print(f"   FAILED: {exc}", flush=True)
    if failed:
        print("\n".join(["\nFailures:"] + failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
