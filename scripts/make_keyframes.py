#!/usr/bin/env python3
"""Extract keyframes for each lecture and draw a contact sheet to check them.

    python scripts/make_keyframes.py                  # every fetched lecture
    python scripts/make_keyframes.py math-galois      # one lecture
    python scripts/make_keyframes.py --sheet-only     # redraw contact sheets

The slow part (one pass over the video) is cached in frames_raw/features.npz,
so tuning the selection logic takes seconds. ``--fresh`` ignores the cache.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Set before numpy is imported: this laptop is shared, so stay on four threads.
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "4")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from shyampatt import keyframes as kf  # noqa: E402

cv2.setNumThreads(4)
LECTURES = ROOT / "data" / "lectures"

# A frame held this long with no writing is worth one "skip me" entry.
MIN_SKIP_RUN = 20


def fmt(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def content_kind(lec: dict, f: kf.Features, kinds: np.ndarray, i: int) -> str:
    """Which kind of writing surface a keyframe shows."""
    if kinds[i] == "title":
        return "title"
    if lec["style"] == "slides":
        return "slide"
    if lec["style"] == "board":
        return "board"
    # Paper lectures cut to typed slides now and then. A camera never sees paper
    # as pure screen white (or as a flat saturated colour), a slide does. A
    # writing tablet is also a screen capture, so the catalogue says when the
    # "paper" is a tablet.
    lightness, a, b = f.colour[i]
    screen_white = lightness >= 252 and f.noise[i] < 0.9
    screen_colour = np.hypot(a - 128, b - 128) > 35 and f.noise[i] < 1.6
    if lec.get("surface") != "tablet" and (screen_white or screen_colour):
        return "slide"
    return "paper"


def skip_runs(kinds: np.ndarray, f: kf.Features) -> list[kf.Keyframe]:
    """One representative entry for each long talking-head or title stretch."""
    out = []
    blank = np.zeros(f.shape, bool)
    for label in ("talking-head",):
        idx = np.flatnonzero(kinds == label)
        for lo, hi in kf._runs([int(i) for i in idx]):
            lo, hi = int(lo), int(hi)
            if hi - lo >= MIN_SKIP_RUN:
                out.append(kf.Keyframe(i=(lo + hi) // 2, ink=blank, state=-1,
                                       kind=label, visible=[[lo, hi]]))
    return out


def process(lec: dict, fresh: bool) -> dict:
    folder = LECTURES / lec["lec_id"]
    video = folder / "video.mp4"
    if not video.exists():
        raise FileNotFoundError(f"{video} missing; run scripts/fetch.py {lec['lec_id']}")
    cfg = kf.Config.for_style(lec["style"], **lec.get("keyframe_overrides", {}))

    cache = folder / "frames_raw" / "features.npz"
    features = None
    if cache.exists() and not fresh:
        features = kf.Features.load(cache)
    if features is None:
        features = kf.analyse(video, cfg, progress=lambda m: print(m, flush=True))
        cache.parent.mkdir(exist_ok=True)
        features.save(cache)

    kinds = kf.classify(features, cfg)
    if lec["style"] == "slides" or lec.get("surface") == "tablet":
        kf.blank_insets(features)        # after classify: it needs the faces only
    # Title cards carry text worth keeping, so only talking heads are left out.
    content = kinds != "talking-head"
    stable = kf.stable_ink(features, content)
    static = kf.static_ink(features, content, cfg)
    states = kf.segment(features, stable, static, content, cfg)
    picks = kf.select(features, stable, static, states, cfg)

    images = {k.i: kf.grab_frame(video, k.i) for k in picks}
    picks = kf.dedupe(picks, images, cfg, features.shape)
    for k in picks:
        k.kind = content_kind(lec, features, kinds, k.i)

    skips = skip_runs(kinds, features)
    for k in skips:
        images.setdefault(k.i, kf.grab_frame(video, k.i))
    everything = sorted(picks + skips, key=lambda k: k.i)

    out = folder / "keyframes"
    out.mkdir(exist_ok=True)
    for old in out.glob("*.jpg"):
        old.unlink()                      # ours, from an earlier run
    records = []
    for idx, k in enumerate(everything):
        name = f"keyframes/{idx:03d}_{k.i:05d}.jpg"
        cv2.imwrite(str(folder / name), images[k.i], [cv2.IMWRITE_JPEG_QUALITY, 92])
        # t0/t1 is the stretch containing this frame; "visible" lists every
        # stretch, which matters when the lecturer goes back to earlier content.
        t0, t1 = min(k.visible, key=lambda r: max(r[0] - k.i, k.i - r[1], 0))
        records.append({
            "idx": idx, "t": k.i, "t0": t0, "t1": t1, "file": name, "kind": k.kind,
            "new_ink_fraction": round(float(k.new_fraction), 3), "visible": k.visible,
        })
    (folder / "keyframes.json").write_text(json.dumps(records, indent=1) + "\n")
    contact_sheet(folder, records, lec)

    kinds_count = {}
    for r in records:
        kinds_count[r["kind"]] = kinds_count.get(r["kind"], 0) + 1
    return {"states": len(states), "keyframes": len(records), "kinds": kinds_count,
            "seconds": features.n}


def contact_sheet(folder: Path, records: list[dict], lec: dict,
                  columns: int = 5, width: int = 384) -> None:
    """Grid of thumbnails with index, time and visible range, for eyeballing."""
    cells = []
    for r in records:
        img = cv2.imread(str(folder / r["file"]))
        height = int(img.shape[0] * width / img.shape[1])
        thumb = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
        label = np.full((22, width, 3), 255, np.uint8)
        skipped = r["kind"] in ("talking-head", "title")
        text = (f"#{r['idx']} {fmt(r['t'])} [{fmt(r['t0'])}-{fmt(r['t1'])}] {r['kind']}"
                + ("" if skipped else f" new={r['new_ink_fraction']:.2f}"))
        cv2.putText(label, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 200) if skipped else (0, 0, 0), 1, cv2.LINE_AA)
        cell = np.vstack([label, thumb])
        cells.append(cv2.copyMakeBorder(cell, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(60, 60, 60)))
    if not cells:
        return
    while len(cells) % columns:
        cells.append(np.full_like(cells[0], 255))
    rows = [np.hstack(cells[i:i + columns]) for i in range(0, len(cells), columns)]
    head = np.full((30, rows[0].shape[1], 3), 255, np.uint8)
    cv2.putText(head, f"{lec['lec_id']}  ({lec['style']})  {len(records)} keyframes", (8, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(folder / "contact.jpg"), np.vstack([head] + rows),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("lec_ids", nargs="*")
    parser.add_argument("--fresh", action="store_true", help="redo the video pass")
    parser.add_argument("--sheet-only", action="store_true")
    args = parser.parse_args()

    catalog = json.loads((LECTURES / "catalog.json").read_text())
    unknown = set(args.lec_ids) - {lec["lec_id"] for lec in catalog}
    if unknown:
        parser.error(f"unknown lecture ids: {sorted(unknown)}")

    failed = []
    for lec in catalog:
        if args.lec_ids and lec["lec_id"] not in args.lec_ids:
            continue
        print(f"== {lec['lec_id']}", flush=True)
        start = time.time()
        try:
            if args.sheet_only:
                folder = LECTURES / lec["lec_id"]
                contact_sheet(folder, json.loads((folder / "keyframes.json").read_text()), lec)
            else:
                print(f"   {process(lec, args.fresh)}  {time.time() - start:.0f}s", flush=True)
        except Exception as exc:
            failed.append(f"{lec['lec_id']}: {exc}")
            print(f"   FAILED: {exc}", flush=True)
    if failed:
        print("\n".join(["\nFailures:"] + failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
