"""The Tesseract baseline on the benchmark samples, on CPU.

    python scripts/run_tesseract_baseline.py all        # or one benchmark name
    python scripts/run_tesseract_baseline.py all --force   # redo even if the output is there

A baseline that is fed badly flatters whatever it is compared with, so Tesseract is given a fair
chance: a few cheap preparations are tried on LectureVideoDB's *validation* sample, the one with the
best mean word recall there is frozen, and only that one (plus plain default Tesseract, for
reference) is run on the scored test sample. Nothing is chosen by looking at test scores.

Writes into cache/bench/<name>/:
    tesseract.json         {id: text}   the chosen settings  (retrieval: tesseract_pages.json, {page_id: text})
    tesseract_raw.json     {id: text}   default Tesseract, LectureVideoDB only
    tesseract.meta.json    settings, version, and the validation comparison
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

# One thread per Tesseract process; parallelism comes from the number of processes (--workers).
os.environ["OMP_THREAD_LIMIT"] = "1"
# pytesseract hands images over through temporary files; keep those inside the project.
_TMP = ROOT / "data" / "bench" / "raw" / "tmp"
_TMP.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = tempfile.tempdir = str(_TMP)

import numpy as np  # noqa: E402
import pytesseract  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from score_reading import format_report, score_reading  # noqa: E402
from shyampatt import bench  # noqa: E402

CACHE = ROOT / "cache" / "bench"
TIMEOUT_S = 180

# width: enlarge narrower images to this many pixels (many frames are 320-480 px wide, far below
# what Tesseract wants). invert: flip dark images so writing is dark on light. psm: Tesseract's
# page layout mode (3 = automatic, its default; 11 = scattered text anywhere on the page).
CONFIGS = {
    "raw": {"width": None, "invert": False, "psm": 3},
    "upscale": {"width": 1600, "invert": False, "psm": 3},
    "upscale_invert": {"width": 1600, "invert": True, "psm": 3},
    "upscale_invert_sparse": {"width": 1600, "invert": True, "psm": 11},
}


def prepare(path: str, config: dict) -> Image.Image:
    image = Image.open(path).convert("RGB")
    if config["width"] is None and not config["invert"]:
        return image
    image = image.convert("L")
    if config["invert"] and np.asarray(image).mean() < 128:
        image = ImageOps.invert(image)
    if config["width"] and image.width < config["width"]:
        scale = config["width"] / image.width
        image = image.resize((config["width"], round(image.height * scale)), Image.LANCZOS)
    return image


def read_one(job: tuple[str, str, dict]) -> tuple[str, str]:
    """(id, text). A crash or timeout raises: a failure must not look like a blank board."""
    item_id, path, config = job
    text = pytesseract.image_to_string(prepare(path, config), lang="eng",
                                       config=f"--psm {config['psm']}", timeout=TIMEOUT_S)
    return item_id, text.strip()


def run(items: list[tuple[str, str]], config: dict, workers: int, label: str) -> dict[str, str]:
    """items = [(id, image path)] -> {id: text}, in the order given."""
    started, out = time.time(), {}
    with ProcessPoolExecutor(workers) as pool:
        for item_id, text in pool.map(read_one, [(i, p, config) for i, p in items]):
            out[item_id] = text
    print(f"  [{label}] {len(out)} images in {time.time() - started:.0f} s", flush=True)
    return out


def write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def done(path: Path, ids: list[str], force: bool) -> bool:
    return not force and path.exists() and set(json.loads(path.read_text(encoding="utf-8"))) == set(ids)


def environment() -> dict:
    return {"tesseract": str(pytesseract.get_tesseract_version()), "lang": "eng",
            "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


# --------------------------------------------------------------------------- per benchmark

def choose_config(workers: int, force: bool) -> str:
    """Pick the settings with the best mean word recall on the validation sample."""
    meta_path = CACHE / "lecturevideodb_dev" / "tesseract.meta.json"
    if meta_path.exists() and not force:
        return json.loads(meta_path.read_text())["chosen"]
    records = list(bench.iter_reading("lecturevideodb_dev"))
    items = [(r["id"], r["image_path"]) for r in records]
    table = {}
    for name, config in CONFIGS.items():
        predictions = run(items, config, workers, f"validation, {name}")
        overall = score_reading(records, predictions)["overall"]
        table[name] = {"recall_mean": round(overall["recall_mean"]["value"], 4),
                       "precision_mean": round(overall["precision_mean"]["value"], 4),
                       "n": overall["n_images"]}
        write(CACHE / "lecturevideodb_dev" / f"tesseract_{name}.json", predictions)
    chosen = max(table, key=lambda k: (table[k]["recall_mean"], table[k]["precision_mean"]))
    write(meta_path, {"chosen": chosen, "validation": table, "configs": CONFIGS, **environment()})
    return chosen


def lecturevideodb(workers: int, force: bool) -> None:
    print("LectureVideoDB")
    chosen = choose_config(workers, force)
    meta = json.loads((CACHE / "lecturevideodb_dev" / "tesseract.meta.json").read_text())
    for name, row in meta["validation"].items():
        print(f"  validation N={row['n']}  {name:<22} recall {row['recall_mean']:.3f}  "
              f"precision {row['precision_mean']:.3f}{'   <- chosen' if name == chosen else ''}")
    records = list(bench.iter_reading("lecturevideodb"))
    items = [(r["id"], r["image_path"]) for r in records]
    for filename, name in (("tesseract.json", chosen), ("tesseract_raw.json", "raw")):
        path = CACHE / "lecturevideodb" / filename
        if not done(path, [i for i, _ in items], force):
            write(path, run(items, CONFIGS[name], workers, f"test, {name}"))
        print(f"\n  {path.relative_to(ROOT)}  (settings: {name})")
        print(format_report(score_reading(records, json.loads(path.read_text(encoding="utf-8")))))
    write(CACHE / "lecturevideodb" / "tesseract.meta.json",
          {"tesseract.json": chosen, "tesseract_raw.json": "raw", "configs": CONFIGS, **environment()})


def accessmath(workers: int, force: bool) -> None:
    print("AccessMath")
    chosen = choose_config(workers, force)
    records = list(bench.iter_reading("accessmath"))
    path = CACHE / "accessmath" / "tesseract.json"
    if not done(path, [r["id"] for r in records], force):
        write(path, run([(r["id"], r["image_path"]) for r in records], CONFIGS[chosen], workers, chosen))
        write(path.with_name("tesseract.meta.json"), {"settings": chosen, "configs": CONFIGS, **environment()})
    print(f"  {path.relative_to(ROOT)}: {len(records)} keyframes read; NOT scored (no ground truth)")


def vidore_v3_pharma(workers: int, force: bool) -> None:
    print("ViDoRe v3 pharmaceuticals")
    pages = list(bench.iter_corpus("vidore_v3_pharma"))
    path = CACHE / "vidore_v3_pharma" / "tesseract_pages.json"
    if not done(path, [p["page_id"] for p in pages], force):
        # Pages are sharp 2000 px renderings, so default Tesseract is the natural choice.
        write(path, run([(p["page_id"], p["image_path"]) for p in pages], CONFIGS["raw"], workers, "pages, raw"))
        write(path.with_name("tesseract.meta.json"), {"settings": "raw", "configs": CONFIGS, **environment()})
    texts = json.loads(path.read_text(encoding="utf-8"))
    print(f"  {path.relative_to(ROOT)}: {len(texts)} pages, {sum(not t for t in texts.values())} with no text")


RUNNERS = {"lecturevideodb": lecturevideodb, "accessmath": accessmath, "vidore_v3_pharma": vidore_v3_pharma}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bench", choices=[*RUNNERS, "all"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true", help="redo work whose output already exists")
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error("--workers must be 1 to 4")
    for name in RUNNERS if args.bench == "all" else [args.bench]:
        RUNNERS[name](args.workers, args.force)


if __name__ == "__main__":
    main()
