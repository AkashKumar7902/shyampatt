"""Tesseract over the word-spotting corpus, with the settings already frozen on validation.

    nice -n 10 python scripts/run_lvdb_retrieval_tesseract.py --workers 3

Writes cache/bench/lecturevideodb_retrieval/tesseract.json ({frame id: text}). The 300 frames of the
reading sample were already read with the same settings, so their text is copied from
cache/bench/lecturevideodb/tesseract.json; the rest are read here, saved every 60 frames, and an
interrupted run carries on where it stopped. That older file is not touched.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval"), str(ROOT / "scripts")]

# Importing this also sets one thread per Tesseract process and keeps temporary files in the project.
from run_tesseract_baseline import CACHE, CONFIGS, environment, run, write  # noqa: E402
from shyampatt import bench  # noqa: E402

OUT = CACHE / "lecturevideodb_retrieval" / "tesseract.json"
CHUNK = 60


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=3, help="one Tesseract thread each")
    args = parser.parse_args()
    if not 1 <= args.workers <= 3:
        parser.error("--workers must be 1 to 3")

    def load(path: Path) -> dict:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    chosen = load(CACHE / "lecturevideodb_dev" / "tesseract.meta.json")["chosen"]
    earlier_meta = load(CACHE / "lecturevideodb" / "tesseract.meta.json")
    version = environment()["tesseract"]
    if earlier_meta.get("tesseract.json") != chosen or earlier_meta.get("tesseract") != version:
        raise SystemExit(f"the cached reading baseline was made with other settings or another Tesseract "
                         f"than {chosen} / {version}; rerun scripts/run_tesseract_baseline.py lecturevideodb")

    records = list(bench.iter_lvdb_corpus())
    wanted = {r["id"] for r in records}
    have = {i: t for i, t in load(CACHE / "lecturevideodb" / "tesseract.json").items() if i in wanted}
    copied = len(have)
    have.update({i: t for i, t in load(OUT).items() if i in wanted})
    todo = [(r["id"], r["image_path"]) for r in records if r["id"] not in have]
    print(f"{len(records)} frames: {copied} from the reading baseline, {len(have) - copied} already here, "
          f"{len(todo)} to read with '{chosen}'")

    def save() -> None:
        write(OUT, {r["id"]: have[r["id"]] for r in records if r["id"] in have})

    save()
    for start in range(0, len(todo), CHUNK):
        have.update(run(todo[start:start + CHUNK], CONFIGS[chosen], args.workers,
                        f"frames {start + 1}-{min(start + CHUNK, len(todo))} of {len(todo)}"))
        save()
    write(OUT.with_name("tesseract.meta.json"),
          {"settings": chosen, "configs": CONFIGS, "n_frames": len(records),
           "copied_from_reading_baseline": copied, **environment()})
    empty = sum(not t for t in have.values())
    print(f"{OUT.relative_to(ROOT)}: {len(have)} frames, {empty} with no text")
    print("score it: python eval/score_lvdb_retrieval.py")


if __name__ == "__main__":
    main()
