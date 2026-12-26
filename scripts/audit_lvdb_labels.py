"""Contact sheets for checking LectureVideoDB's word labels by eye.

    python scripts/audit_lvdb_labels.py      # writes PNGs to data/bench/raw/lecturevideodb/audit/

Many of the dataset's labels name a different word from the one in the picture, so the labels are
worth checking before any score built on them is quoted. Each sheet shows word crops with their
labels; the draws are seeded, so two people look at the same words. Three sets per medium:

    reading_<medium>   any labelled word in the 300-frame reading sample   (the reading score's key)
    solo_<medium>      a usable dictionary word annotated on one frame of its video
    final_<medium>     a word of a committed retrieval query               (the retrieval key)

and "twice_<medium>", a usable word annotated on two or more frames of its video. The sheets hold
crops of dataset frames (no licence stated), so they stay under the git-ignored raw folder.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval"), str(ROOT / "scripts")]

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import make_lvdb_retrieval as make  # noqa: E402
from score_reading import tokens  # noqa: E402
from shyampatt import bench  # noqa: E402

PER_SHEET = 30
OUT = bench.LVDB / "audit"


def boxes_of(frame: str) -> list[tuple]:
    return bench.lvdb_boxes(bench.LVDB_ROOT / "Frames" / f"{frame.removeprefix('lvdb/')}.xml")


def sheet(name: str, items: list[tuple[str, tuple, str]]) -> None:
    """items = [(frame, box, label)]; three columns of ten."""
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    page = Image.new("RGB", (1500, 900), "white")
    draw = ImageDraw.Draw(page)
    for i, (frame, box, label) in enumerate(items):
        image = Image.open(bench.LVDB_ROOT / "Frames" / f"{frame.removeprefix('lvdb/')}.png").convert("RGB")
        crop = image.crop((box[1] - 3, box[2] - 3, box[3] + 3, box[4] + 3))
        scale = min(62 / crop.height, 270 / crop.width)
        crop = crop.resize((max(1, int(crop.width * scale)), max(1, int(crop.height * scale))), Image.LANCZOS)
        x, y = (i % 3) * 500, (i // 3) * 90
        page.paste(crop, (x + 10, y + 12))
        draw.text((x + 290, y + 30), f"{i + 1}. {label}", fill=(180, 0, 0), font=font)
        draw.line((x, y + 89, x + 500, y + 89), fill=(200, 200, 200))
    page.save(OUT / f"{name}.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ids = bench.lvdb_corpus_ids()
    boxes = {f: boxes_of(f) for f in ids}
    every = make.token_sets({f"lvdb/{r}": boxes_of(f"lvdb/{r}") for r in bench.lvdb_list("test")})
    confirmed = make.confirmed_words(every)
    usable = make.eligible_words(make.token_sets(boxes), make.dictionary())
    kind = {f"lvdb/{r}": k for r, k in bench.lvdb_kinds().items()}
    reading = set(bench.load_sample_ids("lecturevideodb")["ids"])
    queries = bench.lvdb_retrieval_queries()
    for medium in make.KINDS:
        frames = [f for f in ids if kind[f] == medium]
        everything = [(f, b, b[0]) for f in frames if f in reading for b in boxes[f] if tokens(b[0])]
        words = [(f, b, make.box_word(b)) for f in frames for b in boxes[f] if make.box_word(b) in usable]
        once = [(f, b, b[0]) for f, b, w in words if w not in confirmed[make.video_of(f)]]
        twice = [(f, b, b[0]) for f, b, w in words if w in confirmed[make.video_of(f)]]
        final = [(q["source"], next(b for b in boxes[q["source"]] if w in tokens(b[0])), w)
                 for q in queries if q["medium"] == medium for w in q["text"].split()]
        for label, pool, seed in (("reading", everything, f"audit-reading-{medium}"),
                                  ("solo", once, f"audit-{medium}-False"),
                                  ("twice", twice, f"audit-{medium}-True"),
                                  ("final", final, f"final-{medium}")):
            sheet(f"{label}_{medium}", random.Random(seed).sample(pool, PER_SHEET))
    print(f"wrote 16 sheets to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
