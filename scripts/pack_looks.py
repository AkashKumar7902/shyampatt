"""Pack the second looks (shyampatt/second_look.py) of one split for a private Kaggle GPU session.

    python scripts/pack_looks.py sure dev        then  scripts/kaggle_run.sh sure-dev

One job = one question + one board. The boards come from the search itself, so this must be run after
the readings are in cache/ and it changes if the ranker changes.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval"), str(ROOT / "scripts")]
import kaggle_pack  # noqa: E402
import run  # noqa: E402
from shyampatt import frozen, index, reader, readers, second_look  # noqa: E402
from shyampatt.search import Searcher  # noqa: E402

# Who proposes the boards, and which model is asked about them in which words. Patram's own proposals are
# the product. The other two answer "would captions, or free OCR, have been enough?": the same checker
# looks at the boards THEY put forward.
PLANS = {
    "patram": ("patram", "strict", "prepared"),
    "tesseract": ("tesseract", None, "prepared"),
    "captions": None,
}
ASK = {"sure": {"patram": [("patram", "copy"), ("patram", "json"), ("qwen", "json")]},
       "proposers": {"tesseract": [("qwen", "json")], "captions": [("qwen", "json")]},
       "final": {"patram": [("qwen", "json"), ("patram", "json")], "tesseract": [("qwen", "json")], "captions": [("qwen", "json")]}}
LOOKS = 5


def searcher(who: str, lecs: list[str]) -> Searcher:
    moments, reps = index.collect([PLANS[who]] if PLANS[who] else [], speech=True, live=False, lecs=lecs)
    if any(r["missing"] for r in reps):
        sys.exit(f"{who}: some boards have no reading yet; the search would be choosing from half a library")
    return Searcher(moments)


def main(what: str, split: str) -> None:
    if split == "heldout" and not frozen.FROZEN:
        sys.exit("held-out questions are looked at once, after the freeze (eval/PREREGISTRATION.md)")
    lecs = run.lectures(split)
    qs = [q for q in run.load_questions(split) if not q["truth"] or q["set"] in run.HEADLINE]
    b = kaggle_pack.Bundle(f"{what}-{split}")
    images, packed, stored = {}, set(), 0
    for who, asks in ASK[what].items():
        s = searcher(who, lecs)
        for q in qs:
            for n, (lec, kf, _) in enumerate(second_look.boards(s, q["question"], q["lec"], tuple(q.get("exclude", ())),
                                                                save_query=True, k=LOOKS), 1):
                at = (lec, kf["idx"])
                if at not in images:
                    images[at] = b.image(readers.picture(lec, kf, "prepared"))
                rel, sha = images[at]
                for model, style in asks:
                    text = second_look.prompt(q["question"], style)
                    if (model, sha, text) in packed:
                        continue
                    packed.add((model, sha, text))
                    if reader.cached([sha], text, second_look.MAX_TOKENS, model, sure=True):
                        stored += 1  # two proposers often agree; the question is asked once
                        continue
                    b.jobs.append({"model": model, "images": [rel], "sha256": [sha], "prompt": text,
                                   "prompt_name": f"look-{style}", "max_tokens": second_look.MAX_TOKENS, "sure": True,
                                   "tag": f"{who}/{q['qid']}/{n}/{lec}/{kf['idx']:03d}/{style}"})
    print(f"{len(qs)} questions, {stored} looks already stored")
    # Ask everything about one board in a row: the server can then reuse the work done on the picture.
    b.jobs.sort(key=lambda j: (j["model"], j["images"][0]))
    b.write(hours=5, stages=sorted({j["model"] for j in b.jobs}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
