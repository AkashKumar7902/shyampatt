"""Write the question sets that need no person and no model.

    python eval/make_sets.py            # writes eval/sets/typed_auto.json, eval/sets/unanswerable_auto.json

typed_auto: "known-item" questions. For every slide shown in a lecture, its title line and its most
distinctive other line, exactly as the PDF's text layer has them. The truth is every span of time
at which any slide holding those words was on screen, in any lecture.

unanswerable_auto, two kinds, both with no right answer on any board that is searched:
  "never shown"      a line of the same week's slide deck from a page this lecture never showed.
                     Same subject, same professor, same style: the hard kind.
  "lecture removed"  a typed_auto question asked of the collection WITHOUT the lecture it came from.
Each has a second stratum, "..., near miss": NEAR (60%) or more of the line's words, but not all, are
together on some slide that is searched. Keeping only the others would test "not found" on the very
signal the ranker uses, so both are kept and reported apart. A line whose words are ALL on a searched
slide is dropped: it has a right answer.

No reader's output is ever opened here. The questions therefore cannot favour a reader, but they do
favour the board over the captions, since they are lines from slides. That is why each one carries
`said_share` (how many of its words were also spoken near that time) and the results are printed
for "also said" and "shown only" separately. Fixed seed; same input gives the same file.
"""
from __future__ import annotations

import json
import math
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import splits  # noqa: E402
from shyampatt import readers  # noqa: E402
from shyampatt.textnorm import STOP, content_tokens, tokens  # noqa: E402

SETS = readers.ROOT / "eval" / "sets"
SEED = 20261226
MADE_AT = "2026-12-26"  # fixed, so that running the script again gives the same bytes
MAX_WORDS = 12       # nobody types a whole paragraph
SAID_PAD = 30.0      # seconds around the slide in which a spoken word counts as "said with it"
NEAR = 0.6           # share of a question's words on one slide that makes it a near miss
PER_LECTURE = 30     # so that one long deck does not become the whole test
BOILERPLATE = 0.3    # a line on this share of a deck's pages is a header or footer
MAX_SHARE = 0.25     # a line on screen for more of the lecture than this does not name a moment
# Slides are matched to the video by picture, and the weak matches are wrong: in cs-software-engg,
# "Waterfall Strengths" was matched to the page "Waterfall Deficiencies" (0.80) and other frames to
# pages of a different lecture (0.56 to 0.70). A wrong key would be charged to every reader alike and
# hide their differences. The cut uses the match score only, never how well a reader did.
# A page without a score had no keyframe of its own; it is kept inside the range of the sure pages.
MIN_MATCH = 0.85
FILE_NAME = re.compile(r"\w\.(?:[a-z]{3,8}\b|\w+/)|https?:|@\w", re.I)


def page_lines(text: str) -> list[str]:
    # The text comes from "pdftotext -layout": things side by side share a line, far apart.
    return [" ".join(x.split()) for ln in text.split("\n") for x in re.split(r"\s{3,}", ln) if x.strip()]


def unshown_pages(lec: str, truth: list[dict]) -> list[dict]:
    """Pages of the PDF this lecture never reached. Decks cover a whole week, and a lecture shows one
    stretch of its deck, so only pages before the first or after the last shown page are taken: a
    page in the middle without a match may have been shown and missed by the matching."""
    pdf = readers.LECTURES / lec / "slides.pdf"
    if not pdf.exists():
        return []
    raw = subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", str(pdf), "-"], check=True, capture_output=True, text=True).stdout
    nums = [p["slide_page"] for p in truth if p["shown"]]
    return [{"slide_page": i, "text": t, "shown": [], "keyframe_idx": []} for i, t in enumerate(raw.split("\f"), 1)
            if t.strip() and not min(nums) <= i <= max(nums)]


def deck_pages(lec: str, unshown: bool = False) -> list[dict]:
    """The lecture's slides, one dict per page, header and footer lines removed. With `unshown`, also
    the deck's pages that never came on screen, with shown == []."""
    truth = [p for p in readers.slide_truth(lec) if p["shown"]]
    sure = [p["slide_page"] for p in truth if (p["match_score"] or 0) >= MIN_MATCH]
    if not sure:
        return []
    known = {p["slide_page"] for p in truth}  # doubtful pages are neither "shown" nor "never shown"
    truth = [p for p in truth if (p["match_score"] or 0) >= MIN_MATCH
             or p["match_score"] is None and min(sure) <= p["slide_page"] <= max(sure)]
    more = [p for p in unshown_pages(lec, truth) if p["slide_page"] not in known] if unshown else []
    pages = [{**p, "lines": page_lines(p["text"])} for p in truth + more]
    # Digits are masked so "12 / 40" and "13 / 40" count as the same footer.
    def mask(x):
        return " ".join("#" if t[0].isdigit() else t for t in tokens(x))
    seen = Counter(k for p in pages for k in {mask(x) for x in p["lines"]})
    limit = max(3, BOILERPLATE * len(pages))
    for p in pages:
        p["lines"] = [x for x in p["lines"] if mask(x) and seen[mask(x)] < limit]
        p["words"] = Counter(content_tokens("\n".join(p["lines"])))
    return pages


def final_builds(pages: list[dict]) -> list[dict]:
    """One entry per slide, not per build step. Decks store "the same slide plus one line" as a new
    page; counting each would count the first line of a slide five times over and make N look
    larger than it is. Shown pages only; the last step's words, the time spans of all steps."""
    out: list[dict] = []
    for p in (p for p in pages if p["shown"]):
        last = out[-1] if out else None
        if last and last["words"] and holds(p["words"], " ".join(last["words"]), 0.95):
            out[-1] = {**p, "shown": last["shown"] + p["shown"], "keyframe_idx": p["keyframe_idx"] or last["keyframe_idx"]}
        else:
            out.append(p)
    return out


def holds(page_words, question: str, share: float) -> bool:
    want = set(content_tokens(question))
    return bool(want) and len(want & set(page_words)) >= share * len(want)


def said_near(lec: str, spans: list, pad: float = SAID_PAD) -> set[str]:
    return {w for s in readers.speech(lec) if any(s["t0"] <= b + pad and s["t1"] >= a - pad for a, b in spans)
            for w in content_tokens(s["text"])}


def pick_lines(page: dict, idf) -> list[tuple[str, str]]:
    """[(role, line)]: the title, and the line whose words are rarest in the other slides."""
    good = [x for x in page["lines"] if len(set(content_tokens(x))) >= 2 and not FILE_NAME.search(x)
            and sum(len(t) >= 3 and t.isalpha() for t in tokens(x)) >= 2]  # words, not a loose formula fragment
    if not good:
        return []
    out = [("title", good[0])]
    # Three words at least: with two, axis labels ("time (sec)") win on every page with a graph.
    if rest := [x for x in good[1:] if len(set(content_tokens(x))) >= 3]:
        # Mean over the words, so a long line does not win by being long.
        out.append(("distinctive", max(rest, key=lambda x: (sum(map(idf, set(content_tokens(x)))) / len(set(content_tokens(x))), x))))
    return [(r, trim(x)) for r, x in out]


def trim(line: str) -> str:
    """At most MAX_WORDS words, not ending in the "of the" where the slide happened to wrap."""
    w = re.sub(r"^\W+(?=\w)", "", line).split()[:MAX_WORDS]
    while len(w) > 2 and w[-1].lower().strip(",") in STOP:
        w.pop()
    return " ".join(w)


def main() -> None:
    rng = random.Random(SEED)
    cat = {c["lec_id"]: c for c in readers.catalog()}
    decks = {lec: d for lec in cat if (d := deck_pages(lec, unshown=True))}
    if not decks:
        sys.exit("no slide_truth.json found; nothing to build from")
    # Two lectures of one course share a deck. Until both are aligned, a line "never shown" in one
    # may be on screen in the other, and a question's list of right answers may be incomplete.
    for lec in list(decks):
        waiting = [c["lec_id"] for c in readers.ready_lectures() if c.get("course_id") and c["course_id"] == cat[lec].get("course_id")
                   and c.get("style") == "slides" and c["lec_id"] not in decks]
        if waiting:
            print(f"SKIPPED {lec}: {waiting} is from the same course and has no slide_truth.json yet")
    decks = {lec: d for lec, d in decks.items() if not any(
        c.get("course_id") and c["course_id"] == cat[lec].get("course_id") and c.get("style") == "slides" and c["lec_id"] not in decks
        for c in readers.ready_lectures())}
    if not decks:
        sys.exit("no lecture can be used yet")
    every = [p for d in decks.values() for p in d]
    df = Counter(w for p in every for w in p["words"])

    def idf(w):
        return math.log((len(every) + 1) / (df[w] + 0.5))

    base = {"lec": None, "lang": "en", "made_by": "code", "made_at": MADE_AT}
    typed, none = [], []
    for lec, deck in decks.items():
        split = splits.of(lec)
        mine = []
        for p in deck:
            if not p["shown"]:
                continue
            for role, q in pick_lines(p, idf):
                truth = [[l2, *map(float, s)] for l2, d2 in decks.items() for p2 in d2 if p2["shown"] and holds(p2["words"], q, 1.0)
                         for s in p2["shown"]]
                total = sum(b - a for p2 in deck for a, b in p2["shown"])
                if sum(b - a for l2, a, b in truth if l2 == lec) > MAX_SHARE * total:
                    continue
                want = set(content_tokens(q))
                here = said_near(lec, [s for l2, *s in truth if l2 == lec])
                share = len(want & here) / len(want)
                mine.append({**base, "qid": f"{lec}-p{p['slide_page']}-{role}", "question": q, "kind": "typed", "truth": truth,
                             "answer_phrase": q, "made_from": f"slides.pdf text layer, page {p['slide_page']}, {role} line",
                             "split": split, "said_share": round(share, 2),
                             "stratum": "also said" if share == 1 else "shown only" if share <= 0.5 else "partly said"})
        uniq = list({tuple(tokens(x["question"])): x for x in reversed(mine)}.values())[::-1]
        typed += sorted(rng.sample(uniq, min(PER_LECTURE, len(uniq))), key=lambda x: uniq.index(x))

        # Lines of never-shown pages. Near misses and the rest are drawn separately.
        shown = [p for d in decks.values() for p in d if p["shown"]]
        cand = [(p, r, q) for p in deck if not p["shown"] for r, q in pick_lines(p, idf)
                if not any(holds(s["words"], q, 1.0) for s in shown)]
        cand = list({tuple(tokens(c[2])): c for c in cand}.values())
        for near, tag in ((False, ""), (True, ", near miss")):
            pool = [c for c in cand if any(holds(s["words"], c[2], NEAR) for s in shown) == near]
            for p, r, q in rng.sample(pool, min(PER_LECTURE // 2, len(pool))):
                none.append({**base, "qid": f"{lec}-none-p{p['slide_page']}-{r}", "question": q, "kind": "unanswerable", "truth": [],
                             "answer_phrase": "", "made_from": f"slides.pdf page {p['slide_page']}, which this lecture never showed",
                             "split": split, "stratum": "never shown" + tag})
    if len(cat) > 1:
        for lec in decks:
            others = [p for l2, d in decks.items() if l2 != lec for p in d if p["shown"]]
            cand = [x for x in typed if x["qid"].startswith(lec + "-p") and not any(holds(s["words"], x["question"], 1.0) for s in others)]
            for near, tag in ((False, ""), (True, ", near miss")):
                pool = [x for x in cand if any(holds(s["words"], x["question"], NEAR) for s in others) == near]
                for x in rng.sample(pool, min(PER_LECTURE // 3, len(pool))):
                    none.append({**base, "qid": x["qid"] + "-removed", "question": x["question"], "kind": "unanswerable", "truth": [],
                                 "answer_phrase": "", "exclude": [lec], "made_from": x["made_from"] + ", its lecture left out of the search",
                                 "split": x["split"], "stratum": "lecture removed" + tag})
    SETS.mkdir(parents=True, exist_ok=True)
    for name, items in (("typed_auto", typed), ("unanswerable_auto", none)):
        (SETS / f"{name}.json").write_text(json.dumps(items, ensure_ascii=False, indent=1) + "\n")
        print(f"{name}: {len(items)} questions", dict(Counter(x["stratum"] for x in items)), dict(Counter(x["split"] for x in items)))


if __name__ == "__main__":
    main()
