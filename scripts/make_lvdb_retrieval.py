"""Make the LectureVideoDB word-spotting benchmark: "find the frame where this was written".

    python scripts/make_lvdb_retrieval.py

Writes (both committed):
    data/bench/lvdb_retrieval_corpus_ids.json   the frames that are searched
    data/bench/lvdb_retrieval_queries.json      the queries and, for each, the frames that answer it
and unpacks the corpus images from the already downloaded zip (nothing is downloaded).

Queries and answers come from the dataset's HUMAN annotations only. No model output and no OCR
output is read here, so no reader had a hand in the key it is scored against.

The rule is written out in data/bench/README.md, section 4; the constants below are that rule. As in
prepare_bench.py, a result that differs from a committed file stops the script.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval"), str(ROOT / "scripts")]

from prepare_bench import LVDB_FILES, extract, safe_relative  # noqa: E402
from score_reading import tokens  # noqa: E402  (the normalisation that decides relevance)
from shyampatt import bench, textnorm  # noqa: E402
from shyampatt.bench import SEED  # noqa: E402

KINDS = ("slides", "whiteboard", "paper", "blackboard")
FRAMES_PER_KIND = 200          # 800 in all; contains the 300-frame reading sample
QUERIES_PER_KIND_AND_TYPE = 75  # 75 single words + 75 pairs per medium = 600 queries
MIN_LETTERS = 5
MAX_FRAME_SHARE = 0.05         # a word on more than this share of the corpus is not a query
# Many one-off labels are wrong words ("CACHE" is labelled "griddlecake", "valence" "volubly"), and
# they are real dictionary words, so the word list cannot catch them. A query word must therefore be
# annotated on at least this many frames of its source video (audit: README section 4).
MIN_FRAMES_OF_VIDEO = 2
# The whiteboard course is screen-recorded with the writing app's title bar and menu on top ("Insert",
# "Actions", "Journal"). That is a watermark in all but name, labelled on too few frames for the 5%
# rule to see. A whiteboard box lying wholly within this top share of the frame is never a query.
TOOLBAR_SHARE = 0.07
MAX_WORD_GAP = 3.0             # same line: gap between two boxes, in box heights
MAX_LINE_GAP = 1.5             # next line: vertical gap between two boxes, in box heights
DICTIONARY = Path("/usr/share/dict/words")


# ---------------------------------------------------------------------------- the corpus

def draw_corpus() -> dict[str, list[str]]:
    """{medium: [frame ids]}: the reading sample's frames, topped up to FRAMES_PER_KIND at random.

    Both draws are uniform within the medium, so the union is still a uniform sample of it.
    """
    reading = set(bench.load_sample_ids("lecturevideodb")["ids"])
    out = {}
    for suffix, kind in bench.LVDB_KINDS.items():
        everything = sorted(f"lvdb/{r}" for r in bench.lvdb_list(f"test-{suffix}"))
        have = [f for f in everything if f in reading]
        rest = [f for f in everything if f not in reading]
        more = random.Random(f"{SEED}-corpus-{kind}").sample(rest, min(FRAMES_PER_KIND - len(have), len(rest)))
        out[kind] = sorted(have + more)
    if not reading <= {f for frames in out.values() for f in frames}:
        raise SystemExit("the corpus must contain every frame of the reading sample")
    return out


def unpack_images(frame_ids: list[str]) -> None:
    """Unpack the corpus frames that are not on disk yet, from the zip that was already checked."""
    frames = bench.LVDB_ROOT / "Frames"
    wanted = [f.removeprefix("lvdb/") for f in frame_ids]
    missing = [r for r in wanted if not (frames / f"{r}.png").exists()]
    if not missing:
        return
    with zipfile.ZipFile(bench.LVDB_ZIP) as z:
        for rel in missing:
            safe = safe_relative(f"{rel}.png", "")  # refuses ".." and absolute paths
            extract(z, f"IIIT-CVid/Frames/{rel}.png", frames / safe)
    print(f"  unpacked {len(missing)} frame images")


# ------------------------------------------------------------------- words and word pairs

def reading_lines(boxes: list[tuple]) -> list[list[tuple]]:
    """Group word boxes into text lines, top to bottom, each line left to right.

    The annotation lists words in no particular order. A box joins the current line when its
    vertical centre is within half a box height of the line's mean centre.
    """
    lines: list[list[tuple]] = []
    for box in sorted(boxes, key=lambda b: (b[2] + b[4], b[1])):
        centre, height = (box[2] + box[4]) / 2, box[4] - box[2]
        if lines:
            line = lines[-1]
            line_centre = sum(b[2] + b[4] for b in line) / (2 * len(line))
            line_height = sum(b[4] - b[2] for b in line) / len(line)
            if abs(centre - line_centre) <= 0.5 * min(height, line_height):
                line.append(box)
                continue
        lines.append([box])
    return [sorted(line, key=lambda b: b[1]) for line in lines]


def neighbours(boxes: list[tuple]) -> list[tuple[tuple, tuple]]:
    """Pairs of boxes that follow each other in reading order and are physically close: side by side
    on a line, or the last word of a line and the first of the line just below."""
    lines = reading_lines(boxes)
    out = []
    for i, line in enumerate(lines):
        for a, b in zip(line, line[1:]):
            if b[1] - a[3] <= MAX_WORD_GAP * ((a[4] - a[2]) + (b[4] - b[2])) / 2:
                out.append((a, b))
        if i + 1 < len(lines):
            a, b = line[-1], lines[i + 1][0]
            if b[2] - a[4] <= MAX_LINE_GAP * ((a[4] - a[2]) + (b[4] - b[2])) / 2:
                out.append((a, b))
    return out


def dictionary() -> set[str]:
    """Lower-cased all-letter entries of the system word list. It is what drops annotation typos."""
    if not DICTIONARY.exists():
        raise SystemExit(f"{DICTIONARY} is missing (Debian/Ubuntu: apt install wamerican). The committed "
                         "queries were made with it; another filter would make another benchmark.")
    return {w.casefold() for w in DICTIONARY.read_text(encoding="utf-8").split() if w.isalpha()}


def token_sets(boxes_by_frame: dict[str, list[tuple]]) -> dict[str, set[str]]:
    """The words each frame's annotation holds, normalised as the reading score normalises them."""
    return {f: set(tokens(" ".join(b[0] for b in boxes))) for f, boxes in boxes_by_frame.items()}


def eligible_words(words_by_frame: dict[str, set[str]], known: set[str]) -> set[str]:
    """Words a query may use: 5+ letters, a dictionary word, on at most 5% of the frames."""
    frames_with = Counter(w for words in words_by_frame.values() for w in words)
    limit = MAX_FRAME_SHARE * len(words_by_frame)
    return {w for w, n in frames_with.items()
            if len(w) >= MIN_LETTERS and w.isalpha() and w in known and n <= limit
            and textnorm.tokens(w) == [w]}  # the search index keeps it as one and the same token


def below_toolbar(boxes: list[tuple], height: int) -> list[tuple]:
    """The boxes that reach below the toolbar strip of a `height`-pixel whiteboard frame."""
    return [b for b in boxes if b[4] > TOOLBAR_SHARE * height]


def video_of(frame_id: str) -> str:
    return frame_id.rsplit("/", 1)[0]


def confirmed_words(words_by_frame: dict[str, set[str]]) -> dict[str, set[str]]:
    """{video: words annotated on at least MIN_FRAMES_OF_VIDEO of its frames}."""
    frames_with: dict[str, Counter] = defaultdict(Counter)
    for frame, words in words_by_frame.items():
        frames_with[video_of(frame)].update(words)
    return {video: {w for w, n in counts.items() if n >= MIN_FRAMES_OF_VIDEO}
            for video, counts in frames_with.items()}


def box_word(box: tuple) -> str | None:
    """The one word in a box, or None ("input/output" is two words; "student's" is ambiguous)."""
    t = tokens(box[0])
    return t[0] if len(t) == 1 and not any(c in box[0] for c in "'’") else None


# ------------------------------------------------------------------------------ the queries

def make_queries(corpus: dict[str, list[str]], boxes_by_frame: dict[str, list[tuple]],
                 known: set[str], confirmed: dict[str, set[str]],
                 per_type: int = QUERIES_PER_KIND_AND_TYPE,
                 content_boxes: dict[str, list[tuple]] | None = None) -> list[dict]:
    """`confirmed` comes from confirmed_words() over every annotated frame of the split, not only
    the corpus: it is a check on the labels, so it uses all the labels there are.

    Queries are drawn from `content_boxes` (the boxes minus screen furniture); which frames are
    relevant is decided on all of `boxes_by_frame`.
    """
    content_boxes = content_boxes or boxes_by_frame
    words_by_frame = token_sets(boxes_by_frame)
    content_words = token_sets(content_boxes)
    ok = eligible_words(words_by_frame, known)
    used: set[frozenset] = set()  # no query text twice, also across media
    medium_of = {f: kind for kind, frames in corpus.items() for f in frames}
    queries = []
    for kind, frames in corpus.items():
        # candidate (as a set of words) -> {source frame of this medium: the text in reading order}
        candidates: dict[str, dict] = {"word": defaultdict(dict), "pair": defaultdict(dict)}
        for frame in frames:
            usable = ok & confirmed.get(video_of(frame), set())
            for w in sorted(content_words[frame] & usable):
                candidates["word"][frozenset([w])][frame] = w
            for a, b in neighbours(content_boxes[frame]):
                x, y = box_word(a), box_word(b)
                if x in usable and y in usable and x != y:
                    candidates["pair"][frozenset([x, y])].setdefault(frame, f"{x} {y}")
        for qtype, found in candidates.items():
            rng = random.Random(f"{SEED}-queries-{kind}-{qtype}")
            # Drawn uniformly from the distinct texts, so frequent words are not favoured.
            pool = sorted((k for k in found if k not in used), key=sorted)
            for n, key in enumerate(rng.sample(pool, min(per_type, len(pool)))):
                used.add(key)
                source = rng.choice(sorted(found[key]))
                relevant = sorted(f for f, words in words_by_frame.items() if key <= words)
                _, _, course, video, _ = source.split("/")
                queries.append({"qid": f"lvr-{kind}-{qtype}-{n:03d}", "text": found[key][source], "type": qtype,
                                "medium": kind, "source": source, "course": course, "video": f"{course}/{video}",
                                "n_relevant": len(relevant), "relevant": relevant,
                                # False: the words are also on another medium, so finding them
                                # there answers the query without reading this one.
                                "own_medium_only": all(medium_of[f] == kind for f in relevant)})
    return queries


# --------------------------------------------------------------------------------- writing

def save(path: Path, payload: dict) -> None:
    text = json.dumps(payload, indent=1) + "\n"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != payload:
            raise SystemExit(f"{path} differs from what the rule now makes; refusing to overwrite it")
        print(f"  {path.relative_to(ROOT)}: unchanged")
        return
    path.write_text(text, encoding="utf-8")
    print(f"  wrote {path.relative_to(ROOT)}")


def main() -> None:
    corpus = draw_corpus()
    ids = sorted(f for frames in corpus.values() for f in frames)
    unpack_images(ids)
    def read_boxes(frame: str) -> list[tuple]:
        return bench.lvdb_boxes(bench.LVDB_ROOT / "Frames" / f"{frame.removeprefix('lvdb/')}.xml")

    boxes = {f: read_boxes(f) for f in ids}
    every_test_frame = token_sets({f"lvdb/{r}": read_boxes(f"lvdb/{r}") for r in bench.lvdb_list("test")})
    content = dict(boxes)
    for f in corpus["whiteboard"]:
        with Image.open(bench.LVDB_ROOT / "Frames" / f"{f.removeprefix('lvdb/')}.png") as image:
            content[f] = below_toolbar(boxes[f], image.height)
    queries = make_queries(corpus, boxes, dictionary(), confirmed_words(every_test_frame), content_boxes=content)

    reading = set(bench.load_sample_ids("lecturevideodb")["ids"])
    per_course = {kind: dict(sorted(Counter(f.split("/")[2] for f in frames).items(), key=lambda kv: int(kv[0])))
                  for kind, frames in corpus.items()}
    save(bench.LVDB_CORPUS_FILE, {
        "seed": SEED,
        "source_sha256": LVDB_FILES["IIIT-CVid.zip"][1],
        "rule": f"test split only; per medium, the reading sample's frames plus random.Random('<seed>-corpus-<medium>')"
                f".sample of the other frames of that medium (sorted), up to {FRAMES_PER_KIND}",
        "per_medium": {kind: len(frames) for kind, frames in corpus.items()},
        "per_medium_from_reading_sample": {kind: len(reading & set(frames)) for kind, frames in corpus.items()},
        "per_medium_and_course": per_course,
        "videos_per_medium": {kind: len({f.rsplit("/", 1)[0] for f in frames}) for kind, frames in corpus.items()},
        "ids": ids,
    })
    save(bench.LVDB_QUERIES_FILE, {
        "seed": SEED,
        "rule": "see data/bench/README.md section 4 and scripts/make_lvdb_retrieval.py",
        "dictionary": {"path": str(DICTIONARY), "sha256": hashlib.sha256(DICTIONARY.read_bytes()).hexdigest()},
        "corpus": bench.LVDB_CORPUS_FILE.name,
        "n_queries": len(queries),
        "per_medium_and_type": {f"{k} {t}": n for (k, t), n in sorted(Counter((q["medium"], q["type"]) for q in queries).items())},
        "queries": queries,
    })
    print(f"  {len(ids)} frames; {len(queries)} queries "
          f"{dict(sorted(Counter((q['medium'] + ' ' + q['type']) for q in queries).items()))}")


if __name__ == "__main__":
    main()
