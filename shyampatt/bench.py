"""Loaders for the public benchmarks used to evaluate Shyampatt.

Run `python scripts/prepare_bench.py all` once; it downloads into data/bench/raw/ (git-ignored),
draws the seeded samples and unpacks what the loaders here need. Sources, licences and sampling
rules are written up in data/bench/README.md.

Two shapes of record, the same for every benchmark of that shape.

Reading (look at one image, say what is written on it)::

    {"id": str, "image_path": str, "words": [str, ...], "text": str | None,
     "kind": "slides" | "whiteboard" | "paper" | "blackboard" | "unknown",
     "group": str,        # course or lecture; frames in one group are not independent
     "labelled": bool}    # False means there is no ground truth, so it cannot be scored

Retrieval (find the right page among many)::

    corpus page: {"page_id": str, "image_path": str, "doc_id": str, "page_number": int}
    query:       {"qid": str, "question": str, "relevant_page_ids": [str, ...],
                  "relevance": {page_id: grade}, "answer": str, ...}

Downloaded files are data from strangers: they are only ever parsed (XML, JSON, images), never
imported or executed.
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "data" / "bench"
RAW = BENCH / "raw"

# One seed for every sample drawn. Changing it changes which items are scored, so don't.
SEED = 20261225

LVDB = RAW / "lecturevideodb"
LVDB_ZIP = LVDB / "download" / "IIIT-CVid.zip"
LVDB_ROOT = LVDB / "extracted" / "IIIT-CVid"

ACCESSMATH = RAW / "accessmath"
ACCESSMATH_ZIP = ACCESSMATH / "download" / "AccessMath_ICDAR_2017_data.zip"
ACCESSMATH_DIR = ACCESSMATH / "extracted" / "keyframes"

PHARMA = RAW / "vidore_v3_pharma"
PHARMA_SUBSET = PHARMA / "subset"

# File-name suffix used by the dataset's own category lists -> the kind we report.
LVDB_KINDS = {"slides": "slides", "wb": "whiteboard", "paper": "paper", "bb": "blackboard"}

READING_BENCHES = ("lecturevideodb", "lecturevideodb_dev", "accessmath")
RETRIEVAL_BENCHES = ("vidore_v3_pharma",)


def sample_ids_path(name: str) -> Path:
    """The committed list of what was sampled for a benchmark."""
    return BENCH / f"{name}_sample_ids.json"


def load_sample_ids(name: str) -> dict:
    path = sample_ids_path(name)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run scripts/prepare_bench.py first")
    return json.loads(path.read_text())


# --------------------------------------------------------------------------- LectureVideoDB

def lvdb_list(name: str) -> list[str]:
    """One of the dataset's frame lists, e.g. "test" -> ["test/10/1/00_03_40_00001", ...]."""
    path = LVDB_ROOT / f"frames-{name}-img.txt"
    return [ln.strip().removesuffix(".xml") for ln in path.read_text().splitlines() if ln.strip()]


def lvdb_kinds() -> dict[str, str]:
    """Which of the four media each test frame shows. The dataset only labels the test split."""
    return {rel: kind for suffix, kind in LVDB_KINDS.items() for rel in lvdb_list(f"test-{suffix}")}


def lvdb_words(xml_path: Path) -> list[str]:
    """The annotated words of one frame (Pascal VOC XML written by LabelImg)."""
    objects = ET.parse(xml_path).getroot().findall("object")
    return [w for o in objects if (w := (o.findtext("name") or "").strip())]


def lvdb_record(rel: str, kinds: dict[str, str]) -> dict:
    """`rel` is "<split>/<course>/<video>/<frame>" without an extension."""
    frames = LVDB_ROOT / "Frames"
    image = frames / f"{rel}.png"
    if not image.exists():
        raise FileNotFoundError(f"{image} is not unpacked: run scripts/prepare_bench.py lecturevideodb")
    return {
        "id": f"lvdb/{rel}",
        "image_path": str(image),
        "words": lvdb_words(frames / f"{rel}.xml"),
        "text": None,  # word boxes only; the dataset has no reading order or full transcription
        "kind": kinds.get(rel, "unknown"),
        "group": f"course-{rel.split('/')[1]}",
        "labelled": True,
    }


# ------------------------------------------------------------------------------- AccessMath

def accessmath_record(item_id: str) -> dict:
    """A whiteboard keyframe. AccessMath has no transcription, so these are never scored."""
    _, lecture, frame = item_id.split("/")
    image = ACCESSMATH_DIR / lecture / f"{frame}.png"
    if not image.exists():
        raise FileNotFoundError(f"{image} is not unpacked: run scripts/prepare_bench.py accessmath")
    return {"id": item_id, "image_path": str(image), "words": [], "text": None,
            "kind": "whiteboard", "group": lecture, "labelled": False}


def lvdb_boxes(xml_path: Path) -> list[tuple[str, int, int, int, int]]:
    """The annotated words of one frame with their boxes: (word, xmin, ymin, xmax, ymax)."""
    out = []
    for o in ET.parse(xml_path).getroot().findall("object"):
        if word := (o.findtext("name") or "").strip():
            box = o.find("bndbox")
            out.append((word, *(int(float(box.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax"))))
    return out


# ------------------------------------------------ LectureVideoDB word spotting (retrieval)
# A second use of the same dataset: "find the frame where this was written". The corpus and the
# queries are made by scripts/make_lvdb_retrieval.py from the human annotations alone.

LVDB_CORPUS_FILE = BENCH / "lvdb_retrieval_corpus_ids.json"
LVDB_QUERIES_FILE = BENCH / "lvdb_retrieval_queries.json"


def _committed(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run scripts/make_lvdb_retrieval.py first")
    return json.loads(path.read_text(encoding="utf-8"))


def lvdb_corpus_ids() -> list[str]:
    """The frames searched (ids like "lvdb/test/<course>/<video>/<frame>"). Needs no dataset."""
    return _committed(LVDB_CORPUS_FILE)["ids"]


def lvdb_retrieval_queries() -> list[dict]:
    """The committed queries with their relevant frames. Needs no dataset."""
    return _committed(LVDB_QUERIES_FILE)["queries"]


def iter_lvdb_corpus() -> Iterator[dict]:
    """A reading record (image path, annotated words, ...) for every frame of the corpus."""
    kinds = lvdb_kinds()
    for item_id in lvdb_corpus_ids():
        yield lvdb_record(item_id.removeprefix("lvdb/"), kinds)


# -------------------------------------------------------------------------------- dispatch

def iter_reading(name: str) -> Iterator[dict]:
    """The sampled items of a reading benchmark, in the order of the committed id list.

    "lecturevideodb" is the scored test sample; "lecturevideodb_dev" is a separate sample from the
    validation split, used only to choose settings; "accessmath" is unlabelled.
    """
    ids = load_sample_ids(name)["ids"]
    if name.startswith("lecturevideodb"):
        kinds = lvdb_kinds()
        for item_id in ids:
            yield lvdb_record(item_id.removeprefix("lvdb/"), kinds)
    elif name == "accessmath":
        for item_id in ids:
            yield accessmath_record(item_id)
    else:
        raise ValueError(f"unknown reading benchmark {name!r}; choose from {READING_BENCHES}")


def _jsonl(path: Path) -> Iterator[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run scripts/prepare_bench.py first")
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def iter_corpus(name: str = "vidore_v3_pharma") -> Iterator[dict]:
    """Every page of the retrieval subset. image_path is made absolute here."""
    if name not in RETRIEVAL_BENCHES:
        raise ValueError(f"unknown retrieval benchmark {name!r}")
    for page in _jsonl(PHARMA_SUBSET / "corpus.jsonl"):
        yield {**page, "image_path": str(PHARMA_SUBSET / page["image_path"])}


def iter_queries(name: str = "vidore_v3_pharma") -> Iterator[dict]:
    """The sampled questions with their relevant pages (grade 2 = page holds the whole answer,
    grade 1 = page is needed but not enough alone)."""
    if name not in RETRIEVAL_BENCHES:
        raise ValueError(f"unknown retrieval benchmark {name!r}")
    yield from _jsonl(PHARMA_SUBSET / "queries.jsonl")
