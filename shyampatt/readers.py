"""One interface over everything that can read a keyframe.

    read_keyframe(lec, kf, reader, prompt) -> {text, reader, prompt, cached, seconds, finish}

The `reader` in the result is the name that travels to the screen ("patram-1.5", "tesseract"), so a
baseline reading can never be shown as Patram's. A missing Patram answer raises NotCached; the batch
function counts them. Nothing here falls back from one reader to another.

To add a reader (docling, qwen, ...): write `_name(path, prompt, live) -> dict` and register it.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import reader as patram
from .reader import PROMPTS, NotCached  # noqa: F401  (re-exported for callers)

# SHYAMPATT_ROOT lets the tests run the whole pipeline on tests/fixture with the same layout.
ROOT = Path(os.environ.get("SHYAMPATT_ROOT", Path(__file__).resolve().parent.parent))
LECTURES = ROOT / "data" / "lectures"
TESS_CACHE = ROOT / "cache" / "tesseract"
# {lecture: {keyframe file name: sha256}}, committed (scripts/frame_hashes.py writes it). Readings are
# looked up by these hashes, so replaying them needs no image bytes.
FRAME_HASHES = ROOT / "cache" / "frame_sha256.json"

# CLI name -> name written into records. Qwen is a comparison reader only.
DISPLAY = {"patram": "patram-1.5", "qwen": "qwen2.5-vl-7b", "tesseract": "tesseract"}
# Which picture of a keyframe was read: as recorded, or levelled and/or enlarged (shyampatt/upright.py).
IMAGES = ("recorded", "prepared")
# {keyframe sha256: {angle, factor, sharpness, sha256 of the prepared picture}}, committed.
PREPARED = ROOT / "cache" / "prepared.json"


# ---------- lectures on disk ----------

def catalog() -> list[dict]:
    p = LECTURES / "catalog.json"
    if not p.exists():
        return []
    c = json.loads(p.read_text())
    return c["lectures"] if isinstance(c, dict) else c


def keyframes(lec: str) -> list[dict]:
    p = LECTURES / lec / "keyframes.json"
    return json.loads(p.read_text()) if p.exists() else []


# Frames without lecture writing: the lecturer's face, and opening and credit cards (names of staff).
NOT_WRITING = {"talking-head", "title"}


def readable(lec: str) -> list[dict]:
    """The keyframes worth reading. Everything downstream (reading, notes, counts) uses this list."""
    return [k for k in keyframes(lec) if k.get("kind") not in NOT_WRITING]


def speech(lec: str) -> list[dict]:
    p = LECTURES / lec / "speech.json"
    return json.loads(p.read_text()) if p.exists() else []


def slide_truth(lec: str) -> list[dict]:
    p = LECTURES / lec / "slide_truth.json"
    return json.loads(p.read_text()) if p.exists() else []


def ready_lectures() -> list[dict]:
    """Catalog entries whose keyframes exist; the rest are still being prepared."""
    return [c for c in catalog() if (LECTURES / c["lec_id"] / "keyframes.json").exists()]


def frame_path(lec: str, kf: dict) -> Path:
    """`file` is written either as "keyframes/x.jpg" or as "x.jpg"; accept both."""
    base = LECTURES / lec
    p = base / kf["file"]
    return p if p.exists() else base / "keyframes" / Path(kf["file"]).name


def stored_hashes() -> dict:
    return json.loads(FRAME_HASHES.read_text()) if FRAME_HASHES.exists() else {}


def image_sha(lec: str, kf: dict) -> str:
    """sha256 of the keyframe image: from the image when it is here (a re-made frame must not pick up
    the old frame's reading), otherwise from the committed list."""
    p = frame_path(lec, kf)
    if p.exists():
        return hashlib.sha256(p.read_bytes()).hexdigest()
    sha = stored_hashes().get(lec, {}).get(Path(kf["file"]).name)
    if not sha:
        raise NotCached(f"{lec} {kf['file']}: no image and no stored hash")
    return sha


def looped(record: dict) -> bool:
    """A reader stuck repeating itself: the answer ran into the length limit AND most of its lines are
    lines that occur more than once. Such a frame counts as not read."""
    if record.get("finish") != "length":
        return False
    lines = [x.strip() for x in record.get("raw", record["text"]).splitlines() if x.strip()]
    return sum(n for n in Counter(lines).values() if n > 1) > 0.5 * len(lines)


def prepared() -> dict:
    return json.loads(PREPARED.read_text()) if PREPARED.exists() else {}


def picture_sha(lec: str, kf: dict, image: str) -> str:
    """The hash of the picture a reading is about. "prepared" of a frame that needed no preparation
    (not in prepared.json) is the recorded frame."""
    if image not in IMAGES:
        raise ValueError(f"unknown image {image!r}; have {IMAGES}")
    sha = image_sha(lec, kf)
    return prepared().get(sha, {}).get("sha256", sha) if image == "prepared" else sha


def picture(lec: str, kf: dict, image: str) -> bytes:
    """The bytes of that picture. Only needed for a new reading, never to replay a cached one."""
    data = frame_path(lec, kf).read_bytes()
    want = picture_sha(lec, kf, image)
    if hashlib.sha256(data).hexdigest() == want:
        return data
    from PIL import Image

    from . import upright
    data, _ = upright.prepare(Image.open(io.BytesIO(data)))
    if data is None or hashlib.sha256(data).hexdigest() != want:
        raise RuntimeError(f"{lec} {kf['file']}: preparing it again does not give the picture in cache/prepared.json")
    return data


# ---------- clean-up ----------

_FENCE_LINE = re.compile(r"^[ \t]*```[\w-]*[ \t]*$", re.M)
_HEAD = re.compile(r"<(head|style)\b[^>]*>.*?(</\1>|\Z)", re.I | re.S)
_IMG = re.compile(r"<img\b[^>]*>|!\[[^\]\n]*\]\([^)\n]*\)", re.I)
_FIGURE = re.compile(r"\[(?:figure|image|diagram|picture)\s*:(?:[^\[\]\n]|\[[^\]\n]*\])*\]?", re.I)
_MATH_TAG = re.compile(r"</?math\b[^>]*>", re.I)
_WRAPPER = re.compile(r"</?(?:html|body|div|span|u|b|figure|figcaption|meta|title)\b[^>]*>|<!DOCTYPE[^>]*>", re.I)
# A paragraph that talks ABOUT the picture, not one that is written on it. Matched at its start only.
_SCENE = re.compile(
    r"(?:(?:the|this) (?:image|picture|photo|frame|video|screenshot|scene) (?:shows|depicts|features|contains|displays|captures|is|appears|includes)\b"
    r"|(?:the )?logo (?:of|for)\b"
    r"|(?:a|an|the) (?:small |large )?(?:inset |video )?(?:image|photo|picture|thumbnail) of\b"
    r"|(?:a|an) hand[- ]drawn\b"
    r"|(?:a|an|the) (?:[\w-]+ ){0,2}?(?:man|woman|person|lecturer|speaker|professor|instructor|hand)\b[^.\n]{0,80}?"
    r"\b(?:is|stands|standing|sits|sitting|holds|holding|wearing|pointing|writing|gesturing|visible|speaking)\b)", re.I)
# A model talking about its own answer ("Here is the content from the image written in LaTeX:").
_CHAT = re.compile(r"(?:(?:sure|certainly)[,!.]|here(?: is|'s| are)|below is|this (?:latex )?code (?:should|will))"
                   r"[^\n]*\b(?:image|latex|content|transcription|code|document|markdown)\b[^\n]*", re.I)
_TEX_WRAPPER = re.compile(r"^[ \t]*\\(?:documentclass|usepackage|begin\{document\}|end\{document\}|maketitle)[^\n]*$", re.M)


def clean(text: str) -> str:
    """What a reader wrote, minus what is not on the board. Used for EVERY reader before indexing and
    scoring; the cache keeps the raw answer.

    Removed: page head and styles, <img ...> and Markdown pictures (with their invented captions),
    "[Figure: ...]" descriptions, code fence lines (their content stays), wrapper tags, whole
    paragraphs that describe the scene (a man, a hand, a logo), a model's one-line talk about its own
    answer, and the LaTeX document wrapper (\\documentclass and the like). <math> tags become $$. Tables,
    sub/sup and every other word stay as the reader wrote them.
    """
    text = _HEAD.sub(" ", text)
    text = _FIGURE.sub(" ", _IMG.sub(" ", _FENCE_LINE.sub("", text)))
    text = _WRAPPER.sub(" ", _MATH_TAG.sub("$$", _TEX_WRAPPER.sub("", text)))
    keep = [p for p in re.split(r"\n[ \t]*\n", text) if p.strip()
            and not _SCENE.match(p.strip()) and not _CHAT.fullmatch(p.strip())]
    return "\n\n".join(p.strip("\n") for p in keep).strip()


# ---------- readers ----------

_tess_lock = threading.Lock()


def _tess_file(lec: str) -> Path:
    return TESS_CACHE / f"{lec}.json"


def _tess_store(lec: str) -> dict:
    p = _tess_file(lec)
    return json.loads(p.read_text()) if p.exists() else {}


def _tesseract(lec: str, kf: dict, prompt: str | None, live: bool | None, image: str) -> dict:
    """The baseline. psm 3 is Tesseract's own default page layout analysis. The frame is upscaled
    2x when it is small, because Tesseract expects about 300 dpi: without this the baseline would
    be weaker than it need be, and the comparison unfair."""
    key = picture_sha(lec, kf, image)  # by content: keyframes get re-made and renumbered
    store = _tess_store(lec)
    if key in store and not live:
        return {"text": store[key], "cached": True, "seconds": None, "finish": "stop"}
    if live is False:
        raise NotCached(f"tesseract {lec} {key}")
    import pytesseract
    from PIL import Image

    # One thread per call: Tesseract's own threads slow each other down when frames run in parallel.
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    t = time.time()
    im = Image.open(io.BytesIO(picture(lec, kf, image))).convert("L")
    if im.width < 1600:
        im = im.resize((im.width * 2, im.height * 2), Image.LANCZOS)
    text = pytesseract.image_to_string(im, lang="eng").strip()
    secs = round(time.time() - t, 2)
    with _tess_lock:  # re-read inside the lock, other frames of the lecture may have landed
        store = _tess_store(lec)
        store[key] = text
        _tess_file(lec).parent.mkdir(parents=True, exist_ok=True)
        tmp = _tess_file(lec).with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(sorted(store.items())), ensure_ascii=False, indent=0))
        tmp.replace(_tess_file(lec))
    return {"text": text, "cached": False, "seconds": secs, "finish": "stop"}


def _model(model: str):
    """A vision model behind reader.py: the cached answer by hash, else the server."""
    def read(lec: str, kf: dict, prompt: str | None, live: bool | None, image: str) -> dict:
        text = PROMPTS[prompt or "board"]
        # The GPU server serves Patram. The comparison reader is only ever replayed unless asked for.
        wanted = live if model == "patram" or live else False
        again = wanted or (wanted is None and os.environ.get("PATRAM_LIVE") == "1")
        r = None if again else patram.cached([picture_sha(lec, kf, image)], text, model=model)
        if r is None:
            if wanted is False:
                raise NotCached(f"{model} {lec} {kf['idx']}")
            r = patram.ask([picture(lec, kf, image)], text, live=wanted, model=model)
        return {"text": r["text"] or "", "cached": r["cached"], "seconds": r["seconds"],
                "finish": r.get("finish"), "usage": r.get("usage")}
    return read


READERS = {"tesseract": _tesseract, "patram": _model("patram"), "qwen": _model("qwen")}


def read_keyframe(lec: str, kf: dict, reader: str, prompt: str | None = None, live: bool | None = None,
                  image: str = "recorded") -> dict:
    """`live`: None = cache, then the reader; False = cache only (NotCached if missing); True = read again."""
    if reader not in READERS:
        raise ValueError(f"unknown reader {reader!r}; have {sorted(READERS)}")
    prompt = None if reader == "tesseract" else (prompt or "board")  # Tesseract takes no prompt
    out = READERS[reader](lec, kf, prompt, live, image)
    # "text" is cleaned (see `clean`); "raw" is what the reader wrote.
    return {**out, "text": clean(out["text"]), "raw": out["text"], "reader": DISPLAY[reader], "prompt": prompt, "image": image}


def read_lecture(lec: str, reader: str, prompt: str | None = None, live: bool | None = None,
                 workers: int | None = None, image: str = "recorded") -> dict:
    """Read every keyframe. Returns {"readings": {idx: record}, "looped": {idx: record},
    "missing": [idx], "total": n}. `looped` frames were answered but are not read: see `looped`.

    `missing` lists frames with no answer; callers must report it. Any other error (server down,
    bad image) is raised: a failure must not look like an empty board.
    """
    kfs = readable(lec)
    # Patram calls wait on the GPU server, which batches them; Tesseract uses this machine's cores.
    workers = workers or (3 if reader == "tesseract" else 16)

    def one(kf):
        try:
            return kf["idx"], read_keyframe(lec, kf, reader, prompt, live, image)
        except NotCached:
            return kf["idx"], None

    with ThreadPoolExecutor(workers) as pool:
        got = list(pool.map(one, kfs))
    return {"readings": {i: r for i, r in got if r is not None and not looped(r)},
            "looped": {i: r for i, r in got if r is not None and looped(r)},
            "missing": [i for i, r in got if r is None], "total": len(kfs)}
