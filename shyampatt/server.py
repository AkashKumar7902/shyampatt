"""The HTTP side: search, ask, read, health, and (optionally) the static site.

    PATRAM_URL=... python -m shyampatt serve

Search needs no GPU. Ask and Read do; when the GPU server is off they say "reader_asleep" instead
of failing or answering from somewhere else.

Settings, all from the environment:
    PATRAM_URL                  the reading server; unset = asleep
    SHYAMPATT_ORIGINS           comma-separated origins allowed by CORS (default: none, same origin only)
    SHYAMPATT_RATE_PER_MIN      GPU-backed calls per visitor per minute (6)
    SHYAMPATT_SEARCH_PER_MIN    searches per visitor per minute (120)
    SHYAMPATT_DAILY_CAP         GPU-backed calls per day, all visitors together (300)
    SHYAMPATT_TRUST_PROXY       "1" behind a proxy that appends the visitor's address to X-Forwarded-For
    SHYAMPATT_MODEL             embedding model, or "none" for word search only
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import threading
import time
from collections import OrderedDict, defaultdict, deque
from pathlib import Path

import requests
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from . import frozen, reader as patram, readers
from .search import Searcher

RATE = int(os.environ.get("SHYAMPATT_RATE_PER_MIN", 6))
SEARCH_RATE = int(os.environ.get("SHYAMPATT_SEARCH_PER_MIN", 120))
DAILY = int(os.environ.get("SHYAMPATT_DAILY_CAP", 300))
MAX_UPLOAD = 10 * 1024 * 1024
MAX_SIDE = 2000  # enough for a board photo; keeps the GPU's image tokens bounded
Image.MAX_IMAGE_PIXELS = 60_000_000  # Pillow then refuses "decompression bombs"
WEB = readers.ROOT / "web"

app = FastAPI(title="Shyampatt", docs_url=None, redoc_url=None)
if origins := [o.strip() for o in os.environ.get("SHYAMPATT_ORIGINS", "").split(",") if o.strip()]:
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["content-type"])


# ---------- limits ----------

class Limits:
    """In memory: one process serves the demo, and a restart forgiving everybody is acceptable.
    The daily count is the money guard; the per-visitor one stops a single visitor using it up."""

    def __init__(self):
        self.lock, self.calls, self.day, self.used = threading.Lock(), defaultdict(deque), "", 0

    def visitor(self, key: str, per_min: int) -> bool:
        now = time.time()
        with self.lock:
            q = self.calls[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= per_min:
                return False
            q.append(now)
            if len(self.calls) > 10_000:  # forget idle visitors, or the table grows for ever
                for k in [k for k, v in self.calls.items() if not v or now - v[-1] > 60]:
                    del self.calls[k]
            return True

    def left(self) -> int:
        with self.lock:
            return DAILY - (self.used if self.day == time.strftime("%Y-%m-%d") else 0)

    def spend(self) -> bool:
        with self.lock:
            today = time.strftime("%Y-%m-%d")
            if today != self.day:
                self.day, self.used = today, 0
            if self.used >= DAILY:
                return False
            self.used += 1
            return True


limits = Limits()


def visitor(request: Request) -> str:
    if os.environ.get("SHYAMPATT_TRUST_PROXY") == "1" and (fwd := request.headers.get("x-forwarded-for")):
        return fwd.split(",")[-1].strip()  # the last entry is the one our own proxy wrote; earlier ones can be forged
    return request.client.host if request.client else "?"


def refuse(code: int, status: str, message: str) -> JSONResponse:
    return JSONResponse({"status": status, "message": message}, status_code=code)


def check_visitor(request: Request) -> JSONResponse | None:
    if not limits.visitor("gpu:" + visitor(request), RATE):
        return refuse(429, "rate_limited", f"At most {RATE} readings a minute for each visitor. Try again in a minute.")
    return None


# ---------- the reading server ----------

_awake = (0.0, False)


def awake() -> bool:
    """Is Patram up? Asked at most every 10 s, with a short timeout: a sleeping server must cost a
    visitor three seconds, not the minutes a cold start takes. The knock itself starts the waking."""
    global _awake
    url = os.environ.get("PATRAM_URL")
    if not url:
        return False
    if time.time() - _awake[0] > 10:
        try:
            ok = requests.get(f"{url.rstrip('/')}/v1/models", timeout=3).status_code == 200
        except requests.RequestException:
            ok = False
        _awake = (time.time(), ok)
    return _awake[1]


_answers: OrderedDict[str, dict] = OrderedDict()  # visitors' answers, in memory only


def ask_patram(images: list, prompt: str) -> dict | None:
    """Patram's reply, or None when the daily cap is used up. Raises NotCached when asleep.

    reader.ask files every answer in cache/patram, which is committed to git. A visitor's question
    or photo must not end up there, so a file this call created is removed again."""
    blobs = [i if isinstance(i, bytes) else Path(i).read_bytes() for i in images]
    try:  # an answer in the committed cache costs nothing and works while the GPU sleeps
        return patram.ask(blobs, prompt, live=False)
    except patram.NotCached:
        pass
    key = hashlib.sha256(b"".join(hashlib.sha256(b).digest() for b in blobs) + prompt.encode()).hexdigest()
    if key in _answers:
        return {**_answers[key], "cached": True}
    if not awake():
        raise patram.NotCached("the reading server is asleep")
    if not limits.spend():
        return None
    out = patram.ask(blobs, prompt)
    patram._path(patram._key(blobs, prompt, 4096)).unlink(missing_ok=True)
    _answers[key] = out
    while len(_answers) > 200:
        _answers.popitem(last=False)
    return out


ASK_PROMPT = (
    "The images are frames of lecture boards or slides, in order. Answer the question using only what is "
    "written or drawn in these images. Keep the answer short and write formulas in LaTeX. If the images do "
    "not contain the answer, reply with exactly: not found\n\nQuestion: {q}"
)


def answer_status(text: str) -> str:
    """A plain rule on Patram's own words; the words are returned unchanged either way. Only a reply
    that opens with, or consists of, "not found" counts: "404 Not Found is an HTTP status" is an answer."""
    if not text.strip():
        return "failed"  # silence is not Patram saying the answer is absent
    t = re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()
    return "not_found" if re.match(r"(?:the )?(?:answer (?:is )?)?not found\b", t) else "answered"


# ---------- search ----------

_searcher: Searcher | None = None
_searcher_lock = threading.Lock()


def searcher() -> Searcher:
    global _searcher
    with _searcher_lock:
        if _searcher is None:
            model = os.environ.get("SHYAMPATT_MODEL", frozen.DENSE_MODEL)
            _searcher = Searcher.load(None if model == "none" else model)
            if _searcher.embedder:
                _searcher.embedder._load()  # now, not during the first visitor's search
        return _searcher


@app.get("/api/search")
def api_search(request: Request, q: str = Query(max_length=300), k: int = Query(10, ge=1, le=50), lec: str | None = None,
               sources: str = Query("both", pattern="^(both|board|speech)$"), reader: str | None = None):
    if not limits.visitor("search:" + visitor(request), SEARCH_RATE):
        return refuse(429, "rate_limited", "Too many searches in a minute. Try again shortly.")
    if not q.strip():
        raise HTTPException(400, "q is empty")
    return searcher().search(q, k, lec, sources, reader)


class Ask(BaseModel):
    q: str = Field(min_length=1, max_length=300)
    moment_ids: list[str] = Field(min_length=1, max_length=4)


@app.post("/api/ask")
def api_ask(body: Ask, request: Request):
    if no := check_visitor(request):
        return no
    by_id = {m["id"]: m for m in searcher().m}
    cites, frames = [], OrderedDict()
    for i in body.moment_ids:
        m = by_id.get(i)
        if m is None:
            raise HTTPException(404, f"no moment {i!r}")
        if m["kf"] is not None:  # a caption has no picture to look at
            cites.append(i)
            kf = next(x for x in readers.keyframes(m["lec"]) if x["idx"] == m["kf"])
            frames[(m["lec"], m["kf"])] = readers.frame_path(m["lec"], kf)  # two lines of one board: one image
    if not frames:
        raise HTTPException(400, "none of these moments has a board to look at")
    t = time.time()
    base = {"answer": None, "cites": cites, "seconds": 0.0, "reader": "patram-1.5"}
    try:
        r = ask_patram(list(frames.values()), ASK_PROMPT.format(q=body.q.strip()))
    except patram.NotCached:
        return {**base, "status": "reader_asleep"}
    except Exception as e:  # the visitor sees "failed"; the reason goes to the log, not to the page
        print(f"ask failed: {e!r}", flush=True)
        return {**base, "status": "failed", "seconds": round(time.time() - t, 2)}
    if r is None:
        return refuse(429, "daily_cap", "The reader's daily budget is used up. Search still works; asking opens again tomorrow.")
    return {**base, "status": answer_status(r["text"] or ""), "answer": r["text"], "seconds": round(time.time() - t, 2)}


@app.post("/api/read")
def api_read(request: Request, image: UploadFile = File()):
    if no := check_visitor(request):
        return no
    raw = image.file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        return refuse(413, "too_large", "Pictures up to 10 MB, please.")
    try:
        im = Image.open(io.BytesIO(raw))
        from PIL import ImageOps
        im = ImageOps.exif_transpose(im).convert("RGB")  # phones store "sideways" as a flag, which the model never sees
    except Exception:
        return refuse(400, "not_an_image", "This file could not be opened as a picture (JPEG, PNG or WebP).")
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)  # re-encoding also leaves the photo's location data behind
    t = time.time()
    try:
        r = ask_patram([buf.getvalue()], readers.PROMPTS["board"])
    except patram.NotCached:
        return refuse(503, "reader_asleep", "The reader's GPU is off right now. Waking it takes a few minutes.")
    except Exception as e:
        print(f"read failed: {e!r}", flush=True)
        return refuse(502, "failed", "The reader did not answer.")
    if r is None:
        return refuse(429, "daily_cap", "The reader's daily budget is used up. It opens again tomorrow.")
    return {"status": "read", "md": r["text"], "reader": "patram-1.5", "seconds": round(time.time() - t, 2),
            "cut_off": r.get("finish") == "length"}


@app.get("/api/health")
def api_health():
    try:
        s = searcher()
        idx = {"moments": len(s.m), "readers": sorted(set(s.reader)), "model": s.model}
    except RuntimeError as e:
        idx = {"moments": 0, "error": str(e)}
    return {"ok": idx["moments"] > 0, "index": idx, "reader": "awake" if awake() else "asleep",
            "reader_configured": bool(os.environ.get("PATRAM_URL")), "calls_left_today": limits.left()}


# ---------- frames and the static site ----------

@app.get("/frames/{lec}/{name}.webp")
def frame(lec: str, name: str):
    """The exported WebP if there is one, otherwise made from the keyframe on the spot. Both names are
    looked up in our own lists, never joined into a path as they came."""
    if lec not in {c["lec_id"] for c in readers.catalog()}:
        raise HTTPException(404)
    kf = next((k for k in readers.keyframes(lec) if Path(k["file"]).stem == name), None)
    if kf is None:
        raise HTTPException(404)
    ready = WEB / "frames" / lec / f"{Path(kf['file']).stem}.webp"
    if ready.exists():
        data = ready.read_bytes()
    else:
        im = Image.open(readers.frame_path(lec, kf)).convert("RGB")
        im.thumbnail((1280, 1280))
        buf = io.BytesIO()
        im.save(buf, "WEBP", quality=70)
        data = buf.getvalue()
    return Response(data, media_type="image/webp", headers={"cache-control": "public, max-age=86400"})


if (WEB / "index.html").exists():  # last, so that it cannot hide the routes above
    app.mount("/", StaticFiles(directory=WEB, html=True), name="site")
