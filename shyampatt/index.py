"""Build and load the index: moments.jsonl, BM25 postings, embeddings.

BM25 is written out here (40 lines) rather than taken from rank-bm25 because we need its score as a
share of the best possible score for the question. That share is comparable between questions, which
plain BM25 is not, and the "not found" rule stands on it.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import frozen, notes, readers
from .textnorm import query_tokens

INDEX = readers.ROOT / "index"
EMB_CACHE = readers.ROOT / "cache" / "embeddings"  # committed: the evaluation replays without torch


# ---------- words ----------

class BM25:
    K1, B = 1.2, 0.5  # textbook k1; b below the usual .75 because our documents are single lines,
    #                   where "short" says little about relevance

    def __init__(self, docs: list[list[str]]):
        self.n = len(docs)
        self.len = np.array([len(d) for d in docs], float)
        self.avg = max(self.len.mean(), 1.0) if self.n else 1.0
        post = defaultdict(list)
        for i, d in enumerate(docs):
            for w, c in Counter(d).items():
                post[w].append((i, c))
        self.post = {w: (np.array([i for i, _ in p]), np.array([c for _, c in p], float)) for w, p in post.items()}

    def idf(self, w: str) -> float:
        df = len(self.post[w][0]) if w in self.post else 0
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def score(self, q: list[str]) -> np.ndarray:
        """Per document, 0..1: weight of the question's words found here / weight of all of them.
        A word that is nowhere in the collection has the highest weight, so a question about
        something the lectures never mention scores low everywhere, as it should."""
        out, best = np.zeros(self.n), 0.0
        for w in dict.fromkeys(q):
            idf = self.idf(w)
            best += idf
            if w in self.post:
                i, c = self.post[w]
                sat = c * (self.K1 + 1) / (c + self.K1 * (1 - self.B + self.B * self.len[i] / self.avg))
                out[i] += idf * np.minimum(sat, 1.0)  # capped, so repeating a word cannot exceed "found"
        return out / best if best else out


# ---------- embeddings ----------

def slug(model: str) -> str:
    return model.split("/")[-1].lower()


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class Embedder:
    """Open multilingual models by name, with every vector cached by text hash.

    The model is only loaded when a text is not in the cache, so `eval/run.py` needs neither the
    download nor torch once the cache is committed. Vectors are stored as float16: the ranking is
    the same and the file is half the size.
    """
    PREFIX = {  # (question, passage): E5 was trained with these words in front and is worse without
        "intfloat/multilingual-e5-small": ("query: ", "passage: "),
        "intfloat/multilingual-e5-base": ("query: ", "passage: "),
        "BAAI/bge-m3": ("", ""),
        "bharatgenai/Param2-Embedding-1.4B": ("", ""),  # check its card before trusting numbers
    }

    def __init__(self, model: str = frozen.DENSE_MODEL):
        if model not in self.PREFIX:
            raise ValueError(f"unknown embedding model {model!r}; have {sorted(self.PREFIX)}")
        self.model, self._net = model, None
        self.npy, self.keys_file = EMB_CACHE / f"{slug(model)}.npy", EMB_CACHE / f"{slug(model)}.keys.json"
        self.rows: dict[str, int] = {}
        self.vecs = None
        if self.npy.exists() and self.keys_file.exists():
            self.vecs = np.load(self.npy)
            keys = json.loads(self.keys_file.read_text())
            if len(keys) != len(self.vecs):
                raise RuntimeError(f"{self.npy} and its key file disagree; delete both and rebuild")
            self.rows = {k: i for i, k in enumerate(keys)}

    def _load(self):
        if self._net is None:
            import torch
            from sentence_transformers import SentenceTransformer

            torch.set_num_threads(int(os.environ.get("SHYAMPATT_THREADS", 3)))
            token = os.environ.get("HF_TOKEN")
            if self.model.startswith("bharatgenai/") and not token:
                raise RuntimeError(f"{self.model} is gated: accept its terms on Hugging Face and set HF_TOKEN")
            opts = dict(device="cpu", token=token, trust_remote_code=self.model.startswith("bharatgenai/"))
            try:  # files already on this machine: no network, and seconds instead of half a minute
                self._net = SentenceTransformer(self.model, local_files_only=True, **opts)
            except Exception:
                self._net = SentenceTransformer(self.model, **opts)
            self._net.max_seq_length = min(self._net.max_seq_length or 512, 512)
        return self._net

    def encode(self, texts: list[str], query: bool = False, save: bool = True) -> np.ndarray:
        """Unit vectors, one row per text. save=False for visitors' questions: they stay in memory."""
        full = [self.PREFIX[self.model][0 if query else 1] + t for t in texts]
        keys = [text_hash(t) for t in full]
        new = {k: t for k, t in zip(keys, full) if k not in self.rows}
        if new:
            v = self._load().encode(list(new.values()), batch_size=32, normalize_embeddings=True,
                                    show_progress_bar=False).astype(np.float16)
            if not save:
                extra = dict(zip(new, v))
                return np.stack([extra[k] if k in extra else self.vecs[self.rows[k]] for k in keys]).astype(np.float32)
            base = 0 if self.vecs is None else len(self.vecs)
            self.vecs = v if self.vecs is None else np.concatenate([self.vecs, v])
            self.rows.update({k: base + i for i, k in enumerate(new)})
            EMB_CACHE.mkdir(parents=True, exist_ok=True)
            np.save(self.npy, self.vecs)
            self.keys_file.write_text(json.dumps(list(self.rows)))
        if not keys:
            return np.zeros((0, 1), np.float32)
        return self.vecs[[self.rows[k] for k in keys]].astype(np.float32)


# ---------- files ----------

def load_moments(path: Path | None = None) -> list[dict]:
    path = path or INDEX / "moments.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines() if x] if path.exists() else []


def collect(specs: list[tuple[str, str | None]], speech: bool = True, live: bool | None = None,
            lecs: list[str] | None = None) -> tuple[list[dict], list[dict]]:
    """Moments of every ready lecture for each (reader, prompt), plus captions. -> (moments, reports)"""
    moments, reports = [], []
    for c in readers.ready_lectures():
        if lecs is not None and c["lec_id"] not in lecs:
            continue
        for n, (rd, pr, *image) in enumerate(specs):  # (reader, prompt[, image])
            ms, rep = notes.board_moments(c["lec_id"], rd, pr, live, *image)
            if n:  # ids stay unique when a second reader is indexed beside the first
                for m in ms:
                    m["id"] += f"~{rd}" + (f"-{pr}" if pr else "")
            moments += ms
            reports.append(rep)
        if speech:
            moments += notes.speech_moments(c["lec_id"])
    return moments, reports


def build(specs: list[tuple[str, str | None]], model: str | None = frozen.DENSE_MODEL,
          live: bool | None = False) -> list[dict]:
    """Write index/moments.jsonl and the embeddings with their sidecar. Returns the reading reports."""
    moments, reports = collect(specs, live=live)
    INDEX.mkdir(parents=True, exist_ok=True)
    (INDEX / "moments.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in moments))
    if model:
        vecs = Embedder(model).encode([m["md"] for m in moments])
        np.save(INDEX / f"embeddings.{slug(model)}.npy", vecs.astype(np.float16))
        (INDEX / f"embeddings.{slug(model)}.json").write_text(json.dumps(
            {"model": model, "ids": [m["id"] for m in moments], "hashes": [text_hash(m["md"]) for m in moments]}))
    return reports


def load_embeddings(moments: list[dict], model: str) -> np.ndarray:
    """Row i belongs to moment i, or this raises: a stale row would silently answer with the text
    of another board."""
    side = INDEX / f"embeddings.{slug(model)}.json"
    if not side.exists():
        raise RuntimeError(f"no embeddings for {model}; run: python -m shyampatt build-index --model {model}")
    s = json.loads(side.read_text())
    if s["ids"] != [m["id"] for m in moments] or s["hashes"] != [text_hash(m["md"]) for m in moments]:
        raise RuntimeError(f"embeddings for {model} do not match moments.jsonl; run build-index again")
    return np.load(INDEX / f"embeddings.{slug(model)}.npy").astype(np.float32)


__all__ = ["BM25", "Embedder", "build", "collect", "load_moments", "load_embeddings", "query_tokens", "slug"]
