"""Rank moments for a question.

score = W_LEX * lex + (1 - W_LEX) * dense      (constants in frozen.py, chosen on dev lectures;
                                                W_LEX shrinks for a question in Devanagari)

A weighted sum, not reciprocal-rank fusion: RRF only knows the order, so its best score is the same
for a perfect match and for the least bad of nothing, and "not found" could not be decided from it.
Board and caption moments keep separate word statistics; adding captions to the index therefore
does not change how boards are ranked, and the system in the evaluation is the one in the product.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import frozen, index, readers
from .textnorm import query_tokens


_EMBEDDERS: dict = {}


def embedder(model: str) -> index.Embedder:
    """One per model and process. Each Embedder rewrites the whole vector cache when it saves, so two
    of them would drop each other's rows, and a replay without the model would then fail."""
    key = (model, index.EMB_CACHE)
    if key not in _EMBEDDERS:
        _EMBEDDERS[key] = index.Embedder(model)
    return _EMBEDDERS[key]


def same_board(a: dict, b: dict) -> bool:
    """One picture shows both, or they were on screen together for most of the shorter one's time.
    The second test is for slides that build up: their stages are separate keyframes, and a student
    who gets four stages of one slide as four results has been given one result."""
    if a["lec"] != b["lec"]:
        return False
    if a["kf"] in b["kfs"] or b["kf"] in a["kfs"]:
        return True
    both = min(a["t1"], b["t1"]) - max(a["t0"], b["t0"])
    return both > 0.5 * min(a["t1"] - a["t0"], b["t1"] - b["t0"])


class Searcher:
    def __init__(self, moments: list[dict], model: str | None = frozen.DENSE_MODEL, vecs: np.ndarray | None = None,
                 w_lex: float | None = None, w_state: float | None = None, threshold: float | None = None):
        self.m = moments
        self.w_lex = 1.0 if model is None else (frozen.W_LEX if w_lex is None else w_lex)
        self.w_state = frozen.W_STATE if w_state is None else w_state
        self.threshold = frozen.THRESHOLD if threshold is None else threshold
        self.model = model
        self.catalog = {c["lec_id"]: c for c in readers.catalog()}
        self.files = {}  # lec -> {keyframe idx: file}
        self.source = np.array([m["source"] for m in moments], dtype=object)
        self.reader = np.array([m["reader"] for m in moments], dtype=object)
        self.lec = np.array([m["lec"] for m in moments], dtype=object)
        toks = [m["plain"].split() for m in moments]

        # Everything on the same board, for the board-level word match: a question often joins the
        # heading of a slide with a word from its third line. Readers are kept apart.
        by_kf: dict[tuple, list[int]] = {}
        for i, m in enumerate(moments):
            for k in m["kfs"]:
                by_kf.setdefault((m["lec"], m["reader"], m["prompt"], k), []).append(i)

        self.parts = []  # (row numbers, BM25 on blocks, BM25 on whole boards or None)
        for key in dict.fromkeys(zip(self.source, self.reader, (m["prompt"] for m in moments))):
            rows = np.array([i for i, m in enumerate(moments) if (m["source"], m["reader"], m["prompt"]) == key])
            state = None
            if key[0] == "board":
                state = index.BM25([[t for j in by_kf[(moments[i]["lec"], key[1], key[2], moments[i]["kf"])]
                                     for t in toks[j]] for i in rows])
            self.parts.append((rows, index.BM25([toks[i] for i in rows]), state))

        self.embedder = embedder(model) if model else None
        self.vecs = None
        if model:
            self.vecs = self.embedder.encode([m["md"] for m in moments]) if vecs is None else vecs

    @classmethod
    def load(cls, model: str | None = frozen.DENSE_MODEL) -> "Searcher":
        ms = index.load_moments()
        if not ms:
            raise RuntimeError("index/moments.jsonl is missing or empty; run: python -m shyampatt build-index")
        return cls(ms, model, index.load_embeddings(ms, model) if model else None)

    # ---------- scoring ----------

    def scores(self, q: str, save_query: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(score, lex, dense) for every moment."""
        qt = query_tokens(q)
        lex = np.zeros(len(self.m))
        for rows, block, state in self.parts:
            s = block.score(qt)
            if state is not None:
                s = (1 - self.w_state) * s + self.w_state * state.score(qt) * (s > 0)
                # (s > 0): the board's words support a block that itself matches; they do not lift
                # every unrelated line of that board into the results.
            lex[rows] = s
        dense = np.zeros(len(self.m))
        if self.model and len(self.m):
            lo, hi = frozen.DENSE_RANGE[self.model]
            cos = self.vecs @ self.embedder.encode([q], query=True, save=save_query)[0]
            dense = np.clip((cos - lo) / (hi - lo), 0, 1)
        w = self.word_weight(qt)
        return w * lex + (1 - w) * dense, lex, dense

    def word_weight(self, qt: list[str]) -> float:
        """W_LEX, less for a question in another script. A Hindi question cannot share a word with
        an English slide, so the words' share of the score would be a fixed zero and every Hindi
        question would come back "not found". Words the collection does hold always count."""
        if self.model is None or not qt:
            return self.w_lex
        usable = sum(t.isascii() or any(t in b.post for _, b, _ in self.parts) for t in qt)
        return self.w_lex * usable / len(qt)

    def rank(self, q: str, k: int = 10, sources: str = "both", reader: str | None = None, lec: str | None = None,
             exclude: tuple = (), save_query: bool = False) -> list[dict]:
        """Top k as [{i, score, lex, dense, also: [row numbers]}]; one board state appears once, as
        its best block, with the other matching blocks of that board under `also`."""
        score, lex, dense = self.scores(q, save_query)
        ok = np.ones(len(self.m), bool)
        if sources != "both":
            ok &= self.source == sources
        if reader:
            ok &= (self.reader == reader) | (self.source == "speech")
        if lec:
            ok &= self.lec == lec
        for x in exclude:
            ok &= self.lec != x
        out: list[dict] = []
        for i in np.argsort(-np.where(ok, score, -1), kind="stable"):
            if not ok[i] or score[i] <= 0:
                break
            m = self.m[i]
            home = None
            if m["source"] == "board":
                for r in out:
                    b = self.m[r["i"]]
                    if b["source"] == "board" and b["reader"] == m["reader"] and same_board(b, m):
                        home = r
                        break
            if home is not None:
                if len(home["also"]) < 3 and lex[i] > 0:
                    home["also"].append(int(i))
                continue
            if len(out) == k:
                break
            out.append({"i": int(i), "score": float(score[i]), "lex": float(lex[i]), "dense": float(dense[i]), "also": []})
        return out

    # ---------- the contract's /api/search ----------

    def _frame(self, m: dict) -> str | None:
        if m["kf"] is None:
            return None
        if m["lec"] not in self.files:
            self.files[m["lec"]] = {k["idx"]: k["file"] for k in readers.keyframes(m["lec"])}
        f = self.files[m["lec"]].get(m["kf"])
        return f"/frames/{m['lec']}/{Path(f).stem}.webp" if f else None

    def _result(self, r: dict, qt: list[str]) -> dict:
        m = self.m[r["i"]]
        words = set(m["plain"].split())
        return {"moment": m, "score": round(r["score"], 4), "lex": round(r["lex"], 4), "dense": round(r["dense"], 4),
                "hits": [w for w in dict.fromkeys(qt) if w in words], "frame": self._frame(m),
                "lecture": self.catalog.get(m["lec"]), "also": [self.m[j] for j in r["also"]]}

    def search(self, q: str, k: int = 10, lec: str | None = None, sources: str = "both",
               reader: str | None = None) -> dict:
        t = time.time()
        qt = query_tokens(q)
        board = self.rank(q, k, "board", reader, lec) if sources != "speech" else []
        spoken = self.rank(q, 3, "speech", None, lec) if sources != "board" else []
        # A weak caption match is not worth showing beside "not found".
        spoken = [r for r in spoken if r["score"] >= self.threshold]
        found = bool(board) and board[0]["score"] >= self.threshold
        return {"q": q, "status": "found" if found else "not_found", "took_ms": round((time.time() - t) * 1000),
                "results": [self._result(r, qt) for r in board], "spoken": [self._result(r, qt) for r in spoken],
                "threshold": self.threshold}
