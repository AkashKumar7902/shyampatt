"""Which lectures are development and which are held out: eval/split.json, and nothing else.

data/lectures/catalog.json is rewritten when lectures are prepared, so its `split` field is not used.
"""
from __future__ import annotations

import json

from shyampatt import readers


def table() -> dict[str, str]:
    """{lecture id: "dev" | "heldout"}."""
    f = readers.ROOT / "eval" / "split.json"
    d = json.loads(f.read_text())
    out = {lec: s for s in ("dev", "heldout") for lec in d[s]}
    if len(out) != len(d["dev"]) + len(d["heldout"]):
        raise SystemExit(f"{f}: a lecture is listed twice")
    return out


def of(lec: str) -> str:
    """The split of one lecture. An unlisted lecture stops the run: it must not count as dev by silence."""
    t = table()
    if lec not in t:
        raise SystemExit(f"lecture {lec!r} is not in eval/split.json; add it there (and to eval/PREREGISTRATION.md)")
    return t[lec]


def home(q: dict) -> str | None:
    """The lecture a question belongs to. A question with no right answer names it only in its qid."""
    if q.get("about_lecture") or q.get("lec") or q.get("truth"):
        return q.get("about_lecture") or q.get("lec") or q["truth"][0][0]
    # Longest first, in case one id is the start of another.
    return next((x for x in sorted(table(), key=len, reverse=True) if q["qid"].startswith(x + "-")), None)
