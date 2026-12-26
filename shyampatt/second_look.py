"""Second look: Patram reads the best boards again, this time knowing the question.

Why this exists: on the development lectures no search score could tell a question the lectures
answer from one they only come near (area under the curve 0.43 to 0.59, where 0.5 is a coin toss).
A threshold on the score therefore cannot say "not found" honestly.

So the search only proposes. For each question the first few boards are shown to the reader once
more with the question beside them, and it must copy the line that shows what was asked. A board
counts only if it can. When none does, the answer is "not found".

    search -> up to LOOKS boards -> Patram: "copy the line that shows it" -> line found on the board? -> result

The copied line is then compared with what Patram read on that board the first time, when it did not
know the question. A line that is not in the first reading was made up to please the question.
"""
from __future__ import annotations

import math
import re

from . import reader, readers
from .textnorm import normalise

LOOKS = 3  # boards looked at per question
MAX_TOKENS = 160  # one line, not a page

# Two ways of asking; the choice between them is made on development lectures only.
PROMPTS = {
    # Close to what the model does all day: copying text. "Not there" is just another thing to write.
    "copy": ("A student is looking for this in a lecture: {q}\n"
             "Copy the one line, formula or label from this board that shows it, exactly as written. "
             "If this board does not show it, reply only: NOT ON THIS BOARD"),
    # A structured answer with an explicit yes or no before the evidence.
    "json": ("A student is looking for this in a lecture: {q}\n"
             "Does this board itself show it, and not only a related topic? "
             'Reply with JSON only: {{"shown": true or false, "line": "the line, formula or label on the board that '
             'shows it, copied exactly, or null"}}'),
}


def prompt(question: str, style: str) -> str:
    return PROMPTS[style].format(q=" ".join(question.split()))


# ---------- which boards to look at ----------

def frame_at(lec: str, t: float) -> dict | None:
    """The keyframe on screen at second t, if it has writing on it."""
    for k in readers.readable(lec):
        if any(a <= t < b for a, b in k.get("visible") or [[k["t0"], k["t1"]]]):
            return k
    return None


def boards(searcher, question: str, lec: str | None = None, exclude: tuple = (), save_query: bool = False,
           k: int = LOOKS, sources: str = "both") -> list[tuple[str, dict, float]]:
    """Up to k different boards as (lecture, keyframe, search score), best first.

    What was said counts too: a caption passage stands for the board that was up while it was spoken.
    """
    out, seen = [], set()
    for r in searcher.rank(question, 20, sources, lec=lec, exclude=exclude, save_query=save_query):
        m = searcher.m[r["i"]]
        if m["kf"] is not None:
            kf = next((k for k in readers.keyframes(m["lec"]) if k["idx"] == m["kf"]), None)
        else:
            kf = frame_at(m["lec"], (m["t0"] + m["t1"]) / 2)
        if kf is None or (m["lec"], kf["idx"]) in seen:
            continue
        seen.add((m["lec"], kf["idx"]))
        out.append((m["lec"], kf, r["score"]))
        if len(out) == k:
            break
    return out


# ---------- what the reader said ----------

def look(lec: str, kf: dict, question: str, style: str, model: str = "patram", live: bool | None = False) -> dict:
    """{"shown", "line", "raw"} for one board. Replays the stored answer unless `live`."""
    text = prompt(question, style)
    sha = readers.picture_sha(lec, kf, "prepared")
    r = None if live else reader.cached([sha], text, MAX_TOKENS, model, sure=True)
    if r is None:
        if live is False:
            raise reader.NotCached(f"no stored second look: {model} {lec} {kf['idx']} {question[:60]!r}")
        r = reader.ask([readers.picture(lec, kf, "prepared")], text, MAX_TOKENS, live, model, sure=True)
    return {**parse(r["text"] or "", style), "p": confidence(r.get("first_tokens") or [], style),
            "raw": r["text"], "seconds": r["seconds"]}


def confidence(tokens: list[dict], style: str) -> float:
    """How likely the reader found "yes, it is on this board", 0 to 1, from its first tokens.

    json: at the first token that is true or false, the share of the yes tokens among yes and no.
    copy: one minus the chance of starting with NOT (of "NOT ON THIS BOARD")."""
    def share(top, yes, no):
        y = sum(math.exp(p) for t, p in top if t.strip(' "').lower() in yes)
        n = sum(math.exp(p) for t, p in top if t.strip(' "').lower() in no)
        return y / (y + n) if y + n else None

    if style == "copy":
        return 1.0 - sum(math.exp(p) for t, p in tokens[0]["top"] if t.strip().upper() in ("NOT", "NO", "N")) if tokens else 0.0
    for t in tokens:
        if t["token"].strip(' "').lower() in ("true", "false", "yes", "no"):
            return share(t["top"], ("true", "yes"), ("false", "no")) or 0.0
    return 0.0


def parse(text: str, style: str) -> dict:
    """An answer that follows neither form is "not shown": a doubtful board must not become a result."""
    text = re.sub(r"^\s*```\w*\s*|\s*```\s*$", "", text.strip())
    if style == "copy":
        said_no = re.search(r"not\s+on\s+this\s+board", text, re.I)
        line = "" if said_no else text.strip()
        return {"shown": bool(line), "line": line or None}
    m = re.search(r'"shown"\s*:\s*"?(true|false|yes|no)', text, re.I)
    # The line often holds LaTeX. json.loads would refuse "\alpha" and, worse, quietly turn "\frac" into a
    # form feed and "\theta" into a tab, so the text is taken by pattern and never decoded as JSON.
    g = re.search(r'"line"\s*:\s*"(.*?)"\s*(?:\}|,\s*"|$)', text, re.S)
    line = g.group(1).replace("\\\\", "\\").replace('\\"', '"').strip() if g else None
    line = line if line and line.lower() not in ("null", "none") else None
    return {"shown": bool(m and m.group(1).lower() in ("true", "yes") and line), "line": line}


def support(line: str | None, first_reading: str) -> float:
    """Share of the copied line's tokens that were in the first reading of the same board, 0 to 1."""
    want = normalise(line or "").split()
    have = set(normalise(first_reading).split())
    return sum(w in have for w in want) / len(want) if want else 0.0
