"""Readings of keyframes -> moments: what was written, where, and from when to when.

A lecturer writes on, so frame after frame repeats what was already there. Searching raw frames
would return the same line ten times; this file keeps each piece of writing once, with the span of
time it was on screen and every keyframe that shows it.

Two rules here protect the evaluation from flattering us:
- writing that disappears and comes back later becomes a NEW moment. Stretching the first one over
  the gap would give it a span of half the lecture, which would overlap any answer;
- running headers and footers, which are on screen all the time, are dropped for the same reason.
"""
from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache

from . import readers
from .textnorm import normalise, tokens

# Two blocks are the same writing above this similarity. See `similar`. Chosen by looking at pairs
# of Tesseract readings of consecutive keyframes: re-readings of one line differ by a few letters,
# while two different bullets of one slide share well under half their words.
SAME = 0.75
# Seconds a block may vanish (lecturer walks in front, a short cut to the face) and still be "it".
# At 45 s, an agenda slide shown twice with another slide between became one moment that claimed the
# time of the slide in the middle as well.
MAX_GAP = 10.0
# A block on this share of ALL keyframes, in a lecture with at least RUNNING_MIN of them, is page
# furniture. Real writing on an accumulating sheet does not survive half a lecture.
RUNNING_SHARE, RUNNING_MIN = 0.5, 8

# Whole blocks that are never lecture content. Every pattern must match the ENTIRE normalised block,
# so a sentence that merely mentions NPTEL or an institute is kept.
STOP_BLOCKS = [re.compile(p + r"\Z") for p in (
    r"(?:nptel|swayam|nptel online certification courses?|nptel swayam|swayam nptel)(?: \d+)?",  # channel logo
    r"(?:www )?(?:nptel|swayam(?: gov)?)(?: (?:ac|iitm|gov))* in(?: \w+)?",  # its web address
    r"national programme? on technology enhanced learning",
    r"free online education(?: swayam)?(?: .{0,20})?",  # Swayam's opening card
    r"(?:watch later|share|subscribe|more videos|press esc to exit full screen|copy link|play|pause)",  # player
    r"(?:slide |page )?\d+(?: (?:of )?\d+)?",  # bare page numbers "12 / 40"
)]

# The banner under most course videos, read in any order and with specks in between. A block is
# banner when every word of three or more letters is from this list and NPTEL's own words are there.
BANNER = set("nptel swayam online certification course courses iit indian institute technology science kharagpur bombay "
             "madras kanpur delhi roorkee guwahati bangalore the and".split())
# The menu bar of the drawing program some lecturers write in. Four of these in one block is a menu.
MENU = {"file", "edit", "view", "insert", "actions", "tools", "help", "format", "window"}
BANNER_KEY = {"nptel", "certification", "iit", "institute"}


# ---------- one reading -> blocks ----------

_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*)$")
_LIST = re.compile(r"^\s*(?:[-*+•▪●➢❖]|\(?\d{1,2}[.)]|\(?[a-z][.)])\s+\S")
_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_MATH_ENV = re.compile(r"^\s*\\begin\{(equation|align|gather|eqnarray|multline)\*?\}")
_FENCE = re.compile(r"^\s*```\w*\s*$")


def parse_blocks(md: str) -> list[dict]:
    """Split Markdown (with HTML tables and LaTeX) into [{kind, md}]. Plain OCR text works too:
    it simply has no headings or formulas, and blank lines separate its paragraphs."""
    blocks: list[dict] = []
    buf: list[str] = []
    kind = "text"

    def flush():
        nonlocal buf, kind
        text = "\n".join(buf).strip()
        if text:
            # A paragraph that is one inline formula and nothing else is a formula.
            k = "formula" if kind == "text" and re.fullmatch(r"\$[^$]+\$[.,]?", text) else kind
            blocks.append({"kind": k, "md": text})
        buf, kind = [], "text"

    def until(lines, i, end: re.Pattern, k):
        """Collect lines up to the one matching `end`. If it never comes (a reading that was cut
        off), stop at a blank line instead, so that one missing "$$" cannot swallow the page."""
        nonlocal buf, kind
        flush()
        kind = k
        j = next((j for j in range(i, len(lines)) if end.search(lines[j][2:] if j == i else lines[j])), None)
        if j is None:
            j = next((j - 1 for j in range(i + 1, len(lines)) if not lines[j].strip()), len(lines) - 1)
        buf = lines[i:j + 1]
        flush()
        return j + 1

    lines = md.replace("\r", "").split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s or _FENCE.match(ln):
            flush()
        elif s.startswith("$$"):
            i = until([*lines[:i], s, *lines[i + 1:]], i, re.compile(r"\$\$"), "formula"); continue
        elif s.startswith("\\["):
            i = until([*lines[:i], s, *lines[i + 1:]], i, re.compile(r"\\\]"), "formula"); continue
        elif _MATH_ENV.match(ln):
            i = until(lines, i, re.compile(r"\\end\{(?:equation|align|gather|eqnarray|multline)"), "formula"); continue
        elif re.match(r"<table", s, re.I):
            i = until(lines, i, re.compile(r"</table>", re.I), "table"); continue
        elif _HEADING.match(ln):
            flush(); kind = "heading"; buf = [s]; flush()
        elif _TABLE_ROW.match(ln):
            if kind != "table":
                flush(); kind = "table"
            buf.append(ln)
        elif _LIST.match(ln):
            if kind != "list":
                flush(); kind = "list"
            buf.append(ln)
        else:
            if kind == "table":  # the table ended without a blank line
                flush()
            buf.append(ln)  # also a wrapped line of a list item
        i += 1
    flush()
    return blocks


def is_noise(kind: str, plain: str, md: str = "") -> bool:
    """Channel furniture, and specks: OCR of a face or a texture gives lone letters and dashes."""
    if any(p.match(plain) for p in STOP_BLOCKS):
        return True
    toks = plain.split()
    long = {t for t in toks if len(t) >= 3}
    if long & BANNER_KEY and long <= BANNER or len(long & MENU) >= 4:
        return True
    if kind in ("formula", "table"):
        return not plain
    if any((len(t) >= 3 and not t[0].isdigit()) or t > "\u0900" for t in toks):
        return False
    # Only short bits left. With a relation between them it is a formula ("y = m x + c"); without
    # one it is axis ticks, or the icons of an annotation toolbar read as "ep 2 5 7 9 o".
    return not (len(toks) >= 2 and re.search(r"[=<>≤≥≈∝→]|\\(?:leq?|geq?|approx|to|in|sim)\b", md))


def _another_word(only_a: list[str], only_b: list[str]) -> bool:
    """True if each side has a real word that is not a misreading of anything on the other side:
    "at constant air mass flow" / "with variable air mass flow" are two slides, not one."""
    def alone(xs, ys):
        return any(len(x) >= 4 and x.isalpha() and all(SequenceMatcher(None, x, y).ratio() < 0.6 for y in ys) for x in xs)
    return alone(only_a, only_b) and alone(only_b, only_a)


@lru_cache(maxsize=200_000)
def _parts(s: str) -> tuple[list[str], Counter, list[str], Counter]:
    """(words, word counts, the words that start with a digit, letter counts) of one text."""
    words = s.split()
    return words, Counter(words), [t for t in words if t[0].isdigit()], Counter(s)


def _shared(a: Counter, b: Counter) -> int:
    if len(b) < len(a):
        a, b = b, a
    return sum(min(n, b[k]) for k, n in a.items() if k in b)


def similar(a: str, b: str) -> float:
    """0..1 on normalised text. The larger of token overlap (robust to re-ordered table cells) and
    character similarity (robust to one misread letter per word, which ruins token overlap).

    Callers only ask whether the answer reaches SAME. Below SAME the value is a lower bound: the slow
    comparison is skipped as soon as it cannot reach SAME any more. A lecture needs about a hundred
    thousand of these, and nearly all are pairs that have nothing to do with each other."""
    if a == b:
        return 1.0
    ta, ca, da, la = _parts(a)
    tb, cb, db, lb = _parts(b)
    inter = _shared(ca, cb)
    union = len(ta) + len(tb) - inter
    jac = inter / union if union else 0.0
    if jac >= SAME and min(len(ta), len(tb)) >= 12:
        return jac  # a paragraph; one word more or less does not make it another one
    # Numbers decide: "Example 3" and "Example 4", or two rows of a table, are different writing
    # although nearly every character agrees.
    if da != db:
        return min(jac, SAME - 0.01)
    # ratio() is twice the letters matched IN ORDER over all letters, so the letters in common, in
    # any order, bound it from above.
    if jac < SAME and 2 * _shared(la, lb) < SAME * (len(a) + len(b)):
        return jac
    score = max(jac, SequenceMatcher(None, a, b, autojunk=False).ratio())
    if score >= SAME and _another_word(list((ca - cb).elements()), list((cb - ca).elements())):
        return min(jac, SAME - 0.01)
    return score


# ---------- a lecture's readings -> moments ----------

def dedupe(frames: list[tuple[dict, list[dict]]]) -> tuple[list[dict], int]:
    """frames: [(keyframe, blocks with "plain")] in time order. Returns (entries, n_running_dropped).

    entry = {kind, md, plain, t0, t1, kf, t, kfs, first: (idx, block number)}; `kf` is the LAST
    keyframe showing the block and `md` its reading there, so the text always belongs to the
    picture shown beside it, and that picture is the fullest state of the board.
    """
    entries: list[dict] = []
    for kf, blocks in frames:
        live = [e for e in entries if kf["t0"] - e["t1"] <= MAX_GAP]
        used: set[int] = set()  # one entry absorbs at most one block per frame
        seen: set[str] = set()
        for n, b in enumerate(blocks):
            if b["plain"] in seen:  # a reader stuck in a loop, or a line shown twice in one frame
                continue
            seen.add(b["plain"])
            best, score = None, SAME
            for e in live:
                if id(e) not in used and (s := similar(e["plain"], b["plain"])) >= score:
                    best, score = e, s
                    if s == 1.0:
                        break
            if best is not None:
                used.add(id(best))
                best.update(kind=b["kind"], md=b["md"], plain=b["plain"], t1=max(best["t1"], kf["t1"]),
                            kf=kf["idx"], t=kf["t"], kfs=best["kfs"] + [kf["idx"]])
            else:
                entries.append({"kind": b["kind"], "md": b["md"], "plain": b["plain"], "t0": kf["t0"],
                                "t1": kf["t1"], "kf": kf["idx"], "t": kf["t"], "kfs": [kf["idx"]],
                                "first": (kf["idx"], n)})
    if len(frames) < RUNNING_MIN:
        return entries, 0
    # Page furniture: count keyframes over all runs of the same text. It may vanish and return, and
    # OCR spells a small footer differently every time, so alike is enough.
    groups: list[tuple[str, set[int], list[dict]]] = []
    for e in entries:
        g = next((g for g in groups if similar(g[0], e["plain"]) >= SAME), None)
        if g is None:
            groups.append(g := (e["plain"], set(), []))
        g[1].update(e["kfs"])
        g[2].append(e)
    drop = {id(e) for _, kfs, es in groups if len(kfs) >= RUNNING_SHARE * len(frames) for e in es}
    keep = [e for e in entries if id(e) not in drop]
    return keep, len(entries) - len(keep)


def board_moments(lec: str, reader: str, prompt: str | None = None, live: bool | None = None,
                  image: str = "recorded") -> tuple[list[dict], dict]:
    """(moments, report). The report says how many keyframes had no reading; show it."""
    got = readers.read_lecture(lec, reader, prompt, live, image=image)
    frames, raw, noise = [], 0, 0
    for kf in sorted(readers.readable(lec), key=lambda k: k["t0"]):
        r = got["readings"].get(kf["idx"])
        if r is None:
            continue
        blocks = []
        for b in parse_blocks(r["text"]):
            raw += 1
            b["plain"] = normalise(b["md"])
            if is_noise(b["kind"], b["plain"], b["md"]):
                noise += 1
            else:
                blocks.append(b)
        frames.append((kf, blocks))
    entries, running = dedupe(frames)
    any_r = next(iter(got["readings"].values()), None)
    out = [{"id": f"{lec}:{e['first'][0]}:{e['first'][1]}", "lec": lec, "kf": e["kf"],
            "t0": e["t0"], "t1": e["t1"], "source": "board", "reader": any_r["reader"], "prompt": any_r["prompt"],
            "kind": e["kind"], "md": e["md"], "plain": e["plain"], "t": e["t"], "kfs": e["kfs"]} for e in entries]
    report = {"lec": lec, "reader": readers.DISPLAY[reader], "prompt": any_r["prompt"] if any_r else prompt,
              "keyframes": got["total"], "missing": len(got["missing"]), "blocks_read": raw, "noise_dropped": noise,
              "running_dropped": running, "moments": len(out),
              "looped": len(got["looped"]),
              "cut_off": sum(r.get("finish") == "length" for r in [*got["readings"].values(), *got["looped"].values()])}
    return out, report


def speech_moments(lec: str) -> list[dict]:
    """Caption passages. They have no keyframe: `kf` is null and the interface shows no picture."""
    out = []
    for i, s in enumerate(readers.speech(lec)):
        plain = normalise(s["text"])
        if plain:
            out.append({"id": f"{lec}:s{i}:0", "lec": lec, "kf": None, "t0": s["t0"], "t1": s["t1"],
                        "source": "speech", "reader": "captions", "prompt": None, "kind": "text",
                        "md": s["text"], "plain": plain, "t": s["t0"], "kfs": []})
    return out
