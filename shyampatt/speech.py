"""Turn a WebVTT caption file into ~20-30 s passages of clean, de-duplicated text.

YouTube's automatic captions are "rolling": every cue repeats the previous line
and adds a new one, so a naive join says everything two or three times.
"""

from __future__ import annotations

import html
import re

# Passage length targets, in seconds.
MIN_LEN, SOFT_MAX, HARD_MAX = 20.0, 28.0, 32.0
# A pause this long usually means a topic break; do not glue across it.
GAP_BREAK = 8.0

_TIME = re.compile(r"(\d+):(\d\d):(\d\d)[.,](\d{3})\s+-->\s+(\d+):(\d\d):(\d\d)[.,](\d{3})")
_TAG = re.compile(r"<[^>]*>")
# Stage directions that are not speech. NPTEL transcripts are full of the first.
_NOISE = re.compile(r"\(\s*(?:Refer|Video|Audio|Music)[^)]*\)|\[[^\]]*\]|>>", re.I)


def _seconds(h, m, s, ms) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def _clean(text: str) -> str:
    return " ".join(_NOISE.sub(" ", text).split())


def parse_vtt(vtt: str) -> list[dict]:
    """Return a list of {t0, t1, text} with the rolling repetition removed."""
    # Word-level timing tags only appear in automatic captions, which are the
    # rolling kind. Human captions may legitimately repeat a line ("Yes." "Yes.")
    rolling = "<c>" in vtt
    cues: list[dict] = []
    previous = ""
    # Only truly empty lines separate cues: auto captions contain lines that
    # hold a single space inside a cue.
    for block in re.split(r"\n\n+", vtt.replace("\r", "")):
        lines = block.split("\n")
        for i, line in enumerate(lines):
            match = _TIME.search(line)
            if match:
                break
        else:
            continue  # header, NOTE or STYLE block
        g = match.groups()
        t0, t1 = _seconds(*g[:4]), _seconds(*g[4:])
        new = []
        for raw in lines[i + 1:]:
            text = " ".join(html.unescape(_TAG.sub("", raw)).split())
            if not text:
                continue
            if rolling and text == previous:
                continue
            previous = text
            new.append(text)
        if new:
            cues.append({"t0": t0, "t1": t1, "text": " ".join(new)})

    # Rolling cues overlap the next one; clip so passages do not overlap.
    for a, b in zip(cues, cues[1:]):
        a["t1"] = max(a["t0"], min(a["t1"], b["t0"]))
    return cues


def merge_passages(cues: list[dict]) -> list[dict]:
    """Glue cues into passages of roughly 20-30 s, preferring sentence ends."""
    out: list[dict] = []
    cur: dict | None = None

    def close():
        nonlocal cur
        if cur:
            cur["text"] = _clean(cur["text"])
            if cur["text"]:
                out.append(cur)
        cur = None

    for cue in cues:
        if cur and (cue["t1"] - cur["t0"] > HARD_MAX or cue["t0"] - cur["t1"] > GAP_BREAK):
            close()
        if cur is None:
            cur = {"t0": cue["t0"], "t1": cue["t1"], "text": cue["text"]}
        else:
            cur["t1"] = cue["t1"]
            cur["text"] += " " + cue["text"]
        length = cur["t1"] - cur["t0"]
        if length >= SOFT_MAX or (length >= MIN_LEN and re.search(r"[.?!][\"')]?$", cur["text"])):
            close()
    close()

    # A very short tail reads better attached to the passage before it.
    if len(out) > 1 and out[-1]["t1"] - out[-1]["t0"] < 8 and out[-1]["t1"] - out[-2]["t0"] <= 36:
        tail = out.pop()
        out[-1]["t1"] = tail["t1"]
        out[-1]["text"] += " " + tail["text"]

    for p in out:
        p["t0"], p["t1"] = round(p["t0"], 2), round(p["t1"], 2)
    return out


def vtt_to_passages(vtt: str) -> list[dict]:
    return merge_passages(parse_vtt(vtt))
