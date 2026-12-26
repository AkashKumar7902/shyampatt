"""NPTEL's own human transcript (data/lectures/<lec>/transcript.pdf) as timed passages.

    python -m shyampatt.transcript      # writes eval/transcripts/<lec>.json (needs pdftotext)

The PDF marks slide changes with "(Refer Slide Time: mm:ss)"; a passage is the speech between two
marks. That is all the timing there is, so a passage can be minutes long. A transcript without such
marks cannot be timed and is not used. eval/run.py reads the committed JSON, not the PDF.
"""
from __future__ import annotations

import json
import re
import subprocess

from . import readers
from .textnorm import normalise

OUT = readers.ROOT / "eval" / "transcripts"
MARK = re.compile(r"\(\s*Refer\s+Slide\s+Time\s*:\s*(\d{1,3})\s*:\s*(\d{2})(?:\s*:\s*(\d{2}))?\s*\)", re.I)
UNHEARD = re.compile(r"\(\(\s*Refer\s+Time\s*:[^)]*\)\)", re.I)  # "((Refer Time: 12:34))": a word not made out
PAGE_NUMBER = re.compile(r"^\s*\d{1,3}\s*$")


def parse(layout: str, duration: float) -> list[dict]:
    """`layout` is "pdftotext -layout" output. -> [{t0, t1, text}] in time order, [] without marks."""
    lines = [x for x in layout.replace("\f", "\n").split("\n") if not PAGE_NUMBER.match(x)]
    # The title block (course, professor, institute, lecture) is centred, i.e. deeply indented.
    while lines and (not lines[0].strip() or len(lines[0]) - len(lines[0].lstrip()) >= 8):
        lines.pop(0)
    parts = MARK.split(UNHEARD.sub(" ", "\n".join(lines)))
    if len(parts) == 1:
        return []
    starts, texts = [0.0], parts[0::4]
    for a, b, c in zip(parts[1::4], parts[2::4], parts[3::4]):
        t = int(a) * 3600 + int(b) * 60 + int(c) if c else int(a) * 60 + int(b)
        starts.append(max(float(t), starts[-1]))  # a mistyped mark must not run time backwards
    ends = starts[1:] + [max(duration, starts[-1])]
    return [{"t0": a, "t1": b, "text": " ".join(x.split())} for a, b, x in zip(starts, ends, texts) if x.strip()]


def passages(lec: str) -> list[dict]:
    p = OUT / f"{lec}.json"
    return json.loads(p.read_text()) if p.exists() else []


def moments(lec: str) -> list[dict]:
    """The same shape as notes.speech_moments, so the same ranker searches them."""
    return [{"id": f"{lec}:t{i}:0", "lec": lec, "kf": None, "t0": s["t0"], "t1": s["t1"], "source": "speech",
             "reader": "nptel-transcript", "prompt": None, "kind": "text", "md": s["text"], "plain": plain,
             "t": s["t0"], "kfs": []}
            for i, s in enumerate(passages(lec)) if (plain := normalise(s["text"]))]


def main() -> None:
    for c in readers.catalog():
        lec = c["lec_id"]
        pdf = readers.LECTURES / lec / "transcript.pdf"
        if not pdf.exists():
            continue
        raw = subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", str(pdf), "-"], check=True,
                             capture_output=True, text=True).stdout
        duration = c.get("duration_s") or max((s["t1"] for s in readers.speech(lec)), default=0)
        got = parse(raw, float(duration))
        if not got:
            print(f"{lec}: NOT usable, no 'Refer Slide Time' marks")
            (OUT / f"{lec}.json").unlink(missing_ok=True)
            continue
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{lec}.json").write_text(json.dumps(got, ensure_ascii=False, indent=1) + "\n")
        # Is it this video's transcript, on this video's clock? Share of each passage's words that the
        # captions also have between the same two marks.
        hit = total = 0
        for p in got:
            said = {w for s in readers.speech(lec) if s["t0"] <= p["t1"] + 30 and s["t1"] >= p["t0"] - 30
                    for w in normalise(s["text"]).split()}
            words = normalise(p["text"]).split()
            hit, total = hit + sum(w in said for w in words), total + len(words)
        span = sorted(p["t1"] - p["t0"] for p in got)[len(got) // 2]
        print(f"{lec}: {len(got)} passages, median {span:.0f} s, last mark {got[-1]['t0']:.0f} of {duration:.0f} s; "
              f"{100 * hit / max(total, 1):.0f}% of its words are in the captions at the same time")


if __name__ == "__main__":
    main()
