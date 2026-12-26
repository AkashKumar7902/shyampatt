"""Draft an answer key for handwritten lecture frames, from the pictures alone.

    python scripts/draft_hand_key.py --per-lecture 6          # needs ANTHROPIC_API_KEY; costs money
    python scripts/draft_hand_key.py --lec math-galois --limit 1   # one frame, to look at first

Why this exists: the public benchmark's labels are wrong on many handwritten words, and handwritten
NPTEL lectures have no published text. So the key is made here, before any reader is scored on it.

  * Two closed models transcribe each frame separately. They are a build-time tool for making the key.
    They are not part of the product or of any system being scored, and they never see a reader's
    output (nothing from cache/ is read in this file).
  * Code compares the two drafts. Where they differ, the frame is marked for a person to settle.
  * `checked_by` stays empty until a person has gone through the frame. The evaluation prints how
    many frames a person checked beside every number made with this key.

Frames are drawn with a fixed seed: the lecture is cut into equal stretches of time and one keyframe
that shows writing is drawn from each, so two states of the same sheet are rarely both picked.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
LEC = ROOT / "data" / "lectures"
OUT = ROOT / "eval" / "keys" / "hand_key.json"
SEED = "shyampatt-handkey-v1"
# Handwritten lectures only; typed slides already have a key (the slide PDF's own text).
LECTURES = ["mech-convective-heat", "math-galois", "phys-linear-response", "civil-mechanics-solids",
            "cs-graph-algorithms", "phys-group-theory", "math-linear-algebra", "cs-theory-of-computation"]
DRAFTERS = ["claude-opus-5-6", "claude-sonnet-5-6"]

ASK = """This is one frame of a recorded university lecture. Transcribe what is written by hand or \
printed on the board, slide or paper, for use as an answer key. Accuracy matters more than completeness.

Rules:
- Copy exactly what is there, including the lecturer's own spelling mistakes and wrong formulas. Do not correct, complete or explain.
- One entry in "lines" per written line, top to bottom, left to right. Put mathematics in LaTeX between $ signs; ordinary words stay outside.
- If part of a line is covered by a hand or person, cut off by the frame edge, or too blurred to be sure of, write [hidden] in place of that part. Never guess it from context.
- Skip half-erased chalk left from earlier writing, logos, watermarks and channel names.
- Labels inside a drawing go in "labels", not in "lines".
- If nothing is written, return empty lists.

Reply with only this JSON:
{"writing": "hand" or "typed" or "both" or "none", "lines": ["..."], "labels": ["..."], "unsure": ["any line or label you are not certain of"]}"""


def api(model: str, image: bytes) -> dict:
    """One transcription. Retries when the service is busy; raises on anything else."""
    mime = "image/png" if image[:4] == b"\x89PNG" else "image/jpeg"
    body = {"model": model, "max_tokens": 6000, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": mime, "data": base64.b64encode(image).decode()}},
        {"type": "text", "text": ASK}]}]}
    head = {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}
    for attempt in range(5):
        r = requests.post("https://api.anthropic.com/v1/messages", json=body, headers=head, timeout=300)
        if r.status_code == 200:
            break
        if r.status_code not in (429, 500, 502, 503, 529):
            raise RuntimeError(f"{model}: {r.status_code} {r.text[:300]}")
        time.sleep(8 * (attempt + 1))
    else:
        raise RuntimeError(f"{model}: still busy after 5 tries")
    d = r.json()
    text = "".join(b.get("text", "") for b in d["content"])
    m = re.search(r"\{.*\}", text, re.S)
    if d.get("stop_reason") != "end_turn" or not m:
        raise RuntimeError(f"{model}: unusable reply ({d.get('stop_reason')}): {text[:200]}")
    try:
        out = json.loads(m.group(0))
    except json.JSONDecodeError:  # LaTeX backslashes left single: double the ones JSON does not know
        out = json.loads(re.sub(r'\\(?!["\\/])', r"\\\\", m.group(0)))
    return {"writing": out.get("writing"), "lines": out.get("lines", []), "labels": out.get("labels", []), "unsure": out.get("unsure", []),
            "tokens": [d["usage"]["input_tokens"], d["usage"]["output_tokens"]]}


def pieces(draft: dict) -> list[str]:
    """Words and symbols of a draft, for comparing two drafts (spacing and LaTeX layout ignored)."""
    text = " ".join(draft["lines"] + draft["labels"]).replace("[hidden]", " ")
    text = re.sub(r"\\(left|right|text|mathrm|displaystyle|quad|qquad|dfrac|tfrac)\b", " ", text)
    return re.findall(r"\\[a-zA-Z]+|[A-Za-z]{2,}|\w|[=+\-<>|∫∑]", text)


def agreement(a: dict, b: dict) -> float:
    """Share of words and symbols the two drafts have in common (1.0 = the same multiset)."""
    from collections import Counter
    x, y = Counter(pieces(a)), Counter(pieces(b))
    n = sum(x.values()) + sum(y.values())
    return round(2 * sum((x & y).values()) / n, 3) if n else 1.0


def pick(lec: str, n: int) -> list[dict]:
    """Up to n keyframes of a lecture, one at random (fixed seed) from each equal stretch of its time."""
    kfs = [k for k in json.loads((LEC / lec / "keyframes.json").read_text()) if k["kind"] not in ("talking-head", "title")]
    rng, end = random.Random(f"{SEED}:{lec}"), max(k["t"] for k in kfs) + 1
    out = []
    for i in range(n):
        part = [k for k in kfs if end * i / n <= k["t"] < end * (i + 1) / n and k not in out]
        if part:  # a stretch with no writing gives no frame; the shortfall shows in the printed list
            out.append(rng.choice(part))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-lecture", type=int, default=6)
    ap.add_argument("--lec")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--print", action="store_true", help="show the drafts and save nothing")
    a = ap.parse_args()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set")
    split = {}
    if (ROOT / "eval" / "split.json").exists():
        split = json.loads((ROOT / "eval" / "split.json").read_text())
    jobs = [(lec, k) for lec in ([a.lec] if a.lec else LECTURES) for k in pick(lec, a.per_lecture)][: a.limit]
    done = {(r["lec"], r["image_sha256"]): r for r in (json.loads(OUT.read_text())["frames"] if OUT.exists() else [])}

    def one(job):
        lec, k = job
        image = (LEC / lec / k["file"]).read_bytes()
        sha = hashlib.sha256(image).hexdigest()
        if (lec, sha) in done and not a.print:  # already drafted (and perhaps already corrected): leave it
            return done[(lec, sha)]
        with ThreadPoolExecutor(len(DRAFTERS)) as two:
            drafts = dict(zip(DRAFTERS, two.map(lambda m: api(m, image), DRAFTERS)))
        first, second = (drafts[m] for m in DRAFTERS)
        return {"lec": lec, "idx": k["idx"], "t": k["t"], "file": k["file"], "image_sha256": sha,
                "writing": first["writing"], "lines": first["lines"], "labels": first["labels"],  # the key: starts as the first draft
                "agreement": agreement(first, second), "drafts": drafts, "checked_by": None}

    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(one, jobs))
    used = {m: [sum(r["drafts"][m]["tokens"][i] for r in rows) for i in (0, 1)] for m in DRAFTERS}
    print("tokens in/out:", used)
    for r in rows:
        print(f"{r['lec']:26s} #{r['idx']:<3d} lines {len(r['lines']):2d} labels {len(r['labels']):2d} agreement {r['agreement']:.2f}")
        if a.print:
            print(json.dumps(r["drafts"], ensure_ascii=False, indent=1))
    if not a.print:
        OUT.write_text(json.dumps({"seed": SEED, "drafters": DRAFTERS, "prompt": ASK, "split": split, "frames": rows},
                                  ensure_ascii=False, indent=1))
        print("wrote", OUT)


if __name__ == "__main__":
    main()
