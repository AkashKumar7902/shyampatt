"""Does the final answer a reader takes from a tutor's handwriting fall in the official GATE range?

    python eval/score_gate.py            development videos: every rule, to choose one
    python eval/score_gate.py heldout    held-out videos: the rows of ROWS only, after the freeze

Written before any model had read these frames (eval/PREREGISTRATION.md, 26 December, 05:54).

Each video has up to six candidate frames in time order. Each reader was asked, frame by frame, for the
final answer written by hand. A rule turns those into one number for the video, or sends it to review:

    last       the last frame that gives a number
    twice      ... accepted only if another frame of the video gives the same number
    backed     ... accepted only if the number also stands in the same reader's full reading of that frame
    two        ... accepted only if the other model's last number is the same
    frame      the last frame on which both models give the same number (added after the first development
               readings, which showed the two often agree one frame before the end)

How the rule is chosen, on development videos: of the rules whose accepted answers are outside the
official range at most 5 % of the time, the one that accepts the most; if none is that good, the one
with the lowest share outside.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from shyampatt import frozen, reader  # noqa: E402
from shyampatt.stats import wilson  # noqa: E402

GATE = ROOT / "data" / "gate"
ANSWER = ('Extract the final_answer as JSON: {"final_answer": "..."}. The final answer is the number written '
          "by hand as the result of the solution on this page. Copy it exactly as written, with its unit if "
          "there is one. If no final result is written by hand on this page, use null.")
# Other ways of asking, tried on development videos after the first one made Patram answer null on 28 of
# 149 videos whose answer is plainly there: neither offers "nothing" as an easy way out.
WORDINGS = {
    "null": ANSWER,
    "plain": ("Look at the handwritten solution on this page. What final numeric answer did the writer arrive at? "
              "Reply with that number and its unit only, exactly as written."),
    "field": 'Extract the following fields as JSON: {"final_answer": "the last result written by hand, with its unit"}',
}
RULES = ("last", "twice", "backed", "two", "frame")
# Every row reported on held-out videos, fixed before they were read (eval/PREREGISTRATION.md). The first is
# the result; the others say what each part of it is worth. (label, reader, the reader it must agree with, rule)
ROWS = (
    ("Patram and Qwen give the same number on a frame (the rule)", ("patram", "null"), ("qwen", "plain"), "frame"),
    ("the same, both asked plainly", ("patram", "plain"), ("qwen", "plain"), "frame"),
    ("Patram agrees with itself, asked two ways", ("patram", "null"), ("patram", "plain"), "frame"),
    ("Qwen agrees with itself, asked two ways", ("qwen", "null"), ("qwen", "plain"), "frame"),
    ("Patram alone", ("patram", "null"), None, "last"),
    ("Patram alone, asked plainly", ("patram", "plain"), None, "last"),
    ("Qwen alone", ("qwen", "null"), None, "last"),
    ("Qwen alone, asked plainly", ("qwen", "plain"), None, "last"),
    ("Tesseract, the number after the last equals sign", ("tesseract", None), None, "last"),
)

# ---------- the number in an answer ----------

_NUM = r"[-+\u2212]?\s*(?:\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
_TEN = r"\s*(?:\\times|\\cdot|[x*\u00d7])\s*10\s*\^?\s*\{?\s*(?P<exp>[-+\u2212]?\s*\d+)\s*\}?"
_FRAC = re.compile(r"(?P<sign>[-\u2212]?)\s*\\d?frac\s*\{\s*(?P<a>\d+(?:\.\d+)?)\s*\}\s*\{\s*(?P<b>\d+(?:\.\d+)?)\s*\}")
_VALUE = re.compile(rf"(?P<num>{_NUM})(?:{_TEN}|\s*/\s*(?P<den>\d+(?:\.\d+)?)(?![\w]))?")


def _float(s: str) -> float:
    return float(re.sub(r"[\s,]", "", s).replace("\u2212", "-"))


def number(text: str | None) -> float | None:
    """The value of a written answer: what stands after its last = or ≈. None when there is no number."""
    if not text:
        return None
    s = str(text).replace("\\,", " ").replace("\\ ", " ").replace("$", " ")
    s = _FRAC.sub(lambda m: f"{m['sign']}{m['a']}/{m['b']}", s)
    for part in reversed(re.split(r"=|\\approx|\\simeq|\u2248|\u2243|~", s)):
        m = _VALUE.search(part)
        if m:
            v = _float(m["num"])
            if m["exp"]:
                v *= 10.0 ** int(_float(m["exp"]))
            elif m["den"] and float(m["den"]):
                v /= float(m["den"])
            return v
    return None


def front(text: str | None) -> float | None:
    """The number in front of a power of ten: 205 for "205 x 10^6 J". Many questions print the power in
    the blank ("____ x 10^6 J", "____ MJ"), and then the official answer is the number in front."""
    m = [x for x in _VALUE.finditer(str(text or "").replace("\\,", " ")) if x["exp"]]
    return _float(m[-1]["num"]) if m else None


def answer_of(text: str) -> str | None:
    """The final_answer string of a reply; None for null. Taken by pattern: LaTeX breaks JSON."""
    m = re.search(r'"final_answer"\s*:\s*(?:"(.*?)"\s*[},\n]|"(.*)$|(null)|([-\d.]+))', text or "", re.S)
    if not m or m.group(3):
        return None
    got = m.group(1) or m.group(2) or m.group(4) or ""
    return None if got.strip().lower() in ("", "null", "none") else got


def same(a: float | None, b: float | None) -> bool:
    return a is not None and b is not None and abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))


# ---------- readings and rules ----------

def frames(q: dict) -> list[dict]:
    f = GATE / "frames" / q["id"] / "frames.json"
    return json.loads(f.read_text()) if f.exists() else []


def shas(q: dict) -> list[str]:
    """sha256 of each candidate frame as sent to the readers (enlarged when small), in time order."""
    got = json.loads((GATE / "frame_sha256.json").read_text()).get(q["id"], [])
    if len(got) != len(frames(q)):  # an unread video must stop the scoring, not pass for "sent to a person"
        raise reader.NotCached(f"{q['id']}: {len(got)} of {len(frames(q))} frames were sent to the readers")
    return got


def reading(q: dict, model: str, wording: str = "null") -> list[dict]:
    """Per frame: the answer string, its number, and every number in the full reading (if there is one)."""
    out = []
    for sha in shas(q):
        a = reader.cached([sha], WORDINGS[wording], model=model)
        if a is None:
            raise reader.NotCached(f"{model} {q['id']}: no answer reading")
        full = reader.cached([sha], reader.PROMPTS["strict"], model=model)
        said = answer_of(a["text"]) if wording != "plain" else (a["text"] or "").strip() or None
        out.append({"said": said, "value": number(said), "front": front(said),
                    "written": {round(v, 6) for m in _VALUE.finditer((full or {}).get("text") or "") if (v := number(m.group(0))) is not None}})
    return out


def kept(text: str) -> str:
    """All of a frame's page text that is stored: what follows the last "=" on the last line where that
    is a number. The frames show exam questions that are all rights reserved, so the rest is dropped."""
    sides = (ln.rsplit("=", 1)[1] for ln in reversed(text.splitlines()) if "=" in ln)
    side = next((s for s in sides if number(s) is not None), None)
    return "" if side is None else "=" + side


def tesseract(q: dict) -> list[dict]:
    """The free baseline. It cannot be asked for the final answer, so that is taken to be the number
    after the last equals sign of a frame. It reads the frame as recorded, enlarged as elsewhere."""
    store = json.loads((ROOT / "cache" / "tesseract" / "gate.json").read_text())
    out = []
    for f in frames(q):
        text = store[f["sha256"]]
        said = next((ln for ln in reversed(text.splitlines()) if "=" in ln and number(ln.rsplit("=", 1)[1]) is not None), None)
        said = said.rsplit("=", 1)[1].strip() if said else None
        out.append({"said": said, "value": number(said), "front": front(said), "written": set()})
    return out


def last(rs: list[dict]) -> dict | None:
    return next((r for r in reversed(rs) if r["value"] is not None), None)


def decide(rule: str, mine: list[dict], other: list[dict]) -> dict | None:
    """The accepted answer (one of `mine`), or None for "send to a person"."""
    if rule == "frame":
        return next((a for a, b in reversed(list(zip(mine, other))) if same(a["value"], b["value"])), None)
    r = last(mine)
    if r is None:
        return None
    ok = {"last": True,
          "twice": sum(same(x["value"], r["value"]) for x in mine) >= 2,
          "backed": any(same(v, r["value"]) for v in r["written"]),
          "two": same((last(other) or {}).get("value"), r["value"])}[rule]
    return r if ok else None


def inside(v: float, q: dict) -> bool:
    return any(lo - 1e-9 <= v <= hi + 1e-9 for lo, hi in q["ranges"])


def right(r: dict, q: dict) -> bool:
    return inside(r["value"], q) or (r.get("front") is not None and inside(r["front"], q))


def videos(split: str) -> list[dict]:
    return [q for q in json.loads((GATE / "questions.json").read_text()) if q["split"] == split and q["ranges"] and frames(q)]


def report(split: str) -> list[dict]:
    """ROWS, counted: [{"label", "inside", "outside", "review", "outside_ids", "ids_inside"}]."""
    qs, seen, out = videos(split), {}, []

    def read(q: dict, who: tuple) -> list[dict]:
        k = (q["id"], *who)
        if k not in seen:
            seen[k] = tesseract(q) if who[0] == "tesseract" else reading(q, *who)
        return seen[k]

    for label, mine, other, rule in ROWS:
        n = {"label": label, "inside": 0, "outside": 0, "review": 0, "outside_ids": [], "ids_inside": []}
        for q in qs:
            v = decide(rule, read(q, mine), read(q, other) if other else [])
            k = "review" if v is None else "inside" if right(v, q) else "outside"
            n[k] += 1
            if k != "review":
                n["outside_ids" if k == "outside" else "ids_inside"].append(q["id"])
        out.append(n)
    return out


def tally(qs: list[dict], rule: str, model: str) -> dict:
    other = "patram" if model == "qwen" else "qwen"
    n = {"videos": len(qs), "inside": 0, "outside": 0, "review": 0, "outside_ids": []}
    for q in qs:
        v = decide(rule, q["_r"][model], q["_r"][other])
        k = "review" if v is None else "inside" if right(v, q) else "outside"
        n[k] += 1
        if k == "outside":
            n["outside_ids"].append((q["id"], v["said"]))
    return n


def choose(rows: dict[str, dict]) -> str:
    share = {r: n["outside"] / max(1, n["inside"] + n["outside"]) for r, n in rows.items()}
    good = [r for r in rows if share[r] <= 0.05 and rows[r]["inside"] + rows[r]["outside"]]
    return max(good, key=lambda r: rows[r]["inside"] + rows[r]["outside"]) if good else min(share, key=share.get)


def load(split: str, wording: dict[str, str] | None = None) -> list[dict]:
    """The videos of a split with their readings. `wording` says how each model was asked."""
    wording = wording or getattr(frozen, "GATE_WORDING", {"patram": "null", "qwen": "null"})
    qs = [q for q in json.loads((GATE / "questions.json").read_text()) if q["ranges"] and q["split"] == split and frames(q)]
    for q in qs:
        q["_r"] = {**{m: reading(q, m, wording[m]) for m in ("patram", "qwen")}, "tesseract": tesseract(q)}
    return qs


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if split == "heldout" and not getattr(frozen, "GATE_RULE", None):
        sys.exit("held-out videos are scored once, after GATE_RULE is set in shyampatt/frozen.py")
    print(f"GATE final answers, {split}: {len(videos(split))} videos\n\n  inside  outside  to a person   (the official range)")
    for n in report(split):
        got = n["inside"] + n["outside"]
        lo, hi = wilson(n["outside"], got) if got else (0, 1)
        print(f"  {n['inside']:6d}  {n['outside']:7d}  {n['review']:11d}   {n['label']}: {n['outside'] / max(1, got):.1%} [{lo:.1%}, {hi:.1%}] of accepted are outside")
    if split == "heldout":
        return
    print("\nEvery rule, with the chosen wordings")
    qs = load(split)
    for model in ("patram", "qwen", "tesseract"):
        usable = [r for r in RULES if model != "tesseract" or r in ("last", "twice")]
        rows = {r: tally(qs, r, model) for r in usable}
        print(f"\n{model:8s} accepted, inside the official range | accepted, outside | sent to a person")
        for r, n in rows.items():
            got = n["inside"] + n["outside"]
            lo, hi = wilson(n["outside"], got) if got else (0, 1)
            print(f"   {r:7s} {n['inside']:4d}  {n['outside']:4d}  {n['review']:4d}    outside {n['outside'] / max(1, got):.1%} [{lo:.1%}, {hi:.1%}] of accepted")
        print("   chosen by the rule above:", choose(rows))


if __name__ == "__main__":
    main()
