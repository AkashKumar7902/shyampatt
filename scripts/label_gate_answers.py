"""Label the GATE videos' answer frames: is the final answer handwritten or printed, and what does it say?

    python scripts/label_gate_answers.py [--limit 8]      # needs ANTHROPIC_API_KEY; costs money

A build-time tool, like the other drafting scripts: a closed model looks at the frames, before any
reader being scored has read them. It is told neither the question's official answer nor any reading.
What it writes to eval/keys/gate_written.json is used for two things only:
  - the split of the score into handwritten and printed answers;
  - telling "the reader misread" from "the tutor wrote another number than the official key".
The score itself, inside or outside the official range, does not use it.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "eval")]
import draft_questions as api  # noqa: E402
import score_gate  # noqa: E402

OUT = ROOT / "eval" / "keys" / "gate_written.json"
MODEL = api.CHECKER
FORMS = ("handwritten", "printed", "both", "none")
ASK = """These are frames, in time order, from the end of one video in which a tutor solves an exam question \
with a numeric answer. Find the tutor's final answer to the question, if it is on any frame.

Do not solve the question. Do not correct the tutor. Copy only what is on the frames.

Reply with JSON only:
{"form": "handwritten" if the final answer appears only in handwriting (pen strokes, also digital ink), \
"printed" if it appears only in typed characters, "both" if it appears in both ways, on the same or on \
different frames, "none" if no final answer is on these frames,
 "written": "the final answer exactly as it stands, with its unit, or null",
 "frame": the number of the frame, counted from 1, where it is clearest, or null}"""


def label(q: dict) -> dict:
    content = []
    for n, f in enumerate(score_gate.frames(q), 1):
        content += [{"type": "text", "text": f"Frame {n}"}, api.picture(score_gate.GATE / "frames" / q["id"] / f["file"])]
    r = api.ask(MODEL, content + [{"type": "text", "text": ASK}], 300)
    if r.get("form") not in FORMS:
        raise RuntimeError(f"{q['id']}: unusable label {r}")
    return {"form": r["form"], "written": r.get("written"), "frame": r.get("frame"), "frames": len(content) // 2,
            "made_by": MODEL, "made_at": api.MADE_AT, "checked_by": None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo = [q for q in json.loads((score_gate.GATE / "questions.json").read_text())
            if q["ranges"] and q["id"] not in done and score_gate.frames(q)][: a.limit]
    failed = []
    with ThreadPoolExecutor(12) as pool:
        for q, job in [(q, pool.submit(label, q)) for q in todo]:
            try:
                done[q["id"]] = job.result()
            except Exception as e:  # noqa: BLE001  (listed below, and tried again on the next run)
                failed.append((q["id"], repr(e)[:160]))
    OUT.write_text(json.dumps(done, ensure_ascii=False, indent=0, sort_keys=True))
    print(f"{len(done)} labelled, {len(failed)} failed {failed[:3]} | tokens in/out {api.spent[MODEL]}")


if __name__ == "__main__":
    main()
