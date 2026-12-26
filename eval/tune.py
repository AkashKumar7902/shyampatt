"""Choose the constants of shyampatt/frozen.py. Reads DEV lectures only, prints the grid, changes nothing.

    python eval/tune.py --reader tesseract
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run  # noqa: E402
from shyampatt import frozen, index  # noqa: E402
from shyampatt.search import Searcher  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reader", default="tesseract", choices=["tesseract", "patram"])
    ap.add_argument("--prompt", default="board")
    ap.add_argument("--model", default=frozen.DENSE_MODEL)
    a = ap.parse_args()
    lecs = run.lectures("dev")
    qs = run.load_questions("dev")
    ans, none = [q for q in qs if q["truth"]], [q for q in qs if not q["truth"]]
    moments, reps = index.collect([(a.reader, a.prompt)], speech=False, live=False, lecs=lecs)
    miss = sum(r["missing"] for r in reps)
    if miss:
        sys.exit(f"{miss} keyframes have no {a.reader} reading; refusing to tune on a partial set")
    print(f"dev: {len(lecs)} lectures, {len(moments)} moments, {len(ans)} answerable, {len(none)} unanswerable")

    s = Searcher(moments, a.model)
    qv = s.embedder.encode([q["question"] for q in qs], query=True)
    cos = s.vecs @ qv.T
    own = [max((cos[i, j] for i, m in enumerate(moments) if run.hit(m, q["truth"])), default=np.nan) for j, q in enumerate(qs) if q["truth"]]
    print(f"cosines: median any pair {np.median(cos):.3f}, 95th pct {np.percentile(cos, 95):.3f}, "
          f"median best-in-truth {np.nanmedian(own):.3f}   (guides DENSE_RANGE)")

    print("\nW_LEX  W_STATE  Hit@1  Hit@5  MRR@10")
    grid = []
    for w in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
        for ws in (0.0, 0.2, 0.4):
            s.w_lex, s.w_state = w, ws
            r = [run.judge(s, q, "board") for q in ans]
            row = (np.mean([x["mrr"] for x in r]), np.mean([x["hit1"] for x in r]), np.mean([x["hit5"] for x in r]))
            grid.append((*row, w, ws))
            print(f"{w:5.1f}  {ws:7.1f}  {row[1]:.3f}  {row[2]:.3f}  {row[0]:.3f}")
    print("best by MRR:", max(grid)[3:], " (prefer the middle of a flat region over the peak)")

    s.w_lex, s.w_state = frozen.W_LEX, frozen.W_STATE
    A, N = [run.judge(s, q, "board") for q in ans], [run.judge(s, q, "board") for q in none]
    print(f"\nthresholds with the frozen weights W_LEX={s.w_lex} W_STATE={s.w_state}")
    print("thr    answerable kept   unanswerable accepted   wrong among accepted")
    for t in np.arange(0.2, 0.96, 0.05):
        p = run.accept_point(A, N, t)
        print(f"{t:.2f}   {p['kept']:4d} of {len(A):<4d}      {p['none_accepted']:4d} of {len(N):<4d}           {p['wrong']:4d} of {p['accepted']}")


if __name__ == "__main__":
    main()
