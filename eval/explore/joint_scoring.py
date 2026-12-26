"""Does letting speech and board evidence from the same stretch of time support each other help? DEV ONLY.

joint score of a moment = its own score + LAM * best score of an overlapping moment from the other source.
LAM is chosen with each lecture left out in turn, so the number printed as "left out" was never tuned on.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
import run  # noqa: E402
from shyampatt import index  # noqa: E402
from shyampatt.search import Searcher  # noqa: E402

lecs = run.lectures("dev")
ans = [q for q in run.load_questions("dev") if q["truth"] and q["set"] in run.HEADLINE]
none = [q for q in run.load_questions("dev") if not q["truth"]]
LAMS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]


class Joint(Searcher):
    lam = 0.0

    def link(self):
        """For every moment, the rows of the other source that are on at the same time (at least 5 s)."""
        self.mates = []
        for i, a in enumerate(self.m):
            self.mates.append(np.array([j for j, b in enumerate(self.m) if a["lec"] == b["lec"] and a["source"] != b["source"]
                                        and min(a["t1"], b["t1"]) - max(a["t0"], b["t0"]) >= min(5, .5 * (b["t1"] - b["t0"]))], int))

    def scores(self, q, save_query=False):
        if not hasattr(self, "memo"):
            self.memo = {}
        if q not in self.memo:
            s, lex, dense = super().scores(q, save_query)
            self.memo[q] = (s, lex, dense, np.array([s[r].max() if len(r) else 0.0 for r in self.mates]))
        s, lex, dense, mate = self.memo[q]
        return (s + self.lam * mate) / (1 + self.lam), lex, dense


L = np.array([q["truth"][0][0] for q in ans])
kind = np.array([q.get("kind") for q in ans])
print("questions", len(ans), "| unanswerable", len(none), "| hit@1 / landing@1 / hit@5 of", len(ans))
for reader, prompt in (("tesseract", None), ("patram", "strict"), ("patram", "board"), ("qwen", "board"), ("qwen", "ocr")):
    specs = run.reader_specs(lecs)[0]
    sp = next((x for x in specs if x["reader"] == reader and (prompt is None or x["prompt"] == prompt) and x.get("image", "recorded") == "recorded"), None)
    if sp is None:
        print("no spec for", reader, prompt, [(x["reader"], x["prompt"]) for x in specs]); continue
    moments, _ = index.collect([(sp["reader"], sp["prompt"])], speech=True, live=False, lecs=lecs)
    s = Joint(moments)
    s.link()
    res = {}
    for lam in LAMS:
        s.lam = lam
        r = [run.judge(s, q, "both") for q in ans]
        res[lam] = {k: np.array([bool(x[k]) for x in r]) for k in ("hit1", "land1", "hit5")}
    print(f"\n{reader} {prompt or ''}: board moments {sum(m['source'] == 'board' for m in moments)}")
    for lam in LAMS:
        v = res[lam]
        print(f"   lam {lam:.1f}  {v['hit1'].sum():3d} {v['land1'].sum():3d} {v['hit5'].sum():3d}   handwritten {v['hit1'][kind == 'handwritten'].sum():3d}/{v['land1'][kind == 'handwritten'].sum():3d}"
              f"   typed {v['hit1'][kind == 'typed'].sum():3d}/{v['land1'][kind == 'typed'].sum():3d}")
    tot = {"hit1": 0, "land1": 0, "hit5": 0}
    picks = []
    for l in sorted(set(L)):
        best = max(LAMS, key=lambda x: (res[x]["land1"][L != l].sum() + res[x]["hit1"][L != l].sum(), -x))
        picks.append(best)
        for k in tot:
            tot[k] += int(res[best][k][L == l].sum())
    print("   left out:", tot, "weights chosen", picks, flush=True)
