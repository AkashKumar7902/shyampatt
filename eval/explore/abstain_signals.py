"""Which text signal separates answerable from unanswerable questions? DEV ONLY, Patram strict/prepared text.

AUC 0.5 = coin toss, 1.0 = perfect. Also: how many answerable questions survive if we allow 10 % false results.
"""
import collections
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
import run  # noqa: E402
from shyampatt import index  # noqa: E402
from shyampatt.search import Searcher  # noqa: E402
from shyampatt.textnorm import query_tokens  # noqa: E402

lecs = run.lectures("dev")
allq = run.load_questions("dev")
ans = [q for q in allq if q["truth"] and q["set"] in run.HEADLINE]
none = [q for q in allq if not q["truth"]]
moments, _ = index.collect([("patram", "strict", "prepared")], speech=True, live=False, lecs=lecs)
s = Searcher(moments)
bm = next(b for _, b, st in s.parts if st is not None)
print("unanswerable by set/stratum:", collections.Counter((q["set"], q.get("stratum")) for q in none))
print("languages:", collections.Counter(q.get("lang") for q in ans), collections.Counter(q.get("lang") for q in none))


def feats(q):
    sc, lex, dense = s.scores(q["question"], True)
    f = {}
    ok = np.ones(len(s.m), bool)
    if q["lec"]:
        ok &= s.lec == q["lec"]
    for x in q.get("exclude", ()):
        ok &= s.lec != x
    for src in ("board", "speech"):
        o = ok & (s.source == src)
        v = np.sort(sc[o])[::-1] if o.any() else np.zeros(3)
        f[f"{src} score"] = v[0]
        f[f"{src} lex"] = lex[o].max() if o.any() else 0
        f[f"{src} dense"] = dense[o].max() if o.any() else 0
        f[f"{src} gap to 5th"] = v[0] - (v[4] if len(v) > 4 else 0)
    f["board + speech"] = f["board score"] + f["speech score"]
    f["max of both"] = max(f["board score"], f["speech score"])
    qt = query_tokens(q["question"])
    known = [t for t in qt if t in bm.post]
    f["share of words known"] = len(known) / max(1, len(qt))
    return f


def auc(a, b):
    a, b = np.array(a), np.array(b)
    return float(((a[:, None] > b[None]).sum() + .5 * (a[:, None] == b[None]).sum()) / (len(a) * len(b)))


FA, FN = [feats(q) for q in ans], [feats(q) for q in none]
langs = sorted({q.get("lang") or "?" for q in ans})
print(f"{'signal':24s} AUC   kept at 10% false |  AUC by language", langs)
for k in FA[0]:
    a, b = [f[k] for f in FA], [f[k] for f in FN]
    cut = np.quantile(b, .9)
    by = []
    for l in langs:
        x = [f[k] for f, q in zip(FA, ans) if (q.get("lang") or "?") == l]
        y = [f[k] for f, q in zip(FN, none) if (q.get("lang") or "?") == l]
        by.append(f"{auc(x, y):.2f}" if x and y else "-")
    print(f"{k:24s} {auc(a, b):.2f}  {100 * np.mean(np.array(a) > cut):4.0f}%              | {by}")
hits = [run.judge(s, q, "board") for q in ans]
print("answer inside the top 3 / 5 boards:", sum(any(run.hit(s.m[r['i']], q['truth']) for r in s.rank(q['question'], 3, 'board', lec=q['lec'], exclude=tuple(q.get('exclude', ())))) for q in ans),
      sum(h["hit5"] for h in hits), "of", len(ans))
print("same with speech allowed, top 3 / 5:", *(sum(any(run.hit(s.m[r['i']], q['truth']) for r in s.rank(q['question'], n, 'both', lec=q['lec'], exclude=tuple(q.get('exclude', ())))) for q in ans) for n in (3, 5)))
