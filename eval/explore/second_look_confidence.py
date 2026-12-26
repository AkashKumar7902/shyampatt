"""Can the reader's own confidence decide "found" or "not found"? DEV ONLY.

For each way of asking: take the k best boards, give each one the model's probability of "yes", show
the board with the highest one, and say "not found" when it is below a cut-off.

The cut-off is the lowest one that lets through at most TARGET of the unanswerable questions. It is
chosen on five lectures and applied to the sixth, in turn, so no question helps to choose its own
cut-off.
"""
import collections
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
import run  # noqa: E402
from shyampatt import index, readers, second_look as sl  # noqa: E402
from shyampatt.search import Searcher  # noqa: E402

TARGET = 0.10
WAYS = (("patram", "copy"), ("patram", "json"), ("qwen", "json"))
lecs = run.lectures("dev")
qs = [q for q in run.load_questions("dev") if not q["truth"] or q["set"] in run.HEADLINE]
s = Searcher(index.collect([("patram", "strict", "prepared")], speech=True, live=False, lecs=lecs)[0])

items = []
for q in qs:
    looks = []
    for lec, kf, score in sl.boards(s, q["question"], q["lec"], tuple(q.get("exclude", ())), save_query=True, k=5):
        spans = kf.get("visible") or [[kf["t0"], kf["t1"]]]
        looks.append({"right": any(lec == t[0] and run.overlaps(a, b, t[1], t[2]) for t in q["truth"] for a, b in spans),
                      "search": score, **{w: sl.look(lec, kf, q["question"], w[1], w[0])["p"] for w in WAYS}})
    # The lecture a question belongs to, for leaving it out: its answer's, or the one it was written about.
    home = q["truth"][0][0] if q["truth"] else (q.get("about_lecture") or q["lec"] or "none")
    items.append({"q": q, "home": home, "looks": looks})
A, N = [i for i in items if i["q"]["truth"]], [i for i in items if not i["q"]["truth"]]
print(len(A), "answerable,", len(N), "unanswerable | their lectures:", dict(collections.Counter(i["home"] for i in N)))


def auc(a, b):
    a, b = np.array(a), np.array(b)
    return float(((a[:, None] > b[None]).sum() + .5 * (a[:, None] == b[None]).sum()) / (len(a) * len(b)))


SCORES = {
    "search score": lambda x: x["search"],
    "patram copy": lambda x: x["patram", "copy"],
    "patram json": lambda x: x["patram", "json"],
    "patram copy+json": lambda x: (x["patram", "copy"] + x["patram", "json"]) / 2,
    "qwen json": lambda x: x["qwen", "json"],
    "patram json + qwen json": lambda x: (x["patram", "json"] + x["qwen", "json"]) / 2,
    "all three": lambda x: (x["patram", "copy"] + x["patram", "json"] + x["qwen", "json"]) / 3,
}


def cut(none, f, k):
    top = sorted((max((f(x) for x in i["looks"][:k]), default=0) for i in none), reverse=True)
    allowed = int(TARGET * len(top))
    return top[allowed]  # a result needs MORE than this, so at most `allowed` get through


print(f"\n{'score':26s} k  AUC   | first place, no cut-off | cut-off from the other lectures: answered  right  false of {len(N)}  right share")
for name, f in SCORES.items():
    for k in (1, 3, 5):
        best = lambda i: max(i["looks"][:k], key=f)  # noqa: E731  (ties go to the search order)
        a, b = [f(best(i)) for i in A], [f(best(i)) for i in N]
        given = right = false = 0
        for home in sorted({i["home"] for i in items}):
            c = cut([i for i in N if i["home"] != home], f, k)
            for i in items:
                if i["home"] == home and f(best(i)) > c:
                    if i["q"]["truth"]:
                        given += 1
                        right += best(i)["right"]
                    else:
                        false += 1
        print(f"{name:26s} {k}  {auc(a, b):.2f}  | {sum(best(i)['right'] for i in A):4d} of {len(A)}             | "
              f"{given:28d} {right:6d} {false:6d}           {right / max(1, given + false):.0%}")
