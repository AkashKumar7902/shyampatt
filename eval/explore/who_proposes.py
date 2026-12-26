"""If an independent model checks the pictures anyway, does it matter who read the boards? DEV ONLY.

The same checker (Qwen2.5-VL-7B, one prompt, five boards) looks at the boards put forward by a search over
  captions            only what was said
  Tesseract           free OCR of the boards + captions
  Patram              Patram's reading of the boards + captions   (the product)
Written before the looks for the first two existed.
"""
import collections
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval"), str(ROOT / "scripts")]
import run  # noqa: E402
from pack_looks import LOOKS, PLANS, searcher  # noqa: E402
from shyampatt import second_look as sl  # noqa: E402

TARGET = 0.10
lecs = run.lectures("dev")
qs = [q for q in run.load_questions("dev") if not q["truth"] or q["set"] in run.HEADLINE]
ans = [q for q in qs if q["truth"]]


def right(q, lec, kf):
    spans = kf.get("visible") or [[kf["t0"], kf["t1"]]]
    return any(lec == t[0] and run.overlaps(a, b, t[1], t[2]) for t in q["truth"] for a, b in spans)


res = {}
for who in PLANS:
    s, out = searcher(who, lecs), {}
    for q in qs:
        looks = [(sl.look(lec, kf, q["question"], "json", "qwen")["p"], right(q, lec, kf))
                 for lec, kf, _ in sl.boards(s, q["question"], q["lec"], tuple(q.get("exclude", ())), save_query=True, k=LOOKS)]
        p, ok = max(looks, key=lambda x: x[0], default=(0.0, False))  # ties go to the search order
        out[q["qid"]] = {"p": p, "right": ok, "first": bool(looks and looks[0][1]), "reach": any(r for _, r in looks)}
    top = sorted((out[q["qid"]]["p"] for q in qs if not q["truth"]), reverse=True)
    res[who] = (out, top[int(TARGET * len(top))])  # every proposer gets its own cut-off, by the same rule


def boot(a, b, sel, f, draws=4000):
    """Paired difference in points; resamples lectures, then questions with their three languages together."""
    tree = collections.defaultdict(lambda: collections.defaultdict(list))
    for q in sel:
        tree[q["truth"][0][0]][q["group"] if "group" in q else q["qid"]].append(f(a, q) - f(b, q))
    d = [x for l in tree.values() for g in l.values() for x in g]
    rng, out = random.Random(7), []
    for _ in range(draws):
        v = [x for l in rng.choices(list(tree), k=len(tree)) for g in rng.choices(list(tree[l].values()), k=len(tree[l])) for x in g]
        out.append(sum(v) / len(v))
    out.sort()
    return f"{100 * sum(d) / len(d):+.1f} [{100 * out[100]:+.1f}, {100 * out[3899]:+.1f}] better {sum(x > 0 for x in d)} worse {sum(x < 0 for x in d)}"


for kind in ("all", "handwritten", "typed"):
    sel = [q for q in ans if kind == "all" or q.get("kind") == kind]
    print(f"\n{kind}: {len(sel)} questions   search first | among the {LOOKS} | first after the check | shown and right (own cut-off) | shown and wrong")
    for who, (out, c) in res.items():
        o = [out[q["qid"]] for q in sel]
        print(f"   {who:10s} {sum(x['first'] for x in o):4d} {sum(x['reach'] for x in o):4d} {sum(x['right'] for x in o):4d} "
              f"{sum(x['right'] and x['p'] > c for x in o):4d} {sum(not x['right'] and x['p'] > c for x in o):4d}")
    for other in ("captions", "tesseract"):
        print(f"   Patram minus {other}, first after the check:", boot("patram", other, sel, lambda w, q: int(res[w][0][q["qid"]]["right"])))
print("\nunanswerable shown a result:", {w: sum(o[q["qid"]]["p"] > c for q in qs if not q["truth"]) for w, (o, c) in res.items()},
      "| cut-offs", {w: round(c, 4) for w, (_, c) in res.items()})
