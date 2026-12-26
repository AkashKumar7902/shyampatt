"""Which "not found" rule built on the second look works? DEV ONLY.

For every rule: how many answerable questions still get a result, how many of those results are the
right moment, and how many unanswerable questions wrongly get one.
"""
import collections
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
import run  # noqa: E402
from shyampatt import index, readers, second_look as sl  # noqa: E402
from shyampatt.search import Searcher  # noqa: E402

lecs = run.lectures("dev")
qs = [q for q in run.load_questions("dev") if not q["truth"] or q["set"] in run.HEADLINE]
s = Searcher(index.collect([("patram", "strict", "prepared")], speech=True, live=False, lecs=lecs)[0])

rows, missing = [], collections.Counter()
for q in qs:
    for n, (lec, kf, score) in enumerate(sl.boards(s, q["question"], q["lec"], tuple(q.get("exclude", ())), save_query=True)):
        first = readers.read_keyframe(lec, kf, "patram", "strict", False, "prepared")["text"]
        spans = kf.get("visible") or [[kf["t0"], kf["t1"]]]
        right = any(lec == t[0] and run.overlaps(a, b, t[1], t[2]) for t in q["truth"] for a, b in spans)
        r = {"q": q, "n": n, "score": score, "right": right}
        for model, style in (("patram", "copy"), ("patram", "json"), ("qwen", "json")):
            try:
                x = sl.look(lec, kf, q["question"], style, model)
                r[model, style] = (x["shown"], sl.support(x["line"], first), x["line"], x["raw"])
            except sl.reader.NotCached:
                missing[model, style] += 1
                r[model, style] = (False, 0.0, None, None)
        rows.append(r)
print("looks", len(rows), "| missing", dict(missing))

by_q = collections.defaultdict(list)
for r in rows:
    by_q[r["q"]["qid"]].append(r)
ans = [q for q in qs if q["truth"]]
none = [q for q in qs if not q["truth"]]
reach = sum(any(r["right"] for r in by_q[q["qid"]]) for q in ans)
print(f"answerable {len(ans)}, right board among the {sl.LOOKS} looked at: {reach}; right board first: {sum(by_q[q['qid']][0]['right'] for q in ans)}")

print("\nper look: 'shown' when the board IS right | is wrong | question has no answer")
for k in (("patram", "copy"), ("patram", "json"), ("qwen", "json")):
    g = lambda f: [r[k][0] for r in rows if f(r)]  # noqa: E731
    a, b, c = g(lambda r: r["right"]), g(lambda r: r["q"]["truth"] and not r["right"]), g(lambda r: not r["q"]["truth"])
    print(f"   {k[0]:6s} {k[1]:4s}  {sum(a)}/{len(a)} = {sum(a) / len(a):.0%} | {sum(b)}/{len(b)} = {sum(b) / len(b):.0%} | {sum(c)}/{len(c)} = {sum(c) / len(c):.0%}")

RULES = {}
for k in (("patram", "copy"), ("patram", "json"), ("qwen", "json")):
    for cut in (0.0, 0.5, 0.8):
        RULES[f"{k[0]} {k[1]}, line {cut:.0%} seen before"] = lambda r, k=k, cut=cut: r[k][0] and r[k][1] >= cut
RULES["patram copy AND json"] = lambda r: r["patram", "copy"][0] and r["patram", "json"][0]
RULES["patram json AND qwen json"] = lambda r: r["patram", "json"][0] and r["qwen", "json"][0]
RULES["patram copy AND qwen json"] = lambda r: r["patram", "copy"][0] and r["qwen", "json"][0]
RULES["no second look"] = lambda r: True

print(f"\n{'rule':36s} answered/{len(ans)}  right  | false/{len(none)}  near miss  other | right share of all given")
for name, ok in RULES.items():
    given = right = false = near = 0
    for q in ans:
        p = next((r for r in by_q[q["qid"]] if ok(r)), None)
        given += p is not None
        right += bool(p and p["right"])
    for q in none:
        p = any(ok(r) for r in by_q[q["qid"]])
        false += p
        near += p and "near miss" in (q.get("stratum") or "")
    print(f"{name:36s} {given:4d}        {right:4d}   | {false:4d}       {near:4d}      {false - near:4d}  | {right / max(1, given + false):.0%}")

if "--examples" in sys.argv:
    for title, f in (("RIGHT board, Patram json says no", lambda r: r["right"] and not r["patram", "json"][0]),
                     ("NO answer, Patram json says yes", lambda r: not r["q"]["truth"] and r["patram", "json"][0])):
        print("\n==", title)
        sel = [r for r in rows if f(r)]
        for r in sel[:: max(1, len(sel) // 8)][:8]:
            print("  ", r["q"].get("lang"), r["q"].get("stratum") or "", "|", r["q"]["question"][:100], "|", repr(r["patram", "json"][3])[:150], "| copy:", repr(r["patram", "copy"][3])[:90])
