"""The table for the whole product: search proposes, a second look decides (shyampatt/second_look.py).

Three searches propose five boards each; the same checker looks at all of them, so the only thing that
differs is where the search text came from. One more row lets Patram check its own reading.

Every constant (checker, wording, number of boards, one cut-off per row) comes from shyampatt/frozen.py
and was chosen on development lectures.
"""
from __future__ import annotations

import collections
import random

from shyampatt import frozen, index, second_look
from shyampatt.reader import NotCached
from shyampatt.search import Searcher

PROPOSERS = {
    "captions": ("Captions only", None),
    "tesseract": ("Tesseract boards + captions", ("tesseract", None, "prepared")),
    "patram": ("Patram boards + captions", frozen.READING),
}


def right(q: dict, lec: str, kf: dict) -> bool:
    """The answer's time and the time this board was on screen overlap. Touching is not enough: the next
    board starts at the very second this one ends, and would count as right as well."""
    spans = kf.get("visible") or [[kf["t0"], kf["t1"]]]
    return any(lec == t[0] and a < t[2] and b > t[1] for t in q["truth"] for a, b in spans)


def outcomes(who: str, lecs: list[str], qs: list[dict], model: str, style: str) -> dict:
    spec = PROPOSERS[who][1]
    moments, reps = index.collect([spec] if spec else [], speech=True, live=False, lecs=lecs)
    if any(r["missing"] for r in reps):
        raise NotCached(f"{who}: some boards have no reading")
    s, out = Searcher(moments), {}
    for q in qs:
        found = second_look.boards(s, q["question"], q["lec"], tuple(q.get("exclude", ())), save_query=True, k=frozen.CHECK_BOARDS)
        looks = [(second_look.look(lec, kf, q["question"], style, model)["p"], right(q, lec, kf)) for lec, kf, _ in found]
        p, ok = max(looks, key=lambda x: x[0], default=(0.0, False))  # ties go to the search order
        out[q["qid"]] = {"p": p, "right": ok, "first": bool(looks and looks[0][1]), "reach": any(r for _, r in looks)}
    return out


def paired(a: dict, b: dict, qs: list[dict], key, draws: int = 4000) -> dict:
    """Difference in points. Resamples lectures, then questions, keeping a question's three languages together."""
    tree = collections.defaultdict(lambda: collections.defaultdict(list))
    for q in qs:
        tree[q["truth"][0][0]][q.get("group") or q["qid"]].append(key(a[q["qid"]]) - key(b[q["qid"]]))
    d = [x for lec in tree.values() for g in lec.values() for x in g]
    rng, out = random.Random(7), []
    for _ in range(draws):
        v = [x for lec in rng.choices(list(tree), k=len(tree))
             for g in rng.choices(list(tree[lec].values()), k=len(tree[lec])) for x in g]
        out.append(sum(v) / len(v))
    out.sort()
    return {"diff": sum(d) / len(d), "low": out[int(.025 * draws)], "high": out[int(.975 * draws) - 1],
            "better": sum(x > 0 for x in d), "worse": sum(x < 0 for x in d)}


def tables(lecs: list[str], ans: list[dict], none: list[dict], add, rate, value, not_run) -> None:
    """Adds E0 (the headline) and E0b (paired differences) through run.py's own table functions."""
    rows, res = [], {}
    systems = [(w, PROPOSERS[w][0], frozen.CHECKER, frozen.CHECK_STYLE, frozen.CHECK_CUTS[w]) for w in PROPOSERS]
    systems.append(("patram", "Patram boards + captions, Patram checks itself", "patram", "json", frozen.CHECK_CUTS["patram-self"]))
    for who, name, model, style, cut in systems:
        try:
            o = outcomes(who, lecs, ans + none, model, style)
        except NotCached as e:
            rows.append(not_run(name, str(e)[:120]))
            continue
        res[name] = (o, cut)
        A, N = [o[q["qid"]] for q in ans], [o[q["qid"]] for q in none]
        rows += [
            rate(f"{name}: right board first, search alone", sum(x["first"] for x in A), len(A)),
            rate(f"{name}: right board first after the second look", sum(x["right"] for x in A), len(A)),
            rate(f"{name}: shown, and right", sum(x["right"] and x["p"] > cut for x in A), len(A)),
            rate(f"{name}: shown, but the wrong board", sum(not x["right"] and x["p"] > cut for x in A), len(A)),
            rate(f"{name}: unanswerable question given a result (should be 0)", sum(x["p"] > cut for x in N), len(N))]
    add("E0", "The whole product: search proposes, a second look decides", rows,
        f"Checker: {frozen.CHECKER}, {frozen.CHECK_BOARDS} boards per question. It says 'not found' when no board passes the cut-off. "
        "Each row's cut-off was set on development lectures to let 10% of unanswerable questions through there.")
    rows = []
    base = PROPOSERS["patram"][0]
    if base in res:
        for name in res:
            if name == base:
                continue
            for what, key in (("right board first after the second look", lambda x: int(x["right"])),
                              ("right board first, search alone", lambda x: int(x["first"]))):
                if "itself" in name and "alone" in what:
                    continue  # the same search
                d = paired(res[base][0], res[name][0], ans, key)
                rows.append(value(f"{base} minus {name}: {what}", round(100 * d["diff"], 1), " points",
                                  f"[{100 * d['low']:+.1f}, {100 * d['high']:+.1f}]  better on {d['better']}, worse on {d['worse']} of {len(ans)}"))
    add("E0b", "Paired differences", rows or [not_run("all", "nothing to compare")],
        "95% ranges resample lectures, then questions with their three languages together.")
