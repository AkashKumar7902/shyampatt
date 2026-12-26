"""Every number in the write-up, from committed files, in one command.

    python eval/run.py                              # replay the caches: no GPU, no network
    python eval/run.py --json eval/results/latest.json --web web/data/evidence.json
    python eval/run.py --live                       # read every keyframe again through PATRAM_URL
    python eval/run.py --split dev|heldout|all      # default: dev until frozen.FROZEN, then heldout

Which lecture is dev or held out: eval/split.json. Cached readings are found by the image hashes in
cache/frame_sha256.json. Public benchmarks are scored from eval/bench/ (counts and ViDoRe queries;
`python scripts/bench_counts.py` recomputes them where the raw data is).

Rates are "N of M" with a 95% Wilson interval; differences between systems use a paired bootstrap
over the same questions. A reader with no cached answers prints "not run", never a number. A reader
with some missing prints how many. Nothing is filled in from another reader.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

if "--live" in sys.argv:
    if not os.environ.get("PATRAM_URL"):
        sys.exit("--live needs PATRAM_URL (see scripts/modal_patram.py)")
    # Fresh answers go to their own folder, set before reader.py is imported: each frame is asked
    # once in this run, and the committed cache stays as it was so the two can be compared.
    os.environ["SHYAMPATT_CACHE"] = str(HERE / "results" / "live_cache" / time.strftime("%Y%m%d-%H%M%S"))
LIVE = None if "--live" in sys.argv else False  # False = cache only, never call a server

# The source zip carries the 27,000 stored readings as one packed file (scripts/pack_source.py), to
# fit the upload limit. Unpack it once, before anything reads the cache.
if not (HERE.parent / "cache").exists() and (HERE.parent / "cache.tar.xz").exists():
    import tarfile
    print("Unpacking cache.tar.xz (once) ...", file=sys.stderr)
    with tarfile.open(HERE.parent / "cache.tar.xz") as packed:
        packed.extractall(HERE.parent, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))

import numpy as np  # noqa: E402

import handwriting  # noqa: E402
import splits  # noqa: E402

from make_sets import SAID_PAD, deck_pages, final_builds, said_near  # noqa: E402
from shyampatt import frozen, index, notes, reader, readers, transcript  # noqa: E402
from shyampatt.search import Searcher  # noqa: E402
from shyampatt.stats import paired_bootstrap, wilson  # noqa: E402
from shyampatt.textnorm import content_tokens  # noqa: E402

SETS = readers.ROOT / "eval" / "sets"
RESULTS = readers.ROOT / "eval" / "results"
TABLES: list[dict] = []


# ---------- printing ----------

def rate(label: str, n: int, m: int, note: str = "", **extra) -> dict:
    lo, hi = wilson(n, m)
    return {"label": label, "type": "rate", "n": int(n), "m": int(m), "rate": n / m if m else None,
            "low": lo if m else None, "high": hi if m else None, "note": note, **extra}


def value(label: str, val, unit: str = "", note: str = "") -> dict:
    return {"label": label, "type": "value", "value": val, "unit": unit, "note": note}


def not_run(label: str, why: str) -> dict:
    return {"label": label, "type": "not_run", "note": why}


def table(id: str, title: str, rows: list[dict], note: str = "", columns: list[str] | None = None) -> None:
    t = {"id": id, "title": title, "command": "python eval/run.py", "note": note,
         "columns": columns or ["", "N of M", "rate", "95% range", "note"], "rows": rows}
    TABLES.append(t)
    print(f"\n{id}  {title}")
    if note:
        print(f"    {note}")
    w = max([len(r["label"]) for r in rows] + [10])
    for r in rows:
        if r["type"] == "rate":
            body = f"{r['n']:>6} of {r['m']:<6}" + (f"{100 * r['rate']:5.1f}%  [{100 * r['low']:.1f}, {100 * r['high']:.1f}]" if r["m"] else "   no data")
        elif r["type"] == "diff":
            body = "no data" if r["diff"] is None else (f"{100 * r['diff']:+6.1f} points [{100 * r['low']:+.1f}, {100 * r['high']:+.1f}]  over {r['m']} questions")
        elif r["type"] == "value":
            body = f"{r['value']} {r['unit']}".rstrip()
        else:
            body = "not run"
        print(f"  {r['label']:<{w}}  {body}" + (f"   {r['note']}" if r["note"] else ""))


# ---------- splits, questions, hits ----------

def lectures(split: str) -> list[str]:
    """Lectures searched. For held-out questions the WHOLE collection is searched, as a student would."""
    return [x for x in evaluated() if split != "dev" or splits.of(x) == "dev"]


def evaluated() -> list[str]:
    """Prepared lectures that are part of the evaluation. A video a user added with
    `python -m shyampatt add` is marked "own" in the catalog and is not."""
    return [c["lec_id"] for c in readers.ready_lectures() if c.get("split") != "own"]


def load_questions(split: str) -> list[dict]:
    ready = set(evaluated())
    out, seen = [], set()
    for f in sorted(SETS.glob("*.json")):
        if f.name.startswith("_"):
            continue
        for q in json.loads(f.read_text()):
            if q["qid"] in seen:
                raise SystemExit(f"duplicate qid {q['qid']} in {f.name}")
            seen.add(q["qid"])
            home = splits.home(q)
            if home is None and q.get("split") not in ("dev", "heldout"):
                raise SystemExit(f"{q['qid']} in {f.name}: no lecture to take its split from, and no split of its own")
            q = {**q, "set": f.stem, "split": splits.of(home) if home else q["split"]}
            if q["truth"] and not any(t[0] in ready for t in q["truth"]):
                continue  # its lecture is not prepared on this machine
            if not q["truth"] and home and home not in ready:
                continue
            if split == "all" or q["split"] == split:
                out.append(q)
    return out


def overlaps(a0: float, a1: float, b0: float, b1: float, tol: float = 0.0) -> bool:
    """Spans share some time. Spans that only touch (one ends as the other begins) do not, at tol 0."""
    return a0 < b1 + tol and b0 < a1 + tol


def hit(m: dict, truth: list, tol: float = 0.0) -> bool:
    return any(m["lec"] == lec and overlaps(m["t0"], m["t1"], t0, t1, tol) for lec, t0, t1 in truth)


def lands(m: dict, truth: list, tol: float = 30.0) -> bool:
    """Stricter, and fair to short caption passages: is the ONE moment the viewer is sent to (the
    cited frame, or the start of the passage) inside the truth? A long span cannot help here."""
    return any(m["lec"] == lec and t0 - tol <= m["t"] <= t1 + tol for lec, t0, t1 in truth)


def judge(s: Searcher, q: dict, sources: str) -> dict:
    top = s.rank(q["question"], 10, sources, lec=q["lec"], exclude=tuple(q.get("exclude", ())), save_query=True)
    ms = [s.m[r["i"]] for r in top]
    ok = [hit(m, q["truth"]) for m in ms]
    first = next((i for i, x in enumerate(ok) if x), None)
    return {"hit1": bool(ok[:1] and ok[0]), "hit5": any(ok[:5]), "mrr": 0.0 if first is None else 1 / (first + 1),
            "hit1_30": any(hit(m, q["truth"], 30) for m in ms[:1]), "hit5_30": any(hit(m, q["truth"], 30) for m in ms[:5]),
            "land1": any(lands(m, q["truth"]) for m in ms[:1]), "best": top[0]["score"] if top else 0.0,
            "top": ms[0]["id"] if ms else None}


def accept_point(answerable: list[dict], none: list[dict], thr: float) -> dict:
    thr = float(thr)  # a numpy threshold would turn every count into a type JSON refuses
    kept = [r for r in answerable if r["best"] >= thr]
    bad = sum(r["best"] >= thr for r in none)
    return {"threshold": round(thr, 3), "kept": len(kept), "answerable": len(answerable), "none_accepted": bad,
            "unanswerable": len(none), "accepted": len(kept) + bad, "wrong": bad + sum(not r["hit1"] for r in kept)}


# ---------- which readers can be compared ----------

PATRAM = [("patram", p, i) for p in readers.PROMPTS for i in readers.IMAGES]
QWEN = [("qwen", p, i) for p in readers.PROMPTS for i in readers.IMAGES]
TESSERACT = [("tesseract", None, i) for i in readers.IMAGES]


def spec_name(reader: str, prompt: str | None, image: str) -> str:
    extra = ", prepared" if image == "prepared" else ""
    if reader == "tesseract":
        return "Tesseract" + (" (prepared)" if extra else "")
    return f"{'Patram 1.5' if reader == 'patram' else 'Qwen2.5-VL-7B'} ({prompt} prompt{extra})"


def read_all(lec: str, sp: dict) -> dict:
    return readers.read_lecture(lec, sp["reader"], sp["prompt"], LIVE, image=sp["image"])


def reader_specs(lecs: list[str]) -> tuple[list[dict], list[dict], list[str]]:
    """(complete, partial, names never read). Only a reader that has read EVERY keyframe is searched:
    a frame not read yet would otherwise count against it as if it had seen a blank board."""
    changes = any(readers.image_sha(x, k) in readers.prepared() for x in lecs for k in readers.readable(x))
    complete, partial, never = [], [], []
    for reader, prompt, image in TESSERACT + PATRAM + QWEN:
        if image == "prepared" and not changes:
            continue  # no frame here differs from the recorded one
        sp = {"reader": reader, "prompt": prompt, "image": image, "name": spec_name(reader, prompt, image)}
        got = [read_all(x, sp) for x in lecs]
        total, missing = sum(r["total"] for r in got), sum(len(r["missing"]) for r in got)
        sp |= {"total": total, "missing": missing, "gap": f"{missing} of {total} keyframes have no reading" if missing else ""}
        (never.append(sp["name"]) if missing == total else (partial if missing else complete).append(sp))
    return complete, partial, never


def cluster_ci(values: list[float], lecs: list[str], groups: list[str], draws: int = 4000) -> tuple[float, float]:
    """95% interval of a mean: resample lectures, then question groups inside each drawn lecture. The
    three languages of one question, and the questions of one lecture, are not independent."""
    cells: dict[str, dict[str, list[float]]] = {}
    for v, lec, g in zip(values, lecs, groups):
        c = cells.setdefault(lec, {}).setdefault(g, [0.0, 0])
        c[0], c[1] = c[0] + v, c[1] + 1
    arrays = [np.array(list(cells[x].values())) for x in sorted(cells)]
    rng = np.random.default_rng(20261226)
    pick = rng.integers(0, len(arrays), (draws, len(arrays)))
    total = np.zeros((draws, 2))
    for slot in range(len(arrays)):
        for i, a in enumerate(arrays):
            rows = np.flatnonzero(pick[:, slot] == i)
            total[rows] += a[rng.integers(0, len(a), (len(rows), len(a)))].sum(axis=1)
    lo, hi = np.percentile(total[:, 0] / total[:, 1], [2.5, 97.5])
    return float(lo), float(hi)


# ---------- E1, E2: against the slide PDFs ----------

def stem(w: str) -> str:
    """A small suffix stripper for E1's generous side: "models", "modelled", "modelling" -> "model".
    Crude on purpose; it is applied to both sides, and only ever makes more words count as said."""
    if not (w.isascii() and w.isalpha()) or len(w) <= 3:
        return w
    if w.endswith("ies"):
        w = w[:-3] + "y"
    elif w.endswith("ing") and len(w) > 5:
        w = w[:-3]
    elif w.endswith("ed") and len(w) > 4:
        w = w[:-2]
    elif w.endswith(("ses", "xes", "zes", "ches", "shes")):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "aeiou":
        w = w[:-1]
    return w


def never_said(lecs: list[str], passages, stemmed: bool, anywhere: bool) -> tuple[int, int]:
    """(slide words not spoken, slide words), over distinct content words per slide."""
    f = stem if stemmed else (lambda w: w)
    n = m = 0
    for lec in lecs:
        spoken = passages(lec)
        for p in final_builds(deck_pages(lec)):
            near = (s for s in spoken if anywhere or any(s["t0"] <= b + SAID_PAD and s["t1"] >= a - SAID_PAD for a, b in p["shown"]))
            said = {f(w) for s in near for w in content_tokens(s["text"])}
            n, m = n + sum(f(w) not in said for w in p["words"]), m + len(p["words"])
    return n, m


def e1_bracket(lecs: list[str]) -> None:
    """The same share under kinder and harsher definitions of "said", and against a human transcript."""
    with_slides = [x for x in lecs if final_builds(deck_pages(x))]
    both = [x for x in with_slides if transcript.passages(x)]
    sources = [("automatic captions, all lectures with slides", with_slides, readers.speech)]
    if both:
        sources += [("automatic captions, lectures with a transcript", both, readers.speech),
                    ("NPTEL transcript, same lectures", both, transcript.passages)]
    rows = [rate(f"{name}: {'stemmed' if st else 'exact'} words, {'anywhere in the lecture' if any_ else 'within 30 s'}",
                 *never_said(ls, src, st, any_))
            for name, ls, src in sources for st in (False, True) for any_ in (False, True)]
    if not with_slides:
        rows = [not_run("all lectures", "no slide_truth.json yet")]
    spans = sorted(s["t1"] - s["t0"] for x in both for s in transcript.passages(x))
    table("E1b", "Words on the slides never said: the bracket", rows,
          f"Lectures with a transcript and slide times: {', '.join(both) or 'none'}. "
          + (f"Their transcript passages are {spans[len(spans) // 2]:.0f} s long (median), so 'within 30 s' is generous to the transcript." if spans else ""))

def e1(lecs: list[str]) -> None:
    rows, all_n, all_m, num_n, num_m = [], 0, 0, 0, 0
    for lec in lecs:
        n = m = nn = nm = 0
        for p in final_builds(deck_pages(lec)):
            said = said_near(lec, p["shown"])
            for w in p["words"]:  # each distinct word of a slide counts once
                num = any(c.isdigit() for c in w)
                m += 1; nm += num
                if w not in said:
                    n += 1; nn += num
        if m:
            rows.append(rate(lec, n, m))
            all_n, all_m, num_n, num_m = all_n + n, all_m + m, num_n + nn, num_m + nm
    if not rows:
        return table("E1", "Said versus shown", [not_run("all lectures", "no slide_truth.json yet")])
    table("E1", "Words on the slides that were never said while the slide was up",
          [rate("all lectures", all_n, all_m), rate("only tokens with a digit", num_n, num_m,
                "captions may spell a number out, which counts as not said here; an upper bound"),
           rate("without those tokens", all_n - num_n, all_m - num_m)] + rows,
          f"Distinct content words per slide (PDF text, build steps of one slide counted once, headers and footers removed) missing from the captions within "
          f"{SAID_PAD:.0f} s of the slide's time on screen. Exact word forms: 'model' does not match 'models'. No reader involved.")


def stale_alignment(lec: str) -> bool:
    """slide_truth.json names keyframes by number. If the keyframes were re-made after the slides were
    aligned, a number now means another picture, taken outside the slide's time on screen."""
    t = {k["idx"]: k["t"] for k in readers.keyframes(lec)}
    return any(i not in t or not any(a - 2 <= t[i] <= b + 2 for a, b in p["shown"])
               for p in readers.slide_truth(lec) if p["shown"] for i in p["keyframe_idx"])


def e2(lecs: list[str], specs: list[dict], absent: list[dict]) -> None:
    rows, per = [], {}
    old = [x for x in lecs if stale_alignment(x)]
    lecs = [x for x in lecs if x not in old]
    if old and not lecs:
        specs, absent = [], []  # nothing to read against: say why, rather than "0 of 0" per reader
    for sp in specs:
        n = m = extra = out = skipped = 0
        by = Counter(), Counter()
        raw_ok, raw_out = 0, 0
        per[sp["name"]] = {}
        for lec in lecs:
            res = read_all(lec, sp)
            # A looped answer is "not read": it scores no words here (leaving the slide out would flatter).
            got = {**res["readings"], **{k: {"text": "", "raw": ""} for k in res["looped"]}}
            for p in final_builds(deck_pages(lec)):
                if not p["keyframe_idx"] or not p["words"]:
                    continue
                k = p["keyframe_idx"][-1]  # slides build up line by line; the last frame is the fullest
                if k not in got:
                    skipped += 1
                    continue
                read = Counter(content_tokens(got[k]["text"]))
                ok = sum((read & p["words"]).values())
                n, m = n + ok, m + sum(p["words"].values())
                raw = Counter(content_tokens(got[k]["raw"]))
                raw_ok, raw_out = raw_ok + sum((raw & p["words"]).values()), raw_out + sum(raw.values())
                # Words read that the slide's text layer does not have: pictures and logos, or inventions.
                out, extra = out + sum(read.values()), extra + sum((read - Counter(content_tokens(p["text"]))).values())
                by[0][lec] += ok; by[1][lec] += sum(p["words"].values())
                per[sp["name"]][(lec, p["slide_page"])] = ok / sum(p["words"].values())
        note = "; ".join(x for x in (sp["gap"], f"{skipped} slides skipped" if skipped else "") if x)
        rows.append(rate(sp["name"], n, m, note))
        rows += [rate(f"  {lec}", by[0][lec], by[1][lec]) for lec in by[1]]
        rows.append(rate(f"  {sp['name']}: precision, as the reader wrote it", raw_ok, raw_out, "before the clean-up"))
        rows.append(rate(f"  {sp['name']}: precision, after clean-up", n, out, "readers.clean; what is indexed and scored"))
        rows.append(rate(f"  {sp['name']}: words read that are not in the PDF text", extra, out,
                         "logos and text inside pictures count here too"))
    rows += [not_run(a, "no reading of these frames") for a in absent]
    rows += [not_run(x, "slide_truth.json is older than keyframes.json; run scripts/align_slides.py") for x in old]
    if not old and not any(r.get("m") for r in rows):
        rows = [not_run("all readers", "no slide_truth.json yet")]
    table("E2", "Reading: share of a slide's words that the reader got", rows,
          "Key: text layer of the slide PDF, matched to the last keyframe showing that slide. Word counts, order ignored. "
          "Words are not independent, so the true range is wider than the one printed.")
    base = per.get("Tesseract", {})
    diffs = []
    for name, d in per.items():
        if name != "Tesseract" and (both := sorted(set(d) & set(base))):
            b = paired_bootstrap([d[k] for k in both], [base[k] for k in both], [k[0] for k in both])
            diffs.append({"label": f"{name} minus Tesseract", "type": "diff", "m": b["n"], **b, "note": "slides, resampled by lecture"})
    if diffs:
        table("E2b", "Reading: mean difference per slide", diffs)


# ---------- E3, E4: search ----------

METRICS = [("hit1", "Hit@1"), ("hit5", "Hit@5"), ("hit1_30", "Hit@1, truth widened by 30 s"),
           ("hit5_30", "Hit@5, truth widened by 30 s"), ("land1", "Hit@1 by landing point (the second we send the viewer to, within 30 s)")]


def systems(lecs: list[str], specs: list[dict]) -> list[dict]:
    """The same ranker over different text. Only what was written into the index differs."""
    speech = [m for lec in lecs for m in notes.speech_moments(lec)]
    out = [{"name": "Speech only (captions)", "s": Searcher(speech), "sources": "speech", "gap": ""}] if speech else []
    for sp in specs:
        boards, _ = index.collect([(sp["reader"], sp["prompt"], sp["image"])], speech=False, live=LIVE, lecs=lecs)
        s = Searcher(boards + speech)
        out.append({"name": f"{sp['name']} boards", "s": s, "sources": "board", "gap": sp["gap"], "spec": sp})
        out.append({"name": f"{sp['name']} boards + speech", "s": s, "sources": "both", "gap": sp["gap"]})
    return out


HEADLINE = ("handwritten", "typed_questions")  # eval/sets/<name>.json
SEARCH_METRICS = [("hit1", "Hit@1"), ("hit5", "Hit@5"), ("mrr", "MRR@10"),
                  ("land1", "Hit@1 by landing point (the second we send the viewer to, within 30 s)")]


def scored(label: str, key: str, rs: list[dict], qs: list[dict], note: str = "") -> dict:
    """One row: a hit rate as N of M, or a mean, with the two-level interval."""
    vals = [float(r[key]) for r in rs]
    lo, hi = cluster_ci(vals, [q["truth"][0][0] for q in qs], [q.get("group", q["qid"]) for q in qs])
    if key == "mrr":
        return value(label, f"{np.mean(vals):.3f} [{lo:.3f}, {hi:.3f}]", "", f"N = {len(vals)}{'; ' + note if note else ''}")
    n = int(sum(vals))
    return {**rate(label, n, len(vals), note), "low": lo, "high": hi}


def e3(lecs: list[str], specs: list[dict], partial: list[dict], never: list[str], qs: list[dict]) -> None:
    ans = [q for q in qs if q["truth"] and q["set"] in HEADLINE]
    if not ans:
        return table("E3", "Find the moment", [not_run("all systems", "no handwritten or typed questions for this split")])
    sys_ = systems(lecs, specs)
    res = {x["name"]: [judge(x["s"], q, x["sources"]) for q in ans] for x in sys_}
    missing = [not_run(a["name"] + " boards", a["gap"] + "; not searched until complete") for a in partial]
    if never:
        missing.append(not_run("never read at all", "; ".join(never)))
    subsets = [("all", list(range(len(ans))))]
    for field, label in (("kind", "kind"), ("lang", "language")):
        subsets += [(f"{label} = {v}", [i for i, q in enumerate(ans) if q.get(field) == v]) for v in sorted({q[field] for q in ans})]
    chance = random_order(sys_, ans)
    opponent, tr_qs = transcript_opponent(lecs, specs, ans)
    control = [q for q in qs if q["truth"] and q["set"] == "typed_auto"]
    nq = len({q.get("group", q["qid"]) for q in ans})
    for i, (key, title) in enumerate(SEARCH_METRICS):
        rows = [scored(f"{name} · {sub}", key, [rs[j] for j in idx], [ans[j] for j in idx],
                       "" if sub != "all" else f"median moment {span(x):.0f} s")
                for x in sys_ for name, rs in [(x["name"], res[x["name"]])] for sub, idx in subsets]
        if key != "mrr":
            rows.append(value("random order", f"{100 * chance[key]:.1f}", "% expected", "board moments shuffled, computed exactly"))
        rows += [scored(label, key, rs, tr_qs, note) for label, rs, note in opponent]
        if i == 0 and control:
            x = next((x for x in sys_ if x["sources"] == "board"), sys_[0])
            rs = [judge(x["s"], q, x["sources"]) for q in control]
            rows.append(rate(f"control, typed_auto (lines copied from slides): {x['name']}", sum(r["hit1"] for r in rs), len(rs),
                             "Wilson range; flatters word search"))
        table(f"E3.{i + 1}", f"Find the moment: {title}", rows + missing,
              f"{len(ans)} questions ({nq} distinct, each in en, hinglish and hi), written by a model before the lectures were read. "
              f"Searched: {len(lecs)} lectures. Ranges resample lectures, then questions. Rows marked [T] search only the lectures "
              "with an NPTEL transcript, on their own questions: compare them with each other." if i == 0 else "")
    lec_of = [q["truth"][0][0] for q in ans]
    table("E3.5", "Hit@1 by lecture (the lecture that holds the answer)",
          [rate(f"{lec} · {n}", sum(r["hit1"] for r, x in zip(rs, lec_of) if x == lec), lec_of.count(lec))
           for lec in sorted(set(lec_of)) for n, rs in res.items()])
    names = list(res)
    pairs = [(b, a) for a in names for b in names if a != b and (
        (a == names[0] and b.endswith("boards")) or (a == "Tesseract boards" and not b.startswith("Tesseract") and b.endswith("boards"))
        or (b == a + " + speech"))]
    rows = []
    for b, a in pairs:
        d = [float(x["hit1"]) - float(y["hit1"]) for x, y in zip(res[b], res[a])]
        lo, hi = cluster_ci(d, lec_of, [q.get("group", q["qid"]) for q in ans])
        rows.append({"label": f"{b} minus {a}", "type": "diff", "m": len(d), "diff": float(np.mean(d)), "low": lo, "high": hi,
                     "note": f"better on {sum(x > 0 for x in d)}, worse on {sum(x < 0 for x in d)}"})
    table("E3.6", "Paired differences in Hit@1", rows or [not_run("no pair", "needs two systems")],
          f"Same resampling. Only {len(set(lec_of))} lectures here, so the ranges are rough.")
    rows = []
    for x in sys_:
        if x["sources"] == "board":
            keep = x["s"].w_lex
            for w, lab in ((1.0, "words only"), (0.0, "meaning only"), (keep, "both, as shipped")):
                x["s"].w_lex = w
                rows.append(rate(f"{x['name']}, {lab}", sum(judge(x["s"], q, "board")["hit1"] for q in ans), len(ans)))
            x["s"].w_lex = keep
    table("E3.7", "Hit@1 with half of the ranker switched off", rows or [not_run("all", "no complete board reader")])
    # Every single answer, so anyone can look at the failures and not only the averages.
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "per_question.json").write_text(json.dumps(
        [{"qid": q["qid"], "question": q["question"], "stratum": q.get("kind"),
          "systems": {n: {"hit1": rs[i]["hit1"], "hit5": rs[i]["hit5"], "top": rs[i]["top"], "score": round(rs[i]["best"], 3)} for n, rs in res.items()}}
         for i, q in enumerate(ans)], ensure_ascii=False, indent=1))
    worst()
    e4(sys_, ans, [q for q in qs if not q["truth"]])


def span(x: dict) -> float:
    return statistics.median([m["t1"] - m["t0"] for m in x["s"].m if x["sources"] in ("both", m["source"])] or [0])


def random_order(sys_: list[dict], ans: list[dict]) -> dict[str, float]:
    """What a ranker that knows nothing would score: the expected hit rate over every ordering of the
    moments it may return (those of the first board system; the captions if there are no boards)."""
    x = next((x for x in sys_ if x["sources"] == "board"), sys_[0])

    def at_least_one(n: int, h: int, k: int) -> float:
        miss = 1.0
        for i in range(min(k, n)):
            miss *= max(n - h - i, 0) / (n - i)
        return 1 - miss

    out = Counter()
    for q in ans:
        ms = [m for m in x["s"].m if m["source"] == x["sources"] and (not q["lec"] or m["lec"] == q["lec"])
              and m["lec"] not in q.get("exclude", ())]
        for key, k, ok in (("hit1", 1, hit), ("hit5", 5, hit), ("hit1_30", 1, lambda m, t: hit(m, t, 30)),
                           ("hit5_30", 5, lambda m, t: hit(m, t, 30)), ("land1", 1, lands)):
            out[key] += at_least_one(len(ms), sum(ok(m, q["truth"]) for m in ms), k) / len(ans)
    return out


def transcript_opponent(lecs: list[str], specs: list[dict], ans: list[dict]) -> tuple[list, list[dict]]:
    """[(row label, per-question results, note)] on the lectures that have a usable NPTEL transcript."""
    have = [x for x in lecs if transcript.passages(x)]
    qs = [q for q in ans if q["truth"][0][0] in have]
    if not qs:
        return [], []
    note = f"lectures: {', '.join(have)}"
    out = []
    for name, ms in (("captions", [m for x in have for m in notes.speech_moments(x)]),
                     ("NPTEL transcript", [m for x in have for m in transcript.moments(x)])):
        s = Searcher(ms)
        span = statistics.median(m["t1"] - m["t0"] for m in ms)
        out.append((f"[T] Speech only ({name})", [judge(s, q, "speech") for q in qs], f"{note}; median passage {span:.0f} s"))
    for x in systems(have, specs):
        if x["sources"] == "board":
            out.append((f"[T] {x['name']}", [judge(x["s"], q, "board") for q in qs], note))
    return out, qs


def worst(n: int = 10) -> None:
    """The questions the fewest systems get, read back from per_question.json so anyone can check."""
    items = json.loads((RESULTS / "per_question.json").read_text())
    score = lambda x, k: sum(s[k] for s in x["systems"].values())  # noqa: E731
    items.sort(key=lambda x: (score(x, "hit1"), score(x, "hit5"), x["qid"]))
    table("E3.8", f"The {n} worst questions (from eval/results/per_question.json)",
          [value(x["qid"], f"first: {score(x, 'hit1')}, top five: {score(x, 'hit5')} of {len(x['systems'])} systems", "",
                 f"[{x['stratum']}] {x['question']}") for x in items[:n]])


def e4(sys_: list[dict], ans: list[dict], none: list[dict]) -> None:
    if not none:
        return table("E4", "Not found", [not_run("all systems", "no unanswerable questions for this split")])
    rows, curves = [], {}
    for x in sys_:
        if x["sources"] != "board":
            continue
        A, N = [judge(x["s"], q, "board") for q in ans], [judge(x["s"], q, "board") for q in none]
        p = accept_point(A, N, frozen.THRESHOLD)
        warn = "" if x["spec"]["reader"] == frozen.THRESHOLD_READER else f"threshold was chosen on {frozen.THRESHOLD_READER} text"
        rows += [rate(f"{x['name']}: answerable questions given a result", p["kept"], p["answerable"], warn),
                 rate(f"{x['name']}: unanswerable questions given a result (should be 0)", p["none_accepted"], p["unanswerable"])]
        for st in sorted({q.get("stratum") or "other" for q in none}):
            sel = [r for r, q in zip(N, none) if (q.get("stratum") or "other") == st]
            rows.append(rate(f"    of these, '{st}'", sum(r["best"] >= frozen.THRESHOLD for r in sel), len(sel)))
        rows.append(rate(f"{x['name']}: wrong among all results given", p["wrong"], p["accepted"]))
        curves[x["name"]] = [accept_point(A, N, t) for t in np.arange(0, 1.001, 0.02)]
    table("E4", f"Not found: the rule at threshold {frozen.THRESHOLD}", rows,
          "'Wrong' = an unanswerable question got a result, or the first result was not the moment. The share depends on the "
          "mix of questions. Full curve: eval/results/notfound_curve.json and .png")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "notfound_curve.json").write_text(json.dumps({"threshold": frozen.THRESHOLD, "curves": curves}, indent=1))
    plot(curves)


def plot(curves: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, grid = "#1B1B18", "#5E5B52", "#D9D4C5"
    fig, axes = plt.subplots(1, len(curves), figsize=(5.2 * len(curves), 3.8), sharey=True, squeeze=False, facecolor="#ffffff")
    for ax, (name, c) in zip(axes[0], curves.items()):
        x = [p["threshold"] for p in c]
        for key, den, col, lab in (("kept", "answerable", "#257de0", "answerable, given a result"),
                                   ("none_accepted", "unanswerable", "#f47230", "unanswerable, given a result")):
            ax.plot(x, [100 * p[key] / max(p[den], 1) for p in c], color=col, lw=2, label=f"{lab} (N = {c[0][den]})")
        ax.axvline(frozen.THRESHOLD, color=soft, lw=1)
        ax.text(frozen.THRESHOLD + 0.01, 50, f"frozen {frozen.THRESHOLD}", color=soft, fontsize=8)
        ax.set_facecolor("#ffffff")
        ax.set_title(name, loc="left", color=ink, fontsize=10)
        ax.set(xlim=(0, 1), ylim=(0, 102))
        ax.set_xlabel("score threshold", color=soft, fontsize=9)
        ax.tick_params(colors=soft, labelsize=8, length=0)
        ax.grid(axis="y", color=grid, lw=0.6)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.legend(frameon=False, fontsize=8, labelcolor=ink, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    axes[0][0].set_ylabel("% of questions", color=soft, fontsize=9)
    fig.savefig(RESULTS / "notfound_curve.png", dpi=130, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


# ---------- H: the handwriting key ----------

def hand_table() -> None:
    k = handwriting.key()
    style = {c["lec_id"]: c["style"] for c in readers.catalog()}
    frames, empty, moved, hidden = [], 0, 0, 0
    for f in k["frames"]:
        if not f["lines"] and not f["labels"]:
            empty += 1
        elif splits.of(f["lec"]) == "heldout" and not frozen.FROZEN:
            hidden += 1
        else:
            kf = next((x for x in readers.keyframes(f["lec"]) if x["idx"] == f["idx"]), None)
            if kf is None or readers.image_sha(f["lec"], kf) != f["image_sha256"]:
                moved += 1
            else:
                frames.append((f, kf))
    checked = sum(bool(f.get("checked_by")) for f in k["frames"])
    note = (f"Key drafted by two closed models ({', '.join(k['drafters'])}) from the pictures alone; {checked} of {len(k['frames'])} frames "
            f"have checked_by set. Skipped: {empty} frames with no lines and no labels"
            + (f", {moved} whose picture has changed" if moved else "")
            + (f", {hidden} held-out frames (hidden until the freeze)" if hidden else "")
            + ". Precision is a lower bound: the key leaves hidden writing out.")
    cells = sorted({(splits.of(f["lec"]), style[f["lec"]]) for f, _ in frames})
    for split, medium in cells:
        sel = [(f, kf) for f, kf in frames if (splits.of(f["lec"]), style[f["lec"]]) == (split, medium)]
        rows, never = [], []
        for reader, prompt, image in TESSERACT + PATRAM + QWEN:
            name, got = spec_name(reader, prompt, image), []
            for f, kf in sel:
                try:
                    r = readers.read_keyframe(f["lec"], kf, reader, prompt, LIVE, image)
                except readers.NotCached:
                    continue
                got.append((handwriting.key_text(f), "" if readers.looped(r) else r["text"], "" if readers.looped(r) else r["raw"], readers.looped(r)))
            if not got:
                never.append(name)
                continue
            gap = f"{len(sel) - len(got)} of {len(sel)} key frames not read, left out" if len(got) < len(sel) else ""
            loops = sum(g[3] for g in got)
            gap = "; ".join(x for x in (gap, f"{loops} looped, scored as not read" if loops else "") if x)
            total = {}
            for tag, col, lenient in (("", 1, False), (", lenient", 1, True), (", before clean-up", 2, False)):
                each = [handwriting.counts(g[0], g[col], lenient) for g in got]
                total[tag] = {w: [sum(c[w][i] for c in each) for i in range(3)] for w in ("words", "symbols")}
            for w in ("words", "symbols"):
                ok, in_key, out = total[""][w]
                rows += [rate(f"{name}: {w} recall", ok, in_key, gap), rate(f"{name}: {w} precision", ok, out),
                         rate(f"{name}: {w} precision, before clean-up", total[", before clean-up"][w][0], total[", before clean-up"][w][2])]
            ok, in_key, out = total[", lenient"]["symbols"]
            rows += [rate(f"{name}: symbols recall, lenient", ok, in_key, "partial = d, U = u"), rate(f"{name}: symbols precision, lenient", ok, out)]
        if never:
            rows.append(not_run("no key frame read", "; ".join(never)))
        table(f"H-{split}-{medium}", f"Handwriting: {medium}, {'development' if split == 'dev' else 'held-out'} lectures, {len(sel)} key frames",
              rows, note + " Ranges are Wilson ranges over tokens, which are not independent.")


# ---------- E5, E6 ----------

def e5(lecs: list[str], specs: list[dict]) -> None:
    cat = {c["lec_id"]: c for c in readers.catalog()}
    hours = sum((cat[x].get("duration_s") or max([k["t1"] for k in readers.keyframes(x)], default=0)) for x in lecs) / 3600
    nk = sum(len(readers.readable(x)) for x in lecs)
    rows = [value("lecture hours", f"{hours:.2f}", "h", f"{len(lecs)} lectures"),
            value("keyframes per lecture hour", f"{nk / hours:.0f}" if hours else "no data", "", f"{nk} keyframes with writing; frames of the lecturer alone are not read")]
    for sp in specs:
        ms, reps = index.collect([(sp["reader"], sp["prompt"], sp["image"])], speech=False, live=LIVE, lecs=lecs)
        size = sum(len(m["md"].encode()) for m in ms)
        if not sp["missing"]:
            rows.append(value(f"{sp['name']}: notes", f"{size / 1024 / max(hours, 1e-9):.0f}", "KB per hour",
                          f"{len(ms)} moments; dropped {sum(r['noise_dropped'] for r in reps)} noise and {sum(r['running_dropped'] for r in reps)} running blocks of {sum(r['blocks_read'] for r in reps)} read"))
        if sp["reader"] != "tesseract":
            got = {x: read_all(x, sp) for x in lecs}
            rs = [r for g in got.values() for r in [*g["readings"].values(), *g["looped"].values()]]
            secs = [r["seconds"] for r in rs if r["seconds"]]
            use = [r["usage"] for r in rs if r.get("usage")]
            rows.append(value(f"{sp['name']}: seconds per call", f"{statistics.median(secs):.1f}" if secs else "no data", "s, median",
                              f"N = {len(secs)}; calls overlap on the server, so this is waiting time and not GPU time"))
            if use:
                rows.append(value(f"{sp['name']}: tokens per call", f"{statistics.mean(u['prompt_tokens'] for u in use):.0f} in, {statistics.mean(u['completion_tokens'] for u in use):.0f} out", "", f"N = {len(use)}"))
            rows.append(rate(f"{sp['name']}: readings cut off at the length limit", sum(r["finish"] == "length" for r in rs), len(rs)))
            for style in sorted({cat[x]["style"] for x, g in got.items() if g["readings"] or g["looped"]}):
                gs = [g for x, g in got.items() if cat[x]["style"] == style]
                rows.append(rate(f"{sp['name']}: not read, answer looped ({style})", sum(len(g["looped"]) for g in gs),
                                 sum(len(g["readings"]) + len(g["looped"]) for g in gs), "cut off and mostly repeated lines; not indexed"))
    # Videos are not committed, so their sizes are remembered the last time they were here.
    f = HERE / "video_bytes.json"
    known = json.loads(f.read_text()) if f.exists() and readers.ROOT == HERE.parent else {}
    now = {x: p.stat().st_size for x in lecs if (p := readers.LECTURES / x / "video.mp4").exists()}
    if now and readers.ROOT == HERE.parent and {**known, **now} != known:
        known = {**known, **now}
        f.write_text(json.dumps(known, indent=1, sort_keys=True) + "\n")
    known = {**known, **now}
    if got := [x for x in lecs if x in known]:
        rows.append(value("video (720p or below)", f"{sum(known[x] for x in got) / 1e6:.0f}", "MB", f"{len(got)} of {len(lecs)} lectures"))
    # Worked out rather than read from index/, which is not committed.
    full = [sp for sp in specs if not sp["missing"]]
    ms, _ = index.collect([(full[0]["reader"], full[0]["prompt"], full[0]["image"])] if full else [], live=LIVE, lecs=lecs)
    size = sum(len(json.dumps(m, ensure_ascii=False).encode()) + 1 for m in ms) + len(ms) * 384 * 2  # e5-small, float16
    rows.append(value("search index size", f"{size / 1e6:.2f}", "MB",
                      f"{len(ms)} moments ({full[0]['name'] if full else 'no board reader'} and captions) with their vectors"))
    table("E5", "Cost and size", rows)


BENCH = HERE / "bench"  # committed; written by scripts/bench_counts.py
LABEL_ERRORS = ("Labels checked by eye on 30 random words per medium were wrong for 14 whiteboard, 5 blackboard, 5 paper, "
                "0 slide words (whiteboard crops checked by an AI helper, not a person). See the amendment in eval/PREREGISTRATION.md.")


def bootstrapped(r: dict, unit: str, note: str) -> dict:  # intervals of a mean, so not N-of-M rates
    lo, hi = r.get("ci95_by_group", r["ci95"])
    return {"type": "value", "value": f"{r['value']:.3f} [{lo:.3f}, {hi:.3f}]", "unit": unit, "note": note}


def e6() -> None:
    """Public benchmarks, from committed files only: no downloaded dataset is opened here."""
    import score_lvdb_retrieval
    import score_reading
    import score_retrieval

    rows = []
    f = BENCH / "lecturevideodb_counts.json"
    counts = json.loads(f.read_text()) if f.exists() else {"keys": {}, "readers": {}}
    preds = sorted(p for p in (HERE.parent / "cache" / "bench" / "lecturevideodb").glob("*.json")
                   if not p.name.endswith((".meta.json", "_ranked.json")))
    if not frozen.FROZEN:  # test frames: a model's score is not looked at before the freeze
        rows += [not_run(f"lecturevideodb: {p.stem}", "hidden until shyampatt/frozen.py says frozen")
                 for p in preds if p.stem.startswith(("patram", "qwen"))]
        preds = [p for p in preds if not p.stem.startswith(("patram", "qwen"))]
    for p in preds:
        r = counts["readers"].get(p.stem)
        if not r or r["predictions_sha256"] != hashlib.sha256(p.read_bytes()).hexdigest():
            rows.append(not_run(f"lecturevideodb: {p.stem}", "its counts are missing or older than the predictions; "
                                "run scripts/bench_counts.py --write where the dataset is"))
            continue
        frames = [{"matched": m, "n_key": k, "n_pred": n, "group": counts["keys"][i]["group"]}
                  for i, (m, k, n, _) in r["frames"].items() if k]  # sorted by id, as written
        missing = sum(not x[3] for x in r["frames"].values())
        if missing == len(r["frames"]):
            rows.append(not_run(f"lecturevideodb: {p.stem}", "no predictions for the sampled items"))
            continue
        o = score_reading._summarise(frames)
        rows.append({"label": f"lecturevideodb: {p.stem}, word recall",
                     **bootstrapped(o["recall_mean"], "mean per image", f"N = {o['n_images']} images; {missing} missing, scored as empty")})
        rows.append({"label": f"lecturevideodb: {p.stem}, word precision", **bootstrapped(o["precision_mean"], "mean per image", "")})
    rows.append(not_run("accessmath (reading)", "no text ground truth, so it cannot be scored"))
    table("E6", "Public benchmarks: reading (LectureVideoDB sample)", rows,
          "Ranges are bootstraps over courses. " + LABEL_ERRORS)

    rows = []
    f = BENCH / "vidore_v3_pharma_queries.json"
    qs = json.loads(f.read_text())["queries"] if f.exists() else []
    for p in sorted((HERE.parent / "cache" / "bench" / "vidore_v3_pharma").glob("*_ranked.json")):
        if not qs:
            break
        r = score_retrieval.score_retrieval(qs, json.loads(p.read_text()))
        for k in ("hit@1", "ndcg@5"):
            rows.append({"label": f"vidore_v3_pharma: {p.stem.removesuffix('_ranked')}, {k}",
                         **bootstrapped(r["metrics"][k], "", f"N = {r['n_queries']} questions")})
    table("E6b", "Public benchmarks: retrieval (ViDoRe v3 pharmaceuticals, annotations CC BY 4.0)",
          rows or [not_run("vidore_v3_pharma", "no queries or rankings committed")])

    # The oracle row needs the dataset, so its aggregate rows are committed and used everywhere.
    f = BENCH / "lvdb_retrieval_oracle_rows.json"
    for t in score_lvdb_retrieval.tables():
        if t["id"] == "E7" and f.exists():
            t["rows"] = [r for r in t["rows"] if not r["label"].startswith("oracle")] + json.loads(f.read_text())
        if not frozen.FROZEN:
            model = [r for r in t["rows"] if r["label"].lower().startswith(("patram", "qwen"))]
            t["rows"] = [r for r in t["rows"] if r not in model]
            if model:
                t["rows"].append(not_run("Patram and Qwen", "hidden until shyampatt/frozen.py says frozen"))
        t["note"] = f"{t['note']} {LABEL_ERRORS}"
        table(**t)


def e8(split: str) -> None:
    """The tutor's handwritten final answer against the exam's official key (eval/score_gate.py)."""
    import score_gate
    part = "dev" if split == "dev" else "heldout"
    n = len(score_gate.videos(part))
    title = f"GATE solution videos: the tutor's handwritten final answer against the official key ({part}, {n} videos)"
    note = ("Right = inside the official range. Accepted answers only are given; the rest go to a person. The range on "
            "the wrong ones is of accepted answers. Rule and wordings were chosen on development videos.")
    try:
        found = score_gate.report(part)
    except (reader.NotCached, KeyError) as e:
        table("E8", title, [not_run("all rows", f"these videos have not been read yet ({e})"[:160])], note)
        return
    rows = []
    for r in found:
        got = r["inside"] + r["outside"]
        rows += [rate(f"{r['label']}: accepted and right", r["inside"], n),
                 rate(f"{r['label']}: accepted but wrong", r["outside"], got, "of accepted answers"),
                 rate(f"{r['label']}: sent to a person", r["review"], n)]
    # What the tutor wrote, and whether by hand, was drafted from the frames by a closed model that is not scored.
    form = {k: v["form"] for k, v in json.loads((HERE / "keys" / "gate_written.json").read_text()).items()}
    ids = [q["id"] for q in score_gate.videos(part)]
    for name, kinds in (("written by hand only", ("handwritten",)), ("also or only printed, or not found", ("both", "printed", "none", None))):
        here = {i for i in ids if form.get(i) in kinds}
        ok, bad = len(here & set(found[0]["ids_inside"])), len(here & set(found[0]["outside_ids"]))
        rows += [rate(f"the rule, answers {name}: accepted and right", ok, len(here)),
                 rate(f"the rule, answers {name}: accepted but wrong", bad, ok + bad, "of accepted answers")]
    table("E8", title, rows, note)
    if part == "heldout":
        e8_after(found, score_gate.videos(part))


def e8_after(found: list[dict], videos: list[dict]) -> None:
    """Two questions asked only after the held-out videos were scored, so neither is a planned result."""
    by = {r["label"]: r for r in found}
    paper = [f"{v['branch']} {v['year']} {v['session']}" for v in videos]  # often one tutor, so resampled whole
    rows = []
    for a, b, name in (("Patram alone, asked plainly", "Qwen alone, asked plainly", "both asked plainly"),
                       ("Patram alone", "Qwen alone", "both told they may answer null"),
                       ("Patram alone, asked plainly", "Qwen alone", "each in the wording it gets most right with")):
        x, y = ([v["id"] in set(by[k]["ids_inside"]) for v in videos] for k in (a, b))
        d = paired_bootstrap(x, y, paper)
        rows.append({"label": f"Patram minus Qwen, answers right, {name}", "type": "diff", "diff": d["diff"], "low": d["low"],
                     "high": d["high"], "m": d["n"], "note": f"only Patram right {sum(i and not j for i, j in zip(x, y))}, "
                                                             f"only Qwen right {sum(j and not i for i, j in zip(x, y))}"})
    why = json.loads((HERE / "keys" / "gate_outside.json").read_text())
    wrong = found[0]["outside_ids"]
    if set(wrong) != set(why["videos"]):
        raise SystemExit("eval/keys/gate_outside.json does not list the same videos as the rule's wrong answers")
    for k, text in why["causes"].items():
        rows.append(rate(f"of the rule's wrong answers: {text}", sum(why["videos"][i]["cause"] == k for i in wrong), len(wrong)))
    table("E8b", "Looked at after the GATE videos were scored: which model reads better alone, and why the rule was wrong", rows,
          "Not planned beforehand. Ranges resample whole exam papers. The causes were assigned from the pictures by a "
          "closed model and no person has checked them.")


# ---------- main ----------

def git(*args: str) -> str:
    r = subprocess.run(["git", "-C", str(HERE.parent), *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="read again through PATRAM_URL (into a separate cache)")
    ap.add_argument("--split", choices=["dev", "heldout", "all"])
    ap.add_argument("--json", type=Path)
    ap.add_argument("--web", type=Path)
    a = ap.parse_args()
    split = a.split or ("heldout" if frozen.FROZEN else "dev")
    if split != "dev" and not frozen.FROZEN:
        sys.exit("held-out results are hidden until shyampatt/frozen.py says FROZEN = True")
    for c in readers.catalog():  # every lecture must be listed, prepared or not
        if c.get("split") != "own":
            splits.of(c["lec_id"])
    leaked = [x for x in frozen.TUNED_ON if splits.table().get(x) == "heldout"]
    if leaked:
        sys.exit(f"constants in frozen.py were tuned on {leaked}, which eval/split.json marks heldout")
    lecs = lectures(split)
    scored = [x for x in lecs if split != "heldout" or splits.of(x) == "heldout"]
    stale = [f"{x}/{k['file']}" for x in lecs for k in readers.readable(x)
             if readers.stored_hashes().get(x, {}).get(Path(k["file"]).name) != readers.image_sha(x, k)]
    commit = git("rev-parse", "--short", "HEAD") or "uncommitted"
    print(f"Shyampatt evaluation   split: {split}   "
          f"commit: {commit}{' + local changes' if commit != 'uncommitted' and git('status', '--porcelain', '-uno') else ''}")
    print(f"scored lectures: {', '.join(scored) or 'none ready'}")
    if stale:
        print(f"WARNING: {len(stale)} keyframes are not in cache/frame_sha256.json as they are now; run scripts/frame_hashes.py")
    if lecs:
        complete, partial, never = reader_specs(lecs)
        qs = load_questions(split)
        import second  # here, because it reads the frozen settings and is only needed with lectures
        head = [q for q in qs if q["truth"] and q["set"] in HEADLINE]
        second.tables(lecs, head, [q for q in qs if not q["truth"]], table, rate, value, not_run)
        e1(scored)
        e1_bracket(scored)
        e2(scored, complete + partial, never)
        hand_table()
        e3(lecs, complete, partial, never, qs)
        e5(lecs, complete + partial)
    e6()
    e8(split)
    out = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "commit": commit, "split": split, "live": a.live, "tables": TABLES}
    for p in (a.json, a.web):
        if p:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
            print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
