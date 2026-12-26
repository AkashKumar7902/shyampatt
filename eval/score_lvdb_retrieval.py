"""Score readers on the LectureVideoDB word-spotting benchmark: "find the frame where this was written".

    python eval/score_lvdb_retrieval.py                    # every cached reader, and the oracle
    python eval/score_lvdb_retrieval.py A.json             # one reader, and the oracle
    python eval/score_lvdb_retrieval.py A.json B.json      # both, and B minus A, paired
    python eval/score_lvdb_retrieval.py A.json --json result.json

A predictions file is a JSON object {frame id: text the reader produced}. The corpus and queries are
the committed files made by scripts/make_lvdb_retrieval.py (rule: data/bench/README.md, section 4).

READ THE "<medium> only" ROWS to judge the reading of one medium. A query belongs to the medium of
the frame it was taken from, but its words are often on frames of other media too, and finding them
on a slide answers a "blackboard" query without reading any blackboard. "blackboard only" holds the
queries that nothing but blackboard frames answer.

HOW A READER IS SCORED. Its text for every corpus frame goes into one BM25 index; each query is run
against it. Retriever, tokeniser (shyampatt/textnorm.py, what the product indexes with) and queries
are the same for every reader, so a difference between two rows is a difference in reading. A frame
holding none of the query's words is never returned, not even to fill up a top 10.

  hit@k      1 if a relevant frame is among the first k, else 0
  recall@10  relevant frames in the first 10 / all relevant frames (below 1 for a perfect system
             when a query has more than 10)
  MRR@10     1 / rank of the first relevant frame, 0 if none in the first 10

"oracle" indexes the human annotation itself: the ceiling of this benchmark.

A MISSING FRAME IS NOT A BLANK FRAME. "" means the reader looked and saw nothing, and counts. An id
that is absent from the file means the frame was never read: it is listed, taken out of the corpus
(and out of the relevant sets; a query left with no relevant frame is dropped), and in a paired
comparison it is taken out for BOTH readers. A reader with missing frames has an easier corpus, so
compare readers by the paired lines, not across rows.

INTERVALS are 95% percentile bootstrap, fixed seed, over queries; and again resampling whole source
videos (queries from one video succeed and fail together: read this one) and whole courses (only 7:
rough). Differences are paired: both readers answer the same queries in each resample.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

from score_reading import bootstrap_ratio  # noqa: E402
from shyampatt import bench  # noqa: E402
from shyampatt.stats import paired_bootstrap  # noqa: E402
from shyampatt.textnorm import tokens  # noqa: E402

K1, B = 1.2, 0.75  # textbook BM25; nothing here was tuned on this benchmark
TOP = 10
METRICS = ("hit@1", "hit@5", "recall@10", "mrr@10")
MEDIA = ("slides", "whiteboard", "paper", "blackboard")
OWN = " only"  # "blackboard only": queries that nothing but a blackboard frame answers

CACHE = ROOT / "cache" / "bench"
# The readers looked for when no file is named. Tesseract's corpus run has its own folder so that the
# 300-frame reading scores (which score every file in cache/bench/lecturevideodb/) stay as they were.
READERS = {
    "tesseract": CACHE / "lecturevideodb_retrieval" / "tesseract.json",
    "patram_ocr": CACHE / "lecturevideodb" / "patram_ocr.json",
    "patram_markdown": CACHE / "lecturevideodb" / "patram_markdown.json",
    "qwen_ocr": CACHE / "lecturevideodb" / "qwen_ocr.json",
}
BASELINE = "tesseract"
# (reader, compared with). Every reader against Tesseract, and Patram against the other open model.
PAIRS = [(name, BASELINE) for name in READERS if name != BASELINE] + [("patram_ocr", "qwen_ocr")]


# ---------------------------------------------------------------------------- retrieval

class BM25:
    """Okapi BM25 over {frame id: tokens}. Written out so replaying needs no extra package."""

    def __init__(self, docs: dict[str, list[str]]):
        self.n = len(docs)
        self.length = {i: len(d) for i, d in docs.items()}
        self.average = sum(self.length.values()) / max(self.n, 1) or 1.0
        self.postings: dict[str, list[tuple[str, int]]] = defaultdict(list)
        for i, doc in docs.items():
            for word, count in Counter(doc).items():
                self.postings[word].append((i, count))
        # Equal scores are ordered by a hash of the id: fixed, and unrelated to course or time.
        self.tie = {i: hashlib.sha1(i.encode()).hexdigest() for i in docs}

    def search(self, query: list[str], top: int = TOP) -> list[str]:
        """Best first; only frames that hold at least one of the query's words."""
        scores: dict[str, float] = defaultdict(float)
        for word in dict.fromkeys(query):
            found = self.postings.get(word, [])
            idf = math.log(1 + (self.n - len(found) + 0.5) / (len(found) + 0.5))
            for i, count in found:
                norm = K1 * (1 - B + B * self.length[i] / self.average)
                scores[i] += idf * count * (K1 + 1) / (count + norm)
        return sorted(scores, key=lambda i: (-scores[i], self.tie[i]))[:top]


def query_metrics(ranked: list[str], relevant: set[str]) -> dict[str, float]:
    first = next((rank for rank, f in enumerate(ranked[:TOP], 1) if f in relevant), None)
    return {"hit@1": float(any(f in relevant for f in ranked[:1])),
            "hit@5": float(any(f in relevant for f in ranked[:5])),
            "recall@10": sum(f in relevant for f in ranked[:10]) / len(relevant),
            "mrr@10": 1 / first if first else 0.0}


def run_queries(predictions: dict[str, str], queries: list[dict], frames: list[str]) -> list[dict]:
    """One row of metrics per query that still has a relevant frame among `frames`."""
    index = BM25({f: tokens(predictions[f]) for f in frames})
    present, rows = set(frames), []
    for q in queries:
        relevant = set(q["relevant"]) & present
        if relevant:
            rows.append({**query_metrics(index.search(tokens(q["text"])), relevant),
                         "qid": q["qid"], "medium": q["medium"], "type": q["type"],
                         "video": q["video"], "course": q["course"], "own": q.get("own_medium_only", False)})
    return rows


def subsets(rows: list[dict]) -> dict[str, list[dict]]:
    """The rows overall, per medium of the query's source frame (all of them, and those whose every
    relevant frame is in that medium), and per query type."""
    out = {"overall": rows}
    out.update({m: [r for r in rows if r["medium"] == m] for m in MEDIA})
    out.update({m + OWN: [r for r in rows if r["medium"] == m and r["own"]] for m in MEDIA})
    out.update({f"{t} queries": [r for r in rows if r["type"] == t] for t in ("word", "pair")})
    return {name: chosen for name, chosen in out.items() if chosen}


def summarise(rows: list[dict]) -> dict:
    ones = [1] * len(rows)
    out: dict = {"n_queries": len(rows), "n_videos": len({r["video"] for r in rows}),
                 "n_courses": len({r["course"] for r in rows}), "metrics": {}}
    for name in METRICS:
        values = [r[name] for r in rows]
        m = {"value": sum(values) / len(values), "sum": sum(values), "ci95": bootstrap_ratio(values, ones)}
        for unit in ("video", "course"):
            groups = [r[unit] for r in rows]
            # With one or two groups a group bootstrap says nothing, so none is given.
            m[f"ci95_by_{unit}"] = bootstrap_ratio(values, ones, groups) if len(set(groups)) > 2 else None
        out["metrics"][name] = m
    return out


def load_predictions(path: Path) -> dict[str, str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not all(isinstance(v, str) for v in data.values()):
        raise ValueError(f"{path} is not a JSON object {{frame id: text}}")
    return data


def oracle_predictions() -> dict[str, str]:
    """The human annotation of every corpus frame as if a reader had produced it. Needs the dataset."""
    frames = bench.LVDB_ROOT / "Frames"
    return {f: " ".join(bench.lvdb_words(frames / f"{f.removeprefix('lvdb/')}.xml"))
            for f in bench.lvdb_corpus_ids()}


def evaluate(predictions: dict[str, str], queries: list[dict] | None = None,
             corpus: list[str] | None = None) -> dict:
    """One reader on its own: every frame it read, every query that can still be answered."""
    queries = queries or bench.lvdb_retrieval_queries()
    corpus = corpus or bench.lvdb_corpus_ids()
    frames = [f for f in corpus if f in predictions]
    if not frames:
        raise ValueError("no prediction is for a frame of the corpus")
    rows = run_queries(predictions, queries, frames)
    return {"n_corpus": len(corpus), "n_frames": len(frames),
            "missing_frames": [f for f in corpus if f not in predictions],
            "n_empty_frames": sum(not predictions[f].strip() for f in frames),
            "n_queries": len(rows), "n_queries_dropped": len(queries) - len(rows),
            "sets": {name: summarise(chosen) for name, chosen in subsets(rows).items()}}


def compare(a: dict[str, str], b: dict[str, str], queries: list[dict] | None = None,
            corpus: list[str] | None = None) -> dict:
    """B minus A on the frames both read, over the same queries."""
    queries = queries or bench.lvdb_retrieval_queries()
    corpus = corpus or bench.lvdb_corpus_ids()
    frames = [f for f in corpus if f in a and f in b]
    if not frames:
        raise ValueError("the two files share no frame of the corpus")
    rows_a, rows_b = run_queries(a, queries, frames), run_queries(b, queries, frames)
    both = {r["qid"]: r for r in rows_a}
    out = {"n_frames": len(frames), "excluded_frames": [f for f in corpus if f not in frames],
           "n_queries": len(rows_a), "sets": {}}
    for name, chosen in subsets(rows_b).items():
        before = [both[r["qid"]] for r in chosen]
        videos = [r["video"] for r in chosen]
        out["sets"][name] = {}
        for metric in METRICS:
            x, y = [r[metric] for r in chosen], [r[metric] for r in before]
            out["sets"][name][metric] = {
                **paired_bootstrap(x, y, n=10_000),
                "by_video": paired_bootstrap(x, y, videos, n=10_000),
                "a": sum(y) / len(y), "b": sum(x) / len(x)}
    return out


# ----------------------------------------------------------------------------- printing

def _range(ci) -> str:
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "      -       "


def format_report(name: str, result: dict) -> str:
    lines = [f"\n{name}: {result['n_frames']} of {result['n_corpus']} frames read "
             f"({result['n_empty_frames']} with no text), {result['n_queries']} queries"
             + (f" ({result['n_queries_dropped']} dropped: no relevant frame left)"
                if result["n_queries_dropped"] else ""),
             f"  {'set':<16} {'N':>4}  {'metric':<9} {'value':>6}  {'95% by query':<16}"
             f" {'95% by video':<16} {'95% by course':<16}"]
    if missing := result["missing_frames"]:
        lines.insert(1, f"  NOT READ, excluded ({len(missing)}): {', '.join(missing[:8])}"
                        + (" ..." if len(missing) > 8 else ""))
    for label, s in result["sets"].items():
        for metric, m in s["metrics"].items():
            lines.append(f"  {label:<16} {s['n_queries']:>4}  {metric:<9} {m['value']:>6.3f}  {_range(m['ci95']):<16}"
                         f" {_range(m['ci95_by_video']):<16} {_range(m['ci95_by_course']):<16}")
    return "\n".join(lines)


def format_comparison(name_a: str, name_b: str, result: dict) -> str:
    lines = [f"\nPAIRED: {name_b} minus {name_a}, both on the same {result['n_frames']} frames "
             f"({len(result['excluded_frames'])} excluded) and {result['n_queries']} queries",
             f"  {'set':<16} {'metric':<9} {name_a[:10]:>10} {name_b[:10]:>10} {'diff':>7}  "
             f"{'95% by query':<18} {'95% by video':<18}"]
    for label, metrics in result["sets"].items():
        for metric, d in metrics.items():
            v = d["by_video"]
            lines.append(f"  {label:<16} {metric:<9} {d['a']:>10.3f} {d['b']:>10.3f} {d['diff']:>+7.3f}  "
                         f"[{d['low']:+.3f}, {d['high']:+.3f}]   [{v['low']:+.3f}, {v['high']:+.3f}]")
    return "\n".join(lines)


# ------------------------------------------------------------- rows for eval/run.py

def _shown(set_name: str) -> tuple[str, ...]:
    """What goes into run.py's tables: all four overall, hit@1 and hit@5 per medium, no query types."""
    if set_name == "overall":
        return METRICS
    return ("hit@1", "hit@5") if set_name.removesuffix(OWN) in MEDIA else ()


def _rows(label: str, result: dict) -> list[dict]:
    """Table rows in eval/run.py's format. Ranges are the by-video bootstrap."""
    note = "95% by resampling videos"
    if result["missing_frames"]:
        note += f"; {len(result['missing_frames'])} frames not read, excluded"
    rows = []
    for name, s in result["sets"].items():
        for metric in _shown(name):
            m, title = s["metrics"][metric], f"{label}: {metric}, {name}"
            low, high = m["ci95_by_video"] or m["ci95"]
            if metric.startswith("hit"):
                rows.append({"label": title, "type": "rate", "n": int(round(m["sum"])), "m": s["n_queries"],
                             "rate": m["value"], "low": low, "high": high, "note": note})
            else:
                rows.append({"label": title, "type": "value", "value": f"{m['value']:.3f} [{low:.3f}, {high:.3f}]",
                             "unit": f"over {s['n_queries']} queries", "note": note})
    return rows


def tables() -> list[dict]:
    """The benchmark as tables for eval/run.py:

        for t in score_lvdb_retrieval.tables():
            table(**t)          # keys: id, title, rows, note, columns

    Row types are run.py's own: "rate" (n, m, rate, low, high), "value", "diff" (diff, low, high,
    m) and "not_run". Never raises for a missing reader or a missing dataset: it says so in a row.
    """
    rows, paired, cached = [], [], {}
    try:
        queries, corpus = bench.lvdb_retrieval_queries(), bench.lvdb_corpus_ids()
    except FileNotFoundError as e:
        return [{"id": "E7", "title": "Word spotting on LectureVideoDB", "note": "", "columns": None,
                 "rows": [{"label": "all", "type": "not_run", "note": str(e)}]}]
    for name, path in READERS.items():
        try:
            cached[name] = load_predictions(path)
            rows += _rows(name, evaluate(cached[name], queries, corpus))
        except (FileNotFoundError, ValueError) as e:
            why = "no predictions cached" if isinstance(e, FileNotFoundError) else str(e)
            rows.append({"label": name, "type": "not_run", "note": why})
    try:
        rows += _rows("oracle (human labels)", evaluate(oracle_predictions(), queries, corpus))
    except FileNotFoundError:
        rows.append({"label": "oracle (human labels)", "type": "not_run",
                     "note": "needs the dataset: scripts/prepare_bench.py lecturevideodb"})

    for name, against in PAIRS:
        if name not in cached or against not in cached:
            continue
        try:
            result = compare(cached[against], cached[name], queries, corpus)
        except ValueError as e:
            paired.append({"label": name, "type": "not_run", "note": str(e)})
            continue
        for label, metrics in result["sets"].items():
            for metric in _shown(label):
                v = metrics[metric]["by_video"]
                paired.append({"label": f"{name} minus {against}: {metric}, {label}", "type": "diff",
                               "diff": v["diff"], "low": v["low"], "high": v["high"], "m": v["n"],
                               "note": f"{len(result['excluded_frames'])} frames excluded from both"})
    if not paired:
        paired = [{"label": f"Patram minus {BASELINE}", "type": "not_run",
                   "note": "needs both: scripts/run_patram_bench.py (GPU)"}]
    head = f"{len(corpus)} frames, {len(queries)} queries made from human labels"
    return [
        {"id": "E7", "title": f"Find the frame where this was written (LectureVideoDB; {head})", "rows": rows,
         "note": "BM25 over each reader's text. Word spotting only: no questions, no paraphrase. "
                 "'<medium> only' = no frame of another medium answers the query.", "columns": None},
        {"id": "E7b", "title": "The same, paired: one reader minus another", "rows": paired,
         "note": "Same frames and queries for both; 95% range by resampling videos.",
         "columns": None},
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", nargs="*", type=Path, help="{frame id: text}; none = every cached reader")
    parser.add_argument("--no-oracle", action="store_true", help="skip the oracle row (it needs the dataset)")
    parser.add_argument("--json", type=Path, help="also write every number here")
    args = parser.parse_args()

    if len(args.predictions) > 2:
        parser.error("at most two files (a paired comparison is between two readers)")
    paths = {p.stem: p for p in args.predictions}
    if len(paths) < len(args.predictions):  # same file name in two folders
        paths = {str(p): p for p in args.predictions}
    if not paths:
        paths = {name: p for name, p in READERS.items() if p.exists()}
        for name in READERS.keys() - paths.keys():
            print(f"{name}: not run (no {READERS[name].relative_to(ROOT)})")
    if not paths:
        raise SystemExit("no predictions to score")

    predictions = {name: load_predictions(p) for name, p in paths.items()}
    corpus, queries = bench.lvdb_corpus_ids(), bench.lvdb_retrieval_queries()
    print(f"LectureVideoDB word spotting: {len(corpus)} frames, {len(queries)} queries, "
          f"BM25 k1={K1} b={B}, {sum(len(q['relevant']) for q in queries) / len(queries):.1f} "
          f"relevant frames per query on average")
    out: dict = {"readers": {}, "paired": {}}
    everyone = dict(predictions)
    if not args.no_oracle:
        everyone["oracle (human labels)"] = oracle_predictions()
    for name, preds in everyone.items():
        out["readers"][name] = evaluate(preds, queries, corpus)
        print(format_report(name, out["readers"][name]))

    names = list(predictions)
    # Two files named: the second minus the first. Cached readers: each minus Tesseract.
    pairs = ([(names[0], names[1])] if args.predictions and len(names) == 2 else
             [(BASELINE, n) for n in names if n != BASELINE] if not args.predictions and BASELINE in names else [])
    for a, b in pairs:
        out["paired"][f"{b} minus {a}"] = result = compare(predictions[a], predictions[b], queries, corpus)
        print(format_comparison(a, b, result))
    if args.json:
        args.json.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
