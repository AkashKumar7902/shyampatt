"""Score ranked pages against the retrieval benchmark.

    python eval/score_retrieval.py ranked.json
    python eval/score_retrieval.py ranked.json --bench vidore_v3_pharma --json result.json

RANKED is a JSON object {qid: [page_id, page_id, ...]}, best first. Every sampled query is scored:
one missing from the file scores zero. A page listed twice counts only at its first place.

METRICS, each computed per query and then averaged (N = number of queries):

  recall@k  relevant pages found in the top k / all relevant pages of the query. Questions here have
            about 4.8 relevant pages on average, so recall@1 cannot come near 1 even for a perfect
            system; read it next to hit@k.
  hit@k     1 if at least one relevant page is in the top k, else 0.
  MRR@10    1 / rank of the first relevant page, 0 if none in the top 10.
  nDCG@5    gain = relevance grade (2: the page holds the whole answer; 1: it is needed but not
            enough), discount log2(rank + 1), divided by the best possible ordering. Linear gain,
            as in trec_eval.

Intervals are 95% percentile bootstrap over queries (10,000 resamples, fixed seed).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from score_reading import bootstrap_ratio  # noqa: E402
from shyampatt import bench  # noqa: E402

KS = (1, 5, 10)


def query_metrics(ranked: list[str], relevance: dict[str, int]) -> dict[str, float]:
    ranked = list(dict.fromkeys(ranked))  # drop repeats, keep order
    out = {}
    for k in KS:
        found = sum(p in relevance for p in ranked[:k])
        out[f"recall@{k}"] = found / len(relevance)
        out[f"hit@{k}"] = float(found > 0)
    out["mrr@10"] = next((1 / i for i, p in enumerate(ranked[:10], 1) if p in relevance), 0.0)
    dcg = sum(relevance.get(p, 0) / math.log2(i + 1) for i, p in enumerate(ranked[:5], 1))
    ideal = sum(g / math.log2(i + 1) for i, g in enumerate(sorted(relevance.values(), reverse=True)[:5], 1))
    out["ndcg@5"] = dcg / ideal
    return out


def score_retrieval(queries: list[dict], ranked: dict[str, list[str]], page_ids: set[str] | None = None) -> dict:
    per_query = [query_metrics(ranked.get(q["qid"], []), q["relevance"]) for q in queries]
    n = len(per_query)
    metrics = {}
    for name in per_query[0]:
        values = [m[name] for m in per_query]
        metrics[name] = {"value": sum(values) / n, "ci95": bootstrap_ratio(values, [1] * n)}
    known = page_ids or set()
    return {
        "n_queries": n,
        "n_missing_queries": sum(q["qid"] not in ranked for q in queries),
        "n_queries_with_repeated_pages": sum(len(set(v)) != len(v) for v in ranked.values()),
        "n_unknown_page_ids": len({p for v in ranked.values() for p in v} - known) if known else None,
        "metrics": metrics,
    }


def format_report(result: dict) -> str:
    lines = [f"N = {result['n_queries']} queries (missing: {result['n_missing_queries']}, "
             f"with repeated pages: {result['n_queries_with_repeated_pages']}, "
             f"unknown page ids: {result['n_unknown_page_ids']})"]
    for name in [f"recall@{k}" for k in KS] + [f"hit@{k}" for k in KS] + ["mrr@10", "ndcg@5"]:
        m = result["metrics"][name]
        lines.append(f"  {name:<10} {m['value']:.3f}  95% [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ranked", type=Path, help="JSON object {qid: [page_id, ...]}")
    parser.add_argument("--bench", default="vidore_v3_pharma", choices=bench.RETRIEVAL_BENCHES)
    parser.add_argument("--json", type=Path, help="also write the result here")
    args = parser.parse_args()
    ranked = json.loads(args.ranked.read_text(encoding="utf-8"))
    pages = {p["page_id"] for p in bench.iter_corpus(args.bench)}
    result = score_retrieval(list(bench.iter_queries(args.bench)), ranked, pages)
    print(f"benchmark: {args.bench}   ranked: {args.ranked}   corpus: {len(pages)} pages")
    print(format_report(result))
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
