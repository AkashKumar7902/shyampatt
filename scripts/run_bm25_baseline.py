"""Word-overlap retrieval (BM25) over page text, on the retrieval benchmark. CPU, seconds.

    python scripts/run_bm25_baseline.py                    # over the Tesseract page text
    python scripts/run_bm25_baseline.py --source markdown  # over the text shipped with the dataset
    python scripts/run_bm25_baseline.py --pages other.json --name patram   # any {page_id: text}

With the retriever held fixed, the difference between two sources is a difference in reading. The
dataset's own "markdown" comes from its authors' OCR pipeline: a reference reader, not ground truth.
Tokens are the ones eval/score_reading.py matches on; no stemming, no stop words, library defaults.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from rank_bm25 import BM25Okapi  # noqa: E402

from score_reading import tokens  # noqa: E402
from score_retrieval import format_report, score_retrieval  # noqa: E402
from shyampatt import bench  # noqa: E402

KEEP = 100  # pages listed per query


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["tesseract", "markdown"], default="tesseract")
    parser.add_argument("--pages", type=Path, help="JSON {page_id: text} to use instead of --source")
    parser.add_argument("--name", help="label for the output file when --pages is given")
    args = parser.parse_args()

    out_dir = ROOT / "cache" / "bench" / "vidore_v3_pharma"
    if args.pages:
        path, name = args.pages, args.name or args.pages.stem
    elif args.source == "tesseract":
        path, name = out_dir / "tesseract_pages.json", "tesseract"
    else:
        path, name = bench.PHARMA_SUBSET / "markdown.json", "markdown"
    text = json.loads(path.read_text(encoding="utf-8"))

    page_ids = [p["page_id"] for p in bench.iter_corpus()]
    missing = [p for p in page_ids if p not in text]
    if missing:
        raise SystemExit(f"{path} lacks {len(missing)} of the {len(page_ids)} pages, e.g. {missing[0]}")
    index = BM25Okapi([tokens(text[p]) for p in page_ids])

    queries = list(bench.iter_queries())
    ranked = {}
    for q in queries:
        scores = index.get_scores(tokens(q["question"]))
        order = sorted(range(len(page_ids)), key=lambda i: (-scores[i], page_ids[i]))
        ranked[q["qid"]] = [page_ids[i] for i in order[:KEEP]]

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"bm25_{name}_ranked.json"
    out.write_text(json.dumps(ranked) + "\n")
    print(f"BM25 over {name} text ({len(page_ids)} pages)  ->  {out}")
    print(format_report(score_retrieval(queries, ranked, set(page_ids))))


if __name__ == "__main__":
    main()
