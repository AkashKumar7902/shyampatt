"""Patram on the word-spotting corpus, which contains the 300-frame reading sample, then score both.

    export PATRAM_URL=...                        # see scripts/modal_patram.py
    python scripts/run_patram_bench.py                                   # the "ocr" prompt
    python scripts/run_patram_bench.py --prompt ocr --prompt markdown    # both
    python scripts/run_patram_bench.py --score-only FILE.json            # score {frame id: text}; read nothing

Writes cache/bench/lecturevideodb/<model>_<prompt>.json ({frame id: text}, only frames that were
really read) and patram_<prompt>.meta.json (what failed and why). Every answer is also kept by
shyampatt/reader.py in cache/patram, so a second run costs nothing and needs no server.

A frame that was not answered is never written as "". It is listed, counted, left out of the
reading score and of the corpus, and left out for BOTH readers in the paired comparisons.

Needs the unpacked frames: scripts/prepare_bench.py lecturevideodb, then
scripts/make_lvdb_retrieval.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import score_lvdb_retrieval as retrieval  # noqa: E402
from score_reading import format_report, score_reading, word_match  # noqa: E402
from shyampatt import bench, reader  # noqa: E402
from shyampatt.stats import paired_bootstrap  # noqa: E402

OUT = ROOT / "cache" / "bench" / "lecturevideodb"
TESSERACT_READING = OUT / "tesseract.json"  # the committed 300-frame baseline
PROBE_FRAMES = 3  # if this many frames in a row fail before any succeeds, the server is the problem


# ------------------------------------------------------------------------------ reading

def read_one(record: dict, prompt: str, model: str = "patram") -> tuple[dict, dict | None, str]:
    """(record, answer or None, why it failed)."""
    try:
        answer = reader.ask([record["image_path"]], reader.PROMPTS[prompt], max_tokens=reader.MAX_TOKENS, model=model)
        if not isinstance(answer.get("text"), str):
            return record, None, "the answer holds no text"
        return record, answer, ""
    except reader.NotCached:
        return record, None, "NotCached: no cached answer and PATRAM_URL is not set"
    except Exception as e:  # one bad frame must not lose the other 799; it is reported below
        return record, None, f"{type(e).__name__}: {e}"[:300]


def read_corpus(records: list[dict], prompt: str, workers: int, model: str = "patram") -> tuple[dict, dict, list]:
    """({id: text}, {id: why it failed}, [ids cut off at the token limit])."""
    results, pending = [], list(records)
    url = os.environ.get("PATRAM_URL")
    while url and pending and not any(answer for _, answer, _ in results):
        results.append(read_one(pending.pop(0), prompt, model))
        if len(results) == PROBE_FRAMES and not any(answer for _, answer, _ in results):
            raise SystemExit(f"{url} answered none of the first {PROBE_FRAMES} frames; nothing was written.\n"
                             f"Last error: {results[-1][2]}")
    with ThreadPoolExecutor(workers) as pool:
        for i, result in enumerate(pool.map(lambda r: read_one(r, prompt, model), pending), 1):
            results.append(result)
            if url and i % 100 == 0:
                print(f"  {i} of {len(pending)}", flush=True)
    texts = {r["id"]: a["text"] for r, a, _ in results if a}
    failed = {r["id"]: why for r, a, why in results if not a}
    truncated = [r["id"] for r, a, _ in results if a and a.get("finish") == "length"]
    return texts, failed, truncated


def write(out_dir: Path, prompt: str, texts: dict, failed: dict, truncated: list, n_corpus: int, model: str = "patram") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{model}_{prompt}.json"
    if path.exists() and len(json.loads(path.read_text(encoding="utf-8"))) > len(texts):
        raise SystemExit(f"{path} already holds more frames than this run read ({len(texts)}); "
                         "not overwriting it. Move it away if that is what you want.")
    path.write_text(json.dumps(texts, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    meta = {"model": model, "prompt": prompt, "prompt_text": reader.PROMPTS[prompt], "max_tokens": reader.MAX_TOKENS,
            "n_corpus": n_corpus, "n_read": len(texts), "n_failed": len(failed), "failed": failed,
            "cut_off_at_token_limit": truncated, "empty_answers": [i for i, t in texts.items() if not t.strip()],
            "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    path.with_name(f"{model}_{prompt}.meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return path


# ------------------------------------------------------------------------------ scoring

def paired_reading(records: list[dict], new: dict[str, str], old: dict[str, str]) -> str:
    """Word recall, new minus Tesseract, over the sampled frames that both read."""
    common = [r for r in records if r["id"] in new and r["id"] in old and word_match(r["words"], "")[1]]
    lines = [f"PAIRED word recall, this reader minus Tesseract, {len(common)} frames both read "
             f"({len(records) - len(common)} of the sample left out)"]
    for kind in ("overall", *retrieval.MEDIA):
        chosen = [r for r in common if kind in ("overall", r["kind"])]
        if not chosen:
            continue
        x, y = ([m / n for m, n, _ in (word_match(r["words"], p[r["id"]]) for r in chosen)] for p in (new, old))
        d = paired_bootstrap(x, y, n=10_000)
        line = f"  {kind:<11} N={d['n']:<4} {d['diff']:+.3f}  95% by frame [{d['low']:+.3f}, {d['high']:+.3f}]"
        if kind == "overall":
            g = paired_bootstrap(x, y, [r["group"] for r in chosen], n=10_000)
            line += f"   by course [{g['low']:+.3f}, {g['high']:+.3f}]"
        lines.append(line)
    return "\n".join(lines)


def report(name: str, predictions: dict[str, str]) -> None:
    print(f"\n{'=' * 30} {name}: READING (the 300-frame sample) {'=' * 30}")
    records = list(bench.iter_reading("lecturevideodb"))
    have = [r for r in records if r["id"] in predictions]
    if missing := [r["id"] for r in records if r["id"] not in predictions]:
        print(f"NOT READ, left out of this score ({len(missing)}): {', '.join(missing)}")
    print("Note: many board labels are wrong words, so even a perfect reader scores well below 1 on "
          "boards (data/bench/README.md, section 4).")
    if have:
        print(format_report(score_reading(have, {r["id"]: predictions[r["id"]] for r in have})))
        print(paired_reading(records, predictions, retrieval.load_predictions(TESSERACT_READING)))

    print(f"\n{'=' * 30} {name}: RETRIEVAL (word spotting) {'=' * 30}")
    queries = bench.lvdb_retrieval_queries()
    print(retrieval.format_report(name, retrieval.evaluate(predictions, queries)))
    print(retrieval.format_report("oracle (human labels)",
                                  retrieval.evaluate(retrieval.oracle_predictions(), queries)))
    baseline = retrieval.READERS[retrieval.BASELINE]
    if baseline.exists():
        tesseract = retrieval.load_predictions(baseline)
        print(retrieval.format_comparison("tesseract", name, retrieval.compare(tesseract, predictions, queries)))
    else:
        print(f"no paired comparison: run scripts/run_lvdb_retrieval_tesseract.py ({baseline.name} is missing)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompt", action="append", choices=["ocr", "markdown"], help="default: ocr")
    parser.add_argument("--model", choices=["patram", "qwen"], default="patram")
    parser.add_argument("--workers", type=int, default=16, help="requests in flight (vLLM batches them)")
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--score-only", type=Path, help="score this {frame id: text} file instead of reading")
    args = parser.parse_args()

    if args.score_only:
        report(args.score_only.stem, retrieval.load_predictions(args.score_only))
        return
    try:
        records = list(bench.iter_lvdb_corpus())
    except FileNotFoundError as e:
        raise SystemExit(f"the frames are not on this machine: {e}")
    for prompt in dict.fromkeys(args.prompt or ["ocr"]):
        texts, failed, truncated = read_corpus(records, prompt, args.workers, args.model)
        if not texts:
            if not os.environ.get("PATRAM_URL"):
                raise SystemExit(
                    f"PATRAM_URL is not set and none of the {len(records)} frames has a cached answer for the "
                    f"'{prompt}' prompt.\nNothing was read or written. Start a server (scripts/modal_patram.py), "
                    "export PATRAM_URL, and run this again.")
            raise SystemExit(f"no frame could be read with the '{prompt}' prompt; nothing was written")
        path = write(args.out_dir, prompt, texts, failed, truncated, len(records), args.model)
        print(f"\n{prompt}: read {len(texts)} of {len(records)} frames -> {path}")
        print(f"  cut off at the token limit: {len(truncated)}   empty answers: "
              f"{sum(not t.strip() for t in texts.values())}   FAILED: {len(failed)}")
        for why, n in Counter(failed.values()).most_common(5):
            print(f"    {n} x {why}")
        for item_id in failed:
            print(f"    failed: {item_id}")
        report(f"{args.model}_{prompt}", texts)


if __name__ == "__main__":
    main()
