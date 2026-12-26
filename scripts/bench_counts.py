"""The public benchmarks, reduced to what may be committed, so that eval/run.py needs no downloads.

    python scripts/bench_counts.py            # recompute from data/bench/raw and say whether they match
    python scripts/bench_counts.py --write    # (re)write eval/bench/ after new predictions

LectureVideoDB states no licence: only per-frame COUNTS (matched / key / predicted words) and a
sha256 of each frame's key are stored, never its words or images. The hash of the predictions file is
stored too, so that counts cannot silently belong to an older file.
ViDoRe v3 annotations are CC BY 4.0: the sampled questions and relevance judgements are stored.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
import score_lvdb_retrieval  # noqa: E402
import score_reading  # noqa: E402
from shyampatt import bench  # noqa: E402

PREDICTIONS = ROOT / "cache" / "bench" / "lecturevideodb"
COUNTS = ROOT / "eval" / "bench" / "lecturevideodb_counts.json"
VIDORE = ROOT / "eval" / "bench" / "vidore_v3_pharma_queries.json"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prediction_files() -> list[Path]:
    return [p for p in sorted(PREDICTIONS.glob("*.json")) if not p.name.endswith((".meta.json", "_ranked.json"))]


def lvdb() -> dict:
    records = list(bench.iter_reading("lecturevideodb"))
    out = {"benchmark": "LectureVideoDB, sampled test frames (data/bench/lecturevideodb_sample_ids.json)",
           "keys": {r["id"]: {"sha256": sha(json.dumps(r["words"], ensure_ascii=False).encode()),
                              "kind": r["kind"], "group": r["group"]} for r in records},
           "readers": {}}
    for f in prediction_files():
        preds, frames = json.loads(f.read_text()), {}
        for r in records:  # a missing prediction scores as an empty answer, as in score_reading
            matched, n_key, n_pred = score_reading.word_match(r["words"], preds.get(r["id"]) or "")
            frames[r["id"]] = [matched, n_key, n_pred, int(r["id"] in preds)]
        out["readers"][f.stem] = {"predictions_sha256": sha(f.read_bytes()), "columns": "matched, key, predicted, answered",
                                  "frames": frames}
    return out


def vidore() -> dict:
    return {"benchmark": "ViDoRe v3 pharmaceuticals, sampled questions",
            "licence": "Annotations CC BY 4.0, ViDoRe V3 authors (Loison et al., arXiv:2601.08620), "
                       "https://huggingface.co/datasets/vidore/vidore_v3_pharmaceuticals",
            "queries": [{"qid": q["qid"], "question": q["question"], "relevance": q["relevance"]}
                        for q in bench.iter_queries("vidore_v3_pharma")]}


ORACLE = ROOT / "eval" / "bench" / "lvdb_retrieval_oracle_rows.json"


def oracle() -> list[dict]:
    """Word spotting with the human labels as the reader: aggregate rows only, no labels."""
    return score_lvdb_retrieval._rows("oracle (human labels)", score_lvdb_retrieval.evaluate(score_lvdb_retrieval.oracle_predictions()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    bad = 0
    for path, build in ((COUNTS, lvdb), (VIDORE, vidore), (ORACLE, oracle)):
        name = path.relative_to(ROOT)
        try:
            now = build()
        except FileNotFoundError as e:
            print(f"{name}: raw data not here, not checked ({str(e).splitlines()[0]})")
            continue
        if a.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(now, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n")
            print(f"{name}: written")
        else:
            same = path.exists() and json.loads(path.read_text()) == json.loads(json.dumps(now))
            bad += not same
            print(f"{name}: {'MATCHES' if same else 'DOES NOT MATCH'} the raw data")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
