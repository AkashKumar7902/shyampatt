"""Score a reader's transcriptions against a reading benchmark.

    python eval/score_reading.py cache/bench/lecturevideodb/tesseract.json
    python eval/score_reading.py preds.json --bench lecturevideodb --json result.json

PREDICTIONS is a JSON object {record id: predicted text}. Which items are scored is decided by the
committed sample list, not by the file: a missing id counts as an empty answer.

HOW MATCHING IS DONE (identical for the key and the prediction)

1. Unicode NFKC, then case-folding ("ﬁle" = "file", "Heap" = "heap").
2. Apostrophes are deleted, so "don't" = "dont".
3. Every other character that is not a letter, digit or combining mark separates tokens. So
   punctuation and symbols never matter, and Markdown or LaTeX markup ("**heap**", "|CPU|RAM|")
   costs a reader nothing. The flip side: "I/O" is the two tokens "i" and "o", and a number like
   3.14 is "3" and "14", on both sides. A word that is only symbols ("=", "->") has no token and
   is not counted.
4. In predictions only, common HTML tags (<table>, <td>, <br> ...) are removed first, so that tag
   names are not mistaken for words.
5. Matching is by count, ignoring order and position: a word the key holds three times must be
   predicted three times to score three.

WORD RECALL = matched key tokens / key tokens. This is the headline number.
WORD PRECISION = matched / predicted tokens. Printed because recall alone rewards a reader that
pours out words. It is a LOWER BOUND where the key is incomplete (LectureVideoDB does not annotate
equations or symbols, so correctly read formula letters count against precision).

CHARACTER ERROR RATE is computed only for records that carry a full transcription ("text"):
Levenshtein distance / key length, after NFKC, case-folding, straightening curly quotes and dashes
and collapsing whitespace; punctuation is kept. It can exceed 1.

INTERVALS are 95% percentile bootstrap, 10,000 resamples, fixed seed. Frames from one course share
a lecturer, so a second interval that resamples whole courses is printed too; with only a handful of
courses it is rough, but it is the honest guide to how the number would move on new courses.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shyampatt import bench  # noqa: E402

BOOTSTRAP_SEED = 0
RESAMPLES = 10_000

_HTML_TAG = re.compile(
    r"</?(?:table|thead|tbody|tr|td|th|br|hr|sub|sup|b|i|u|p|div|span|ul|ol|li|img|figure|"
    r"figcaption|caption|em|strong|h[1-6])(?:\s[^<>]*)?/?>", re.IGNORECASE)
_APOSTROPHES = str.maketrans("", "", "'’‘ʼ`´")
_STRAIGHTEN = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "−": "-"})


def tokens(text: str) -> list[str]:
    """Steps 1-3 above."""
    text = unicodedata.normalize("NFKC", text).casefold().translate(_APOSTROPHES)
    return "".join(c if unicodedata.category(c)[0] in "LNM" else " " for c in text).split()


def word_match(key_words: list[str], predicted: str) -> tuple[int, int, int]:
    """(matched, tokens in key, tokens predicted)."""
    key = Counter(tokens(" ".join(key_words)))
    pred = Counter(tokens(_HTML_TAG.sub(" ", predicted)))
    return sum((key & pred).values()), sum(key.values()), sum(pred.values())


def _clean_for_cer(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold().translate(_STRAIGHTEN)
    return " ".join(text.split())


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance by Myers' bit-parallel method (fast enough for whole pages)."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    positions: dict[str, int] = {}
    for i, c in enumerate(b):
        positions[c] = positions.get(c, 0) | (1 << i)
    full = (1 << len(b)) - 1
    last = 1 << (len(b) - 1)
    plus, minus, score = full, 0, len(b)
    for c in a:
        eq = positions.get(c, 0)
        xv = eq | minus
        xh = (((eq & plus) + plus) ^ plus) | eq
        h_plus = minus | ~(xh | plus) & full
        h_minus = plus & xh
        if h_plus & last:
            score += 1
        elif h_minus & last:
            score -= 1
        h_plus = ((h_plus << 1) | 1) & full
        h_minus = (h_minus << 1) & full
        plus = h_minus | ~(xv | h_plus) & full
        minus = h_plus & xv
    return score


def bootstrap_ratio(num, den, groups=None) -> tuple[float, float]:
    """95% interval of sum(num) / sum(den), resampling items (or whole groups of items).

    With den all ones this is the interval of a plain mean.
    """
    num, den = np.asarray(num, float), np.asarray(den, float)
    if groups is not None:
        names = sorted(set(groups))
        num = np.array([num[[g == n for g in groups]].sum() for n in names])
        den = np.array([den[[g == n for g in groups]].sum() for n in names])
    if not den.sum() > 0:  # nothing to take a ratio of (e.g. a reader that returned no words at all)
        return float("nan"), float("nan")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(num), size=(RESAMPLES, len(num)))
    bottom = den[draws].sum(axis=1)
    ratios = num[draws].sum(axis=1)[bottom > 0] / bottom[bottom > 0]
    low, high = np.percentile(ratios, [2.5, 97.5])
    return float(low), float(high)


def _rate(num, den, groups=None) -> dict:
    """A rate with its counts and interval(s)."""
    out = {"value": float(np.sum(num) / max(np.sum(den), 1e-12)), "ci95": bootstrap_ratio(num, den)}
    if groups is not None and len(set(groups)) > 1:
        out["ci95_by_group"] = bootstrap_ratio(num, den, groups)
        out["n_groups"] = len(set(groups))
    return out


def _summarise(rows: list[dict]) -> dict:
    """Mean-per-image and pooled recall and precision for a set of scored images."""
    scorable = [r for r in rows if r["n_key"] > 0]
    groups = [r["group"] for r in scorable]
    matched = [r["matched"] for r in scorable]
    n_key = [r["n_key"] for r in scorable]
    n_pred = [r["n_pred"] for r in scorable]
    recall = [r["matched"] / r["n_key"] for r in scorable]
    # An empty answer has no correct words in it: precision 0, not "undefined".
    precision = [r["matched"] / r["n_pred"] if r["n_pred"] else 0.0 for r in scorable]
    ones = [1] * len(scorable)
    return {
        "n_images": len(scorable),
        "key_words": int(sum(n_key)),
        "matched_words": int(sum(matched)),
        "predicted_words": int(sum(n_pred)),
        "recall_mean": _rate(recall, ones, groups),
        "recall_pooled": _rate(matched, n_key, groups),
        "precision_mean": _rate(precision, ones, groups),
        "precision_pooled": _rate(matched, n_pred, groups),
    }


def score_reading(records: list[dict], predictions: dict[str, str]) -> dict:
    records = [r for r in records if r["labelled"]]
    if not records:
        raise ValueError("these records have no ground truth, so there is nothing to score")
    rows, cer_rows, missing = [], [], 0
    for r in records:
        predicted = predictions.get(r["id"])
        if predicted is None:
            missing, predicted = missing + 1, ""
        if r.get("words") or r.get("text"):
            words = r["words"] or [r["text"]]
            matched, n_key, n_pred = word_match(words, predicted)
            rows.append({"id": r["id"], "kind": r["kind"], "group": r["group"],
                         "matched": matched, "n_key": n_key, "n_pred": n_pred})
        if r.get("text"):
            ref, hyp = _clean_for_cer(r["text"]), _clean_for_cer(predicted)
            if ref:
                cer_rows.append((edit_distance(ref, hyp), len(ref), r["group"]))

    out = {
        "n_records": len(records),
        "n_missing_predictions": missing,
        "n_unknown_ids_in_predictions": len(set(predictions) - {r["id"] for r in records}),
        "n_without_scorable_words": sum(r["n_key"] == 0 for r in rows),
        "overall": _summarise(rows),
        "by_kind": {k: _summarise([r for r in rows if r["kind"] == k]) for k in sorted({r["kind"] for r in rows})},
    }
    if cer_rows:
        errors, lengths, groups = zip(*cer_rows)
        ones = [1] * len(cer_rows)
        out["cer"] = {"n": len(cer_rows),
                      "mean": _rate([e / n for e, n in zip(errors, lengths)], ones, groups),
                      "pooled": _rate(errors, lengths, groups)}
    return out


def _fmt(rate: dict) -> str:
    text = f"{rate['value']:.3f}  95% [{rate['ci95'][0]:.3f}, {rate['ci95'][1]:.3f}]"
    if "ci95_by_group" in rate:
        low, high = rate["ci95_by_group"]
        text += f"   by course ({rate['n_groups']}) [{low:.3f}, {high:.3f}]"
    return text


def format_report(result: dict) -> str:
    o = result["overall"]
    lines = [
        f"N = {o['n_images']} images, {o['key_words']} key words "
        f"(missing predictions: {result['n_missing_predictions']}, "
        f"images with no scorable word: {result['n_without_scorable_words']}, "
        f"ids not in the sample: {result['n_unknown_ids_in_predictions']})",
        f"  word recall,    mean per image  {_fmt(o['recall_mean'])}",
        f"  word recall,    pooled          {_fmt(o['recall_pooled'])}   = {o['matched_words']} of {o['key_words']}",
        f"  word precision, mean per image  {_fmt(o['precision_mean'])}",
        f"  word precision, pooled          {_fmt(o['precision_pooled'])}   = {o['matched_words']} of {o['predicted_words']}",
    ]
    if len(result["by_kind"]) > 1:
        lines.append("  by medium (mean per image):")
        for kind, s in result["by_kind"].items():
            r, p = s["recall_mean"], s["precision_mean"]
            lines.append(f"    {kind:<11} N={s['n_images']:<4} recall {r['value']:.3f} "
                         f"[{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]   precision {p['value']:.3f} "
                         f"[{p['ci95'][0]:.3f}, {p['ci95'][1]:.3f}]")
    if "cer" in result:
        lines += [f"  CER, mean per item (N={result['cer']['n']})  {_fmt(result['cer']['mean'])}",
                  f"  CER, pooled                  {_fmt(result['cer']['pooled'])}"]
    else:
        lines.append("  CER: not computed (no full transcriptions in this benchmark)")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", type=Path, help="JSON object {id: predicted text}")
    parser.add_argument("--bench", default="lecturevideodb", choices=bench.READING_BENCHES)
    parser.add_argument("--json", type=Path, help="also write the full result here")
    args = parser.parse_args()
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    records = list(bench.iter_reading(args.bench))
    if not any(r["labelled"] for r in records):
        raise SystemExit(f"{args.bench} has no ground truth; it cannot be scored")
    result = score_reading(records, predictions)
    print(f"benchmark: {args.bench}   predictions: {args.predictions}")
    print(format_report(result))
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
