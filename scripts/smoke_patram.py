"""First look at Patram on lecture frames: the smallest test of the riskiest assumption.

The whole entry rests on one thing nobody has measured in public: can Patram 1.5 read a frame of
lecture video (typed slides, handwriting over slides, handwritten paper, chalk on a board) well
enough to search? This script sends a handful of frames with each prompt and prints what comes
back, so a person can look before anything else is built on it.

    export PATRAM_URL=...            # see scripts/modal_patram.py
    python scripts/smoke_patram.py data/lectures/*/keyframes/0010_*.jpg

Answers go into the same cache as everything else (cache/patram), so nothing is paid for twice.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shyampatt import reader  # noqa: E402

# The trained phrasings from the model card, our OCR 3.0 prompt, and two probes of things the
# model card names but does not show for video frames: saying what is unreadable, and pointing.
PROBES = {
    **reader.PROMPTS,
    "html": "Parse this document page to HTML code.",
    "json": "Parse this document to JSON.",
    "hidden": (
        "Is any writing on the board, slide or paper hidden by a person or too blurred to read? "
        'Answer as JSON: {"hidden": true or false, "where": "...", "blurred": true or false}.'
    ),
    "handwritten_only": "Only the handwritten parts, as Markdown with formulas in LaTeX. Leave out printed text.",
}


def main(paths: list[str]) -> None:
    if not paths:
        sys.exit(__doc__)
    for p in paths:
        print("=" * 100, "\n", p)
        for name, prompt in PROBES.items():
            t = time.time()
            try:
                out = reader.ask([p], prompt, max_tokens=reader.MAX_TOKENS)
            except Exception as e:  # show the failure, keep going: this is a look, not a pipeline
                print(f"--- {name}: FAILED {e!r}")
                continue
            tag = "cached" if out["cached"] else f"{time.time() - t:.1f}s"
            usage = out.get("usage") or {}
            print(f"--- {name} [{tag}, finish={out['finish']}, in={usage.get('prompt_tokens')}, out={usage.get('completion_tokens')}]")
            print(out["text"])


if __name__ == "__main__":
    main(sys.argv[1:])
