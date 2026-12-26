"""Pack the held-out lectures for their single reading. Refuses to run before the freeze.

    python scripts/pack_heldout.py        then  scripts/kaggle_run.sh heldout

Only the settings chosen on the development lectures are read, plus each reader's runner-up, so that
the held-out table can show whether the choice mattered. Nothing here may be changed after the tag
`frozen-v1`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import kaggle_pack  # noqa: E402
from shyampatt import frozen  # noqa: E402

# model -> prompts, for the frame as recorded and for the levelled / enlarged one
AS_RECORDED = {"patram": ["strict", "board"], "qwen": ["board", "ocr"]}
PREPARED = {"patram": ["strict", "board"], "qwen": ["board", "ocr"]}


def main() -> None:
    if not frozen.FROZEN:
        sys.exit("not frozen yet: set FROZEN = True in shyampatt/frozen.py, commit and tag frozen-v1 first")
    lecs = json.loads((ROOT / "eval" / "split.json").read_text())["heldout"]
    gone = [x for x in lecs if not (ROOT / "data" / "lectures" / x / "keyframes.json").exists()]
    if not lecs or gone:  # half a held-out set must not be read and then called the held-out set
        sys.exit(f"held-out lectures missing here: {gone or 'all of them'}")
    b = kaggle_pack.Bundle("heldout")
    for lec in lecs:
        kaggle_pack.lecture_jobs(b, lec, AS_RECORDED, PREPARED)
    print(len(lecs), "lectures:", ", ".join(lecs))
    b.write(hours=6, stages=["patram", "qwen"])


if __name__ == "__main__":
    main()
