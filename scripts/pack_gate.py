"""Pack the GATE solution videos' answer frames for a private Kaggle GPU session.

    python scripts/pack_gate.py dev        then  scripts/kaggle_run.sh gate-dev
    python scripts/pack_gate.py heldout    only after GATE_RULE is set in shyampatt/frozen.py

One picture per frame: the one upright.prepare() makes, or the recorded one when it changes nothing.
The hashes of what was sent go to data/gate/frame_sha256.json, which is all the scoring needs, so the
score can be replayed without the pictures.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval"), str(ROOT / "scripts")]
import kaggle_pack  # noqa: E402
import score_gate  # noqa: E402
from shyampatt import frozen, reader, upright  # noqa: E402

GATE = ROOT / "data" / "gate"
HASHES = GATE / "frame_sha256.json"


def main(split: str, wordings: tuple[str, ...] = ()) -> None:
    rule = getattr(frozen, "GATE_RULE", None)
    if split == "heldout" and not rule:
        sys.exit("held-out videos are read once, after GATE_RULE is set in shyampatt/frozen.py")
    # The full reading is slow and only one rule needs it; on held-out videos it is made only for that rule.
    prompts = {"answer": score_gate.ANSWER} if split == "dev" else {w: score_gate.WORDINGS[w] for w in ("null", "plain")}
    if split == "dev" or rule == "backed":
        prompts["strict"] = reader.PROMPTS["strict"]
    if wordings:  # another way of asking, compared on development videos only
        if split != "dev":
            sys.exit("wordings are compared on development videos")
        prompts = {w: score_gate.WORDINGS[w] for w in wordings}
    hashes = json.loads(HASHES.read_text()) if HASHES.exists() else {}
    b = kaggle_pack.Bundle(f"gate-{split}" + "".join(f"-{w}" for w in wordings))
    videos = 0
    for q in json.loads((GATE / "questions.json").read_text()):
        if q["split"] != split or not q["ranges"] or not score_gate.frames(q):
            continue
        videos += 1
        hashes[q["id"]] = []
        for k in score_gate.frames(q):
            src = GATE / "frames" / q["id"] / k["file"]
            data, _ = upright.prepare(Image.open(src))
            rel, sha = b.image(data if data is not None else src)
            hashes[q["id"]].append(sha)
            for model in ("patram", "qwen"):
                for name, text in prompts.items():
                    b.jobs.append({"model": model, "images": [rel], "sha256": [sha], "prompt": text, "prompt_name": name,
                                   "max_tokens": reader.MAX_TOKENS, "tag": f"{split}/{q['id']}/{k['file']}/{name}"})
    HASHES.write_text(json.dumps(hashes, indent=0, sort_keys=True))
    print(videos, "videos")
    b.write(hours=8, stages=["patram", "qwen"])


if __name__ == "__main__":
    main(sys.argv[1], tuple(sys.argv[2:]))
