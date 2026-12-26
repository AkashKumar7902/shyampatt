"""Where the handwritten final answer sits in each GATE picture, so the site can show that part only.

The printed exam questions are all rights reserved, so the published pictures are cut down to the
answer. This is for display: both models read the whole frame, and the scores do not use these boxes.
A small closed model (Claude Haiku) finds the boxes once; they are saved to scripts/gate_crops.json.
All crops were then looked over; these were set to null by hand because they showed a face or much of
the question: 23RvMf0Mb1w, cyJoJs7d94k, d_-mfECaY8w, RwJN09EbNDw, 83orcxGlVPI.
Where a picture missed the answer, the box was asked for again from a larger model (claude-sonnet-5-6), naming
the value to look for; pictures that still showed no answer were set to null.

    set -a; . ~/.config/patram-hack/anthropic.env; set +a
    .venv/bin/python scripts/gate_crops.py
"""
import base64, concurrent.futures as cf, io, json, os, re, sys, time
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
import score_gate as gate  # noqa: E402
from shyampatt import frozen  # noqa: E402

OUT = ROOT / "scripts" / "gate_crops.json"
ASK = ('This is a video frame of someone solving an exam question. Give the box around the FINAL ANSWER only '
       '(usually handwritten, boxed or underlined, or the last line of working; it may be typed). Leave out the '
       'printed question. Reply with JSON only: {"box":[left,top,right,bottom]} as whole numbers from 0 to 1000 '
       'of the picture width and height. If there is no answer in the picture, reply {"box":null}.')


def shown(q):
    """The frame the site shows for this video (same choice as export_web.export_gate)."""
    mine, other, frames = q["_r"]["patram"], q["_r"]["qwen"], gate.frames(q)
    got = gate.decide(frozen.GATE_RULE, mine, other)
    at = len(frames) - 1 if got is None else next(i for i, r in enumerate(mine) if r is got)
    return gate.GATE / "frames" / q["id"] / frames[at]["file"], mine[at]["said"]


def find(q):
    src, said = shown(q)
    im = Image.open(src).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    hint = f" A reader took the final answer to be: {said}." if said else ""
    body = {"model": "claude-haiku-5-5", "max_tokens": 1000, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(buf.getvalue()).decode()}},
        {"type": "text", "text": ASK + hint}]}]}
    head = {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}
    for attempt in range(5):
        r = requests.post("https://api.anthropic.com/v1/messages", json=body, headers=head, timeout=120)
        if r.status_code == 200:
            d = r.json()
            m = re.search(r"\{.*\}", "".join(b.get("text", "") for b in d["content"]), re.S)
            u = d["usage"]
            return q["id"], (json.loads(m.group(0))["box"] if m else None), u["input_tokens"], u["output_tokens"]
        if r.status_code not in (429, 500, 502, 503, 529):
            raise RuntimeError(f"{r.status_code} {r.text[:300]}")
        time.sleep(8 * (attempt + 1))
    raise RuntimeError("still busy after 5 tries")


if __name__ == "__main__":
    boxes = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo = [q for q in gate.load("heldout") if q["id"] not in boxes]
    if "--one" in sys.argv:
        todo = todo[:1]
    tin = tout = 0
    with cf.ThreadPoolExecutor(6) as pool:
        for vid, box, i, o in pool.map(find, todo):
            boxes[vid], tin, tout = box, tin + i, tout + o
            OUT.write_text(json.dumps(boxes, indent=0, sort_keys=True) + "\n")  # keep what is paid for
    OUT.write_text(json.dumps(boxes, indent=0, sort_keys=True) + "\n")
    print(f"{len(todo)} asked, {sum(1 for b in boxes.values() if b)} boxes of {len(boxes)}; tokens in {tin} out {tout}")
