"""python -m shyampatt <command>

    read --lec X --reader patram|tesseract [--prompt board]   fill the cache for one lecture (or --lec all)
    build-index [--reader ...] [--prompt ...] [--model ...]   moments.jsonl + embeddings
    search "query" [--lec X] [--sources board|speech|both]
    serve [--port 8000]
    add <video or image> [--title ...] [--reader ...]         read your own file and index it
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

from . import frozen, readers


def _clock(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def cmd_read(a) -> int:
    lecs = [c["lec_id"] for c in readers.ready_lectures()] if a.lec == "all" else [a.lec]
    missing = 0
    for lec in lecs:
        if not readers.keyframes(lec):
            sys.exit(f"{lec}: no keyframes.json under {readers.LECTURES / lec}")
        r = readers.read_lecture(lec, a.reader, a.prompt, live=True if a.again else None)
        new = sum(not x["cached"] for x in r["readings"].values())
        missing += len(r["missing"])
        print(f"{lec}: {len(r['readings'])} of {r['total']} keyframes read by {readers.DISPLAY[a.reader]} "
              f"({new} now, the rest from cache), {len(r['missing'])} missing")
    if missing:
        print(f"{missing} readings are missing: PATRAM_URL is not set and they are not in the cache.")
    return 1 if missing else 0


def cmd_build(a) -> int:
    from . import index
    specs = [(r, a.prompt if r == "patram" else None) for r in a.reader.split(",")]
    reps = index.build(specs, None if a.model == "none" else a.model)
    if not reps:
        sys.exit("no lecture has keyframes yet")
    for r in reps:
        print(f"{r['lec']:<28} {r['reader']:<11} {r['moments']:>4} moments from {r['keyframes'] - r['missing']} of {r['keyframes']} keyframes"
              f"   (dropped: {r['noise_dropped']} noise, {r['running_dropped']} running)" + (f"   {r['cut_off']} readings cut off" if r["cut_off"] else ""))
    miss = sum(r["missing"] for r in reps)
    if miss:
        print(f"WARNING: {miss} keyframes have no cached reading and are NOT in this index.")
    print(f"wrote {index.INDEX}")
    return 1 if miss else 0


def cmd_search(a) -> int:
    from .search import Searcher
    r = Searcher.load(None if a.model == "none" else a.model).search(a.query, a.k, a.lec, a.sources)
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=1))
        return 0
    print(f"{r['status']}  (threshold {r['threshold']}, {r['took_ms']} ms)")
    for head, rows in (("written on the board", r["results"]), ("said aloud", r["spoken"])):
        print(f"\n{head}: {len(rows)}")
        for x in rows:
            m = x["moment"]
            print(f"  {x['score']:.2f} (words {x['lex']:.2f}, meaning {x['dense']:.2f})  {m['lec']}  {_clock(m['t0'])}-{_clock(m['t1'])}"
                  f"  [{m['reader']}, {m['kind']}]\n        {' '.join(m['md'].split())[:150]}")
    return 0


def cmd_serve(a) -> int:
    import uvicorn
    uvicorn.run("shyampatt.server:app", host=a.host, port=a.port)
    return 0


def cmd_add(a) -> int:
    """Put a visitor's own file beside the lectures, read it, rebuild the index."""
    src = Path(a.file)
    if not src.exists():
        sys.exit(f"{src} does not exist")
    lec = "my-" + (re.sub(r"[^a-z0-9]+", "-", (a.title or src.stem).lower()).strip("-") or "file")
    home = readers.LECTURES / lec
    if home.exists():
        sys.exit(f"{home} exists already; choose another --title or remove it")
    (home / "keyframes").mkdir(parents=True)
    if src.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"):
        from PIL import Image, ImageOps
        ImageOps.exif_transpose(Image.open(src)).convert("RGB").save(home / "keyframes" / "0000_0.jpg", quality=92)
        kfs = [{"idx": 0, "t": 0.0, "t0": 0.0, "t1": 1.0, "file": "keyframes/0000_0.jpg", "kind": "image", "new_ink_fraction": 1.0}]
        (home / "keyframes.json").write_text(json.dumps(kfs))
    else:
        shutil.copy2(src, home / "video.mp4")
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        try:
            import make_keyframes
            make_keyframes.LECTURES = readers.LECTURES
            print(make_keyframes.process({"lec_id": lec, "style": a.style}, fresh=False))
        except Exception:
            shutil.rmtree(home)  # ours, made a moment ago; half a lecture must not stay behind
            raise
        if not readers.keyframes(lec):
            shutil.rmtree(home)
            sys.exit("no writing was found in this video (very short clips are the usual cause); nothing was added")
    cat = readers.catalog() + [{"lec_id": lec, "title": a.title or src.stem, "style": a.style, "split": "own", "duration_s": None}]
    (readers.LECTURES / "catalog.json").write_text(json.dumps(cat, ensure_ascii=False, indent=1) + "\n")
    print(f"added as {lec}")
    a.lec, a.again = lec, False
    code = cmd_read(a)
    print("Now run: python -m shyampatt build-index --reader", a.reader)
    return code


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m shyampatt", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)

    def reading(p, many=False):
        # No default: which reader made a text must be a decision somebody took.
        p.add_argument("--reader", required=True, **({"help": "one, or several joined by commas"} if many else {"choices": sorted(readers.READERS)}))
        p.add_argument("--prompt", default="board", choices=sorted(readers.PROMPTS), help="patram only")

    p = sub.add_parser("read"); p.set_defaults(f=cmd_read)
    p.add_argument("--lec", required=True); reading(p); p.add_argument("--again", action="store_true", help="ignore the cache")
    p = sub.add_parser("build-index"); p.set_defaults(f=cmd_build)
    reading(p, many=True); p.add_argument("--model", default=frozen.DENSE_MODEL)
    p = sub.add_parser("search"); p.set_defaults(f=cmd_search)
    p.add_argument("query"); p.add_argument("--k", type=int, default=5); p.add_argument("--lec")
    p.add_argument("--sources", choices=["both", "board", "speech"], default="both")
    p.add_argument("--model", default=frozen.DENSE_MODEL); p.add_argument("--json", action="store_true")
    p = sub.add_parser("serve"); p.set_defaults(f=cmd_serve)
    p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8000)
    p = sub.add_parser("add"); p.set_defaults(f=cmd_add)
    p.add_argument("file"); p.add_argument("--title"); reading(p)
    p.add_argument("--style", choices=["slides", "paper", "board"], default="slides", help="what the video films; tunes the keyframe picker")
    a = ap.parse_args()
    return a.f(a)
