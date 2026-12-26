"""Turn the pipeline's outputs into the files the static site reads.

    python scripts/export_web.py                        # real collection  -> web/
    python scripts/export_web.py --root data/fixture    # placeholder set  -> data/fixture/site/

Reads   lectures/catalog.json, lectures/<lec>/{keyframes.json, keyframes/*.jpg, speech.json},
        examples.json {"queries": [4 texts], "placeholders": [texts]}, data/gate/
Writes  data/{corpus,moments,checked,gate}.json, frames/<lec>/<file>.webp, strips/<lec>.webp, gate/<video>.webp

The real collection takes its readings straight from the stored Patram answers (cache/), and holds the
development lectures only until shyampatt/frozen.py says FROZEN; after that, all of them. `--lectures`
overrides. The placeholder set reads index/moments.jsonl, or falls back to Tesseract.

Running it twice changes nothing: a picture is re-encoded only when its source is newer.

The placeholder set can never reach web/: a run that finds the reader name "fixture" refuses to
write there. It gets its own site folder, whose html, css and js are links to the ones in web/.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import io
import json
import os
import re
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "eval")]
WEB = REPO / "web"
# Which GATE videos the page shows. Add "heldout" only after they have been scored once.
GATE_SPLITS = ("heldout",)
GATE_WIDTH, GATE_QUALITY = 480, 60
FRAME_WIDTH, FRAME_QUALITY = 1280, 70
CELL = (96, 54)
STRIP_COLUMNS = 40  # WebP stops at 16383 px a side; wrapping keeps long lectures inside it
GENERATED = {"data", "frames", "strips", "gate"}  # everything else in web/ is source


def read_json(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_if_changed(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def picture_of(folder: Path, frame: dict) -> Path:
    """`file` is written as "x.jpg" or as "keyframes/x.jpg"; both mean the same picture."""
    return folder / "keyframes" / Path(frame["file"]).name


def stale(target: Path, *sources: Path) -> bool:
    return not target.exists() or target.stat().st_mtime < max(s.stat().st_mtime for s in sources)


def plain_text(md: str) -> str:
    """Fallback only. notes.py writes `plain` for real moments."""
    return re.sub(r"\s+", " ", re.sub(r"[#*|`$\\{}_^]", " ", md)).strip().lower()


# ---------------------------------------------------------------- moments


def tesseract_readings(root: Path, cache: Path, lec: str, frames: list[dict]) -> dict[str, str]:
    path = cache / "tesseract" / f"{lec}.json"
    cached = read_json(path)
    home = root / "lectures" / lec
    # The cache is keyed by the picture's sha256 (shyampatt/readers.py); this returns it by keyframe number.
    sha = lambda f: hashlib.sha256(picture_of(home, f).read_bytes()).hexdigest()  # noqa: E731
    if cached is not None:
        return {str(f["idx"]): cached.get(sha(f), "") for f in frames}
    try:
        import pytesseract
    except ImportError:
        sys.exit("No index/moments.jsonl and no Tesseract cache. Install pytesseract or run the reader first.")
    print(f"  {lec}: no readings yet, running Tesseract on {len(frames)} keyframes")
    out = {}
    for f in frames:
        with Image.open(picture_of(home, f)) as im:
            out[str(f["idx"])] = pytesseract.image_to_string(im)
    write_if_changed(path, json.dumps({sha(f): out[str(f["idx"])] for f in frames}, ensure_ascii=False, indent=1))
    return out


def fallback_moments(root: Path, cache: Path, lec: str, frames: list[dict], speech: list[dict]) -> list[dict]:
    """Moments good enough to use the site with, before notes.py has written the real ones."""
    moments, previous = [], None
    readings = tesseract_readings(root, cache, lec, frames)
    for f in frames:
        md = re.sub(r"\n\s*\n+", "\n\n", readings.get(str(f["idx"]), "")).strip()
        # A state whose reading equals the last one adds nothing to an index.
        if len(plain_text(md)) < 4 or md == previous:
            continue
        previous = md
        moments.append({"id": f"{lec}:{f['idx']}:0", "lec": lec, "kf": f["idx"], "t0": f["t0"], "t1": f["t1"],
                        "source": "board", "reader": "tesseract", "prompt": "", "kind": "text",
                        "md": md, "plain": plain_text(md)})
    for i, s in enumerate(speech):
        moments.append({"id": f"{lec}:s{i}:0", "lec": lec, "kf": None, "t0": s["t0"], "t1": s["t1"],
                        "source": "speech", "reader": "captions", "prompt": "", "kind": "text",
                        "md": s["text"], "plain": plain_text(s["text"])})
    return moments


# ---------------------------------------------------------------- the second look, replayed


def copied(line: str | None) -> str | None:
    """The checker writes a line break as the two characters \\n. \\nu, \\neq and the like are LaTeX."""
    return re.sub(r"\\n(?!(?:u|e|eq|eg|i|ot|otin|abla|mid)(?![a-zA-Z]))", "\n", line) if line else None


def answer_board(truth: list, boards: list) -> dict:
    """The board to send a visitor to. Its picture must be from a time when the answer was up: a board that
    fills slowly overlaps the answer's time while its picture is still nearly empty."""
    for lec, kf in boards:
        if any(lec == t[0] and t[1] <= kf["t"] <= t[2] for t in truth):
            return {"lec": lec, "kf": kf["idx"], "t": kf["t"]}
    lec, kf = min(boards, key=lambda b: min(abs(b[1]["t"] - t[1]) for t in truth if t[0] == b[0]))
    return {"lec": lec, "kf": kf["idx"], "t": kf["t"]}


def checked_questions(lecs: list[str]) -> dict:
    """Every held-out test question with what the product answered, right or wrong. The steps are those of
    eval/second.py, which prints the counts; tests/test_web.py holds the two against each other. Nothing is
    asked of a model here: an answer that is not stored stops the export."""
    import run  # eval/run.py
    import second  # eval/second.py
    from shyampatt import frozen, index, reader, readers, second_look
    from shyampatt.search import Searcher

    if not frozen.FROZEN:
        sys.exit("Held-out answers are not shown before the freeze.")
    questions = [q for q in run.load_questions("heldout") if not q["truth"] or q["set"] in run.HEADLINE]
    searcher = Searcher(index.collect([frozen.READING], speech=True, live=False, lecs=lecs)[0])
    out = []
    for q in questions:
        looked = []
        for lec, kf, _ in second_look.boards(searcher, q["question"], q["lec"], tuple(q.get("exclude", ())), k=frozen.CHECK_BOARDS):
            got = second_look.look(lec, kf, q["question"], frozen.CHECK_STYLE, frozen.CHECKER)
            looked.append({"lec": lec, "kf": kf["idx"], "t": kf["t"], "line": copied(got["line"]), "p": got["p"], "right": second.right(q, lec, kf)})
        looked.sort(key=lambda b: -b["p"])  # stable: ties keep the search order
        results = [b for b in looked if b["p"] > frozen.CHECK_CUT]
        item = {"question": q["question"], "lang": q["lang"], "status": "found" if results else "not_found",
                "answerable": bool(q["truth"]),
                # An answer is judged by its first board, as in the evaluation.
                "right": results[0]["right"] if results and q["truth"] else bool(results) == bool(q["truth"]),
                "results": [{"lec": b["lec"], "kf": b["kf"], "t": b["t"], "line": b["line"], "p": round(b["p"], 3)} for b in results],
                "looked": [{"lec": b["lec"], "kf": b["kf"], "t": b["t"]} for b in looked]}
        if q["truth"] and not item["right"]:
            item["answer"] = answer_board(q["truth"], [(t[0], kf) for t in q["truth"] for kf in readers.keyframes(t[0])
                                                       if second.right({"truth": [t]}, t[0], kf)])
        if q.get("exclude"):
            item["without"] = list(q["exclude"])
        out.append(item)
    return {"checker": reader.MODELS[frozen.CHECKER].split("/")[-1], "cut": frozen.CHECK_CUT,
            "key_checked_by_a_person": sum(bool(q.get("checked_by")) for q in questions), "questions": out}


# ---------------------------------------------------------------- GATE answers


def readable(said):
    """A model's words made fit to show: Patram's "illegible" tags removed, a runaway number cut short.
    Display only; the scores use the words exactly as the model gave them."""
    if said is None:
        return None
    text = re.sub(r"</?illegible[a-z_]*>", "", said).strip()
    return (text[:20] + "…" if len(text) > 24 else text) or None


def crop_to(im, box):
    """The box (0 to 1000 of each side) with room around it, never smaller than a readable strip."""
    W, H = im.size
    x0, y0, x1, y1 = (v / 1000 for v in box)
    w = min(max((x1 - x0) * W * 1.3, 0.42 * W), W)
    h = min(max((y1 - y0) * H * 1.4, 0.22 * H), H)
    left = min(max((x0 + x1) / 2 * W - w / 2, 0), W - w)
    top = min(max((y0 + y1) / 2 * H - h / 2, 0), H - h)
    return im.crop((int(left), int(top), int(left + w), int(top + h)))


def export_gate(out: Path) -> dict:
    """The final answers read from the tutors' frames beside the official ones. No question text: the
    papers are all rights reserved."""
    import score_gate as gate  # eval/score_gate.py
    from shyampatt import frozen, reader

    chosen = getattr(frozen, "GATE_RULE", None)
    if "heldout" in GATE_SPLITS and not chosen:
        sys.exit("Held-out GATE videos are not shown before GATE_RULE is set in shyampatt/frozen.py.")
    rule, rows = chosen or "frame", []
    # Only the part of each frame holding the answer is published: the printed questions are all rights
    # reserved. The boxes come from scripts/gate_crops.py and play no part in the scores.
    boxes = json.loads((Path(__file__).with_name("gate_crops.json")).read_text())
    for q in (q for split in GATE_SPLITS for q in gate.load(split)):
        mine, other, frames = q["_r"]["patram"], q["_r"]["qwen"], gate.frames(q)
        got = gate.decide(rule, mine, other)
        at = len(frames) - 1 if got is None else next(i for i, r in enumerate(mine) if r is got)
        state = "review" if got is None else "match" if gate.right(got, q) else "differ"
        rows.append({"id": q["id"], "branch": q["branch"], "year": q["year"], "section": q["section"], "number": q["number"],
                     "topic": html.unescape(q["topic"]), "split": q["split"], "t": frames[at]["t"], "state": state,
                     "patram": readable(mine[at]["said"]), "qwen": readable(other[at]["said"]), "official": q["ranges"],
                     # The question may print the power of ten itself; then the number in front of it is what counts.
                     "front": state == "match" and not gate.inside(got["value"], q)})
        src, dst = gate.GATE / "frames" / q["id"] / frames[at]["file"], out / "gate" / f"{q['id']}.webp"
        if not src.exists():
            sys.exit(f"{src} is missing. The GATE pictures are only on the laptop that fetched them.")
        box = boxes.get(q["id"])
        if not box:  # no answer area found: show no picture rather than a whole question
            dst.unlink(missing_ok=True)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as im:
            im = crop_to(im.convert("RGB"), box)
            im = im.resize((GATE_WIDTH, round(im.height * GATE_WIDTH / im.width)), Image.LANCZOS)
            # The chosen frame can change with the rule, so the bytes decide, not the dates.
            data = io.BytesIO()
            im.save(data, "WEBP", quality=GATE_QUALITY, method=5)
            rows[-1]["size"] = list(im.size)
        if not dst.exists() or dst.read_bytes() != data.getvalue():
            dst.write_bytes(data.getvalue())
    for old in (out / "gate").glob("*.webp"):
        if old.stem not in {r["id"] for r in rows}:
            old.unlink()
    rows.sort(key=lambda r: (r["branch"], -r["year"], r["section"], r["number"]))
    return {"rule": rule, "rule_chosen": bool(chosen), "splits": list(GATE_SPLITS),
            "readers": {m: reader.MODELS[m].split("/")[-1] for m in ("patram", "qwen")}, "questions": rows}


# ---------------------------------------------------------------- pictures


def export_frames(folder: Path, frames: list[dict], out: Path) -> tuple[int, int]:
    out.mkdir(parents=True, exist_ok=True)
    size, wanted = (1280, 720), set()
    for f in frames:
        src, dst = picture_of(folder, f), out / (Path(f["file"]).stem + ".webp")
        wanted.add(dst.name)
        if stale(dst, src):
            with Image.open(src) as im:
                im = im.convert("RGB")
                if im.width > FRAME_WIDTH:
                    im = im.resize((FRAME_WIDTH, round(im.height * FRAME_WIDTH / im.width)), Image.LANCZOS)
                im.save(dst, "WEBP", quality=FRAME_QUALITY, method=5)
        with Image.open(dst) as im:
            size = im.size
    for old in out.glob("*.webp"):  # keyframes were re-chosen: drop pictures nothing points at
        if old.name not in wanted:
            old.unlink()
    return size


def export_strip(folder: Path, frames: list[dict], out: Path):
    sources = [picture_of(folder, f) for f in frames]
    rows = -(-len(frames) // STRIP_COLUMNS)
    want = (CELL[0] * min(len(frames), STRIP_COLUMNS), CELL[1] * rows)
    if not stale(out, *sources, folder / "keyframes.json"):
        with Image.open(out) as im:
            if im.size == want:
                return
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", want)
    for i, src in enumerate(sources):
        with Image.open(src) as im:
            cell = ImageOps.fit(im.convert("RGB"), CELL, Image.LANCZOS)
        sheet.paste(cell, (CELL[0] * (i % STRIP_COLUMNS), CELL[1] * (i // STRIP_COLUMNS)))
    sheet.save(out, "WEBP", quality=60, method=6)


# ---------------------------------------------------------------- main


def for_the_site(item: dict) -> dict:
    """The catalogue fields the pages show, under the contract's names, and nothing else: where the
    slides were downloaded from is of no use to a phone."""
    title = item.get("title") or item.get("lecture_title") or item["lec_id"]
    # The number has its own place in the interface ("L10"), so it is not repeated in the title.
    title = re.sub(r"^\s*(?:lecture|lec|l)[\s.-]*\d+\s*[:.\-–]?\s*", "", title, flags=re.I) or title
    youtube = item.get("youtube_licence") or re.sub(r"^.*YouTube licence field:\s*", "", item.get("licence") or "")
    # Named only when the catalogue recorded it from the NPTEL site.
    nptel = "CC BY-NC-SA" if re.search(r"NPTEL site footer: Creative Commons Attribution-NonCommercial-ShareAlike", item.get("licence") or "") else ""
    return {"lec_id": item["lec_id"], "course_id": item.get("course_id", ""),
            "course": item.get("course") or item.get("course_title", ""), "no": item.get("lecture_no"), "title": title,
            "professor": item.get("professor", ""), "institute": item.get("institute", ""),
            "youtube_id": item.get("youtube_id", ""), "url": item.get("url", ""), "duration_s": item["duration_s"],
            "style": item.get("style", ""), "licence": nptel, "youtube_licence": youtube, "split": item.get("split", "")}


def link_shell(out: Path):
    """Give the placeholder site the real html, css and js, by link, so there is one copy to edit."""
    out.mkdir(parents=True, exist_ok=True)
    for item in WEB.iterdir():
        link = out / item.name
        if item.name not in GENERATED and not link.is_symlink():
            link.symlink_to(os.path.relpath(item, out))
    (out / "data").mkdir(exist_ok=True)
    for item in (WEB / "data").glob("evidence*.json"):
        link = out / "data" / item.name
        if not link.is_symlink():
            link.symlink_to(os.path.relpath(item, out / "data"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="", help="folder holding lectures/, index/ and cache/ (default: this repository)")
    ap.add_argument("--out", help="site folder to write into (default: web/, or <root>/site with --root)")
    ap.add_argument("--lectures", choices=("dev", "all"), help="which lectures go on the site (default: dev until the freeze)")
    args = ap.parse_args()

    if args.root:
        root = (REPO / args.root).resolve()
        index, cache, out = root / "index", root / "cache", Path(args.out or root / "site").resolve()
    else:
        root, index, cache, out = REPO / "data", REPO / "index", REPO / "cache", Path(args.out or WEB).resolve()

    catalog = read_json(root / "lectures" / "catalog.json")
    if not catalog:
        sys.exit(f"{root / 'lectures' / 'catalog.json'} is missing: nothing to export yet.")
    catalog = catalog["lectures"] if isinstance(catalog, dict) else catalog

    ready_file = index / "moments.jsonl"
    ready = None
    if not args.root:
        import splits  # eval/splits.py
        from shyampatt import frozen, index as built
        which = args.lectures or ("all" if frozen.FROZEN else "dev")
        catalog = [c for c in catalog if which == "all" or splits.of(c["lec_id"]) == "dev"]
        ready = {}
        for m in built.collect([frozen.READING], speech=True, live=False, lecs=[c["lec_id"] for c in catalog])[0]:
            ready.setdefault(m["lec"], []).append(m)
    elif ready_file.exists():
        ready = {}
        for line in ready_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                m = json.loads(line)
                ready.setdefault(m["lec"], []).append(m)

    # First collect everything, then check it, then write: a refused run leaves the site as it was.
    jobs, moments, waiting = [], [], []
    for item in catalog:
        lec = item["lec_id"]
        folder = root / "lectures" / lec
        frames = [f for f in read_json(folder / "keyframes.json", []) if picture_of(folder, f).exists()]
        if not frames:
            waiting.append(lec)
            continue
        frames.sort(key=lambda f: (f["t0"], f["idx"]))
        if ready is not None:
            mine = ready.get(lec, [])
        else:
            mine = fallback_moments(root, cache, lec, frames, read_json(folder / "speech.json", []))
        jobs.append((item, folder, frames))
        moments += mine
    if not jobs:
        sys.exit("The catalogue is there but no lecture has keyframes yet.")

    readers = sorted({m["reader"] for m in moments})
    placeholder = "fixture" in readers or any(j[0]["lec_id"].startswith("fx-") for j in jobs)
    if placeholder and out == WEB.resolve():
        sys.exit("Refusing to write placeholder data into web/.")
    if out != WEB.resolve():
        link_shell(out)

    for kind in ("frames", "strips"):  # a lecture that left the collection leaves the site
        for old in (out / kind).glob("*"):
            if old.stem not in {j[0]["lec_id"] for j in jobs}:
                shutil.rmtree(old) if old.is_dir() else old.unlink()
    sizes = read_json(REPO / "eval" / "video_bytes.json", {})

    lectures = []
    for item, folder, frames in jobs:
        lec = item["lec_id"]
        size = export_frames(folder, frames, out / "frames" / lec)
        export_strip(folder, frames, out / "strips" / f"{lec}.webp")
        video = next(iter(folder.glob("video.*")), None)
        lectures.append({
            **for_the_site(item), "n_states": len(frames), "strip": f"strips/{lec}.webp", "strip_cell": list(CELL),
            "strip_columns": STRIP_COLUMNS, "frame_size": list(size),
            # Only a measured size is exported; without the video the notes page leaves the line out.
            "video_bytes": item.get("video_bytes") or (video.stat().st_size if video else sizes.get(lec)),
            "states": [{"kf": f["idx"], "t0": f["t0"], "t1": f["t1"], "t": f["t"], "kind": f.get("kind", ""),
                        "file": Path(f["file"]).stem + ".webp"} for f in frames]})

    boards = [m for m in moments if m["source"] == "board"]
    read_by = {r: len({(m["lec"], kf) for m in boards if m["reader"] == r for kf in m.get("kfs") or [m["kf"]]}) for r in readers}
    stats = {"lectures": len(lectures), "duration_s": round(sum(l["duration_s"] for l in lectures)),
             "states": sum(l["n_states"] for l in lectures),
             "boards_by_reader": {r: n for r, n in read_by.items() if n},
             "moments": len(moments), "spoken": len(moments) - len(boards)}
    compact = {"ensure_ascii": False, "separators": (",", ":")}
    examples = read_json(root / "examples.json")
    if not args.root:
        checked = checked_questions([l["lec_id"] for l in lectures])
        missing = set(examples["queries"]) - {q["question"] for q in checked["questions"]}
        if missing:
            sys.exit(f"The first screen offers questions that were not looked at: {missing}")
        write_if_changed(out / "data" / "checked.json", json.dumps(checked, **compact))
        print(f"  {len(checked['questions'])} test questions, {sum(q['right'] for q in checked['questions'])} answered rightly")
        gate = export_gate(out)
        write_if_changed(out / "data" / "gate.json", json.dumps(gate, **compact))
        print(f"  GATE {'+'.join(gate['splits'])}, rule {gate['rule']}{'' if gate['rule_chosen'] else ' (not fixed yet)'}: "
              + ", ".join(f"{sum(r['state'] == k for r in gate['questions'])} {k}" for k in ("match", "differ", "review")))
    write_if_changed(out / "data" / "corpus.json", json.dumps({"lectures": lectures, "stats": stats, "examples": examples}, **compact))
    write_if_changed(out / "data" / "moments.json", json.dumps(moments, **compact))

    def total(pattern):
        files = list(out.glob(pattern))
        return len(files), sum(f.stat().st_size for f in files)

    print(f"{out}: {stats['lectures']} lectures, {stats['states']} board states, {len(moments)} moments, read by {read_by}")
    unread = [l["lec_id"] for l in lectures if not any(m["lec"] == l["lec_id"] for m in boards)]
    if unread:
        print(f"  WARNING, on the wall but not read yet, so not searchable: {', '.join(unread)}")
    if waiting:
        print(f"  waiting for keyframes: {', '.join(waiting)}")
    for name in ("corpus.json", "moments.json"):
        raw = (out / "data" / name).read_bytes()
        print(f"  data/{name}: {len(raw) / 1024:.0f} KB, {len(gzip.compress(raw)) / 1024:.0f} KB gzipped")
    for label, pattern in (("frames", "frames/*/*.webp"), ("strips", "strips/*.webp"), ("gate", "gate/*.webp")):
        n, size = total(pattern)
        print(f"  {label}: {n} files, {size / 1048576:.1f} MB, {size / 1024 / max(n, 1):.0f} KB each")


if __name__ == "__main__":
    main()
