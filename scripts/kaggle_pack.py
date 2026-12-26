"""Pack frames and reading jobs into a bundle for a free Kaggle GPU session, and unpack the answers.

    python scripts/kaggle_pack.py smoke              # writes build/kaggle/smoke/{work.tar, jobs.jsonl, ...}
    python scripts/kaggle_pack.py dev                # the development lectures, every prompt being compared
    python scripts/kaggle_pack.py lvdb               # the public benchmark's test frames
    python scripts/kaggle_pack.py take <out.zip>     # copies the answers into cache/
    python scripts/kaggle_pack.py show smoke [tag]   # prints what came back, job by job

The session itself is kaggle/kernel/run_on_kaggle.py. Every job names its images by the sha256 of
their bytes, so an answer made on Kaggle is found again here by content, whatever the file is called.
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from shyampatt import bench, reader, upright  # noqa: E402

LEC = ROOT / "data" / "lectures"
BUILD = ROOT / "build" / "kaggle"
USER = "akashkumar7902"
# Trained phrasings from the model card that the product does not use but the first look should see.
EXTRA = {
    "html": "Parse this document page to HTML code.",
    "json": "Parse this document to JSON.",
    "handwritten_only": "Only the handwritten parts, as Markdown with formulas in LaTeX. Leave out printed text.",
    "hidden": ("Is any writing on the board, slide or paper hidden by a person or too blurred to read? "
               'Answer as JSON: {"hidden": true or false, "where": "...", "blurred": true or false}.'),
}
PROMPTS = {**reader.PROMPTS, **EXTRA}


class Bundle:
    """Collects images (by content) and jobs for one session."""

    def __init__(self, name: str):
        self.dir = BUILD / name
        shutil.rmtree(self.dir, ignore_errors=True)
        (self.dir / "work" / "img").mkdir(parents=True)
        self.jobs: list[dict] = []

    def image(self, data: bytes | Path | Image.Image) -> tuple[str, str]:
        """Store one image; returns (path inside the bundle, sha256 of its bytes)."""
        if isinstance(data, Image.Image):  # a picture made here (turned, enlarged): fix its bytes once
            buf = io.BytesIO()
            data.convert("RGB").save(buf, "JPEG", quality=92)
            data = buf.getvalue()
        elif isinstance(data, Path):
            data = data.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        ext = "png" if data[:4] == b"\x89PNG" else "jpg"
        rel = f"img/{sha[:20]}.{ext}"
        (self.dir / "work" / rel).write_bytes(data)
        return rel, sha

    def job(self, image, prompt: str, tag: str, model: str = "patram", max_tokens: int = reader.MAX_TOKENS):
        rel, sha = image if isinstance(image, tuple) else self.image(image)
        self.jobs.append({"model": model, "images": [rel], "sha256": [sha], "prompt": PROMPTS[prompt],
                          "prompt_name": prompt, "max_tokens": max_tokens, "tag": tag})

    def write(self, hours: float, stages: list[str], workers: int = 8) -> Path:
        work = self.dir / "work"
        shutil.copy(ROOT / "shyampatt" / "reader.py", work / "reader.py")
        (work / "run.json").write_text(json.dumps({"hours": hours, "stages": stages, "workers": workers}))
        lines = "\n".join(json.dumps(j, ensure_ascii=False) for j in self.jobs) + "\n"
        (work / "jobs.jsonl").write_text(lines)
        (self.dir / "jobs.jsonl").write_text(lines)  # kept beside the bundle for `show`
        ds = self.dir / "ds"
        ds.mkdir()
        with tarfile.open(ds / "work.tar", "w") as t:
            t.add(work, arcname="work")
        # Each bundle gets its own private dataset and its own private session, so two can run side by side.
        slug = f"shyampatt-{self.dir.name}"
        (ds / "dataset-metadata.json").write_text(json.dumps({
            "title": f"{slug}-work", "id": f"{USER}/{slug}-work", "licenses": [{"name": "unknown"}]}))
        kernel = self.dir / "kernel"
        shutil.copytree(ROOT / "kaggle" / "kernel", kernel, ignore=shutil.ignore_patterns("__pycache__"))
        meta = json.loads((kernel / "kernel-metadata.json").read_text())
        meta.update(id=f"{USER}/{slug}", title=slug, dataset_sources=[f"{USER}/{slug}-work"])
        (kernel / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
        size = (ds / "work.tar").stat().st_size / 1e6
        by = {}
        for j in self.jobs:
            by[j["model"]] = by.get(j["model"], 0) + 1
        print(f"{self.dir}: {len(self.jobs)} jobs {by}, {len(list((work / 'img').iterdir()))} images, {size:.1f} MB")
        return ds


def keyframe(lec: str, idx: int) -> Path:
    kfs = json.loads((LEC / lec / "keyframes.json").read_text())
    return LEC / lec / next(k["file"] for k in kfs if k["idx"] == idx)


def keyframe_at(lec: str, t: float) -> Path:
    """The keyframe whose board state was on screen at second t."""
    kfs = json.loads((LEC / lec / "keyframes.json").read_text())
    return LEC / lec / min(kfs, key=lambda k: 0 if k["t0"] <= t <= k["t1"] else min(abs(k["t0"] - t), abs(k["t1"] - t)))["file"]


def video_frame(lec: str, share: float) -> Image.Image:
    """One raw frame from a lecture video, `share` of the way through (for lectures with no keyframes yet)."""
    cap = cv2.VideoCapture(str(LEC / lec / "video.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) * share))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"could not read a frame from {lec}")
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def smoke() -> Path:
    """The first look: a few frames of every kind, development lectures only, with each prompt.

    Asked of Patram and of a same-size open model, so the first answer to "does Patram read boards"
    comes with the answer to "does any model of this size".
    """
    b = Bundle("smoke")
    three = ["markdown", "board", "ocr"]

    def both(img, tag, prompts=three, qwen=("board", "ocr")):
        stored = b.image(img)
        for p in prompts:
            b.job(stored, p, f"{tag}/{p}")
        for p in qwen:
            b.job(stored, p, f"{tag}/{p}", model="qwen")
        return stored

    # Typed slides (answer key exists; expected to be easy).
    both(keyframe_at("ee-basic-electronics", 988), "slide/ee-988", three + ["html", "json"])
    both(keyframe_at("ee-basic-electronics", 510), "slide/ee-510")
    both(keyframe_at("cs-software-engg", 378), "slide/se-378-diagram", three + ["html"])
    both(keyframe_at("cs-software-engg", 1389), "slide/se-1389")

    # Handwriting on paper, 600 x 480, written at a slant with the hand in shot: the hardest case.
    for idx in (9, 17, 30, 45):
        src = keyframe("mech-convective-heat", idx)
        im = Image.open(src)
        angle, sharp = upright.tilt(im)
        both(src, f"paper/mech-{idx:03d}/as-recorded")
        both(upright.enlarged(im), f"paper/mech-{idx:03d}/enlarged", ["board", "ocr"], ("board",))
        both(upright.enlarged(upright.turned(im, angle)), f"paper/mech-{idx:03d}/levelled{angle:+.0f}-enlarged",
             ["board", "ocr"], ("board",))
    # Handwriting on paper, 1280 x 720, level.
    for idx in (27, 45):
        src = keyframe("math-galois", idx)
        both(src, f"paper/galois-{idx:03d}/as-recorded")
    both(upright.enlarged(Image.open(keyframe("math-galois", 27))), "paper/galois-027/enlarged", ["board"], ())

    # Chalk and marker boards: raw frames, because these lectures have no keyframes yet.
    for lec in ("phys-linear-response", "civil-mechanics-solids"):
        for share in (0.4, 0.7):
            im = video_frame(lec, share)
            tag = f"board/{lec}-{int(share * 100)}"
            both(im, f"{tag}/as-recorded")
            if im.width < 1000:
                both(upright.enlarged(im), f"{tag}/enlarged", ["board"], ())

    # Handwritten formulas over a typed slide (IIT Kharagpur), kept from the first day's look.
    kgp = ROOT / "build" / "smoke" / "kgp_1200.jpg"
    if kgp.exists():
        both(kgp, "mixed/kgp-1200", three + ["handwritten_only", "hidden"])
    b.job(keyframe("mech-convective-heat", 17), "hidden", "paper/mech-017/as-recorded/hidden")

    # The public benchmark's tuning frames (never its test frames): plain transcription, both models.
    ids = bench.load_sample_ids("lecturevideodb_dev")["ids"][:24]
    for item in ids:
        rec = bench.lvdb_record(item.removeprefix("lvdb/"), {})
        both(Path(rec["image_path"]), f"lvdb-dev/{item.removeprefix('lvdb/val/')}", ["ocr", "board"], ("ocr",))
    return b.write(hours=1.6, stages=["patram", "qwen"])


PREPARED = ROOT / "cache" / "prepared.json"  # keyframe sha256 -> how it was prepared and the result's sha256


def lecture_jobs(b: Bundle, lec: str, plan: dict[str, list[str]], prepared_plan: dict[str, list[str]]) -> None:
    """Jobs for every keyframe with writing in one lecture.

    `plan` maps a model to the prompts asked of the frame as recorded; `prepared_plan` to those asked
    of the levelled / enlarged frame, for frames the rule in upright.prepare() changes.
    """
    log = json.loads(PREPARED.read_text()) if PREPARED.exists() else {}
    for k in json.loads((LEC / lec / "keyframes.json").read_text()):
        if k["kind"] in ("talking-head", "title"):
            continue
        src = LEC / lec / k["file"]
        stored = b.image(src)
        for model, prompts in plan.items():
            for p in prompts:
                b.job(stored, p, f"{lec}/{k['idx']:03d}/as-recorded/{p}", model=model)
        data, info = upright.prepare(Image.open(src))
        if data is None:
            continue
        rel, sha = b.image(data)
        log[stored[1]] = {**info, "sha256": sha}
        for model, prompts in prepared_plan.items():
            for p in prompts:
                b.job((rel, sha), p, f"{lec}/{k['idx']:03d}/prepared/{p}", model=model)
    PREPARED.write_text(json.dumps(log, indent=0, sort_keys=True))


DEV = ["mech-convective-heat", "math-galois", "phys-linear-response", "civil-mechanics-solids",
       "ee-basic-electronics", "cs-software-engg"]


def dev() -> Path:
    """Development lectures: the prompts being compared, as recorded and prepared, Patram and Qwen."""
    b = Bundle("dev")
    for lec in DEV:
        lecture_jobs(b, lec, {"patram": ["markdown", "board", "strict"], "qwen": ["board", "ocr"]},
                     {"patram": ["markdown", "board", "strict"], "qwen": ["board"]})
    return b.write(hours=6, stages=["patram", "qwen"])


def lvdb() -> Path:
    """The public benchmark's 800 test frames, plain transcription, as recorded, Patram then Qwen.

    Read before the freeze to save time; the answers are not scored until shyampatt/frozen.py is final.
    """
    b = Bundle("lvdb")
    for rec in bench.iter_lvdb_corpus():
        stored = b.image(Path(rec["image_path"]))
        for model in ("patram", "qwen"):
            b.job(stored, "ocr", rec["id"], model=model)
    return b.write(hours=5, stages=["patram", "qwen"])


def take(zip_path: str) -> None:
    """Copy a session's answers into cache/. Existing answers are kept; nothing is overwritten."""
    new = old = 0
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.startswith("cache/") and name.endswith(".json"):
                dest = ROOT / name
                if dest.exists():
                    old += 1
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(name))
                new += 1
        print(f"{new} new answers, {old} already here")
        if "status.json" in z.namelist():
            print(z.read("status.json").decode())


def show(name: str, only: str = "") -> None:
    """Print each job's answer from the cache, so a person can read them against the frames."""
    for line in (BUILD / name / "jobs.jsonl").read_text().splitlines():
        j = json.loads(line)
        if only and only not in j["tag"]:
            continue
        path = reader._path(_key(j), j["model"])
        print("=" * 110)
        if not path.exists():
            print(f"{j['model']:6s} {j['tag']}   (no answer)")
            continue
        r = json.loads(path.read_text())
        u = r.get("usage") or {}
        print(f"{j['model']:6s} {j['tag']}   [{r['seconds']} s, in {u.get('prompt_tokens')}, out {u.get('completion_tokens')}, {r['finish']}]")
        print(r["text"])


def _key(j: dict) -> str:
    """The cache key of a job, from the hashes recorded when it was packed (no image needed)."""
    h = hashlib.sha256()
    for sha in j["sha256"]:
        h.update(bytes.fromhex(sha))
    h.update(json.dumps([j["prompt"], reader.MODELS[j["model"]], j["max_tokens"]], ensure_ascii=False).encode())
    return h.hexdigest()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "smoke":
        smoke()
    elif cmd == "dev":
        dev()
    elif cmd == "lvdb":
        lvdb()
    elif cmd == "take":
        take(sys.argv[2])
    elif cmd == "show":
        show(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "")
    else:
        sys.exit(__doc__)
