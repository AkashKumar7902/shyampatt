"""Shyampatt on your own pages, on a free Kaggle GPU session (GPU T4 x2, internet on).

    python kaggle/try_own.py --pages <folder of pictures or PDFs> --questions <text file, one per line>

What happens, with the same code and settings that were scored (shyampatt/frozen.py):

    1. Patram 1.5 reads every page. The reading is printed as it came.
    2. Search over those readings picks up to five pages for each question.
    3. A second model (Qwen2.5-VL-7B) looks at those pages with the question beside them and must copy
       the line that answers it. If no page passes the cut-off, the answer is "not found on these pages".
    4. Both models are asked for the final number written by hand on each page. It is given only when
       they give the same one; otherwise it is left to you.

Everything stays in the session. Nothing is sent anywhere except to the two models running beside it.
The two models take turns on the cards, so expect about 20 minutes (16 in our test run), most of it downloading and loading.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval"), str(ROOT / "kaggle" / "kernel")]
PICTURES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
LONGEST = 2000  # pixels; a phone photo is brought down to this, more would not fit the models' context
LEC = "own"     # all the pages together are one "lecture" of the search


def pages_of(folder: Path) -> list[tuple[str, "Image.Image"]]:  # noqa: F821
    """(name, picture) of every page, in name order. A PDF gives one picture per page."""
    from PIL import Image, ImageOps

    out = []
    for f in sorted(p for p in folder.rglob("*") if p.is_file()):
        if f.suffix.lower() in PICTURES:
            out.append((f.name, ImageOps.exif_transpose(Image.open(f)).convert("RGB")))
        elif f.suffix.lower() == ".pdf":
            import pypdfium2
            for n, page in enumerate(pypdfium2.PdfDocument(f), 1):
                scale = LONGEST / max(page.get_size())
                out.append((f"{f.name}, page {n}", page.render(scale=scale).to_pil().convert("RGB")))
    for _, im in out:
        im.thumbnail((LONGEST, LONGEST))
    return out


def lay_out(pages: list, home: Path) -> list[str]:
    """Put the pages where the project expects a lecture's keyframes, away from the project's own data."""
    from PIL import Image

    from shyampatt import index, readers, upright

    readers.LECTURES, readers.PREPARED, index.INDEX = home / "lectures", home / "prepared.json", home / "index"
    index.EMB_CACHE = home / "embeddings"
    folder = readers.LECTURES / LEC / "keyframes"
    folder.mkdir(parents=True, exist_ok=True)
    frames, prepared = [], {}
    for i, (_, im) in enumerate(pages):
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=92)
        saved = buf.getvalue()
        (folder / f"{i:04d}.jpg").write_bytes(saved)
        frames.append({"idx": i, "t": i, "t0": i, "t1": i + 1, "file": f"keyframes/{i:04d}.jpg", "kind": "image", "new_ink_fraction": 1.0})
        better, _ = upright.prepare(Image.open(io.BytesIO(saved)))
        if better is not None:  # small pictures are enlarged and slanted ones turned level, as in the evaluation
            prepared[hashlib.sha256(saved).hexdigest()] = {"sha256": hashlib.sha256(better).hexdigest()}
    (readers.LECTURES / LEC / "keyframes.json").write_text(json.dumps(frames))
    (readers.LECTURES / "catalog.json").write_text(json.dumps([{"lec_id": LEC, "title": "your pages", "style": "paper", "split": "own", "duration_s": None}]))
    readers.PREPARED.write_text(json.dumps(prepared))
    return [name for name, _ in pages]


def search_and_check(names: list[str], questions: list[str]) -> list[dict]:
    """The scored path: search proposes up to five pages, the checker copies the line or says it is not there."""
    from shyampatt import frozen, index, second_look
    from shyampatt.search import Searcher

    moments, _ = index.collect([frozen.READING], speech=False, live=False)
    try:
        searcher = Searcher(moments)
    except ImportError:  # no embedding library in this session: words only, and said so
        print("note: sentence-transformers is not installed, so search goes by words alone (the scored one also goes by meaning)")
        searcher = Searcher(moments, model=None)
    out = []
    for q in questions:
        looks = [{**second_look.look(lec, kf, q, frozen.CHECK_STYLE, frozen.CHECKER, live=None), "page": names[kf["idx"]]}
                 for lec, kf, _ in second_look.boards(searcher, q, k=frozen.CHECK_BOARDS)]
        best = max(looks, key=lambda x: x["p"], default=None)  # ties go to the search order
        found = bool(best and best["p"] > frozen.CHECK_CUT and best["line"])
        out.append({"question": q, "found": found, "page": best["page"] if found else None, "line": best["line"] if found else None,
                    "looked_at": [{"page": x["page"], "p": round(x["p"], 3)} for x in looks]})
    return out


def final_answers(model: str, count: int) -> list[str | None]:
    """The final handwritten answer on each page, as one model gives it, in the wording chosen for it."""
    import score_gate
    from shyampatt import frozen, reader, readers

    wording, out = frozen.GATE_WORDING[model], []
    for kf in readers.keyframes(LEC)[:count]:
        text = reader.ask([readers.picture(LEC, kf, "prepared")], score_gate.WORDINGS[wording], model=model)["text"] or ""
        out.append(score_gate.answer_of(text) if wording != "plain" else text.strip() or None)
    return out


class Models:
    """One model at a time on the session's cards, or servers that are already running (for tests)."""

    def __init__(self, patram_url: str | None, qwen_url: str | None):
        self.urls, self.kernel = {"patram": patram_url, "qwen": qwen_url}, None

    def start(self, name: str):
        if self.urls[name]:
            os.environ["PATRAM_URL"] = self.urls[name]
            return None
        import run_on_kaggle as kernel
        if self.kernel is None:
            self.kernel = kernel
            kernel.OUT.mkdir(parents=True, exist_ok=True)
            kernel.install()
        folder = kernel.download(name)
        server = kernel.serve(name, folder, kernel.patch_patram(folder) if name == "patram" else [])
        if server is None:
            sys.exit(f"{name} did not start; its log is above")
        os.environ["PATRAM_URL"] = kernel.URL
        return server

    def stop(self, server) -> None:
        if server is not None:
            self.kernel.stop(server)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pages", type=Path, required=True)
    ap.add_argument("--questions", type=Path)
    ap.add_argument("--home", type=Path, default=Path("/kaggle/working/own"), help="where readings and results are kept")
    ap.add_argument("--patram-url"); ap.add_argument("--qwen-url")
    a = ap.parse_args()
    pages = pages_of(a.pages)
    if not pages:
        sys.exit(f"no pictures or PDFs in {a.pages}")
    questions = [q.strip() for q in a.questions.read_text().splitlines() if q.strip()] if a.questions else []
    os.environ["SHYAMPATT_CACHE"] = str(a.home / "cache" / "patram")  # set before shyampatt is imported: nothing lands in the repo
    names = lay_out(pages, a.home)
    print(f"{len(pages)} pages, {len(questions)} questions")

    from shyampatt import frozen, readers
    models = Models(a.patram_url, a.qwen_url)

    server = models.start("patram")
    try:
        got = readers.read_lecture(LEC, "patram", frozen.READING[1], live=None, workers=8, image=frozen.READING[2])
        patram_says = final_answers("patram", len(pages))
    finally:
        models.stop(server)
    for i, name in enumerate(names):
        print(f"\n===== {name}: as read by Patram 1.5 =====")
        print(got["readings"][i]["text"] if i in got["readings"] else "(Patram repeated itself on this page; it counts as not read)")

    server = models.start("qwen")
    try:
        qwen_says = final_answers("qwen", len(pages))
        answers = search_and_check(names, questions)
    finally:
        models.stop(server)

    if answers:
        print("\n===== Your questions =====")
    for r in answers:
        print(f"\n{r['question']}\n   " + (f"{r['page']}: {r['line']}" if r["found"] else f"not found on these pages ({len(r['looked_at'])} looked at)"))
    import score_gate
    print("\n===== The final number written by hand, if both models give the same one =====")
    finals = []
    for name, p, q in zip(names, patram_says, qwen_says):
        agree = score_gate.same(score_gate.number(p), score_gate.number(q))
        finals.append({"page": name, "patram": p, "qwen": q, "accepted": agree})
        # Most lecture pages have no final answer at all: say so, rather than printing Qwen's lone guess.
        if p is None:
            line = "no final answer read (expected unless the page is a worked solution)"
        else:
            line = p if agree else f"look yourself (Patram: {p}; Qwen: {q or 'no final answer'})"
        print(f"{name}: {line}")
    (a.home / "results.json").write_text(json.dumps(
        {"readings": {names[i]: r["text"] for i, r in got["readings"].items()}, "questions": answers, "final_answers": finals},
        ensure_ascii=False, indent=1))
    print(f"\nAll of it is in {a.home / 'results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
