#!/usr/bin/env python3
"""Download everything listed in data/lectures/catalog.json.

Per lecture: video.mp4 (<=720p), captions.vtt, speech.json, and where NPTEL
publishes them slides.pdf and transcript.pdf.

Safe to re-run: files that already exist are not downloaded again, so a failed
run is fixed by running it again. speech.json is cheap and always rebuilt.

    python scripts/fetch.py                     # all lectures
    python scripts/fetch.py ee-basic-electronics math-galois
    python scripts/fetch.py --no-video          # captions and PDFs only
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yt_dlp  # noqa: E402

from shyampatt import nptel  # noqa: E402
from shyampatt.speech import vtt_to_passages  # noqa: E402

LECTURES = ROOT / "data" / "lectures"
CATALOG = LECTURES / "catalog.json"

# H.264 first because OpenCV decodes it much faster than AV1.
FORMAT = (
    "bv*[height<=720][vcodec^=avc1]+ba[ext=m4a]/"
    "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720]"
)


def ydl_options(**extra) -> dict:
    """Common yt-dlp options. YouTube needs a JavaScript runtime to solve its challenges."""
    runtimes = {name: {} for name in ("deno", "node") if shutil.which(name)}
    if not runtimes:
        sys.exit("yt-dlp needs deno or node on PATH to read YouTube formats")
    return {"quiet": True, "no_warnings": True, "noprogress": True,
            "js_runtimes": runtimes, "retries": 10, "fragment_retries": 10, **extra}


def caption_candidates(info: dict) -> list[tuple[str, str, bool]]:
    """English-labelled tracks, best first: human-made, then YouTube's automatic one.

    Entries are (language code, human readable description, is_automatic).
    """
    manual = {code: (tracks[0].get("name") or code)
              for code, tracks in (info.get("subtitles") or {}).items()
              if code == "en" or code.startswith("en-")}

    def rank(item):
        name = item[1].lower()
        if "verified" in name:
            return 0
        if "official" in name:
            return 1
        return 3 if "testing" in name else 2

    out = [(code, f"manual: {name}", False) for code, name in sorted(manual.items(), key=rank)]
    auto = info.get("automatic_captions") or {}
    out += [(code, "YouTube automatic captions", True) for code in ("en-orig", "en") if code in auto][:1]
    return out


def check_captions(path: Path, duration: float) -> str | None:
    """Why a downloaded track is unusable, or None if it is fine.

    NPTEL has uploaded Tamil translations under its "English" label, and a
    half-empty track is as bad as a wrong-language one.
    """
    passages = vtt_to_passages(path.read_text(encoding="utf-8"))
    letters = [c for p in passages for c in p["text"] if c.isalpha()]
    if not letters or sum(c.isascii() for c in letters) / len(letters) < 0.9:
        return "not English text"
    words = sum(len(p["text"].split()) for p in passages)
    if words < 40 * duration / 60:
        return f"too sparse ({words} words)"
    return None


def fetch_captions(lec: dict, info: dict, folder: Path) -> None:
    captions = folder / "captions.vtt"
    if captions.exists() and check_captions(captions, lec["duration_s"]) is None:
        return
    rejected = []
    for code, description, automatic in caption_candidates(info):
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            opts = ydl_options(skip_download=True, writesubtitles=not automatic,
                               writeautomaticsub=automatic, subtitleslangs=[code],
                               subtitlesformat="vtt", outtmpl=str(Path(tmp) / "c.%(ext)s"))
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([lec["url"]])
            found = sorted(Path(tmp).glob("*.vtt"))
            why = check_captions(found[0], lec["duration_s"]) if found else "did not download"
            if why:
                rejected.append(f"{description} [{code}]: {why}")
                continue
            found[0].replace(captions)
        lec["captions_source"] = description
        lec["captions_rejected"] = rejected
        return
    raise RuntimeError("no usable English captions: " + "; ".join(rejected or ["none offered"]))


def fetch_youtube(lec: dict, folder: Path, want_video: bool) -> None:
    """Video and captions, plus the metadata we keep in the catalogue."""
    with yt_dlp.YoutubeDL(ydl_options()) as ydl:
        info = ydl.extract_info(lec["url"], download=False)

    lec["duration_s"] = int(info["duration"])
    lec["youtube_channel"] = info.get("channel")
    lec["youtube_title"] = info.get("title")
    lec["youtube_licence"] = info.get("license") or "not set (standard YouTube licence)"

    video = folder / "video.mp4"
    if want_video and not video.exists():
        opts = ydl_options(format=FORMAT, merge_output_format="mp4",
                           outtmpl=str(folder / "video.%(ext)s"),
                           sleep_interval=2)
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([lec["url"]])

    fetch_captions(lec, info, folder)
    passages = vtt_to_passages((folder / "captions.vtt").read_text(encoding="utf-8"))
    (folder / "speech.json").write_text(json.dumps(passages, indent=1, ensure_ascii=False))


def save_pdf(data: bytes, path: Path) -> None:
    """Write a PDF atomically, refusing HTML error pages that arrive with status 200."""
    if not data.startswith(b"%PDF"):
        raise RuntimeError(f"not a PDF (starts {data[:30]!r})")
    part = path.with_suffix(".part")
    part.write_bytes(data)
    part.replace(path)


def fetch_slides(lec: dict, folder: Path) -> None:
    spec = lec.get("slides")
    if not spec:
        lec["slides_source"] = None
        return
    target = folder / "slides.pdf"
    member = f" (member '{spec['member']}')" if spec["kind"] == "zip" else ""
    lec["slides_source"] = f"NPTEL downloads: {spec['url']}{member}; covers {spec['covers']}"
    if target.exists():
        return
    data = nptel.get_bytes(spec["url"])
    if spec["kind"] == "zip":
        # Read the one member into memory; nothing from the archive is extracted
        # to a path of the archive's choosing.
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            data = archive.read(spec["member"])
    save_pdf(data, target)


def fetch_transcript(lec: dict, folder: Path) -> None:
    """NPTEL's official transcript PDF, plus the licence lines for the lecture."""
    page = nptel.lesson_page(lec["lesson_url"])
    lec["licence"] = (
        f"NPTEL site footer: {nptel.site_licence(lec['course_id']) or 'not found'}; "
        f"YouTube licence field: {lec.get('youtube_licence', 'unknown')}"
    )
    link = (page.get("current") or {}).get("transcriptPdf")
    if not link:
        lec["transcript_source"] = None
        return
    status = "verified" if link.get("verified") else "unverified"
    lec["transcript_source"] = f"NPTEL lesson page ({status}): {link['url']}"
    target = folder / "transcript.pdf"
    if not target.exists():
        save_pdf(nptel.get_bytes(nptel.drive_download_url(link["url"])), target)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("lec_ids", nargs="*", help="default: every lecture in the catalogue")
    parser.add_argument("--no-video", action="store_true", help="skip video downloads")
    args = parser.parse_args()

    catalog = json.loads(CATALOG.read_text())
    unknown = set(args.lec_ids) - {lec["lec_id"] for lec in catalog}
    if unknown:
        parser.error(f"unknown lecture ids: {sorted(unknown)}")

    failures = []
    for lec in catalog:
        if args.lec_ids and lec["lec_id"] not in args.lec_ids:
            continue
        folder = LECTURES / lec["lec_id"]
        folder.mkdir(parents=True, exist_ok=True)
        print(f"== {lec['lec_id']}", flush=True)
        # Each step is independent, so one failure does not block the others.
        steps = [
            ("youtube", lambda: fetch_youtube(lec, folder, not args.no_video)),
            ("slides", lambda: fetch_slides(lec, folder)),
            ("transcript", lambda: fetch_transcript(lec, folder)),
        ]
        for name, step in steps:
            try:
                step()
            except Exception as exc:  # report and carry on
                failures.append(f"{lec['lec_id']} {name}: {exc}")
                print(f"   FAILED {name}: {exc}", flush=True)
        print("   " + " ".join(sorted(p.name for p in folder.iterdir())), flush=True)
        # Save after every lecture so an interrupted run keeps what it learned.
        CATALOG.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")

    if failures:
        print("\nFailures:\n  " + "\n  ".join(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
