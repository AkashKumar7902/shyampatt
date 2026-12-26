"""Build the source zip for the submission form, under its 50 MB limit.

    .venv/bin/python scripts/pack_source.py        # writes build/shyampatt-source.zip

It holds the committed files of HEAD (never the git history), with two changes: the stored readings
in cache/ go in as one packed cache.tar.xz, which eval/run.py unpacks on first run, and the lecture
pictures and slide PDFs under data/lectures/ are left out (they are only needed to rebuild from the
videos; the repository has them).
"""
import io
import subprocess
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "shyampatt-source.zip"
LIMIT = 50_000_000


def main():
    committed = subprocess.run(["git", "archive", "--format=tar", "HEAD"], cwd=ROOT, check=True, capture_output=True).stdout
    OUT.parent.mkdir(exist_ok=True)
    packed = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(committed)) as head, zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z, \
            tarfile.open(fileobj=packed, mode="w:xz") as cache:
        for member in head:
            if not member.isfile():
                continue
            if member.name.startswith("cache/"):
                cache.addfile(member, head.extractfile(member))
            elif not (member.name.startswith("data/lectures/") and member.name.endswith((".jpg", ".pdf"))):
                z.writestr("shyampatt/" + member.name, head.extractfile(member).read())
        cache.close()  # finish the xz stream before it is copied into the zip
        z.writestr("shyampatt/cache.tar.xz", packed.getvalue(), compress_type=zipfile.ZIP_STORED)
    size = OUT.stat().st_size
    print(f"{OUT.relative_to(ROOT)}: {size / 1e6:.1f} MB (limit {LIMIT / 1e6:.0f} MB)")
    if size > LIMIT:
        raise SystemExit("too big for the form")


if __name__ == "__main__":
    main()
