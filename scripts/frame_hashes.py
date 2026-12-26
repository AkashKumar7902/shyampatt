"""Write cache/frame_sha256.json: the sha256 of every keyframe image, by lecture and file name.

    python scripts/frame_hashes.py          # run again whenever keyframes are re-made

Cached readings are found by these hashes (shyampatt/readers.py), so they replay without the images.
An entry whose image is not on this machine is kept, as long as keyframes.json still names it.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shyampatt import readers  # noqa: E402


def main() -> None:
    old, out, lost = readers.stored_hashes(), {}, 0
    for c in readers.ready_lectures():
        lec, rows = c["lec_id"], {}
        for k in readers.keyframes(lec):
            p, name = readers.frame_path(lec, k), Path(k["file"]).name
            sha = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else old.get(lec, {}).get(name)
            lost += sha is None
            if sha:
                rows[name] = sha
        out[lec] = rows
    readers.FRAME_HASHES.write_text(json.dumps(out, indent=0, sort_keys=True) + "\n")
    print(f"{sum(map(len, out.values()))} keyframes of {len(out)} lectures; {lost} with neither image nor hash")


if __name__ == "__main__":
    main()
