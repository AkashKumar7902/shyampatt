"""Three tiny fake lectures under tests/fixture/, laid out like the real repo.

    python tests/make_fixture.py
    SHYAMPATT_ROOT=tests/fixture python -m shyampatt read --lec all --reader tesseract

Everything in them is invented and says so ("fixture-..."); no number from it means anything.
"""
import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent / "fixture"
LECS = {
    "fixture-probability": [
        ["Bayes Theorem", "P(A|B) = P(B|A) P(A) / P(B)", "Prior and posterior belief"],
        ["Total Probability", "Partition of the sample space", "Sum over all disjoint events"],
        ["Worked Example 4", "Two factories make 60 and 40 percent of bulbs", "Defective rate 0.02 and 0.05"]],
    "fixture-algorithms": [
        ["Quick Sort", "Choose a pivot and partition the array", "Average cost n log n"],
        ["Merge Sort", "Divide the array into halves", "Merging needs extra memory"],
        ["Heap Property", "Parent key is larger than child key", "Insert by sift up"]],
    "fixture-circuits": [
        ["Kirchhoff Voltage Law", "Voltages around a loop sum to zero", "Choose one direction"],
        ["Time Constant", "Capacitor charges through resistor", "After five constants 99 percent"],
        ["Thevenin Equivalent", "Open circuit voltage and series resistance", "Load line method"]]}
UNSHOWN = {"fixture-probability": ["Markov Chains", "Stationary distribution of transition matrix"],
           "fixture-algorithms": ["Dijkstra Shortest Path", "Relax edges using priority queue"],
           "fixture-circuits": ["Operational Amplifier", "Virtual ground at inverting input"]}


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    big, small = ImageFont.load_default(44), ImageFont.load_default(30)
    cat = []
    for n, (lec, slides) in enumerate(LECS.items()):
        d = OUT / "data" / "lectures" / lec
        (d / "keyframes").mkdir(parents=True)
        kfs, truth, idx = [], [], 0
        for s, lines in enumerate(slides):
            mine = []
            for shown in range(1, len(lines) + 1):  # the slide builds up line by line
                im = Image.new("RGB", (960, 540), "white")
                dr = ImageDraw.Draw(im)
                for j, line in enumerate(lines[:shown]):
                    dr.text((60, 60 + 110 * j), line, "black", font=big if j == 0 else small)
                t0 = s * 90.0 + (shown - 1) * 30.0
                f = f"keyframes/{idx:04d}_{int(t0 + 29)}.jpg"
                im.save(d / f, quality=80)
                kfs.append({"idx": idx, "t": t0 + 29, "t0": t0, "t1": t0 + 30, "file": f, "kind": "slide", "new_ink_fraction": 0.3})
                mine.append(idx)
                idx += 1
            truth.append({"slide_page": s + 1, "text": "\n".join(lines), "shown": [[s * 90.0, s * 90.0 + 90]], "keyframe_idx": mine, "match_score": 1.0})
        truth.append({"slide_page": len(slides) + 1, "text": "\n".join(UNSHOWN[lec]), "shown": [], "keyframe_idx": [], "match_score": 0.0})
        speech = [{"t0": i * 30.0, "t1": i * 30.0 + 30, "text": f"so now let us look at this {slides[i // 3][0].lower() if i % 3 == 0 else 'carefully as you can see here'}"} for i in range(9)]
        for name, x in (("keyframes", kfs), ("slide_truth", truth), ("speech", speech)):
            (d / f"{name}.json").write_text(json.dumps(x, indent=1))
        cat.append({"lec_id": lec, "title": lec, "style": "slides", "duration_s": 270, "split": "heldout" if n == 2 else "dev"})
    (OUT / "data" / "lectures" / "catalog.json").write_text(json.dumps(cat, indent=1))
    (OUT / "eval").mkdir(parents=True, exist_ok=True)
    (OUT / "eval" / "split.json").write_text(json.dumps({s: [c["lec_id"] for c in cat if c["split"] == s] for s in ("dev", "heldout")}))


if __name__ == "__main__":
    main()
