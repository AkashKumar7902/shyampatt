"""Write a clearly labelled placeholder collection under data/fixture/.

The interface needs something to draw before the real keyframes and readings exist. This makes
three invented lectures: pictures with typed text and formulas, readings that match them, and
spoken passages. Every reading carries the reader name "fixture" and every picture is stamped
PLACEHOLDER, so no screenshot or export of it can be mistaken for a Patram reading.

    python scripts/make_fixture.py
    python scripts/export_web.py --root data/fixture      # writes data/fixture/site, never web/

Nothing here touches data/lectures, index/ or web/.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent / "data" / "fixture"

# One board is a list of blocks. A block is (kind, markdown, lines to draw). The drawing uses
# matplotlib's own formula engine, which knows less LaTeX than KaTeX, so where they differ the
# drawn form is given separately. When it is None the markdown is drawn as it stands.
PROB = [
    [("heading", "## Bayes' theorem", None),
     ("formula", r"$$P(A\mid B) = \frac{P(B\mid A)\,P(A)}{P(B)}$$", None),
     ("text", "$P(A)$ is the prior, $P(A\\mid B)$ the posterior.", None),
     ("list", "- prior: what we believed before\n- likelihood: how well $A$ explains $B$\n- evidence: $P(B)$, the same for every $A$", None)],
    [("heading", "## Law of total probability", None),
     ("formula", r"$$P(B) = \sum_{i=1}^{n} P(B\mid A_i)\,P(A_i)$$", None),
     ("text", "The events $A_1, \\dots, A_n$ must be disjoint and cover the sample space.", None)],
    [("heading", "## Example: a medical test", None),
     ("table", "| | Test positive | Test negative |\n|---|---|---|\n| Disease | 0.99 | 0.01 |\n| No disease | 0.05 | 0.95 |", None),
     ("text", "Prevalence $P(D) = 0.001$", None),
     ("formula", r"$$P(D\mid +) = \frac{0.99 \times 0.001}{0.99 \times 0.001 + 0.05 \times 0.999} \approx 0.019$$", None)],
    [("heading", "## Independence", None),
     ("formula", r"$$P(A \cap B) = P(A)\,P(B)$$", None),
     ("text", "Pairwise independence does not imply mutual independence.", None)],
    [("heading", "## Random variables", None),
     ("text", "A random variable is a function $X : \\Omega \\to \\mathbb{R}$.", None),
     ("formula", r"$$F_X(x) = P(X \leq x)$$", None),
     ("list", "- non-decreasing\n- right continuous\n- $F_X(-\\infty) = 0$, $F_X(\\infty) = 1$", None)],
    [("heading", "## Expectation and variance", None),
     ("formula", r"$$E[X] = \sum_x x\,p_X(x)$$", None),
     ("formula", r"$$\mathrm{Var}(X) = E[X^2] - (E[X])^2$$", None)],
    [("heading", "## Binomial distribution", None),
     ("formula", r"$$P(X=k) = \binom{n}{k} p^k (1-p)^{n-k}$$", None),
     ("text", "Mean $np$, variance $np(1-p)$", None)],
]
LINALG = [
    [("heading", "Eigenvalues and eigenvectors", None),
     ("formula", r"$$A x = \lambda x, \quad x \neq 0$$", None),
     ("formula", r"$$\det(A - \lambda I) = 0$$", None),
     ("text", "This is the characteristic equation of $A$.", None)],
    [("heading", "Example, 2 by 2", None),
     ("formula", r"$$A = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$$", ["A  =  [ 2  1 ;  1  2 ]"]),
     ("formula", r"$$(2-\lambda)^2 - 1 = 0 \Rightarrow \lambda = 1, 3$$", None),
     ("text", "Eigenvectors are $(1,-1)$ and $(1,1)$ [unclear] orthogonal.", ["Eigenvectors are $(1,-1)$ and $(1,1)$  ~~~~  orthogonal."])],
    [("heading", "Diagonalisation", None),
     ("formula", r"$$A = P D P^{-1}$$", None),
     ("text", "Possible when $A$ has $n$ linearly independent eigenvectors.", None),
     ("formula", r"$$A^k = P D^k P^{-1}$$", None)],
    [("heading", "Spectral theorem", None),
     ("text", "Every real symmetric matrix has an orthonormal basis of eigenvectors.", None),
     ("formula", r"$$A = Q \Lambda Q^T = \sum_i \lambda_i q_i q_i^T$$", None)],
    [("heading", "Rank and nullity", None),
     ("formula", r"$$\mathrm{rank}(A) + \mathrm{nullity}(A) = n$$", None),
     ("text", "Column space, null space, row space, left null space.", None)],
    [("heading", "Gram-Schmidt", None),
     ("formula", r"$$u_2 = v_2 - \frac{\langle v_2, u_1\rangle}{\langle u_1, u_1\rangle} u_1$$", None),
     ("text", "Subtract the projection, then normalise.", None)],
]
SIGNALS = [
    [("heading", "Fourier transform", None),
     ("formula", r"$$X(f) = \int_{-\infty}^{\infty} x(t)\, e^{-j 2\pi f t}\, dt$$", None),
     ("text", "Exists when $x(t)$ is absolutely integrable.", None)],
    [("heading", "Convolution", None),
     ("formula", r"$$y(t) = \int x(\tau)\, h(t-\tau)\, d\tau$$", None),
     ("text", "Convolution in time is multiplication in frequency.", None),
     ("formula", r"$$Y(f) = X(f)\,H(f)$$", None)],
    [("heading", "Sampling theorem", None),
     ("formula", r"$$f_s \geq 2 f_{max}$$", None),
     ("text", "Below the Nyquist rate the copies overlap: aliasing.", None)],
    [("heading", "Low-pass filter", None),
     ("text", "R in series, C to ground. Output taken across C.", None),
     ("formula", r"$$H(f) = \frac{1}{1 + j 2\pi f R C}$$", None),
     ("formula", r"$$f_c = \frac{1}{2\pi R C}$$", None)],
    [("heading", "Common transform pairs", None),
     ("table", "| Signal | Transform |\n|---|---|\n| $\\delta(t)$ | $1$ |\n| $\\mathrm{rect}(t)$ | $\\mathrm{sinc}(f)$ |\n| $e^{-at}u(t)$ | $1/(a + j 2\\pi f)$ |", None)],
    [("heading", "Parseval's relation", None),
     ("formula", r"$$\int |x(t)|^2 dt = \int |X(f)|^2 df$$", None),
     ("text", "Energy is the same in both domains.", None)],
]
LECTURES = [
    ("fx-prob", "Probability", "Conditioning and Bayes' theorem (placeholder)", "slides", PROB, 2951),
    ("fx-linalg", "Linear Algebra", "Eigenvalues and diagonalisation (placeholder)", "paper", LINALG, 2214),
    ("fx-signals", "Signals and Systems", "The Fourier transform (placeholder)", "board", SIGNALS, 3127),
]
LOOK = {  # background, ink, accent, font
    "slides": ("#fbfbfd", "#1c2340", "#7a1f2b", "DejaVu Sans"),
    "paper": ("#efe7d2", "#1f2f6b", "#1f2f6b", "DejaVu Serif"),
    "board": ("#2f4a3d", "#eef0e6", "#e9d98a", "DejaVu Sans"),
}


def lines_of(block):
    kind, md, drawn = block
    if drawn:
        return drawn
    if kind == "heading":
        return [md.lstrip("# ")]
    if kind == "formula":
        return [md.replace("$$", "$").replace(r"\,", " ")]
    if kind == "table":
        rows = [r.strip("|").split("|") for r in md.split("\n") if "---" not in r]
        return ["     ".join(c.strip() for c in r) for r in rows]
    return md.replace("- ", "•  ").split("\n") if kind == "list" else [md]


def draw(path: Path, style: str, blocks, page: int):
    bg, ink, accent, font = LOOK[style]
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=bg)
    y = 0.86
    for block in blocks:
        kind = block[0]
        size = {"heading": 34, "formula": 34}.get(kind, 23)
        for line in lines_of(block):
            fig.text(0.07 if kind != "formula" else 0.14, y, line.replace(r"\mid", "|"), fontsize=size,
                     color=accent if kind == "heading" else ink, family=font, va="center")
            y -= {"heading": 0.14, "formula": 0.17}.get(kind, 0.09)
    fig.text(0.98, 0.03, f"PLACEHOLDER, not a lecture frame   {page}", fontsize=12, color=ink, ha="right", family="monospace")
    fig.savefig(path, facecolor=bg, pil_kwargs={"quality": 85})
    plt.close(fig)


def main():
    rng = random.Random(7)  # same picture every time, so screenshots can be compared
    catalog, moments = [], []
    for lec, course, title, style, boards, duration in LECTURES:
        folder = ROOT / "lectures" / lec
        (folder / "keyframes").mkdir(parents=True, exist_ok=True)
        catalog.append({
            "lec_id": lec, "course_id": lec, "course": course, "title": title,
            "professor": "Placeholder Professor", "institute": "Placeholder Institute",
            "youtube_id": "", "url": "", "duration_s": duration, "style": style,
            "licence": "Invented for testing. Not an NPTEL lecture.", "split": "dev"})
        # Boards fill up block by block, as they do in a lecture; slides mostly change whole.
        steps = []
        for b, board in enumerate(boards):
            start = 1 if style != "slides" or b % 2 else len(board)
            steps += [(b, n) for n in range(start, len(board) + 1)]
        weights = [rng.uniform(0.5, 3.2) for _ in steps]
        t, frames, speech = 24.0, [], []
        scale = (duration - 60) / sum(weights)
        seen = {}
        for idx, ((b, n), w) in enumerate(zip(steps, weights)):
            t1 = t + w * scale
            at = round(min(t1 - 1, t + 0.8 * (t1 - t)), 1)
            name = f"{idx:03d}_{int(at)}.jpg"
            draw(folder / "keyframes" / name, style, boards[b][:n], idx)
            frames.append({"idx": idx, "t": at, "t0": round(t, 1), "t1": round(t1 - 2, 1), "file": name,
                           "kind": style, "new_ink_fraction": round(1 / n, 2)})
            fresh = boards[b][seen.get(b, 0):n]
            seen[b] = n
            for j, (kind, md, _) in enumerate(fresh):
                moments.append({"id": f"{lec}:{idx}:{len(boards[b][:n]) - len(fresh) + j}", "lec": lec, "kf": idx + (len(boards[b]) - n if style != "slides" or b % 2 else 0),
                                # As notes.py does it: a line stays on the board while the rest is added.
                                "kfs": list(range(idx, idx + len(boards[b]) - n + 1)), "t0": round(t, 1),
                                "t1": round(t1 - 2, 1), "source": "board", "reader": "fixture",
                                "prompt": "board", "kind": kind, "md": md, "plain": md.lower()})
            topic = boards[b][0][1].lstrip("# ").lower()
            speech.append({"t0": round(t, 1), "t1": round(min(t1, t + 28), 1),
                           "text": f"so now let us look at {topic} and I will write it here step by step you can check each line with your own notes"})
            t = t1
        for i, s in enumerate(speech):
            moments.append({"id": f"{lec}:s{i}:0", "lec": lec, "kf": None, "t0": s["t0"], "t1": s["t1"],
                            "source": "speech", "reader": "captions", "prompt": "", "kind": "text",
                            "md": s["text"], "plain": s["text"].lower()})
        (folder / "keyframes.json").write_text(json.dumps(frames, indent=1))
        (folder / "speech.json").write_text(json.dumps(speech, indent=1))
        print(f"{lec}: {len(frames)} pictures")
    (ROOT / "lectures" / "catalog.json").write_text(json.dumps(catalog, indent=1, ensure_ascii=False))
    # The same file for the real set is data/examples.json; export_web.py carries it into corpus.json.
    (ROOT / "examples.json").write_text(json.dumps({
        "queries": ["Bayes theorem", "0.99", "low-pass filter R C", "आइगेनवैल्यू कैसे निकालते हैं"],
        "placeholders": ["Bayes theorem", "P(A|B)", "आइगेनवैल्यू कैसे निकालते हैं"]}, ensure_ascii=False, indent=1))
    (ROOT / "index").mkdir(exist_ok=True)
    (ROOT / "index" / "moments.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in moments))
    (ROOT / "README.txt").write_text(
        "PLACEHOLDER DATA made by scripts/make_fixture.py. Invented lectures, invented readings.\n"
        "Nothing here was read by Patram and nothing here may be exported into web/.\n")
    print(f"{len(moments)} moments under {ROOT}")


if __name__ == "__main__":
    main()
