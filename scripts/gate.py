"""Build the GATE handwriting test set: solution videos joined to the official answer keys.

    python scripts/gate.py match            # keys + question papers, then join each video to one question by its text
    python scripts/gate.py frames           # candidate answer frames of the matched numeric videos
    python scripts/gate.py tesseract        # Tesseract's reading of those frames, cached by picture hash
    python scripts/gate.py sheet            # contact sheets of the frames
    python scripts/gate.py check [n] [seed] # n random matches: video frame beside the paper's text, to check by eye

Downloads, question papers and video OCR live in build/gate/ (not committed). The question papers are
all rights reserved, so data/gate/questions.json holds only the sha256 of each question's text.
Nothing here reads a model's answer or decides whether a frame is right.
"""
from __future__ import annotations

import collections
import hashlib
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import textwrap
import threading
import time
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["OMP_THREAD_LIMIT"] = "1"  # one thread per Tesseract; two run at once (CPU below)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytesseract  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

cv2.setNumThreads(1)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "gate"
FRAMES = DATA / "frames"
WORK = ROOT / "build" / "gate"
PDF, VID, OCR = WORK / "pdf", WORK / "vid", WORK / "ocr"
BASE = "https://gate2027.iitm.ac.in/"
LINKS = WORK / "pdfs.txt"  # the exam site's link list: each question paper is followed by its key
YT_DLP = ROOT / ".venv" / "bin" / "yt-dlp"

CPU = threading.Semaphore(2)     # at most two CPU-heavy jobs, while four downloads wait on the network
REFUSED = threading.Event()      # set once YouTube starts saying no; nothing more is fetched
refusals: list[str] = []
in_a_row = [0]                   # refusals since the last download that worked

# Acceptance of a text match (see score()).
MIN_SCORE, MIN_MARGIN, MIN_HITS = 0.45, 0.15, 6


# ---------------------------------------------------------------- PDFs

def download(path: str) -> Path:
    f = PDF / path.removeprefix("static/doc/download/").replace("/", "_")
    if not f.exists():
        req = urllib.request.Request(BASE + path, headers={"User-Agent": "Mozilla/5.0"})
        data = urllib.request.urlopen(req, timeout=120).read()
        f.write_bytes(data)
        time.sleep(0.5)
    return f


def pdf_text(f: Path) -> str:
    return subprocess.run(["pdftotext", "-layout", str(f), "-"], capture_output=True, text=True).stdout


def render(f: Path, dpi: int) -> list[np.ndarray]:
    """Every page of a PDF as a grey picture, one page at a time to keep the disk small."""
    pages = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(f)], capture_output=True, text=True).stdout)[1])
    for n in range(1, pages + 1):
        raw = subprocess.run(["pdftoppm", "-r", str(dpi), "-gray", "-f", str(n), "-l", str(n), str(f)],
                             capture_output=True).stdout
        yield cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)


def lines_of(g: np.ndarray, horizontal: bool, length: int) -> np.ndarray:
    """Mask of long straight ruling lines (table borders)."""
    ink = cv2.threshold(g, 200, 255, cv2.THRESH_BINARY_INV)[1]
    kernel = np.ones((1, length) if horizontal else (length, 1), np.uint8)
    return cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)


def key_rows_by_ocr(f: Path, dpi: int) -> list[str]:
    """A scanned key table, read row by row: cut at the horizontal rules, erase the vertical ones."""
    rows = []
    for g in render(f, dpi):
        h = lines_of(g, True, g.shape[1] // 4)
        ys = [y for y in np.flatnonzero((h > 0).sum(1) > g.shape[1] // 3)]
        cuts = [y for i, y in enumerate(ys) if i == 0 or y - ys[i - 1] > 3]
        for a, b in zip(cuts, cuts[1:]):
            if not dpi // 8 < b - a < dpi:
                continue
            row = g[a + 4:b - 3].copy()
            row[cv2.dilate(lines_of(row, False, int(row.shape[0] * 0.8)), np.ones((1, 5), np.uint8)) > 0] = 255
            rows.append(pytesseract.image_to_string(row, config="--psm 7").strip())
    return rows


RANGE = re.compile(r"(-?\s?\d+(?:\.\d+)?)\s*(?:to|TO|To)\s*(-?\s?\d+(?:\.\d+)?)")


def ranges_of(answer: str) -> list[list[float]]:
    """'2.9 to 3.1' (or several joined by OR) as [[2.9, 3.1]]; empty for MTA and the like."""
    a = answer.replace("–", "-").replace("−", "-")
    out = [[float(x.replace(" ", "")), float(y.replace(" ", ""))] for x, y in RANGE.findall(a)]
    if not out and re.fullmatch(r"\s*-?\d+(\.\d+)?\s*", a):
        out = [[float(a), float(a)]]
    return [sorted(r) for r in out]


KEYLINE = re.compile(r"^\s*(\d{1,3})\s+(?:(\d{1,2})\s+)?(MCQ|MSQ|NAT)\s+(\S+)\s+(.+?)\s+([12])\s*$")
SCANLINE = re.compile(r"((?i:MCQ|MSQ|NAT))\W+((?i:[A-Z]{2}(?:-?[0-9A-Z])?))\b\s*(.*)$")


def parse_key(f: Path) -> list[dict]:
    """Rows {q, session, type, section, ranges} of one key PDF, in printed order."""
    cache = f.with_suffix(".rows.json")
    if cache.exists():
        return json.loads(cache.read_text())
    rows = []
    for ln in pdf_text(f).splitlines():
        m = KEYLINE.match(ln)
        if m:
            q, sess, typ, sec, ans, _ = m.groups()
            rows.append({"q": int(q), "session": sess, "type": typ, "section": sec, "ranges": ranges_of(ans) if typ == "NAT" else []})
    if len(rows) < 40:  # no usable text layer: a scanned table (2021)
        passes = []
        for dpi in (300, 400):
            got, last, sec_before = [], 0, None
            for ln in key_rows_by_ocr(f, dpi):
                m = SCANLINE.search(ln)
                if not m:
                    continue
                typ, sec, rest = m.groups()
                typ, sec = typ.upper(), sec.upper()
                lead = re.findall(r"\d+", ln[:m.start()])
                # The number is counted from the row order, restarting when the section changes;
                # a printed number that is larger means a row was lost, so follow the print.
                group = "GA" if sec == "GA" else "tech"
                last = 1 if group != sec_before else last + 1
                if len(lead) >= 2 and last < int(lead[0]) <= last + 3:
                    last = int(lead[0])
                sec_before = group
                got.append({"q": last, "session": lead[1] if len(lead) >= 2 else None, "type": typ, "section": sec,
                            "ranges": ranges_of(re.sub(r"\s+[12]\s+(0|1/3|2/3)\W*$", "", rest)) if typ == "NAT" else []})
            passes.append(got)
        a, b = passes
        rows = a if len(a) >= len(b) else b
        other = b if rows is a else a
        # A numeric range is kept only when both resolutions read the same numbers.
        seen = collections.Counter((r["q"], r["section"], json.dumps(r["ranges"])) for r in other)
        for r in rows:
            r["ocr_agreed"] = bool(seen[(r["q"], r["section"], json.dumps(r["ranges"]))])
            if not r["ocr_agreed"]:
                r["ranges"] = []
    cache.write_text(json.dumps(rows))
    return rows


def paper_text(f: Path) -> tuple[str, bool]:
    """A question paper as text; the scanned ones (2021) are read with Tesseract and cached."""
    text = pdf_text(f)
    if len(re.findall(r"(?m)^\s*Q\s*\.\s*\d", text)) >= 30:
        return text, False
    cache = f.with_suffix(".ocr.txt")
    if not cache.exists():
        pages = []
        for g in render(f, 200):
            rules = cv2.bitwise_or(lines_of(g, True, 200), lines_of(g, False, 80))
            g = g.copy()
            g[cv2.dilate(rules, np.ones((3, 3), np.uint8)) > 0] = 255
            pages.append(pytesseract.image_to_string(g, config="--psm 4"))
        cache.write_text("\n".join(pages))
    return cache.read_text(), True


QSTART = re.compile(r"(?m)^\W{0,3}Q\s*[.,]\s*(\d{1,3})\b(?!\s*[-–—~]+\s*Q)")
# Tesseract often loses the dot of "Q.5".
QSCAN = re.compile(r"(?m)^\W{0,3}Q\s*[.,]?\s*(\d{1,3})\b(?!\s*[-–—~]+\s*Q)")
NOISE = re.compile(r"(?mi)^.*(Carry (ONE|TWO) marks?|Page \d+ of \d+|Organi[sz]ing Institute|GATE 20\d\d|Copyright).*$")


def parse_paper(text: str, scanned: bool = False) -> list[dict]:
    """Questions in printed order, each with the block it belongs to (numbering restarts start a block)."""
    text = NOISE.sub("", text)
    marks = list((QSCAN if scanned else QSTART).finditer(text))
    out, block, last = [], 0, 0
    for i, m in enumerate(marks):
        n = int(m[1])
        if (n <= 3 and last >= 7) or last - n >= 30:  # numbering restarts (tolerant of a lost "Q.1")
            if i + 1 < len(marks) and 0 < int(marks[i + 1][1]) - n <= 4:  # the next one must follow on
                block += 1
                last = n
        else:
            last = n
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        out.append({"q": n, "block": block, "text": text[m.end():end][:3000].strip()})
    return out


# ---------------------------------------------------------------- the official questions

def paper_links() -> list[tuple[int, str, str | None, str, str]]:
    """(year, branch, paper set, question paper path, key path) for 2021-2025."""
    paths = LINKS.read_text().split()
    out = []
    for i, p in enumerate(paths):
        y = re.search(r"/(202[1-5])(?:_Key)?/|Answer_keys(202[1-5])/", p)
        if not y or not re.search(r"(?i)(answer_keys|_key/|answerkey)", p):
            continue
        year = int(y[1] or y[2])
        name = p.rsplit("/", 1)[1].upper()
        m = re.match(r"(XH-?C\d|GG[-_]?G?\d|[A-Z]{2})[-_]?G?([12])?(?![0-9]{2})", name)
        branch, pset = m[1].replace("-", "").replace("_", ""), m[2]
        out.append((year, branch, pset, paths[i - 1], p))
    return out


NO_KEY: set[tuple[int, str, str]] = set()  # (year, branch, set) in a paper but not in its key; filled by official()


def sets_without_key(size: dict[int, int], keyed: int) -> set[int]:
    """Blocks of a paper that belong to a set the key does not cover. `size` maps a block (a run of
    question numbers, in printed order) to its number of questions; `keyed` is how many sets the key
    has. A real set has many questions: a stray number read by OCR is not one."""
    tech = [b for b in sorted(size) if size[b] >= 30]
    return set(tech[keyed:])


def official(wanted: set[tuple[int, str]]) -> list[dict]:
    """Every question of the wanted (year, branch) papers: key row joined to the paper's text."""
    def one(link):
        year, branch, pset, qp, kp = link
        qfile, kfile = download(qp), download(kp)
        with CPU:
            rows = parse_key(kfile)
            qs = parse_paper(*paper_text(qfile))
        # Sessions of a merged file (CE, ME, CS in some years) are numbered 1, 2 in printed order.
        counts = collections.Counter(r["session"] for r in rows if r["session"])
        sessions = sorted((x for x, n in counts.items() if n > 10), key=int)  # a misread digit is not a session
        many = len(sessions) > 1 and branch in ("CE", "ME", "CS")
        keyed = {}
        for r in rows:
            s = pset or (str(sessions.index(r["session"]) + 1) if many and r["session"] in sessions else None)
            keyed[(s, r["section"] == "GA", r["q"])] = (r, s)
        # The paper's blocks: a block of at most 12 questions that is followed by more is General Aptitude.
        size = collections.Counter(q["block"] for q in qs)
        kind, tech_seen = {}, 0
        for b in sorted(size):
            ga = size[b] <= 12 and len(size) > 1
            kind[b] = (ga, str(tech_seen + 1) if many else pset)
            tech_seen += not ga
        # A paper may hold two sets while its key covers one (CE 2022). Joined anyway, every question
        # of the second set would get the first set's answer.
        lonely = sets_without_key(size, len(sessions) if many else 1)
        if lonely:
            print(f"  {year} {branch}: the paper holds {tech_seen} sets, the key {len(sessions) if many else 1}; "
                  f"{sum(size[b] for b in lonely)} questions have no official answer and are left out", flush=True)
            NO_KEY.update((year, branch, str(n + 1)) for n, b in enumerate(b for b in sorted(size) if size[b] >= 30) if b in lonely)
        out = []
        for q in qs:
            if q["block"] in lonely:
                continue
            ga, s = kind[q["block"]]
            if len(size) == 1:  # one running numbering (2022 on): GA is Q1-10
                ga, s = q["q"] <= 10, pset
            hit = keyed.get((s, ga, q["q"])) or (keyed.get((s, False, q["q"])) if not ga else None)
            if hit:
                r, s = hit
                out.append({"year": year, "branch": branch, "session": s, "q": q["q"], "section": r["section"],
                            "type": r["type"], "ranges": r["ranges"], "text": q["text"]})
        print(f"  {year} {branch}{pset or ''}: key rows {len(rows)} ({sum(bool(r['ranges']) for r in rows)} numeric), "
              f"questions {len(qs)}, joined {len(out)}", flush=True)
        return out

    links = [x for x in paper_links() if (x[0], x[1]) in wanted]
    with ThreadPoolExecutor(3) as pool:
        return [q for part in pool.map(one, links) for q in part]


# ---------------------------------------------------------------- the video list

TITLE_Q = re.compile(r"Q\s*\.?\s*0*(\d{1,3})", re.I)
TITLE_BRANCH = re.compile(r"(?<![A-Z])(XH[-\s]?C\d|XE|XL|CSE|CS|EC|EE|ME|CE|MT|CH|IN|AE|CY|MA|PH|BT|PI|GG|AG|ST|ES)\s?([12](?!\d))?(?![A-Z])")


def listed() -> list[dict]:
    """The videos of 2021-2025 whose title gives a question number, a branch and a year."""
    rows = json.loads((DATA / "portal_rows.json").read_text())
    out, seen = [], set()
    for bid, label, vid, title, topic in rows:
        t = re.sub(r"\.mp4$", "", title).replace("_", " ")
        both = f"{t} | {label}"
        q = TITLE_Q.match(t.strip())
        y = re.search(r"(?<!\d)(202[1-5])(?!\d)", both)
        b = TITLE_BRANCH.search(t[q.end():].upper()) if q else None
        b = b or TITLE_BRANCH.search(label.upper())
        if not (q and y and b) or vid in seen:
            continue
        seen.add(vid)
        branch = b[1].replace("-", "").replace(" ", "").replace("CSE", "CS")
        s = re.search(r"(?<![A-Z])S(?:ET|ESSION)?\s*-?\s*([12])(?!\d)", both.upper())
        out.append({"id": vid, "title": title, "branch": branch, "year": int(y[1]), "q": int(q[1]),
                    "session": b[2] or (s[1] if s else None), "topic": topic.replace("&amp;", "&")})
    return out


# ---------------------------------------------------------------- YouTube

def fetch(vid: str) -> Path | None:
    """Download one video at 480p or below. After YouTube refuses five times running, stop asking."""
    f = VID / f"{vid}.mp4"
    if f.exists():
        return f
    if REFUSED.is_set():
        return None
    time.sleep(random.uniform(1.0, 3.0))
    try:
        r = subprocess.run([str(YT_DLP), "-q", "--no-warnings", "--sleep-requests", "1", "-f",
                            "bv*[height<=480][ext=mp4]/b[height<=480]", "-o", str(f),
                            f"https://www.youtube.com/watch?v={vid}"], capture_output=True, text=True, timeout=240)
        err = r.stderr
    except subprocess.TimeoutExpired:
        err = "timeout"
    if f.exists():
        in_a_row[0] = 0
        return f
    last = (err.strip().splitlines() or ["?"])[-1]
    print(f"  not fetched {vid}: {last[:200]}", flush=True)
    if re.search(r"Sign in to confirm|HTTP Error (429|403)|rate.?limit", err, re.I):
        refusals.append(f"{vid}: {last[:200]}")
        in_a_row[0] += 1
        if in_a_row[0] >= 5 or re.search(r"Sign in to confirm|HTTP Error 429", err):
            REFUSED.set()
            print("YOUTUBE IS REFUSING: no more downloads this run", flush=True)
    return None


def grab(cap: cv2.VideoCapture, t: float) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    return f if ok else None


def duration(cap: cv2.VideoCapture) -> float:
    return cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 25)


def ocr_frame(bgr: np.ndarray) -> str:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    if g.mean() < 110:  # light writing on dark
        g = 255 - g
    return pytesseract.image_to_string(g)


def read_video(vid: str) -> str | None:
    """The text on screen at four moments of the first half, cached; the printed question is in it."""
    out = OCR / f"{vid}.json"
    if out.exists():
        return json.loads(out.read_text())["text"]
    f = fetch(vid)
    if not f:
        return None
    with CPU:
        cap = cv2.VideoCapture(str(f))
        d, texts = duration(cap), []
        for share in (0.04, 0.15, 0.3, 0.5):
            fr = grab(cap, d * share)
            if fr is None:
                continue
            texts.append(ocr_frame(fr))
            if len(texts) == 2:
                cv2.imwrite(str(OCR / f"{vid}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        cap.release()
    if not texts:
        return None
    out.write_text(json.dumps({"text": "\n".join(texts)}))
    return "\n".join(texts)


# ---------------------------------------------------------------- matching

def words(text: str) -> set[str]:
    t = unicodedata.normalize("NFKC", text).lower()  # folds the papers' mathematical italics to plain letters
    return set(re.findall(r"[a-z]{3,}|\d+(?:\.\d+)?", t))


def candidates(v: dict, index: dict) -> list[dict]:
    """Same number, and ten either side, in every session of that year's paper. None when the title
    itself names a set that has no official key: a look-alike in the other set is not its question."""
    if (v["year"], v["branch"], v.get("session")) in NO_KEY:
        return []
    return [q for n in (v["q"], v["q"] + 10, v["q"] - 10) for q in index.get((v["year"], v["branch"], n), [])]


def score(seen: set[str], cands: list[dict], idf: dict) -> list[tuple[float, int, dict]]:
    """For each candidate: the share of its words (rarer ones weigh more) that appear on screen."""
    out = []
    for c in cands:
        w = words(c["text"])
        hit = w & seen
        total = sum(idf.get(x, 1) for x in w) or 1
        out.append((sum(idf.get(x, 1) for x in hit) / total, len(hit), c))
    return sorted(out, key=lambda x: -x[0])


def judge(v: dict, ranked: list) -> dict | None:
    if not ranked:
        return None
    best, hits, c = ranked[0]
    # A runner-up printing the same question (a shared GA question) with the same answer is no rival.
    rest = [r for r in ranked[1:] if not (words(r[2]["text"]) == words(c["text"]) and r[2]["ranges"] == c["ranges"])]
    second = rest[0][0] if rest else 0.0
    if best < MIN_SCORE or hits < MIN_HITS or best - second < MIN_MARGIN:
        return None
    ranges = c["ranges"]
    return {"id": v["id"], "title": v["title"], "branch": v["branch"], "year": v["year"], "session": c["session"],
            "number": c["q"], "section": c["section"], "topic": v["topic"], "type": c["type"],
            "lo": min(r[0] for r in ranges) if ranges else None, "hi": max(r[1] for r in ranges) if ranges else None,
            "ranges": ranges, "split": "dev" if int(hashlib.sha256(v["id"].encode()).hexdigest(), 16) % 3 == 0 else "heldout",
            "match_score": round(best, 3), "margin": round(best - second, 3), "words_matched": hits,
            "title_number": v["q"], "question_sha256": hashlib.sha256(c["text"].encode()).hexdigest()}


def by_year(vs) -> dict:
    return dict(sorted(collections.Counter(v["year"] for v in vs).items()))


# The six videos matched to XL 2021 all end in an option letter (A-D), so its numeric rows were joined to
# the wrong section's questions: that paper numbers each of its sections from 1. Left out whole.
MISJOINED = {(2021, "XL")}


def match() -> None:
    for d in (PDF, VID, OCR, DATA):
        d.mkdir(parents=True, exist_ok=True)
    vids = [v for v in listed() if (v["year"], v["branch"]) not in MISJOINED]
    print("listed", len(vids), by_year(vids), flush=True)
    qs = official({(v["year"], v["branch"]) for v in vids})
    index = collections.defaultdict(list)
    for q in qs:
        index[(q["year"], q["branch"], q["q"])].append(q)
    df = collections.Counter(w for q in qs for w in words(q["text"]))
    idf = {w: math.log((len(qs) + 1) / n) for w, n in df.items()}
    numeric = [v for v in vids if any(c["ranges"] for c in candidates(v, index))]
    random.Random(26).shuffle(numeric)  # so a run cut short is still a fair sample
    print("with a numeric candidate", len(numeric), by_year(numeric), flush=True)

    done, found, lock = [0], [], threading.Lock()

    def one(v):
        text = read_video(v["id"])
        m = None
        if text is not None:
            m = judge(v, score(words(text), candidates(v, index), idf))
            if not (m and m["ranges"]):  # only matched numeric videos are needed again
                (VID / f"{v['id']}.mp4").unlink(missing_ok=True)
        with lock:
            done[0] += 1
            if m:
                found.append(m)
            if done[0] % 50 == 0:
                print(f"  {done[0]}/{len(numeric)} videos, {len(found)} matched, "
                      f"{sum(bool(x['ranges']) for x in found)} numeric", flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, numeric))
    found.sort(key=lambda m: m["id"])
    (DATA / "questions.json").write_text(json.dumps(found, indent=1))
    read = [v for v in numeric if (OCR / f"{v['id']}.json").exists()]
    num = [m for m in found if m["ranges"]]
    print("read", len(read), by_year(read))
    print("matched", len(found), by_year(found))
    print("matched numeric", len(num), by_year(num), "| split", dict(collections.Counter(m["split"] for m in num)))
    print("refusals", len(refusals), refusals[:5])


# ---------------------------------------------------------------- candidate answer frames

def ink(bgr: np.ndarray) -> np.ndarray:
    """Thin strokes, dark or bright, on a 640-wide copy."""
    g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (640, 360), interpolation=cv2.INTER_AREA)
    k = np.ones((9, 9), np.uint8)
    strokes = cv2.max(cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, k), cv2.morphologyEx(g, cv2.MORPH_TOPHAT, k))
    return strokes > 40


def covered(a: np.ndarray, b: np.ndarray) -> float:
    """Share of a's strokes also present in b."""
    wide = cv2.dilate(b.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return float((a & wide).sum()) / max(1, int(a.sum()))


def states(f: Path) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """(time, frame, ink) of each on-screen state in the last 45 %, taken just before it changes."""
    cap = cv2.VideoCapture(str(f))
    d, out, prev = duration(cap), [], None
    for t in np.arange(d * 0.55, d - 0.1, 1.0):
        fr = grab(cap, float(t))
        if fr is None:
            continue
        cur = (float(t), fr, ink(fr))
        # A state ends when strokes already on screen disappear.
        if prev and prev[2].sum() > 300 and covered(prev[2], cur[2]) < 0.75:
            out.append(prev)
        prev = cur
    end = grab(cap, max(0.0, d - 0.3))
    if end is not None:
        prev_end = (d - 0.3, end, ink(end))
        if prev and prev[2].sum() > 300 and covered(prev[2], prev_end[2]) < 0.75:
            out.append(prev)
        out.append(prev_end)
    elif prev:
        out.append(prev)
    cap.release()
    return out


CARD = re.compile(r"(?i)thank\s*you|thanks for watching|subscribe")


def is_card(bgr: np.ndarray, strokes: np.ndarray) -> bool:
    """Blank frames and closing cards: NPTEL's purple author card (also while it fades to black), a black
    screen, almost no strokes, or a sparse page that only says goodbye."""
    hsv = cv2.cvtColor(cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    h, s, v = (hsv[..., i] for i in range(3))
    if ((h >= 128) & (h <= 165) & (s > 90) & (v > 15)).mean() > 0.45 or (v < 30).mean() > 0.9:
        return True
    n = int(strokes.sum())
    return n < 700 or (n < 9000 and bool(CARD.search(ocr_frame(bgr))))


def pick(found: list) -> list:
    """At most six: drop cards and frames a later kept frame fully shows; keep the last two, then the fullest."""
    kept = []
    for t, fr, m in reversed(found):
        if is_card(fr, m) or any(covered(m, k[2]) > 0.95 for k in kept):
            continue
        kept.append((t, fr, m))
    if len(kept) > 6:
        kept = kept[:2] + sorted(kept[2:], key=lambda k: -int(k[2].sum()))[:4]
    return sorted(kept, key=lambda k: k[0])


def frames_one(q: dict) -> None:
    out = FRAMES / q["id"]
    if (out / "frames.json").exists():
        (VID / f"{q['id']}.mp4").unlink(missing_ok=True)
        return
    f = fetch(q["id"])
    if not f:
        return
    with CPU:
        kept = pick(states(f))
        out.mkdir(parents=True, exist_ok=True)
        index = []
        for i, (t, fr, _) in enumerate(kept):
            name = f"{i}.jpg"
            cv2.imwrite(str(out / name), fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            index.append({"file": name, "t": round(t, 1), "sha256": hashlib.sha256((out / name).read_bytes()).hexdigest()})
        (out / "frames.json").write_text(json.dumps(index))
    f.unlink()


def numeric_questions() -> list[dict]:
    return [q for q in json.loads((DATA / "questions.json").read_text()) if q["ranges"]]


def frames() -> None:
    qs = numeric_questions()
    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(frames_one, qs), 1):
            if i % 50 == 0:
                print(f"  {i}/{len(qs)}", flush=True)
    fetched = [q for q in qs if (FRAMES / q["id"] / "frames.json").exists()]
    counts = [len(json.loads((FRAMES / q["id"] / "frames.json").read_text())) for q in fetched]
    print("fetched", len(fetched), by_year(fetched))
    print("with frames", sum(c > 0 for c in counts), by_year(q for q, c in zip(fetched, counts) if c),
          "| frames", sum(counts), "| per video", dict(sorted(collections.Counter(counts).items())))
    print("refusals", len(refusals), refusals[:5])


# ---------------------------------------------------------------- Tesseract, sheets, checking by eye

def all_frames():
    for q in numeric_questions():
        idx = FRAMES / q["id"] / "frames.json"
        if idx.exists():
            for k in json.loads(idx.read_text()):
                yield q, FRAMES / q["id"] / k["file"], k


def tesseract() -> None:
    """Same settings and cache shape as shyampatt/readers.py: {picture sha256: text}."""
    store_file = ROOT / "cache" / "tesseract" / "gate.json"
    store = json.loads(store_file.read_text()) if store_file.exists() else {}
    todo = [(p, k["sha256"]) for _, p, k in all_frames() if k["sha256"] not in store]

    def one(item):
        p, sha = item
        im = Image.open(p).convert("L")
        if im.width < 1600:
            im = im.resize((im.width * 2, im.height * 2), Image.LANCZOS)
        sys.path[:0] = [str(ROOT / "eval")]
        import score_gate  # only the line the scorer reads is kept, never the question text
        return sha, score_gate.kept(pytesseract.image_to_string(im, lang="eng"))

    def save():
        store_file.write_text(json.dumps(dict(sorted(store.items())), ensure_ascii=False, indent=0))

    with ThreadPoolExecutor(2) as pool:
        for i, (sha, text) in enumerate(pool.map(one, todo), 1):
            store[sha] = text
            if i % 200 == 0:
                save()
                print(f"  {i}/{len(todo)}", flush=True)
    save()
    print("tesseract readings", len(store))


def sheet(per_page: int = 12) -> None:
    """One row per video, its candidate frames in time order, the key's range in the red label."""
    out = WORK / "sheets"
    out.mkdir(parents=True, exist_ok=True)
    qs = [q for q in numeric_questions() if (FRAMES / q["id"] / "frames.json").exists()]
    for page in range(math.ceil(len(qs) / per_page)):
        rows = []
        for q in qs[page * per_page:(page + 1) * per_page]:
            tiles = [cv2.resize(cv2.imread(str(FRAMES / q["id"] / k["file"])), (320, 180))
                     for k in json.loads((FRAMES / q["id"] / "frames.json").read_text())]
            row = np.hstack(tiles + [np.zeros((180, 320, 3), np.uint8)] * (6 - len(tiles)))
            cv2.rectangle(row, (0, 0), (420, 18), (0, 0, 200), -1)
            cv2.putText(row, f"{q['id']} {q['branch']} {q['year']} Q{q['number']} KEY {q['lo']}..{q['hi']}", (4, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            row[-2:] = (0, 0, 255)
            rows.append(row)
        cv2.imwrite(str(out / f"sheet{page:02d}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 82])
    print("sheets in", out)


def check(n: int = 15, seed: int = 1) -> None:
    """For n random numeric matches: the video's frame beside the matched question's text."""
    out = WORK / "check"
    out.mkdir(parents=True, exist_ok=True)
    pick_ = random.Random(seed).sample(numeric_questions(), n)
    qs = official({(q["year"], q["branch"]) for q in pick_})
    text = {hashlib.sha256(q["text"].encode()).hexdigest(): q["text"] for q in qs}
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    rows = []
    for i, q in enumerate(pick_):
        row = Image.new("RGB", (1200, 340), "white")
        im = Image.open(OCR / f"{q['id']}.jpg")
        im.thumbnail((600, 338))
        row.paste(im, (0, 0))
        body = re.sub(r"\n\s*\n+", "\n", unicodedata.normalize("NFKC", text.get(q["question_sha256"], "?")))
        lines = [f"#{i + 1} {q['title']} -> {q['branch']}{q['session'] or ''} {q['year']} Q{q['number']} "
                 f"key {q['lo']}..{q['hi']} score {q['match_score']} margin {q['margin']}"]
        for ln in body.splitlines():
            lines += textwrap.wrap(re.sub(r"\s{2,}", " ", ln), 85) or []
        ImageDraw.Draw(row).multiline_text((610, 4), "\n".join(lines[:20]), fill="black", font=font)
        ImageDraw.Draw(row).line((0, 338, 1200, 338), fill="red", width=3)
        rows.append(row)
    for page in range(math.ceil(n / 5)):
        part = rows[page * 5:page * 5 + 5]
        canvas = Image.new("RGB", (1200, 340 * len(part)), "white")
        for i, r in enumerate(part):
            canvas.paste(r, (0, 340 * i))
        canvas.save(out / f"check{page}.jpg", quality=88)
    print("pictures in", out)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    run = {"match": match, "frames": frames, "tesseract": tesseract, "sheet": sheet}
    if cmd == "check":
        check(*[int(x) for x in sys.argv[2:4]])
    elif cmd in run:
        run[cmd]()
    else:
        sys.exit(__doc__)
