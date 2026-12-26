"""Write the search questions a student would type, before any reader has read the full lectures.

    python scripts/draft_questions.py            # needs ANTHROPIC_API_KEY; costs money
    python scripts/draft_questions.py --show 6   # print a few of the saved ones

Three sets, each question in English, Hinglish (Hindi in Latin letters) and Hindi:

  handwritten.json       from the randomly drawn frames of the handwriting key. A closed model looks at the
                         picture and writes two questions. A second model looks at the neighbouring
                         keyframes and says in which of them the answer can be seen; those times are the key.
  typed_questions.json   from the text layer of the published slide PDFs, pages drawn at random. The key is
                         every time a page holding the answer was on screen (picture matching, no model).
  unanswerable_hand.json things a student of the same course would ask that the lecture does not cover. A
                         second model checks each against the lecture's captions and slide text.

The closed models are a build-time tool. They never see the output of any reader being scored, and
nothing in cache/ is read here. No person has checked the questions unless `checked_by` says so.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
LEC, SETS = ROOT / "data" / "lectures", ROOT / "eval" / "sets"
KEY = ROOT / "eval" / "keys" / "hand_key.json"
WRITER, CHECKER, SEED = "claude-opus-5-6", "claude-sonnet-5-6", "shyampatt-questions-v1"
MADE_AT = "2026-12-26"
spent = {WRITER: [0, 0], CHECKER: [0, 0]}

STYLE = """Write the way an Indian engineering student types into a search box the night before an exam: \
short (3 to 14 words), natural, about the idea and not about "the slide" or "the board". Do not copy the \
wording or the symbols; say in words what the formula, value, definition or drawing is. The question must \
be specific enough that this place in the lecture is the right answer to it. Give each question three times: \
"en" (English), "hinglish" (Hindi in Latin letters, technical terms left in English, as students really type), \
"hi" (Hindi in Devanagari, technical terms as commonly said, transliterated where that is what people say)."""


def ask(model: str, content: list | str, max_tokens: int = 6000) -> dict:
    """One question to a Claude model, answered as JSON. Retries when busy; raises on anything else."""
    body = {"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": content}]}
    head = {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}
    for attempt in range(6):
        r = requests.post("https://api.anthropic.com/v1/messages", json=body, headers=head, timeout=300)
        if r.status_code == 200:
            d = r.json()
            spent[model][0] += d["usage"]["input_tokens"]
            spent[model][1] += d["usage"]["output_tokens"]
            m = re.search(r"\{.*\}", "".join(b.get("text", "") for b in d["content"]), re.S)
            if m and d.get("stop_reason") == "end_turn":
                try:
                    return json.loads(m.group(0))
                except json.JSONDecodeError:
                    try:
                        return json.loads(re.sub(r'\\(?!["\\/])', r"\\\\", m.group(0)))
                    except json.JSONDecodeError:
                        pass  # ask again
            continue
        if r.status_code not in (429, 500, 502, 503, 529):
            raise RuntimeError(f"{model}: {r.status_code} {r.text[:300]}")
        time.sleep(6 * (attempt + 1))
    raise RuntimeError(f"{model}: no usable answer after 6 tries")


def picture(path: Path) -> dict:
    data = path.read_bytes()
    mime = "image/png" if data[:4] == b"\x89PNG" else "image/jpeg"
    return {"type": "image", "source": {"type": "base64", "media_type": mime, "data": base64.b64encode(data).decode()}}


def load(lec: str, name: str):
    return json.loads((LEC / lec / name).read_text())


def catalog() -> dict:
    c = json.loads((LEC / "catalog.json").read_text())
    return {l["lec_id"]: l for l in (c if isinstance(c, list) else c["lectures"])}


def items(base: str, q: dict, **common) -> list[dict]:
    """The same question in three languages, as three items sharing one key."""
    return [{"qid": f"{base}-{lang}", "question": q[lang].strip(), "lec": None, "lang": lang, **common,
             "answer_phrase": q.get("answer_phrase", ""), "group": base, "made_at": MADE_AT, "checked_by": None}
            for lang in ("en", "hinglish", "hi") if q.get(lang)]


# ------------------------------------------------------------------------------- handwriting

def handwritten(frame: dict, course: dict) -> list[dict]:
    lec = frame["lec"]
    kfs = [k for k in load(lec, "keyframes.json") if k["kind"] not in ("talking-head", "title")]
    here = next(k for k in kfs if k["idx"] == frame["idx"])
    made = ask(WRITER, [picture(LEC / lec / here["file"]), {"type": "text", "text": (
        f"This is what was written at one moment of a lecture on {course['course_title']}.\n"
        f"Write 2 different questions whose answer can be read in this picture.\n{STYLE}\n"
        'Reply with only JSON: {"questions": [{"en": "...", "hinglish": "...", "hi": "...", '
        '"answer_phrase": "the written words or formula that answer it, copied"}]}')}])["questions"][:2]
    # The same writing stays in view over several keyframes; find all of them so none is marked wrong.
    at = kfs.index(here)
    near = kfs[max(0, at - 7): at + 8]
    content = []
    for k in near:
        content += [{"type": "text", "text": f"Picture {k['idx']}:"}, picture(LEC / lec / k["file"])]
    asked = "\n".join(f"Q{i}: {q['en']}  (answer: {q['answer_phrase']})" for i, q in enumerate(made))
    content.append({"type": "text", "text": (
        f"For each question, list every picture in which its answer can be read, even if partly crowded by other "
        f"writing. Leave out pictures where the answer is not written yet, is rubbed out, or is covered.\n{asked}\n"
        'Reply with only JSON: {"Q0": [picture numbers], "Q1": [picture numbers]}')})
    seen = ask(CHECKER, content)
    out = []
    for i, q in enumerate(made):
        idxs = sorted({int(x) for x in seen.get(f"Q{i}", [])} & {k["idx"] for k in near} | {frame["idx"]})
        truth = [[lec, a, b] for k in near if k["idx"] in idxs for a, b in k.get("visible") or [[k["t0"], k["t1"]]]]
        out += items(f"hw-{lec}-{frame['idx']}-{i}", q, kind="handwritten", truth=truth, truth_keyframes=idxs,
                     source_seen_by_checker=frame["idx"] in {int(x) for x in seen.get(f"Q{i}", [])},
                     made_by=f"{WRITER}; times by {CHECKER}", made_from="the frame's picture and its neighbours' pictures")
    return out


# --------------------------------------------------------------------------------- slides

def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def typed(lec: str, course: dict, n: int = 12) -> list[dict]:
    pages = [p for p in load(lec, "slide_truth.json")
             if p["shown"] and (p.get("match_score") or 0) >= 0.85 and len(words(p["text"])) >= 12]
    chosen = random.Random(f"{SEED}:{lec}").sample(pages, min(n, len(pages)))
    listing = "\n\n".join(f"PAGE {p['slide_page']}\n{p['text'][:1500]}" for p in chosen)
    made = ask(WRITER, (
        f"These are pages of the slides of one lecture on {course['course_title']}.\nWrite 1 question for each page, "
        f"answered by that page and not by the others.\n{STYLE}\nReply with only JSON: "
        '{"questions": [{"page": 0, "en": "...", "hinglish": "...", "hi": "...", '
        '"answer_phrase": "the words on the page that answer it, copied exactly"}]}\n\n' + listing), 9000)["questions"]
    out = []
    for q in made:
        page = next((p for p in pages if str(p["slide_page"]) == str(q.get("page"))), None)
        need = words(q.get("answer_phrase", ""))
        if not page or not need or len(need & words(page["text"])) < 0.7 * len(need):
            continue  # the quoted answer is not on the page: drop the question
        # Slides build up line by line, so the answer can stand on several pages of the PDF.
        holds = [p for p in pages if len(need & words(p["text"])) >= 0.9 * len(need) or p is page]
        out += items(f"tq-{lec}-{page['slide_page']}", q, kind="typed", truth=[[lec, a, b] for p in holds for a, b in p["shown"]],
                     made_by=WRITER, made_from="slide PDF text only")
    return out


# --------------------------------------------------------------------------- unanswerable

def unanswerable(lec: str, course: dict, n: int = 6) -> list[dict]:
    said = " ".join(s["text"] for s in load(lec, "speech.json"))
    shown = " ".join(p["text"] for p in load(lec, "slide_truth.json")) if (LEC / lec / "slide_truth.json").exists() else ""
    lecture = f"CAPTIONS\n{said[:45000]}\n\nSLIDES\n{shown[:20000]}"
    made = ask(WRITER, (
        f"Below is everything said in one lecture of the course {course['course_title']} ({course.get('lecture_title', '')}).\n"
        f"Write {n} questions a student of this course would really ask that this lecture does NOT answer: closely related "
        f"topics from the lectures before or after it, using vocabulary that does occur here where natural.\n{STYLE}\n"
        'Reply with only JSON: {"questions": [{"en": "...", "hinglish": "...", "hi": "..."}]}\n\n' + lecture))["questions"][:n]
    asked = "\n".join(f"Q{i}: {q['en']}" for i, q in enumerate(made))
    verdict = ask(CHECKER, (
        "For each question, is its answer given anywhere in this lecture, even briefly? Reply with only JSON: "
        '{"Q0": "answered" or "mentioned" or "absent", ...}. "mentioned" = the topic comes up but the question is not answered.\n'
        f"{asked}\n\n{lecture}"))
    out = []
    for i, q in enumerate(made):
        if verdict.get(f"Q{i}") in ("absent", "mentioned"):
            out += items(f"na-{lec}-{i}", q, kind="unanswerable", truth=[], stratum=f"near miss: {verdict[f'Q{i}']}",
                         about_lecture=lec, made_by=f"{WRITER}; absence checked by {CHECKER}",
                         made_from="captions and slide PDF text of the lecture")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", type=int)
    a = ap.parse_args()
    names = ("handwritten", "typed_questions", "unanswerable_hand")
    if a.show:
        for n in names:
            rows = json.loads((SETS / f"{n}.json").read_text())
            groups = sorted({r["group"] for r in rows})
            print(f"\n== {n}: {len(groups)} questions in 3 languages")
            for g in random.Random(1).sample(groups, min(a.show, len(groups))):
                g_rows = [r for r in rows if r["group"] == g]
                print(f"- {g}  spans {len(g_rows[0]['truth'])}  answer: {g_rows[0]['answer_phrase'][:90]}")
                for r in g_rows:
                    print(f"    {r['lang']:8s} {r['question']}")
        return
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set")
    cat = catalog()
    split = json.loads((ROOT / "eval" / "split.json").read_text())
    side = {l: s for s in ("dev", "heldout") for l in split[s]}
    frames = [f for f in json.loads(KEY.read_text())["frames"] if f["lines"]]
    slides = [l for l in cat if (LEC / l / "slide_truth.json").exists()]
    with ThreadPoolExecutor(12) as pool:
        hw = [pool.submit(handwritten, f, cat[f["lec"]]) for f in frames]
        ty = [pool.submit(typed, l, cat[l]) for l in slides]
        na = [pool.submit(unanswerable, l, cat[l]) for l in cat]
        for name, futures in zip(names, (hw, ty, na)):
            rows, failed = [], 0
            for f in futures:
                try:
                    rows += f.result()
                except Exception as e:  # noqa: BLE001  (say which failed; do not lose the rest)
                    failed += 1
                    print(f"  {name}: one source failed: {e!r}"[:300])
            for r in rows:
                r["split"] = side[r["truth"][0][0] if r["truth"] else r["about_lecture"]]
            (SETS / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
            by = {s: len({r["group"] for r in rows if r["split"] == s}) for s in ("dev", "heldout")}
            print(f"{name}: {len({r['group'] for r in rows})} questions x 3 languages {by}, sources failed: {failed}")
    print("tokens in/out:", spent)


if __name__ == "__main__":
    main()
