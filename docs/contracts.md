# Shyampatt: working contracts

Working name: **Shyampatt** (श्यामपट्ट, "blackboard"). One line: *search what was written on the
board, not only what was said.* Entry for the Patram Innovision Hackathon, Track 2 (Read, then
retrieve). Closes 28 Dec 2026, 23:59 IST.

This file is the agreement between the parts, so that people and helpers building different parts
meet in the middle. If you need to break a contract, change this file in the same commit.

## The user, as two moments

1. A third-year student at a state engineering college, the night before an exam, on a phone with
   a 1.5 GB/day data plan. They remember the professor wrote a derivation somewhere in a 40-hour
   course. They have about twenty seconds of patience. They must leave knowing which lecture and
   which minute, and be able to read the board without loading the video.
2. A Hindi-medium student types the question in Hindi or Hinglish about an English lecture.

## What the model does and what code does

| Step | Who | Notes |
|---|---|---|
| Choose which frames to read (keyframes) | code | `shyampatt/keyframes.py` |
| Read a keyframe into text | **Patram 1.5** | `shyampatt/reader.py`, cached by image+prompt hash |
| Split readings into blocks, drop repeats, attach times | code | `shyampatt/notes.py` |
| Rank moments for a question | code + an open embedding model | `shyampatt/search.py` |
| Decide "not found" | code (a frozen score rule) and Patram's own abstention at the answer step | |
| Write a short answer from the top frames | **Patram 1.5** (multi-image question) | optional step; never needed to see results |
| Times, citations, highlights, counts | code | a fact the model does not produce is one it cannot get wrong |

No closed model is in the pipeline. Claude was used at build time only (drafting test questions
from the slide PDFs' own text; never from Patram's output), and that is disclosed in the write-up.

## Files on disk

```
data/lectures/catalog.json                 list of lectures (see fields below)
data/lectures/<lec>/video.mp4              git-ignored
data/lectures/<lec>/speech.json            [{t0,t1,text}]  ~20-30 s passages from captions
data/lectures/<lec>/keyframes.json         [{idx,t,t0,t1,file,kind,new_ink_fraction}]
data/lectures/<lec>/keyframes/<idx>_<t>.jpg
data/lectures/<lec>/slides.pdf             only for style "slides"
data/lectures/<lec>/slide_truth.json       [{slide_page,text,shown:[[t0,t1]],keyframe_idx:[..],match_score}]
cache/patram/<aa>/<sha>.json               every Patram answer, committed
cache/tesseract/<lec>.json                 {image sha256: text} baseline reader, committed
cache/frame_sha256.json                    {lec: {keyframe file: sha256}}; scripts/frame_hashes.py
eval/bench/*.json                          public benchmarks as counts; scripts/bench_counts.py
eval/transcripts/<lec>.json                NPTEL transcript passages; python -m shyampatt.transcript
index/moments.jsonl                        one line per moment (see below)
index/embeddings.<model>.npy               row i = moment i
eval/sets/*.json                           frozen question sets with keys
eval/results/*.json                        what eval/run.py wrote last time
web/                                       static site (reads web/data/*.json) 
```

`catalog.json` item: `lec_id, course_id, course, title, professor, institute, youtube_id, url,
duration_s, style ("slides"|"paper"|"board"), licence`. Which lecture is dev or held out is
`eval/split.json`, not the catalog.

A **moment** (one line of `index/moments.jsonl`):

```json
{"id": "<lec>:<idx>:<block>", "lec": "<lec>", "kf": 12, "t0": 1893.0, "t1": 1961.0,
 "source": "board" | "speech", "reader": "patram-1.5" | "tesseract" | "captions",
 "prompt": "board", "kind": "heading|text|formula|table|list",
 "md": "…Markdown with LaTeX as the reader wrote it…", "plain": "…lower-cased search text…"}
```

`reader` is carried all the way to the screen. The interface names the reader of every piece of
text it shows; nothing read by Tesseract or taken from captions is ever labelled as Patram.

## Search API (served by `shyampatt/server.py`)

`GET /api/search?q=<text>&k=10&lec=<optional>` →

```json
{"q": "...", "status": "found" | "not_found", "took_ms": 41,
 "results": [{"moment": {...moment...}, "score": 0.71, "lex": 0.4, "dense": 0.8,
              "hits": ["bayes","theorem"], "frame": "/frames/<lec>/<file>.webp",
              "lecture": {...catalog item...}}],
 "spoken": [ ...same shape, source "speech", at most 3... ],
 "threshold": 0.31}
```

`status` is `not_found` when the best board score is below the frozen threshold; `spoken` may still
carry what was said aloud. `POST /api/ask {q, moment_ids[<=4]}` → `{status: "answered" |
"not_found" | "reader_asleep" | "failed", answer, cites: [moment ids], seconds}`; `reader_asleep`
means the GPU server is not up, and the screen says so. `POST /api/read` (multipart image) →
`{md, reader, seconds}` for a visitor's own picture.

## Web data (static, so the page works with no server)

Written by `scripts/export_web.py`. The real site holds the development lectures only until
`frozen.FROZEN`, then all of them (`--lectures dev|all` overrides). Its readings come straight from
the stored Patram answers (`strict` prompt, `prepared` picture) plus captions, not from `index/moments.jsonl`.

`web/data/checked.json`: every held-out test question that counts in the headline (334 on 26 December 2026)
with what the product answered, right or wrong. The same steps as `eval/second.py`, replayed from
`cache/`; a missing answer stops the export. `data/examples.json` is `{queries: [4], placeholders}` and its
queries must be among these questions.

```json
{"checker": "Qwen2.5-VL-7B-Instruct", "cut": 0.465, "key_checked_by_a_person": 0,
 "questions": [{"question": "...", "lang": "en|hi|hinglish", "status": "found" | "not_found",
                "answerable": true, "right": false, "answer": {"lec": "...", "kf": 4, "t": 750},
                "results": [{"lec": "...", "kf": 11, "t": 446, "line": "copied line" | null, "p": 0.914}],
                "looked": [{"lec": "...", "kf": 11, "t": 446}], "without": ["lec left out of this search"]}]}
```

A board is a result when `p > cut`; best `p` first. `right` judges the first board. `answer` stands only on an
answerable question that went wrong. The counts on the page are counted in the browser, and
`tests/test_web.py` holds them against `eval/results/heldout.json`.
**Only a question in this file may be shown as "checked" or "not found".** Everything else on the static
site is "search matches, not checked", also when a server answered `not_found` from its score.

In `corpus.json`, `licence` is what the NPTEL site states ("CC BY-NC-SA") and `youtube_licence` is the
video's own licence field; either is empty when the catalog does not record it.

`web/data/gate.json`: `{rule, rule_chosen, splits, readers: {patram, qwen}, questions: [{id, branch, year, section,
number, topic, split, t, state: "match"|"differ"|"review", patram, qwen, official: [[lo, hi]], front, size}]}`,
with one picture each in `web/gate/<id>.webp`: the frame that was accepted, or the last one when none was.
`GATE_SPLITS` in `scripts/export_web.py` says which videos are shown; `heldout` is refused until
`frozen.GATE_RULE` is set. `front` means the number matched without its power of ten. No question text.

`web/data/corpus.json`: `{lectures: [catalog item + {n_states, strip: "strips/<lec>.webp",
strip_cell: [w,h], states: [{kf, t0, t1, t, kind}]}], stats: {...}}`.
`web/data/moments.json`: the moments, `plain` included, so the browser can do word search
by itself and light the wall up while the visitor types. Dense (cross-language) results arrive
from `/api/search` and are merged in when they come.

## Evaluation (one command: `python eval/run.py`)

Replays committed caches and prints every table in the write-up; `--live` re-reads with a GPU.
Every rate is printed as N of M with a 95% range. Keys are written before the run they score.
Dev lectures are used to build; held-out lectures are read once, after the tag `frozen-v1`.
