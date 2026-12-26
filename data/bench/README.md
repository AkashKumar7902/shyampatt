# Public benchmarks

Everything below was checked by opening the sources on **2026-12-25**. Nothing used here needed an
account, a form or gated access. Downloads live in `raw/` (git-ignored); the sampled ids are
committed next to this file.

| Benchmark | Used for | Scored? | Licence in one line |
|---|---|---|---|
| LectureVideoDB | reading lecture frames | yes, 300 frames | **none stated** |
| LectureVideoDB word spotting (section 4) | written word → frame it is on | yes, 551 queries, 800 frames | **none stated** |
| AccessMath | reading whiteboards | **no**: no text ground truth | no separate data licence |
| ViDoRe v3 pharmaceuticals | question → right slide | yes, 300 queries, 1,500 pages | CC BY 4.0 annotations, FDA public-domain pages |

## Commands

```bash
source .venv/bin/activate
uv pip install numpy pillow pytesseract pyarrow rank-bm25   # plus /usr/bin/tesseract
python scripts/prepare_bench.py all               # download, check SHA-256, sample, unpack
python scripts/run_tesseract_baseline.py all      # baseline, 4 processes
python scripts/run_bm25_baseline.py               # retrieval over Tesseract page text
python eval/score_reading.py PREDICTIONS.json     # {id: text}
python eval/score_retrieval.py RANKED.json        # {qid: [page_id, ...]}
```

For the GPU run, the loaders and `shyampatt/reader.py` fit together like this:

```python
from shyampatt import bench, reader
items = list(bench.iter_reading("lecturevideodb"))
answers = reader.ask_many([([r["image_path"]], reader.PROMPTS["ocr"]) for r in items])
preds = {r["id"]: a["text"] for r, a in zip(items, answers)}   # save, then score_reading.py
```

Use the `ocr` prompt, not `board`: the key includes watermarks and logos ("IIT Madras"), which
`board` tells the reader to leave out.

---

## 1. LectureVideoDB (CVIT, IIIT Hyderabad)

**Cite:** K. Dutta, M. Mathew, P. Krishnan, C. V. Jawahar, "Localizing and Recognizing Text in
Lecture Videos", ICFHR 2018.

**Sources**
- Project page: <https://cvit.iiit.ac.in/research/projects/cvit-projects/lecturevideodb>. The host
  did not resolve on 2026-12-25 (NXDOMAIN, also from 8.8.8.8), so it was read from the Internet
  Archive capture `20260815074249`; the paper came from capture `20260617063241`.
- The page's download link, `http://cdn.iiit.ac.in/cdn/preon.iiit.ac.in/~kartik/IIIT-CVid.zip`,
  answered **HTTP 404**.
- **Downloaded instead from a third-party mirror**, not run by the authors:
  <https://huggingface.co/datasets/staghado/IIIT-CVid>, commit `8159222f11460bff70bec7990ade19c468755fe4`,
  `IIIT-CVid.zip`, 2,427,254,987 bytes, SHA-256 `b5b562580e250ee3336462b7699bc79d0d1149d3b8cc82f1b221a0d0ce4fb489`.
  It has the official file name, and its per-split word counts (82,263 / 15,379 / 40,103) equal the
  paper's Table II. That is good evidence, not proof, that it is the authors' file.

**Licence.** No licence or terms of use appear on the project page, in the paper, or in the
archive's `Readme.txt`. The only condition the page words is: *"If you use this work or dataset,
please cite"*. No licence means no stated permission: use it to measure, cite it, do not
redistribute frames (including on the site or in the write-up) without asking the authors. The
paper says the frames come from MIT OCW, Khan Academy and NPTEL courses; their terms were not
checked.

**Contents.** 5,474 frames (paper; the archive holds 5,475), 137,745 words, 24 courses. Split by
course: train 3,170 (archive: 3,171), val 549, test 1,755. Four media: slides, whiteboard, paper,
blackboard. One Pascal VOC XML per frame: word strings and boxes. Equations and symbols are not
annotated. No reading order or page transcription, so no character error rate.

**What we use.** Zip kept in `raw/lecturevideodb/download/`; all XML and frame lists unpacked, but
images only for the sampled frames.

**Sampling rule** (seed 20261225)
- `lecturevideodb_sample_ids.json`: 300 of the 1,755 test frames, stratified by medium in proportion
  to the split (slides 63, whiteboard 42, paper 90, blackboard 105); within a medium,
  `random.Random("20261225-<medium>").sample` of the sorted list.
- `lecturevideodb_dev_sample_ids.json`: 100 of the 549 validation frames,
  `random.Random(20261225).sample`. Used only to choose baseline settings. The validation split
  has no whiteboard words (paper, Table III), so the choice never saw a whiteboard.

**Caveats**
- **The key is badly wrong on boards.** Besides typos (`excharge` for "Exchange"), many labels are
  a different, real word: a box holding "CACHE" is labelled `griddlecake`, "valence" `volubly`,
  "Electrical" `eltanin`. In a uniform draw of 30 labelled words per medium from these 300 frames,
  wrong labels were: slides 0, paper 5, blackboard 5, whiteboard 14 (section 4, "The labels"). So
  the board and whiteboard recall below is measured against a partly wrong key, a perfect reader
  would score far below 1 there, and a better reader's gain is understated.
- Keys are almost all lower-case (43 of the 9,590 words in the two samples have a capital);
  watermarks and logos are annotated.
- Many frames are very small (320×256).
- The test split is only 7 courses, so read the by-course interval as well as the per-image one.
- **"By medium" is really "by course".** In the test split every slide frame comes from one course
  (20) and every whiteboard frame from one course (24); paper is courses 14 and 18; blackboard is
  3, 7 and 10. A slides-versus-blackboard gap mixes medium, lecturer, hand and video resolution.
- These are public frames; a model may have seen them in training. Not checked.

## 2. AccessMath / LectureMath (Davila, Zanibbi and others)

**Cite:** K. Davila, R. Zanibbi, "Whiteboard Video Summarization via Spatio-Temporal Conflict
Minimization", ICDAR 2017. LectureMath: K. Davila, F. Xu, S. Setlur, V. Govindaraju,
"FCN-LectureNet", IEEE Access 9, 2021.

**Sources**
- <https://www.cs.rit.edu/~dprl/software.html> (data, code and video links)
- Data: <https://www.cs.rit.edu/~rlaz/files/tangent-v/AccessMath_ICDAR_2017_data.zip> (236,610,823
  bytes, downloaded). Videos: <https://www.cs.rit.edu/~accessmath/am_videos/> (not downloaded).
- <https://github.com/kdavila/lecturemath>: LectureMath v1.1 annotations on Dropbox (446 MB, not
  downloaded: its README lists keyframes, binary images and boxes, no transcriptions).

**Licence, as found**
- Lab page: *"We use licenses that do not restrict non-commercial use wherever possible."*
- The data zip contains `gpl-3.0.txt`; the code's readme says *"The code is distributed under GNU
  Public License."*
- LectureMath repository `LICENSE`: MIT, *"Copyright (c) 2021 Kenny Davila and Fei Xu"* (worded for
  "software").
- No licence written specifically for the video frames was found.

**Contents.** 12 linear-algebra lectures; XML annotations (segments, content boxes, connected
components); 130 annotated 1920×1080 keyframes. LaTeX strings exist for 9 formula entries of
lecture 01 only.

**What we use.** All 130 keyframes (`accessmath_sample_ids.json`; fewer than 300 exist, so nothing
is sampled). **They cannot be scored**: there is no text to compare with. Tesseract's output is
kept for side-by-side reading only.

## 3. ViDoRe v3, pharmaceuticals: the retrieval benchmark

**Cite:** A. Loison, Q. Macé, A. Edy, V. Xing, T. Balough, G. Moreira, B. Liu, M. Faysse,
C. Hudelot, G. Viaud, "ViDoRe V3: A Comprehensive Evaluation of Retrieval Augmented Generation in
Complex Real-World Scenarios", arXiv:2601.08620.

**Source.** <https://huggingface.co/datasets/vidore/vidore_v3_pharmaceuticals>, commit
`3abd4aa8a9445fb5538a78a19ba50bd57bd22b5c`, not gated.

**Licence, from the dataset card:** *"All annotations, query-document relevance judgments (qrels),
and related metadata generated for this corpus are distributed under the Creative Commons
Attribution 4.0 International License (CC BY 4.0)."* and *"The licensing status of the original
source documents (the corpus) and any parsed text (`markdown` column in the corpus) are inherited
from their respective publishers."*

**Licence of every one of the 52 documents (`documents_metadata`):** *"Unless otherwise noted, the
contents of the FDA website (www.fda.gov) — both text and graphics — are not copyrighted. They are
in the public domain and may be republished, reprinted and otherwise used freely by anyone without
the need to obtain permission from FDA. Credit to the U.S. Food and Drug Administration as the
source is appreciated but not required."*

**Why this one.** Slide decks (50 decks and 2 books), English, with tables and charts; several
relevant pages per question, marked and graded by people, with reference answers; a licence that
allows a hackathon to use and show it.

**What we downloaded.** Queries, qrels, metadata, and both corpus files (751 MB, deleted after the
sampled page images were copied out unchanged; `--keep-parquet` keeps them). The dataset's own page
text for the 1,500 pages is in `raw/vidore_v3_pharma/subset/markdown.json`.

**Sampling rule** (seed 20261225, `vidore_v3_pharma_sample_ids.json`)
- 300 of the 364 English queries: `random.Random("20261225-pharma-queries").sample` of the sorted ids.
- 1,500 of the 2,313 pages: all 865 pages relevant to a sampled query, plus 635 drawn with
  `random.Random("20261225-pharma-pages").sample` from the rest.

**Caveats**
- A smaller corpus is easier. **Do not put these numbers beside the public leaderboard.**
- On average 4.8 pages are relevant per query, so a perfect ranking scores recall@1 = 0.466,
  recall@5 = 0.851, recall@10 = 0.967 on this subset.
- Half of the English queries were written by people, half generated and then checked (182 each,
  of 364).
- Pages are sharp 2000-px renderings, not video frames: this tests retrieval over read text, not
  reading under video conditions. Regulatory slides have few formulas.

## 4. LectureVideoDB word spotting: "find the frame where this was written"

A retrieval benchmark made from section 1's **human annotations by code**. No model and no OCR
output is read when making it. It asks whether a reader's text lets a search land on the right frame.

```bash
source .venv/bin/activate
python scripts/prepare_bench.py lecturevideodb                  # once, if not already done
python scripts/make_lvdb_retrieval.py                           # corpus, queries, unpacks 500 more frames
nice -n 10 python scripts/run_lvdb_retrieval_tesseract.py --workers 3
python eval/score_lvdb_retrieval.py                             # every cached reader, and the oracle
python eval/score_lvdb_retrieval.py A.json B.json               # two readers, paired (B minus A)
PATRAM_URL=... python scripts/run_patram_bench.py --prompt ocr --prompt markdown   # GPU server
python scripts/audit_lvdb_labels.py                             # label contact sheets to check by eye
```

`eval/run.py` can print it with `for t in score_lvdb_retrieval.tables(): table(**t)`.

### Corpus (`lvdb_retrieval_corpus_ids.json`)

800 test-split frames, 200 per medium: the 300 frames of the reading sample, plus
`random.Random("20261225-corpus-<medium>").sample` of the other test frames of that medium.

| Medium | frames (of them in the reading sample) | videos | by course |
|---|---|---|---|
| slides | 200 (63) | 79 | 20: 200 |
| whiteboard | 200 (42) | 32 | 24: 200 |
| paper | 200 (90) | 58 | 14: 105, 18: 95 |
| blackboard | 200 (105) | 78 | 3: 52, 7: 79, 10: 69 |

The media are balanced; **the courses are not, and cannot be**: one course each for slides and
whiteboard. There is no dev corpus: nothing was tuned on this benchmark (the Tesseract settings were
frozen earlier on validation frames, and BM25 has textbook constants).

### Queries (`lvdb_retrieval_queries.json`)

Words are normalised as in `eval/score_reading.py`. A word may be a query when all of these hold:

1. five or more letters, alphabetic;
2. listed in `/usr/share/dict/words` (American English, `wamerican`; its SHA-256 is in the file);
3. annotated on at most 5% of the corpus frames (drops stop words and the watermarks and footers
   "madras", "washington", "university", and also common course words such as "network");
4. **annotated on at least 2 frames of the source frame's video** (counted over all 1,755 test
   annotations). Added because of the labels, below;
5. on whiteboard source frames, not lying wholly in the top 7% of the frame: the writing
   application's menu ("Insert", "Actions", "Journal").

*Single-word queries* are such words. *Two-word queries* are two such words in neighbouring boxes of
one frame: boxes are grouped into lines by vertical centre; neighbours are side by side on a line
(gap at most 3 box heights), or the last word of a line and the first of the next (gap at most 1.5).

A frame is **relevant** when its annotation holds all the query's words, anywhere on the frame,
whatever its medium. Per medium and type, 75 queries are drawn (seeded) uniformly from the distinct
query texts, then one source frame for each; no text is used twice. Where fewer exist, all are taken.

| Medium of the source frame | single | pair | total | `own_medium_only` |
|---|---|---|---|---|
| slides | 75 | 75 | 150 | 121 |
| whiteboard | 75 | 59 | 134 | 101 |
| paper | 75 | 75 | 150 | 113 |
| blackboard | 75 | 42 | 117 | 64 |

551 queries from 167 videos; 3.8 relevant frames on average (167 have one, 37 more than ten, at most 39).

**`own_medium_only`** is true when every relevant frame is in the source frame's medium. **Use these
rows ("blackboard only") to judge how well one medium is read.** A "blackboard" query whose word is
also on a slide is answered by reading the slide: Tesseract's blackboard hit@5 is 0.402 over all
blackboard queries and 0.047 over the 64 that only a blackboard frame answers.

### The labels

Rule 4 exists because of this. Wrong labels among 30 seeded draws per cell
(`scripts/audit_lvdb_labels.py` makes the same sheets). **Judged by Claude looking at the crops, not
by a person**; the judging changed no label and removed no query.

| Drawn from | slides | whiteboard | paper | blackboard |
|---|---|---|---|---|
| any labelled word, the 300 reading frames | 0 | **14** | 5 | 5 |
| dictionary word of 5+ letters on 1 frame of its video | 1 | **17** | 1 | 8 |
| the same, on 2 or more frames | 1 | 0 | 0 | 0 |
| words of the committed queries | 0 | 0 | 0 | 2 |

The wrong words look like what automatic correction against a word list would make of hard
handwriting. The cause is unknown, and so is whether the authors' file or only this third-party
mirror has it. The crop labels in the same zip carry the same words. **So "a key no model wrote"
cannot be claimed for this dataset without that qualification.**

### Scoring

BM25 (k1 1.2, b 0.75) over each reader's text of all 800 frames, tokenised by
`shyampatt/textnorm.py`; no stemming. Only frames holding at least one query word are returned.
hit@1, hit@5, recall@10, MRR@10; 95% bootstrap over queries, over source videos and over courses.
"oracle" indexes the annotation itself. A frame a reader never answered is listed and excluded (for
both readers in a paired comparison); an empty answer is an answer.

### What this benchmark does not show

- **It is word spotting.** No questions, no paraphrase, no meaning: a query is a word that was
  written. It says nothing about finding an answer, a concept, a formula, a diagram or speech.
- **It leans to the easier words.** Rule 4 keeps words that stay on screen and that annotators got
  right twice; words written once, and the hardest handwriting, are mostly left out. Words under
  five letters, abbreviations, technical terms absent from the dictionary ("routers", "checksum")
  and all symbols are never asked for.
- **The key is incomplete and partly wrong.** A frame whose copy of the word is mislabelled or
  unlabelled counts as not relevant, so a reader that reads it correctly is marked wrong for
  returning it. A few queries (about 2 in 100 in the audit) ask for a word that is not there.
- **Exact words only.** "carrier" does not find "carriers", and one wrong letter is a miss.
- **Consecutive frames of one video share words**, so several frames are relevant, frames are not
  independent, and nothing tests telling near-duplicate frames apart. Read the by-video interval.
- **Medium is confounded with course**, lecturer, hand, subject and resolution; with one whiteboard
  course and one slides course, those rows say nothing about other courses.
- The frames are public and a model may have trained on them. Not checked.

### Tesseract baseline (5.3.4, settings of section 1, run 2026-12-26)

95% ranges resample source videos. Every number: `python eval/score_lvdb_retrieval.py`.

| Queries | N | hit@1 | hit@5 | recall@10 | MRR@10 |
|---|---|---|---|---|---|
| all | 551 | 0.579 [0.520, 0.642] | 0.633 [0.575, 0.696] | 0.458 [0.397, 0.523] | 0.603 [0.546, 0.665] |
| slides | 150 | 0.967 [0.940, 0.992] | 0.993 [0.979, 1.000] | 0.906 [0.876, 0.933] | 0.978 [0.959, 0.995] |
| whiteboard | 134 | 0.500 [0.402, 0.618] | 0.612 [0.503, 0.737] | 0.367 [0.256, 0.494] | 0.545 [0.445, 0.662] |
| paper | 150 | 0.420 [0.324, 0.515] | 0.473 [0.372, 0.573] | 0.309 [0.234, 0.386] | 0.446 [0.350, 0.540] |
| blackboard | 117 | 0.376 [0.295, 0.476] | 0.402 [0.327, 0.495] | 0.180 [0.140, 0.229] | 0.390 [0.313, 0.486] |
| slides only | 121 | 0.967 [0.936, 0.992] | 0.992 [0.975, 1.000] | 0.976 [0.954, 0.996] | 0.977 [0.954, 0.995] |
| whiteboard only | 101 | 0.366 [0.257, 0.494] | 0.505 [0.380, 0.641] | 0.365 [0.236, 0.512] | 0.421 [0.311, 0.546] |
| paper only | 113 | 0.292 [0.190, 0.400] | 0.354 [0.241, 0.470] | 0.266 [0.177, 0.361] | 0.322 [0.219, 0.432] |
| blackboard only | 64 | 0.031 [0.000, 0.079] | 0.047 [0.000, 0.109] | 0.027 [0.000, 0.071] | 0.039 [0.000, 0.092] |
| **oracle, all** | 551 | 0.991 [0.983, 0.998] | 1.000 | 0.976 [0.967, 0.983] | 0.995 [0.989, 0.999] |

Patram: not run (needs a GPU).

## Baseline results (Tesseract 5.3.4, run 2026-12-25/26)

**LectureVideoDB reading**, 300 test frames, 6,834 key tokens, mean per frame:

| Settings | Word recall (95%) | by course | Word precision (95%) |
|---|---|---|---|
| chosen: enlarge to 1600 px, invert dark, `--psm 11` | 0.307 [0.272, 0.344] | [0.113, 0.547] | 0.274 [0.237, 0.311] |
| plain default | 0.292 [0.255, 0.329] | [0.093, 0.534] | 0.279 [0.241, 0.317] |

Chosen settings by medium (recall): slides 0.847 (N=63), whiteboard 0.299 (N=42), paper 0.196
(N=90), blackboard 0.082 (N=105). On the 100 validation frames the four settings tried scored
0.456 to 0.490, so the choice among them matters little.

**ViDoRe v3 pharmaceuticals retrieval**, 300 queries over 1,500 pages, BM25:

| Page text from | recall@1 | recall@5 | recall@10 | hit@10 | MRR@10 | nDCG@5 |
|---|---|---|---|---|---|---|
| Tesseract | 0.255 | 0.444 | 0.550 | 0.820 | 0.618 | 0.489 |
| dataset's `markdown` (reference reader) | 0.264 | 0.473 | 0.566 | 0.827 | 0.639 | 0.518 |
| best possible | 0.466 | 0.851 | 0.967 | 1 | 1 | 1 |

Paired over the same queries, `markdown` minus Tesseract: nDCG@5 +0.028 [+0.013, +0.045],
recall@10 +0.016 [-0.001, +0.035]. **On these sharp born-digital slides a better reader has little
room to help retrieval**; evidence about reading boards has to come from LectureVideoDB.

## Looked at, not downloaded

| Dataset | What it measures, size | Licence; gated? | 100–300 item subset? |
|---|---|---|---|
| ViDoRe v3 computer science | retrieval + answers; 2 textbooks, 1,360 pages, 215 English queries | CC BY 4.0; books CC BY 4.0; open | whole set fits; the fallback choice |
| REAL-MM-RAG TechSlides (IBM) | retrieval; 1,963 slides, 1,354 synthetic queries, one page each | CDLA-Permissive-2.0; open | yes |
| ViDoRe v2 biomedical lectures | retrieval; 1,016 MIT lecture slides, 160 English queries | CC BY-NC-SA 4.0; open | whole set fits |
| MMLongBench-Doc | questions within one long PDF; 135 files, 1,091 questions | *"intended and licensed for research use only"*, CC BY-NC 4.0; open | yes |
| SlideVQA (NTT) | pick slides in a 20-slide deck and answer; 2,619 decks, 14,484 QA | NTT "software license agreement for evaluation" (limited to evaluating the paper's methods); Hugging Face copy gated | skipped |
| LPM (lecture presentations) | figure ↔ speech retrieval; 9,000+ slides, 180+ h | CC BY-NC-SA 4.0; Google Drive | not question → page |
| M3AV | ASR, slide and script generation; 1,113 videos, ~373 h | CC BY-NC-SA 4.0; open (2 GB without audio) | not question → page |
| EduVidQA (IIT Kharagpur, NPTEL among sources) | long answers to student questions on lectures; 5,252 QA, 296 CS videos | repository MIT; videos via YouTube | answers, not page retrieval; needs videos |
