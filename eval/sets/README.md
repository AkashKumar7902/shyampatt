# Question sets

Every `*.json` here is a list of items. `eval/run.py` reads all of them, except files starting with `_`.
A set is written before the run it scores, and is not changed afterwards; a wrong key is listed in
the write-up rather than quietly fixed.

| Field | Meaning |
|---|---|
| `qid` | unique across all files |
| `question` | what a student would type |
| `lec` | search only this lecture, or `null` for the whole collection |
| `lang` | `en`, `hi` (Devanagari) or `hinglish` (Hindi in Latin letters) |
| `kind` | `typed` (answer is on a printed slide), `handwritten` (paper or board), `unanswerable` |
| `truth` | `[[lec, t0, t1], ...]`, every span (seconds) in which the answer is visible; `[]` if unanswerable |
| `answer_phrase` | the words on the board that answer it; for people checking, not used in scoring |
| `made_by` | `code`, a person's name, or a model's name and version |
| `made_from` | what the author looked at. **Never a reader's output** (Patram or Tesseract): that would test a reader against itself |
| `made_at` | date |
| `split` | optional; otherwise taken from the lecture in `lec` / `truth` |
| `exclude` | optional list of lectures left out of the search for this question |
| `stratum` | optional label; results are also printed per stratum |
| `said_share` | typed_auto only: share of the question's words also spoken within 30 s of the slide |

## Sets

| File | Made by | Made from | State |
|---|---|---|---|
| `typed_auto.json` | code (`eval/make_sets.py`, fixed seed) | text layer of the slide PDFs | written by the script |
| `unanswerable_auto.json` | code (same script) | slide pages never shown; questions whose lecture is left out | written by the script |
| `typed_questions.json` | a closed model (Claude) | slide PDF text only | 144; no person has checked them |
| `handwritten.json` | a closed model (Claude) | the frames, seen by eye | 264; no person has checked them |
| `unanswerable_hand.json` | a closed model (Claude), absence checked by another | the subject, checked against the lectures | 216; no person has checked them |

Each question in the last three sets exists in English, Hindi and Hinglish (with the same `truth`), where that applies.

`typed_auto` questions are lines copied from slides, so they flatter word search and the board side.
They answer "is what was shown findable at all?", not "does it understand a student's question?";
that is what the other sets are for.

Which slide was on screen when comes from `scripts/align_slides.py` (picture matching). Matches scoring
under 0.85 are not used as keys (`MIN_MATCH` in `eval/make_sets.py` says why). Run `make_sets.py` again
only before the freeze, and only after every lecture of a course is aligned.

## Dev and held-out

`eval/split.json` marks each lecture `dev` or `heldout`. Weights, thresholds
and prompts may look at dev only (`eval/tune.py` refuses anything else). `eval/run.py` scores dev by
default until the git tag `frozen-v1` exists, and held-out after it.
