# Written before the first reading

26 December 2026, 00:55 IST. At this commit Patram 1.5 has not read one lecture frame for this
project. This file fixes what will be reported and what each possible first result would change,
so that the story cannot be fitted to the numbers afterwards.

## Development and held-out lectures

| Style | Development (built and tuned on) | Held out (scored once, after the freeze) |
|---|---|---|
| Typed slides | ee-basic-electronics, cs-software-engg | aero-jet-propulsion, civil-watershed |
| Handwriting on paper | mech-convective-heat, math-galois | cs-graph-algorithms, phys-group-theory |
| Chalk or marker board | phys-linear-response, civil-mechanics-solids | math-linear-algebra, cs-theory-of-computation |

Rule: a lecture whose frames or text anyone looked at while building is development. The four board
lectures, which nobody had looked at, were split by sorting on sha256("shyampatt-split-v1:" + id)
and taking the first two as development.

Held-out lectures are blind for prompts, thresholds, fusion constants and the choice of image
preparation. They are not blind for the keyframe picker, which ran on every lecture.
The freeze is recorded in `shyampatt/frozen.py` in the commit that makes it.

## The first look, and what it changes

The first GPU session reads about 45 frames from development lectures only, plus 24 tuning frames of
LectureVideoDB (never its test frames), with Patram and with Qwen2.5-VL-7B, a same-size open model.

| If the first look shows | Then |
|---|---|
| Patram reads level handwriting and chalk boards well enough that a person can match most lines | The handwriting tables are the headline. Typed slides are reported as the control, where older OCR is already enough. |
| Patram reads the slanted 600 x 480 paper only after levelling and enlarging | Levelling becomes a step of the pipeline, and "as recorded" against "levelled and enlarged" is reported as a finding about the model. |
| Patram cannot read the handwriting either way | The headline becomes where Patram can and cannot read lecture frames. The product searches slides and speech and says so. |
| Qwen reads the same frames as well or better | The first table says so. The claim is then about the system and about whatever measured Patram behaviour differs, not about Patram alone being able to read boards. |

## Reported whatever the outcome

1. LectureVideoDB test sample, word recall by medium: Patram, Qwen2.5-VL-7B, Tesseract. Human word annotations are the key.
2. The trained prompt ("Parse this document to Markdown.") against the board prompt, on the same frames.
3. As recorded against levelled and enlarged, on the low-resolution lectures.
4. Search over boards against search over speech (automatic captions, and NPTEL's own transcript where one exists), on questions whose answer key no reader wrote.
5. The share of answers cut off at the token limit, by style.
6. The worst number found, in the README.

## Amendment, 26 December 2026, 00:50 IST

Made while the first GPU session was running and before any of its answers had been opened.

LectureVideoDB (as obtained from a third-party copy) has wrong labels on its handwritten frames. In
30 random labelled words per medium, checked against the picture, the label was wrong for 14
whiteboard, 5 blackboard, 5 paper and 0 slide words: the handwritten word "different" is labelled
"ailment", and "carrier" is labelled "savvier". The whiteboard crops were checked twice, both times
by an AI helper and not by a person.

So:

1. LectureVideoDB is reported with this error count beside it, for every reader alike. Its whiteboard
   row carries no claim. It is not described as a clean human key.
2. The main evidence on handwriting has to be a key made from our own lecture frames, written without
   seeing any reader output, with who or what wrote it stated.
3. Tesseract already finds whiteboard-only words in its top five for 51 of 101 queries there, so
   "ordinary OCR cannot search handwriting" will not be claimed as a general statement.

## Amendment, 26 December 2026, 01:30 IST

Made after the first look (development and tuning frames only) and before any full lecture was read.

1. Lecture 8 of cs-software-engg was dropped because its published slide deck does not match the
   video; the id now means lecture 7. Both were development lectures.
2. The first look met the first two rows of the table above: level handwriting and chalk boards are
   read well, and slanted low-resolution paper only after levelling and enlarging. It also met the
   fourth: Qwen2.5-VL-7B read some frames as well or better, so every reading table carries it.
3. The handwriting key (`eval/keys/hand_key.json`, 47 frames from 8 lectures) was drafted from the
   pictures by two closed models working separately, and is committed before the lectures are read.
   No person has checked it yet; tables print how many frames a person has checked.
4. A third prompt, "strict", is added to the comparison on development lectures.

## Amendment, 26 December 2026, 03:20 IST: a second answer key that no model wrote

Made before Patram or any other reader was run on these videos, and before the development lecture
readings were opened.

NPTEL publishes solution videos for past GATE exam questions (5,911 listed on gate.nptel.ac.in). The
GATE organisers publish the official answer to every question. For numeric-answer questions this gives
a test of handwriting reading whose key nobody here wrote: does the final number read from the
tutor's handwriting fall inside the official range?

Go/no-go, decided beforehand as "14 or more of 20: build it". Of 20 videos drawn at random (seed 26)
from the numeric-answer questions of 2021 to 2025 that matched a key by title, 14 showed a
handwritten final answer on a frame that does not also print it. An AI helper judged this by looking
at closing frames; `data/gate/pick20.json` lists the 20. The same look showed that some titles number
the questions differently from the official paper, so a match by number alone is not accepted.

Fixed now:

1. A video is matched to a question only when the question's own text confirms it.
2. Videos are split by sha256 of the video id: one third development, two thirds held out.
3. Reported on held-out videos: accepted and inside the official range; accepted and outside it
   (silent errors); sent to review. For Patram, Qwen2.5-VL-7B and Tesseract on the same frames.
4. An answer outside the range is looked at by eye before it is called a reading error: the tutor may
   have written a different number from the key. Such videos are counted separately, not removed.
5. Frames that print the answer in type are reported in their own row.

### GATE videos: how an answer is accepted (05:54 IST, before any model had read these frames)

`eval/score_gate.py` holds the code. Each video has up to six candidate frames. Each model is asked,
frame by frame, for the final answer written by hand. Four rules are compared on the development
videos only: take the last number (`last`); also ask that another frame gives the same number
(`twice`); that the number stands in the same model's full reading of that frame (`backed`); or that
the other model ends on the same number (`two`).

The rule kept is the one that accepts the most videos among those whose accepted answers are outside
the official range at most 5 % of the time; if none is that good, the one with the lowest share
outside. Prompts, the choice of frames and the number parsing may be repaired on development videos.
After `GATE_RULE` is set in `shyampatt/frozen.py`, the held-out videos are read and scored once.

## The freeze, 26 December 2026: lecture search

The commit tagged `frozen-v1` sets `FROZEN = True`. No held-out lecture had been read by any model
reader before it, and no held-out question had been searched with a model's reading. Fixed from here on, in
`shyampatt/frozen.py`: how the boards are read (`READING`), the ranking constants, the checker, its
wording, five boards per question, and one cut-off per search.

What was learned on the development lectures, and so is a prediction for the held-out ones:

1. The second look was added because no search score could say "not found" (area under the curve 0.43
   to 0.59). It is the largest change to the product since this file was first written.
2. Expected: with search alone, Patram's reading puts the right board first more often than Tesseract's
   (development: 98 against 78 of 204).
3. Expected: after the second look there is no difference between the two (129 and 129).
4. Expected: more than 10 % of the unanswerable questions get a result, because the cut-offs were set on
   the development questions themselves. With each lecture left out in turn it was 13 %.
5. Expected: no clear difference between Patram's and Qwen's readings in search.

The headline table for the product is `E0`. All of its rows are reported whatever they show. Unanswerable
held-out questions that name no lecture are asked of the held-out lectures only.

Not covered by this freeze: the GATE videos, which have their own (`GATE_RULE`).

**Correction, 07:55 IST the same morning, before any held-out result was opened.** The note above says that
unanswerable questions naming no lecture are asked of the held-out lectures only. That is not what the
frozen code does and never was: every held-out question, answerable or not, searches all twelve
lectures (`lectures()` in `eval/run.py`). The code stands and the sentence was wrong. It makes the
held-out test harder than the development one, which searched six.
Tesseract had also not yet read the enlarged held-out pictures; it was run now, with its settings unchanged.

### GATE videos: after the first development readings (09:17 IST, 26 December; no held-out GATE frame read by any model)

What was changed, all of it on development videos:

- A wrong key was found: the 2022 Civil paper has two sets and the official page links a key for set 1
  only. Set 2 videos had been joined to set 1's answers. They are out (3 development, 6 held out), and
  `scripts/gate.py` now refuses a set without its own key. All six videos matched to the 2021 XL paper
  answer with option letters, so that paper was mis-joined; it is out whole (4 and 2). These removals
  rest on the tutors' written answers, drafted from the frames by a closed model that is not scored.
- A power of ten may stand in the question ("____ x 10^6 J"): the number in front of it also counts.
- A fifth rule, `frame`: the last frame on which both models give the same number.
- Patram answered null on 28 of 149 videos whose answer is plainly there. Two other wordings, `plain` and
  `field`, are being asked of both models.

How the wording is chosen, written before those answers came back: every pair (Patram's wording, Qwen's
wording) with every rule is scored on the development videos, and the choice is made by the sentence
already above: most videos accepted among those with at most 5 % outside. A tie goes to the pair with
the same wording for both, then to fewer outside. This is 9 pairs and a handful of rules on 149 videos, so
the development figure will flatter the choice; only the held-out figure is a result.

### GATE videos: the rule and every row to be reported (11:01 IST, 26 December; no held-out GATE frame read by Patram or Qwen)

All nine pairs of wordings were scored on the 149 development videos. By the sentence above the choice is
Patram asked with `null`, Qwen asked with `plain`, rule `frame`: 105 inside, 3 outside, 41 to a person. The
next best allowed was `null` for both (102, 4, 43). Both asked plainly accepts far more (130 inside) but 10
outside, 7.1 %, over the limit set beforehand, so it was not chosen. It is reported as a second row.

Reported on the 316 held-out videos, whatever they show, and nothing else: the nine rows of `ROWS` in
`eval/score_gate.py`, and the first row split by whether the tutor's answer stands only in handwriting. The
self-check rows use the same reader asked two ways, not its full reading as first noted in docs/findings.md:
the full reading would cost about five more GPU hours to answer the same question.

Expected: the rule accepts 65 to 78 % of videos; 2 to 7 % of what it accepts is outside the range; each
reader alone is outside more often than the pair; Qwen alone more often than Patram alone, because Patram
leaves more blank; Tesseract is outside more than 80 % of the time.

Seen early by mistake: a dry run of the scoring printed Tesseract's row on the held-out videos (21 inside,
241 outside, 54 blank) before the models had read them. Nothing was changed because of it. The same dry run
counted unread videos as "sent to a person"; the scoring now stops instead, with a test.
