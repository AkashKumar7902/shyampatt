# Findings log

Raw notes for the write-up, in the order things were found. Results to claim are only in the sections marked
"held-out" and in "Labels other people made". Everything else was seen while building, on development lectures
and practice videos.

## 26 December 2026, first full reading of the development lectures

204 answerable questions (68 distinct, each in English, Hinglish and Hindi). First result correct:

| Searched | All (204) | Handwritten (132) | Typed slides (72) |
|---|---|---|---|
| Captions only | 75 | 57 | 18 |
| Tesseract boards + captions | 81 | 48 | 33 |
| Patram boards only (strict prompt) | 81 | 37 | 44 |
| Patram boards + captions | 99 | 58 | 41 |
| Qwen2.5-VL-7B boards + captions | 98 | 58 | 40 |

- Typed slides: Patram + captions beats captions by 31.9 points, range +12.5 to +54.2.
- Handwritten boards: +0.8 points, range -8.3 to +10.6. No gain shown. Lecturers mostly say what they
  write by hand, so the captions already hold it.
- Over everything: +11.8 points, range -2.2 to +28.2. The range includes zero.
- Patram and Qwen cannot be told apart here (+0.5 points, range -3.2 to +4.4).
- Handwriting itself is read well: on 11 board frames Patram (strict) gets 34 of 39 words and 215 of 256
  symbols, Tesseract 3 of 39 and 18 of 256. The key was drafted by two closed models and no person has
  checked it yet.

## Tried and dropped: adding up speech and board evidence from the same minute

Idea: a line both said and written at the same moment should score higher than either alone.
`eval/explore/joint_scoring.py`. With the weight chosen on the other five lectures each time, Patram's
first-place hits fell from 99 to 92 and Qwen's from 98 to 93. Tesseract's rose from 81 to 84. Dropped.

## Failed: "not found" from the search score

`eval/explore/abstain_signals.py`. Asked to separate the 204 answerable questions from 175 the lectures
do not answer, 11 different score signals gave an area under the curve of 0.43 to 0.59 (0.5 is a coin
toss). At the old threshold of 0.50 the Patram index answered 43 of 204 answerable questions and 31 of
175 unanswerable ones. Most of the unanswerable questions are near misses: the lecture mentions the
topic but does not cover what was asked.

The replacement being measured is `shyampatt/second_look.py`: search proposes three boards, and Patram
looks at each again with the question and must copy the line that shows it.

## 26 December 2026, 06:00: the second look, and what it does to the claim about Patram

Same 204 answerable and 175 unanswerable questions. `eval/explore/second_look_confidence.py`,
`eval/explore/who_proposes.py`.

**The second look works.** Asked of five boards per question, with the cut-off taken from the other
lectures: Qwen2.5-VL-7B as checker shows the right moment for 103 of 204 and wrongly answers 23 of 175.
Patram checking its own reading: 78 and 18. Area under the curve 0.84 against 0.77.
Taking the board the checker is surest of puts the right one first for 129 of 204, up from 98.

**With the checker, who read the boards stops mattering.** The same checker on boards proposed by a
search over captions, Tesseract + captions, or Patram + captions:

| Proposed by | Right board first, search alone | First after the check |
|---|---|---|
| Captions | 73 | 112 |
| Tesseract + captions | 78 | 129 |
| Patram + captions | 98 | 129 |

(Judged per board here, so the first column differs by a few from the table above, which is per moment.)

So: Patram's reading makes a search better when nothing looks again at the pictures (a phone, a static
page, no GPU), and we found no gain from it over free OCR when a vision model does. Six lectures is a small
library; five boards out of 262 is a generous net. We do not know what happens with thousands.

Consequence for the entry: the claim about Patram's reading rests on the GATE test, where the reading
itself is what is scored, not on search.

# Held-out lectures (scored once, 26 December 2026, code as tagged `frozen-v1`)

204 answerable and 130 unanswerable questions about six lectures no model reader had seen, searched
over all twelve. Full output: `eval/results/heldout.txt`.

| Boards proposed by a search over | Right board first, search alone | First after the second look | Shown and right | Unanswerable given a result |
|---|---|---|---|---|
| Captions | 89 | 117 | 94 | 2 of 130 |
| Tesseract + captions | 92 | 117 | 95 | 2 of 130 |
| **Patram + captions (the product)** | **100** | **134** | **112** | **7 of 130** |
| Patram + captions, Patram checks itself | 100 | 127 | 89 | 3 of 130 |

Paired, first after the second look: Patram minus Tesseract +8.3 points, range -0.5 to +17.7 (better on 25
questions, worse on 8). Patram minus captions +8.3, range -2.1 to +20.6 (28 and 11). Both ranges include zero.

What was predicted before the run, and what happened:

| Prediction | Result |
|---|---|
| Search alone: Patram ahead of Tesseract | Ahead, 100 against 92, but the range includes zero (-2.0 to +10.3). Not shown |
| After the second look: no difference | **Wrong direction.** Patram ahead by 8.3 points, range just includes zero |
| More than 10 % of unanswerable questions get a result | **Wrong.** 5.4 % for the product |

The development lectures showed no gain after the second look (129 and 129) and the held-out ones a likely
one. Twelve lectures cannot settle it. The honest claim is "likely better, not proven".

# Labels other people made (LectureVideoDB test frames, 26 December 2026)

800 frames, 551 word searches made from human labels. Ranges resample videos. Readings were made before the
freeze and scored after it, as pre-registered.

| Reader | Right frame first | On blackboard-only searches (64) |
|---|---|---|
| Tesseract | 319 (57.9 %) | 2 |
| Patram | 478 (86.8 %) | 55 |
| Qwen2.5-VL-7B | 504 (91.5 %) | 58 |

Patram minus Tesseract +28.9 points (+22.5 to +35.0). **Patram minus Qwen -4.7 (-7.4 to -2.0): the other open
model is better at this search.** On typed slides Tesseract is as good as either. Many labels are wrong
(14 of 30 whiteboard words in our check), and the set states no licence, so no frame of it is shown.

# Is it the second model, or any second look? (149 GATE practice videos)

| Accept when | Right | Wrong | To a person |
|---|---|---|---|
| Patram and Qwen give the same number on the same frame | 102 | 4 | 43 |
| Patram's number also stands in Patram's own full reading | 105 | 6 | 38 |
| Qwen's number also stands in Qwen's own full reading | 109 | 15 | 25 |

Patram checked against itself does nearly as well as the pair. Both rows go beside the main one on the held-out videos.

# How the question is put changes the trade (149 GATE practice videos, 26 December 2026)

| Patram asked | Right | Wrong | "No answer" |
|---|---|---|---|
| "... if no final result is written by hand, use null" | 110 | 10 | 29 (28 of them had an answer) |
| "What final numeric answer did the writer arrive at?" | 131 | 18 | 0 |

Taking away the easy way out removes every blank, finds 21 more answers and adds 8 wrong ones. Most of the wrong
ones are numbers that are on the page but are not the answer (a given value, an earlier step, a reference
page), not misread digits. The chosen rule keeps the cautious wording for Patram: with Qwen agreeing on the
same frame, 105 right, 3 wrong, 41 to a person. The self-check rows are now one reader asked two ways
(Patram 108 right, 7 wrong; Qwen 129 and 16); see the last amendment in eval/PREREGISTRATION.md.

# Held-out GATE videos (scored once, 26 December 2026, 14:29 IST, rule as tagged `frozen-gate`)

316 videos, 1,101 frames. The raw readings were committed (`1c11c7cf`) before the scoring was run. Right = inside
the official range. All nine rows, as fixed beforehand:

| Accept when | Right | Wrong | To a person | Wrong, of accepted |
|---|---|---|---|---|
| **Patram and Qwen give the same number on a frame (the rule)** | **214** | **20** | **82** | **8.5 %** (5.6 to 12.8) |
| the same, both asked plainly | 274 | 25 | 17 | 8.4 % |
| Patram agrees with itself, asked two ways | 221 | 31 | 64 | 12.3 % |
| Qwen agrees with itself, asked two ways | 264 | 44 | 8 | 14.3 % |
| Patram alone | 224 | 32 | 60 | 12.5 % |
| Patram alone, asked plainly | 261 | 55 | 0 | 17.4 % |
| Qwen alone | 250 | 66 | 0 | 20.9 % |
| Qwen alone, asked plainly | 231 | 85 | 0 | 26.9 % |
| Tesseract, the number after the last equals sign | 21 | 241 | 54 | 92.0 % |

What was predicted, and what happened:

| Prediction | Result |
|---|---|
| The rule accepts 65 to 78 % of videos | 74.1 %, as predicted |
| 2 to 7 % of what it accepts is outside the range | **Wrong.** 8.5 %. It also misses the 5 % limit it was chosen to keep; on the practice videos it was 2.8 % |
| Each reader alone is outside more often than the pair | Yes: 12.5 to 26.9 % |
| Qwen alone is outside more often than Patram alone | Yes: 20.9 against 12.5 %, and 26.9 against 17.4 % |
| Tesseract is outside more than 80 % of the time | 92.0 % (this row had been seen early) |

- **The practice figure flattered the rule, as the pre-registration warned.** The rule was the best of nine
  pairs of wordings, each with a handful of rules, on 149 videos.
- **The rule we chose was not the best one.** Asking both plainly accepts 60 more right answers at the same share
  wrong. It was passed over because it broke the 5 % limit on the practice videos (7.1 %). The headline stays the rule.
- Answers written only by hand are harder: 17 of 170 accepted are wrong, against 3 of 64 when print also shows the answer.

Looked at afterwards, so not planned results:

- **Why the 20 were wrong** (`eval/keys/gate_outside.json`; causes assigned from the pictures by a closed model,
  not checked by a person). 8: a given value, an earlier step or a side remark. 5: a number from a clip of another
  lecture or a recap slide. 4: the tutor's own answer is outside the official range and was read as written. 1: the right
  answer in another unit. 2: a "?" read as a digit. The weak point is choosing the answer, more than reading digits. In
  10 of the 20 the number came from a frame before the last one, where the solution was not finished.
- **Patram against Qwen, each alone.** Asked the same plain question, Patram gets 261 right and Qwen 231 (+9.5 points,
  +2.8 to +16.4). Told they may answer null, Patram gets fewer right (224 against 250; -8.2, -18.4 to +1.3) and
  half as many wrong (32 against 66). Each in its better wording, 261 against 250 (+3.5, -1.1 to +8.0): not shown.
