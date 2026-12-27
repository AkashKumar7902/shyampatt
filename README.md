# श्यामपट्ट Shyampatt: search what was written on the board

A student types a question in English, Hindi or Hinglish. Shyampatt gives the minute of the lecture where the teacher wrote the answer on the board, or says it was not found.

![A question, the board that answers it, and the line on that board](docs/shots/formula-desktop-en.png)
*A held-out test question. The highlighted line was copied from the board in the picture; the link opens the lecture at that minute.*

![A question the lectures do not answer, and the closest boards](docs/shots/notfound-desktop-en.png)
*A question these lectures do not answer. It says so and lists the closest boards.*

**Patram 1.5 does the reading.** It reads every board, slide and sheet of paper in 12 NPTEL lectures (7 hours 13 minutes). A search over its readings and the captions proposes five boards. A second open model (Qwen2.5-VL-7B) then looks at those five with the question beside them and must copy the line that answers it. If it cannot, the answer is "not found".

**Try it:** [akashkumar7902.github.io/shyampatt](https://akashkumar7902.github.io/shyampatt/)

**Watch it:** [the 2½ minute demo](https://youtu.be/nTDtl0tjV3o) · [slides](docs/deck.pdf) · [two-page write-up](docs/writeup.pdf)

## Run it

Reproduce every number (no GPU, no key, no network after the install; about a minute). Python 3.11:

```
git clone https://github.com/AkashKumar7902/shyampatt && cd shyampatt
pip install numpy==2.4.6 matplotlib==3.11.2 requests==2.34.2 pillow==13.0.0
python eval/run.py
```

The site is at https://akashkumar7902.github.io/shyampatt/. To serve it yourself: `python -m http.server 8000 --directory web`, then http://localhost:8000.

**Your own pages:** open [`kaggle/try_your_own.ipynb`](kaggle/try_your_own.ipynb) on Kaggle (free GPU T4 x2, internet on), give it photos or a PDF and your questions, and run all. It uses the same reading, search and check that were scored.

## What was measured

Six lectures and 316 GATE videos were held back, the settings were frozen, and each set was scored once. The expectations were written down first ([`eval/PREREGISTRATION.md`](eval/PREREGISTRATION.md)); several were wrong and [`docs/findings.md`](docs/findings.md) says which.

**1. Finding the board** (table E0). 204 questions the lectures answer, 130 they do not.

| Search over | Right board first | Shown, and right | Not answerable, but given a result |
|---|---|---|---|
| Captions | 117 of 204 | 94 of 204 | 2 of 130 |
| Tesseract + captions | 117 of 204 | 95 of 204 | 2 of 130 |
| **Patram + captions** | **134 of 204** | **112 of 204** | **7 of 130** |

Patram is ahead by 8.3 points, with a 95 % range of -0.5 to +17.7: likely better, not proven.

**2. Reading a handwritten final answer** (table E8). NPTEL tutors solve past GATE questions by hand; the exam publishes the official answers, so nobody here wrote the key. An answer is accepted when Patram and Qwen read the same number on the same frame, and otherwise goes to a person.

| 316 videos | Right | Wrong | To a person |
|---|---|---|---|
| **Both agree (our rule)** | **214** | **20** | **82** |
| Patram alone, asked plainly | 261 | 55 | 0 |
| Qwen alone, asked plainly | 231 | 85 | 0 |
| Tesseract | 21 | 241 | 54 |

**The worst number:** 8.5 % of what the rule accepts is wrong. It was chosen to stay under 5 %, and on the practice videos it did (2.8 %).

**3. Labels other people made** (table E7). In LectureVideoDB, the right frame came first for 478 of 551 searches with Patram, 319 of 551 with Tesseract and **504 of 551 with Qwen**, which is better than Patram here.

## What it cannot do

- **A question you type on the site gets search matches only.** The second look needs a GPU, so on the site it has been run only for the 334 test questions. The notebook runs it on any question.
- It misses often: 73 of the 204 answerable questions got "not found" and 19 got a wrong board.
- The test questions were written by a closed model (Claude) and by code, not by students. No person outside the project has checked them or tried the site.
- Six held-out lectures are few, so the ranges are wide. All lectures are in English.
- Two models agreeing is not proof. In 13 of the 20 wrong GATE answers both took some other number on the frame for the answer.

## Where things are

`shyampatt/` reading, search, check, server · `eval/` questions, keys, scoring · `cache/` every model answer, stored by content so the scoring replays · `web/` the site · `kaggle/` GPU runs · [`docs/writeup.pdf`](docs/writeup.pdf) two pages · [`DATA-LICENSES.md`](DATA-LICENSES.md) whose material this is

Code: MIT. Lectures: NPTEL, CC BY-NC-SA. Not affiliated with NPTEL, GATE or BharatGen. Built with Claude Code; closed models helped to write code, questions and keys, and none is used in the product or as a scored reader.
