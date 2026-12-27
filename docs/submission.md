# HackerEarth submission: what goes in each field

Deadline: Monday 28 December 2026, 11:59 pm IST. "Save as Draft" first; submit once the links work signed out.

| Field | Required | What to put there |
|---|---|---|
| Title | yes | Shyampatt: search what the teacher wrote on the board |
| Theme | yes | Track 2: Read, then retrieve (Hugging Face model) |
| Description | yes | the text below |
| Snapshots | no | `docs/shots/formula-desktop-en.png`, `notfound-desktop-en.png`, `hindi-desktop-hi.png`, `gate-desktop-en.png` |
| Video URL | yes | https://youtu.be/nTDtl0tjV3o (unlisted; the same film is `docs/shyampatt-demo.mp4`) |
| Presentation | yes | `docs/deck.pdf` |
| Demo Link | yes | https://akashkumar7902.github.io/shyampatt/ (the `gh-pages` branch of the public repository holds a copy of `web/`) |
| Repository URL | no | https://github.com/AkashKumar7902/shyampatt (public copy, without history) |
| Source Code | no | `build/shyampatt-source.zip` (`python scripts/pack_source.py`) |
| Instructions to Run | no | the text below |
| Additional File | no | `docs/writeup.pdf` (the two-page write-up) |

## Description

Teachers say "so this becomes equal to that" while writing the formula, so searching captions cannot find it. Shyampatt searches what was written on the board. A student asks in English, Hindi or Hinglish and gets the minute of the lecture where the answer was written, or "not found".

Patram 1.5 reads every board, slide and handwritten sheet of 12 NPTEL lectures (7 h 13 min). A search over those readings and the captions proposes five boards, and a second open model must copy the line that answers the question, or the answer is "not found". This second look needs a GPU: on the website it has been run for the 334 test questions, and a new question gets search matches.

Measured on six lectures held back until the method was frozen: the right board came first for 134 of 204 questions with Patram, against 117 of 204 with Tesseract. The lead is likely but not proven. On 316 GATE solution videos scored against the official key, accepting an answer only when two models read the same number gave 214 right, 20 wrong and 82 sent to a person. That is 8.5 % wrong among the accepted, which misses our own 5 % limit.

The write-up (attached) says what failed. Every number is printed by one command from stored model readings, and a Kaggle notebook runs the same pipeline on your own pages.

## Instructions to Run

Unzip, then with Python 3.11:

    cd shyampatt
    pip install numpy==2.4.6 matplotlib==3.11.2 requests==2.34.2 pillow==13.0.0
    python eval/run.py

It prints every number in the write-up in about a minute, with no GPU, key or network. The first run unpacks the stored model readings (cache.tar.xz).

The site: `python -m http.server 8000 --directory web`, then open http://localhost:8000.

Your own pages: open `kaggle/try_your_own.ipynb` on Kaggle with GPU T4 x2 and internet on, add your photos or a PDF and your questions, and run all.
