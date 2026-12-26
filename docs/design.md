# Shyampatt: design

## The idea of the look

**The index at the back of the book, for video.** Every student knows that page: a term, a row of
dots, a page number. Here it is a term, a row of dots, a lecture and a minute. The site is a quiet
typographic index page set on paper, and the only pictures on it are real frames from real
lectures. Above the index sits **the wall**: every lecture in the collection drawn as a strip of
its own boards, which lights up as you type.

What a similar product would have, and we will not: a dark "chalkboard" skin, chalk fonts, chalk
dust textures, blue gradients, rounded cards with shadows, emoji, hero illustrations, a chatbot
bubble. The boards in the frames are the only chalk on the page.

## Who it is for (decides the first screen)

A student on a phone with a small data plan, twenty seconds of patience, the night before an exam.
So: text first. The page shell is under 150 KB before frames. Frames are WebP, lazy, about 40 KB.
The video is never loaded until the visitor presses play. A Hindi-medium student can type in Hindi
or Hinglish and read the interface in Hindi.

## Palette

| Name | Light | Dark | Used for |
|---|---|---|---|
| paper | `#F6F3EA` | `#141613` | page |
| ink | `#1B1B18` | `#EDEBE3` | text |
| ink-2 | `#5E5B52` | `#A7A498` | secondary text, spoken passages |
| rule | `#D9D4C5` | `#2C2F2A` | hairlines, dotted leaders |
| marker | `#FFE94A` | `#FFE94A` | **only** a match: highlighted words, lit cells on the wall. Text on marker is always `#1B1B18`. |
| red pencil | `#C2371E` | `#F0705A` | only "not found" after a second look, a test answer that was wrong, `[unclear]`, and failures |

No other colour. Links are ink with an underline. Follow `prefers-color-scheme`; no toggle.

## Type

- Text and headings: **STIX Two Text** (it sits well beside mathematics). 17px/1.5 body on a phone,
  18px for index entries, 28px italic for the search line.
- Hindi: **Tiro Devanagari Hindi**.
- Times, lecture numbers, counts: **IBM Plex Mono** 500, with tabular figures. `L07 · 31:42`.
- Mathematics: KaTeX, loaded only when a result holds LaTeX.
- Self-host the fonts as subset woff2 in `web/fonts/` (no calls to a font CDN); `font-display: swap`.

## Screens

Hash routes, so any static host works: `#/` (search), `#/m/<moment id>`, `#/l/<lec>`,
`#/gate`, `#/evidence`, `#/add`.

### 1. Search (home)

Top bar, one line: wordmark `श्यामपट्ट Shyampatt` on the left; `Lectures · GATE answers · Evidence · Add your own
· हिं/EN` on the right. Nothing else.

One sentence: **Search what was written on the board, not only what was said.**
Under it in mono, from `corpus.json` (never hard-coded): `12 NPTEL lectures · 9 h 41 min · 713
boards read by Patram 1.5`.

The search field is a single ruled line, like a line in a notebook, with no box and no button.
Placeholder text cycles through real examples from the collection, one of them in Hindi and one a
formula. `/` focuses it. Below the line, four example queries as plain underlined links; they are
real queries that show different kinds of answer (a formula, a table value, a diagram label, a
Hindi question).

**The wall (the one bold element).** One row per lecture: on the left a mono label (`L07`), the
course in small caps and the professor; then the strip. The strip is the lecture's timeline from
0 to its duration; each board state is a cell spanning its `[t0, t1]`, filled with that
keyframe's thumbnail from the lecture's sprite. At rest every cell is greyscale at 55% opacity.
While the visitor types, word search runs in the browser on `moments.json` and the wall answers
within one frame: cells holding a match turn full colour with a marker-yellow bar on top, and the
rest fade to 25%. Hover or focus on a cell opens a small preview (larger frame, first two lines
of the reading, time); click opens the moment. On a phone the label sits above its strip and the
strip fills the width.

Build two versions of the wall, switchable with `?wall=timeline` (cells proportional to time, as
above) and `?wall=sheet` (equal cells, wrapping, like a contact sheet), so they can be compared
on real data before one is chosen.

**The index (results).** Appears under the search line when there is a query; the wall moves below
it. Two groups, each with a small-caps heading and a count: *Written on the board* and *Said
aloud*. An entry:

```
[frame 132px]  Bayes' theorem  P(A|B) = P(B|A) P(A) / P(B)  ........  Probability · L07 · 31:42
               …two more lines of the reading, the matched words under marker yellow…
               read by Patram 1.5
```

- The frame thumbnail is the real keyframe; alt text is the first line of the reading.
- The reading excerpt renders Markdown and LaTeX; matched words get a marker swipe (a yellow
  background that draws left to right once, 200 ms).
- Dotted leader, then lecture and time in mono, right-aligned; the whole entry is one link.
- "read by Patram 1.5" comes from the moment's `reader` field. Tesseract or captions are named as
  such. Never write a reader name that is not in the data.
- *Said aloud* entries are italic, in ink-2, start with an opening quotation mark, and have no frame.
- Arrow keys move through entries, Enter opens.

**Three kinds of answer, never to be mistaken for one another.**

1. *Checked: the line is on this board.* The second look ran and a board passed. Bold ink heading; the
   copied line is the entry's title, all of it under marker; the model that copied it is named.
2. *Not found in these lectures.* Only when the second look ran and no board passed. Red pencil, and what
   was looked at is listed. Not found is a finished answer, drawn with the same care as a result.
3. *Search matches, not checked.* Any other question on the static site. Secondary ink, and one sentence
   saying that nothing has checked these. No match at all is said in the same ink, never in red.

Under 1 and 2 the plain matches stay available in a closed disclosure with the third heading. The first
screen lists all the test questions, the wrong answers first, with the counts taken from the data. A test
question says whether its answer was right; a wrong one says so in red pencil and links to the right place.

**A copied line that is mathematics** is set by KaTeX (`web/mathline.js` finds it among the words). What KaTeX
refuses is shown as it was copied.

**Formulas only.** A checkbox under the search line (`&formulas=1` in the link). It keeps boards with a
formula that states something (a relation, a fraction, an integral) and hides what was only said. It
filters the plain matches, not a checked answer.

**On a phone** the wall is not drawn: its labels stay as the list of lectures, and each result carries a
strip of six boards from its own lecture, in time order, with this board in its place.

**Share** on each result opens WhatsApp with the lecture's title, the minute and the YouTube link there.

**Spelling by sound.** A word the collection does not hold is matched by its consonants across the two
scripts (`samikaran`, `समीकरण`; `capacitor`, `कैपेसिटर`): `sounds()` in `web/search.js`.

**Whose lectures.** NPTEL, lecturer and institute stand on every result and lecture; licence and video
link on each lecture's page and in the list; the footer has them for all, and says there is no affiliation.

**States to draw:** empty (wall at rest), typing with word matches only, server results merged in,
checked, not found, no match, server unreachable (word search still works; one line in ink-2 says cross-language
search is off), loading (the leaders pulse, no spinner).

### 2. Moment `#/m/<id>`

The lecture's strip across the top with this cell lit; previous and next board.
Two columns on a wide screen, stacked on a phone:

- Left, *The board*: the frame at full column width. Caption in mono: `at 31:42 · on screen
  30:10–33:05`. A text button **Play from here**; only then is the YouTube player created
  (`start=` the time). Until then no request goes to YouTube.
- Right, *As read by Patram 1.5*: the reading rendered. `[unclear]` is drawn with a red wavy
  underline. A small toggle shows the model's exact output as plain text. Under it, in ink-2
  italic, *Said while this was on the board*: the caption passages for that time range.
- At the foot: *Ask about this board*, one line. The answer comes from Patram reading the frame
  again with the question. States: answering, answered (with the time it took), not found
  (Patram's own words), reader asleep (the GPU is off; say that waking takes a few minutes and
  that results above never needed it), failed.

### 3. Lecture `#/l/<lec>`: the board notes

Everything written in one lecture as one long page: a mono time gutter on the left, each board
state a section, its frame as a small figure that opens on tap. Header: title, professor,
institute, licence line, and one honest comparison from the data: `418 MB of video → 46 KB of
notes`. Buttons: *Download notes (.md)*, *Print*. A print stylesheet that drops the chrome.

### 4. Evidence `#/evidence`

Tables drawn from `web/data/evidence.json` (written by `eval/run.py`; one tally source for every
number on the site and in the write-up). Every rate is shown as N of M with its range. The worst
number is given the same weight as the best. Each table names the command that prints it.

### 5. Add your own `#/add`

Drop a picture of a board, a slide or a page. The reading appears as on the moment screen, and
can be searched with the rest for this visit. Shows the reader's state honestly (awake, waking,
asleep), from `/api/health`.

### 6. GATE answers `#/gate`

The final answer two models read from a tutor's handwriting, beside the official one. Branch, year and one of
three results: *matches*, *differs*, *two readers disagree: look yourself*. No yellow and no red here: a
difference may be the reading, the tutor or the key, and the row says so. The questions are not written out
(the papers are all rights reserved); the page links to the official ones.

## Words on the screen

Short and plain. No "AI-powered", no exclamation marks, no "Oops". English and Hindi for every
string, in one file `web/strings.js`; the Hindi is written as a person would say it, not
translated word by word. Numbers on the screen come from data files, never from the HTML.

## Motion

The wall's fade and colour (150 ms), the marker swipe (200 ms, once), nothing else.
`prefers-reduced-motion` turns both off.

## Access

Semantic HTML (`main`, `nav`, `ol` for the index, `figure`/`figcaption` for frames). Everything
works from the keyboard. Contrast at least AA in both schemes. The wall's cells are buttons with
labels like "Lecture 7, 31:42, Bayes' theorem".
