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
`#/gate`, `#/add`.

### 1. Search (home)

Top bar, one line: wordmark `श्यामपट्ट Shyampatt` on the left; `Lectures · GATE answers · Add your own
· हिं/EN` on the right. Nothing else.

One sentence: **Search what was written on the board**. Under it in mono, from `corpus.json` (never
hard-coded), the number of lectures and their length.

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
- *Said aloud* entries are italic, in ink-2, start with an opening quotation mark, and have no frame.
- Arrow keys move through entries, Enter opens.

**What a result says, and what it does not.** The screen shows the thing that was asked for and nothing
about how it was found: no model names, no "checked" or "not checked", no notes on the method. Numbers
and limits belong in the README and the write-up.

- A question with an answer worked out ahead shows the board with its copied line under marker.
- One with no board passing says *Not found in these lectures*, then *Closest boards*.
- Anything else shows the matches: *On the board*, *Said aloud*.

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

**Whose lectures.** Lecturer and institute stand on every result and lecture; the footer names NPTEL, the
institutes and the licence once.

**States to draw:** empty (wall at rest), typing with word matches only, server results merged in,
answer found, not found, no match, server unreachable (word search still works; one line in ink-2 says cross-language
search is off), loading (the leaders pulse, no spinner).

### 2. Moment `#/m/<id>`

The lecture's strip across the top with this cell lit; previous and next board.
Two columns on a wide screen, stacked on a phone:

- Left, *The board*: the frame at full column width, then **play from here** (a triangle and the time),
  a link to YouTube and share. Only on play is the YouTube player created; until then no request goes
  to YouTube.
- Right, *Text*: the reading rendered, with a button that copies it. `[unclear]` is drawn with a red
  wavy underline. Under it, *Said aloud*: the caption passages for that time range.
- At the foot, only when a server is attached: *Ask about this board*.

### 3. Lecture `#/l/<lec>`: the board notes

Everything written in one lecture as one long page: a mono time gutter on the left, each board state a
section, its frame as a small figure that opens on tap. Header: title, professor, institute. Buttons:
*Notes* (download), *Print*, YouTube. A print stylesheet drops the chrome.

### 4. Add your own `#/add`

Only when a server is attached. Drop a picture of a board, a slide or a page; its text joins the search
for this visit.

### 5. GATE answers `#/gate`

The tutor's final answer beside the official one, with a close-up of where it was written. Branch, year and
one of three results, each with its sign: *Match* (tick), *Differ* (cross), *Review* (a person). The
questions are not written out (the papers are all rights reserved); the page links to the official ones.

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
