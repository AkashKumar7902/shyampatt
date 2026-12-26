"""The one text normalisation used everywhere: index, search, de-duplication and scoring.

If the index and the evaluation normalised text differently, a reading could score well and still
not be findable (or the other way round), so nothing else in the repo tokenises text by itself.

What it does, and why:
- NFKC: slide PDFs store mathematics as styled letters (U+1D465 "math italic x"), sub/superscripts and
  ligatures ("fi"); a student types plain letters.
- LaTeX: layout-only commands vanish (\\left, \\quad, \\mathbf ...), the commands that carry meaning
  stay as words (int, frac, sum, alpha). Unicode symbols map to the same words, so "∫", "\\int" and
  a reader that wrote either one meet.
- Letters and digits are split ("x1", "x_1", "x_{1}", "x₁" all become "x 1"), because the PDF, the
  OCR and the LaTeX disagree on exactly this. Decimals stay whole; "1,000" becomes "1000".
- CamelCase is NOT split: "HashMap" and "hashmap" must stay equal, and OCR gets case wrong.
- Devanagari words stay whole. Python's \\w does not match vowel signs (they are combining marks),
  so the usual \\w+ would cut "मैट्रिक्स" into pieces; the character range is written out instead.
"""
from __future__ import annotations

import html
import re
import unicodedata

# Commands that only change how something looks or is spaced.
_LAYOUT = (
    "left right big Big bigg Bigg bigl bigr Bigl Bigr biggl biggr middle quad qquad displaystyle textstyle "
    "scriptstyle limits nolimits mathbf mathrm mathit mathsf mathtt mathcal mathbb mathfrak mathscr "
    "boldsymbol bm text textbf textit texttt textrm textsf emph underline operatorname mbox hbox rm bf it "
    "hspace vspace hfill hline cline label tag nonumber notag begin end").split()
_ENVS = r"\\(?:begin|end)\s*\{[a-zA-Z]+\*?\}(?:\{[lcr|\s]*\})?"
_LAYOUT_RE = re.compile(r"\\(?:%s)(?![a-zA-Z])\*?" % "|".join(_LAYOUT))
_SPACING_RE = re.compile(r"\\[,;:!> ]|~|\\\\")
_COMMAND_RE = re.compile(r"\\([a-zA-Z]+)")
# Different spellings of the same command.
_ALIAS = {"dfrac": "frac", "tfrac": "frac", "le": "leq", "ge": "geq", "ne": "neq", "to": "rightarrow",
          "varepsilon": "epsilon", "vartheta": "theta", "varphi": "phi", "iint": "int", "oint": "int",
          "implies": "rightarrow", "longrightarrow": "rightarrow", "ldots": "", "cdots": "", "dots": "",
          "vdots": "", "cdot": "", "widehat": "hat", "overline": "bar", "infin": "infty"}
_SYMBOL = {"∫": "int", "∮": "int", "∑": "sum", "∏": "prod", "√": "sqrt", "∂": "partial", "∇": "nabla",
           "∞": "infty", "≤": "leq", "≥": "geq", "≠": "neq", "≈": "approx", "∈": "in", "∪": "cup",
           "∩": "cap", "⊂": "subset", "⊆": "subseteq", "→": "rightarrow", "⇒": "rightarrow",
           "←": "leftarrow", "∀": "forall", "∃": "exists", "±": "pm", "×": "times"}
_GREEK = dict(zip("αβγδεζηθικλμνξοπρςστυφχψω",
                  "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho "
                  "sigma sigma tau upsilon phi chi psi omega".split()))
# Applied after NFKC, which already folds "ϕ"/"ϵ" and N-ary "Σ" lookalikes where it can.
_UNI = str.maketrans({k: f" {v} " for k, v in {**_SYMBOL, **_GREEK}.items()})
# Only real HTML tag names: "if a <b and c> d" on a slide is mathematics, not markup.
_TAG_RE = re.compile(r"</?(?:table|thead|tbody|tr|td|th|br|p|div|span|b|i|u|em|strong|sub|sup|ul|ol|li|img|h[1-6]|"
                     r"caption|figure|figcaption|center|code|pre)(?:\s+[a-z-]+\s*=[^<>]*)?\s*/?>", re.I)
_IMG_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_UNCLEAR_RE = re.compile(r"\[\s*unclear\s*\]", re.I)  # the reader's "cannot read" mark is not content

# Danda and double danda (0964, 0965) are punctuation and are left out of the word range.
_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?|[\u0900-\u0963\u0966-\u097F]+|[^\W\d_\u0900-\u097F]+")
_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def tokens(text: str) -> list[str]:
    """Normalised tokens, in reading order."""
    t = _UNCLEAR_RE.sub(" ", _IMG_RE.sub(" ", html.unescape(text)))
    t = _TAG_RE.sub(" ", t)
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(_ENVS, " ", t)
    t = _SPACING_RE.sub(" ", t)
    t = _LAYOUT_RE.sub(" ", t)
    # Spaces around the name so that "2\pi r" gives "2 pi r" and not "pir".
    t = _COMMAND_RE.sub(lambda m: f" {_ALIAS.get(m.group(1), m.group(1))} ", t)
    t = t.lower().translate(_DEV_DIGITS).translate(_UNI)
    t = t.replace("\u200c", "").replace("\u200d", "")  # joiners: invisible, typed inconsistently
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)  # 1,000 -> 1000 but "1,2" stays two numbers
    return _TOKEN_RE.findall(t)


def normalise(text: str) -> str:
    return " ".join(tokens(text))


# Words that carry no evidence. Used for the "content words" of the evaluation and to drop filler
# from a question, so "what is the formula for X" is judged on X. Hinglish filler is included
# because students type it; words that are also English content ("the", "main") are handled by use:
# "main" (Hinglish "in") is NOT listed, as "main memory" matters more.
STOP = frozenset("""
a an the and or but if then than that this these those there here it its is are was were be been being am
of in on at to from by for with as into onto over under about between through during without within
do does did done doing have has had having will would shall should can could may might must
i you he she we they me him her us them my your his our their mine yours what which who whom whose
when where why how not no nor so such only very too also just both each all any some more most other
let s t d ll ve re m o up down out off again further once own same few because until while
kya hai hain ka ki ke ko se mein aur kaise kaun kab kahan kyon kyu hota hoti hote karo karte wala wali
क्या है हैं का की के को से में और कैसे कौन कब कहाँ क्यों होता होती होते पर यह वह ये वे एक इस उस था थी थे कि जो ने
""".split())


def content_tokens(text: str) -> list[str]:
    """Tokens that carry meaning. Single letters are dropped: in OCR they are mostly noise and in
    captions the letter "a" would count as a match for a variable."""
    return [w for w in tokens(text) if w not in STOP and (len(w) > 1 or w.isdigit())]


def query_tokens(text: str) -> list[str]:
    """A question's tokens without filler; single letters stay (a query can be "P(A|B)").
    If a question is nothing but filler, keep it all rather than search for nothing."""
    t = tokens(text)
    return [w for w in t if w not in STOP or len(t) == 1] or t
