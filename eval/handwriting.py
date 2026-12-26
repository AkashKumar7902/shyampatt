"""Score readings against the handwriting key (eval/keys/hand_key.json): words and mathematical
symbols apart, recall and precision.

The key was drafted from the pictures alone by two closed models; `checked_by` says how many frames a
person has gone through. Key and reading go through the same `split_tokens`.

WHAT COUNTS AS WHAT (by the token itself, not by whether it stood between $ signs, so that a reader is
not punished for writing mathematics without them):
  words    runs of 3 or more letters, and the common 2-letter English words; case ignored
  symbols  single letters (other 2-letter runs are split: "dx" = d, x), numbers, Greek letters and
           LaTeX commands by name, operators and primes; case kept
Layout is dropped first: \\left, \\mathrm, \\text, accents (\\dot, \\bar ...), spacing, braces, ^ and _.
\\frac{a}{b} becomes a / b. [hidden] and [unclear] are removed from both sides.
"lenient" rows also read ∂ as d and U as u. They are printed beside the strict rows, never instead.
"""
from __future__ import annotations

import html
import json
import re
import unicodedata
from collections import Counter

from shyampatt import readers

KEY = readers.ROOT / "eval" / "keys" / "hand_key.json"

_MARKS = re.compile(r"\[\s*(?:hidden|unclear)\s*\]", re.I)
_TAGS = re.compile(r"</?(?:table|thead|tbody|tr|td|th|br|hr|p|sub|sup|i|em|strong|ul|ol|li|h[1-6]|math|div|span|u|b)\b[^<>]*>", re.I)
_LAYOUT = ("left right big Big bigg Bigg bigl bigr middle quad qquad displaystyle textstyle limits nolimits mathbf mathrm "
           "mathit mathsf mathcal mathbb mathscr boldsymbol bm text textbf textit textrm operatorname mbox hbox rm bf it "
           "hspace vspace hline nonumber dot ddot hat widehat bar overline underline vec tilde widetilde boxed underbrace "
           "overbrace").split()
_LAYOUT_RE = re.compile(r"\\(?:%s)(?![a-zA-Z])\*?" % "|".join(_LAYOUT))
_ENV = re.compile(r"\\(?:begin|end)\s*\{[a-zA-Z]+\*?\}(?:\{[lcr|\s]*\})?")
_FRAC = re.compile(r"\\[dt]?frac\s*\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}")
_ALIAS = {"le": "leq", "ge": "geq", "ne": "neq", "to": "rightarrow", "longrightarrow": "rightarrow", "implies": "Rightarrow",
          "varepsilon": "epsilon", "vartheta": "theta", "varphi": "phi", "iint": "int", "oint": "int", "cdot": "",
          "cdots": "", "ldots": "", "dots": "", "vdots": "", "infin": "infty"}
_FUNCTIONS = {"sin", "cos", "tan", "cot", "sec", "log", "ln", "exp", "lim", "max", "min", "det", "const"}
_UNICODE = {"∫": "int", "∮": "int", "∑": "sum", "∏": "prod", "√": "sqrt", "∂": "partial", "∇": "nabla", "∞": "infty",
            "≤": "leq", "≥": "geq", "≠": "neq", "≈": "approx", "∈": "in", "∪": "cup", "∩": "cap", "⊂": "subset",
            "⊆": "subseteq", "→": "rightarrow", "⇒": "Rightarrow", "←": "leftarrow", "∀": "forall", "∃": "exists",
            "±": "pm", "×": "times", "÷": "/", "−": "-", "⋅": " ", "·": " ", "′": "'", "’": "'"}
_GREEK = dict(zip("αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩ",
                  ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau upsilon phi "
                   "chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Phi Psi Omega").split()))
_NAMES = str.maketrans({k: f" \\{v} " for k, v in _GREEK.items()} |
                       {k: (f" \\{v} " if v.isalpha() else v) for k, v in _UNICODE.items()})
_TOKEN = re.compile(r"\\[a-zA-Z]+|[^\W\d_]+|\d+(?:\.\d+)?|[=+\-/<>'|!%]")
_SHORT_WORDS = {"of", "is", "at", "to", "as", "if", "by", "so", "we", "in", "on", "an", "be", "or", "it", "no", "do",
                "up", "us", "my", "he"}


def split_tokens(text: str, lenient: bool = False) -> tuple[Counter, Counter]:
    """(words, symbols) of a key line or a reading."""
    t = _TAGS.sub(" ", _MARKS.sub(" ", text))
    t = unicodedata.normalize("NFKC", html.unescape(t)).translate(_NAMES)
    t = re.sub(r"^\s*(?:[-*+]|#{1,6})\s+", " ", t, flags=re.M)        # list bullets and headings
    t = re.sub(r"^[\s|:-]+$", " ", t, flags=re.M)                      # rules and table separator rows
    t = re.sub(r"(?m)^\s*\|.*\|\s*$", lambda m: m.group(0).replace("|", " "), t)
    t = _LAYOUT_RE.sub(" ", _ENV.sub(" ", t))
    for _ in range(3):  # nested fractions
        t = _FRAC.sub(lambda m: f" {m.group(1)} / ", t)
    t = re.sub(r"\\[,;:!> ]|\\\\|[{}^_$&~*`]", " ", t)
    t = re.sub(r"\\prime(?![a-zA-Z])", "'", t)
    t = re.sub(r"(?<=[^\W\d_]{3})-(?=[^\W\d_]{3})|[—–]|-{2,}", " ", t)  # a hyphen or dash is not a minus
    words, symbols = Counter(), Counter()
    for tok in _TOKEN.findall(t):
        if tok.startswith("\\"):
            name = _ALIAS.get(tok[1:], tok[1:])
            if name in _FUNCTIONS:
                words[name] += 1
            elif name:
                symbols["d" if lenient and name == "partial" else name] += 1
        elif tok.isalpha() and (len(tok) >= 3 or tok.lower() in _SHORT_WORDS):
            words[tok.casefold()] += 1
        elif tok.isalpha():
            for c in tok:
                symbols["u" if lenient and c == "U" else c] += 1
        else:
            symbols[tok] += 1
    return words, symbols


def key() -> dict:
    return json.loads(KEY.read_text())


def key_text(frame: dict) -> str:
    return "\n".join(frame["lines"] + frame["labels"])


def counts(truth: str, read: str, lenient: bool = False) -> dict:
    """{"words": (matched, in key, read), "symbols": ...} for one frame."""
    k, r = split_tokens(truth, lenient), split_tokens(read, lenient)
    return {name: (sum((a & b).values()), sum(a.values()), sum(b.values())) for name, a, b in zip(("words", "symbols"), k, r)}
