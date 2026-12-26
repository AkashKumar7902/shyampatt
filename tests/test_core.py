"""The mistakes that would cost a night: a wrong hit rule, a broken interval, moments that swallow a
lecture, text that no longer matches itself, a missing answer that looks like an empty board."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import run  # noqa: E402
from shyampatt import notes, readers, server  # noqa: E402
from shyampatt.index import BM25  # noqa: E402
from shyampatt.search import Searcher  # noqa: E402
from shyampatt.stats import paired_bootstrap, wilson  # noqa: E402
from shyampatt.textnorm import content_tokens, normalise, query_tokens, tokens  # noqa: E402


# ---------- hits ----------

def test_overlap_and_hit():
    m = {"lec": "a", "t0": 100.0, "t1": 130.0, "t": 128.0}
    assert run.hit(m, [["a", 120, 200]])
    assert not run.hit(m, [["b", 120, 200]])  # right time, wrong lecture
    assert not run.hit(m, [["a", 130, 200]])  # only touching
    assert not run.hit(m, [["a", 155, 200]])
    assert run.hit(m, [["a", 155, 200]], 30)
    assert run.hit(m, [["a", 0, 10], ["a", 110, 111]])  # any truth span, however short
    assert not run.hit(m, [])


def test_landing_point_ignores_long_spans():
    m = {"lec": "a", "t0": 0.0, "t1": 3000.0, "t": 2990.0}
    assert run.hit(m, [["a", 100, 200]]) and not run.lands(m, [["a", 100, 200]])


def test_accept_point():
    good, bad, none = {"best": .9, "hit1": True}, {"best": .8, "hit1": False}, {"best": .7, "hit1": False}
    p = run.accept_point([good, bad], [none], 0.75)
    assert (p["accepted"], p["wrong"], p["none_accepted"], p["kept"]) == (2, 1, 0, 2)
    assert run.accept_point([good, bad], [none], 0.5)["wrong"] == 2


# ---------- intervals ----------

def test_wilson():
    lo, hi = wilson(8, 10)
    assert (round(lo, 3), round(hi, 3)) == (0.490, 0.943)  # published value
    assert wilson(0, 10)[0] == 0 and 0.27 < wilson(0, 10)[1] < 0.29
    assert wilson(0, 0) == (0.0, 1.0)


def test_paired_bootstrap():
    r = paired_bootstrap([1, 1, 1, 0] * 20, [0, 1, 0, 0] * 20)
    assert r["diff"] == 0.5 and r["low"] > 0.3 and r["n"] == 80
    wide = paired_bootstrap([1] * 20 + [0] * 20, [0] * 40, ["x"] * 20 + ["y"] * 20)
    assert wide["low"] == 0 and wide["high"] == 1  # two lectures that disagree: anything is possible


# ---------- text ----------

def test_latex_unicode_and_plain_meet():
    assert normalise(r"\int_0^1 x_1\,dx") == normalise("∫ 0 1 x₁ dx") == "int 0 1 x 1 dx"
    assert normalise(r"\left(\dfrac{a}{b}\right)") == "frac a b"
    assert normalise(r"$2\pi r$") == "2 pi r" == normalise("2πr")
    assert normalise(r"\mathbf{A}\mathbf{x} = \mathbf{b}") == "a x b"
    assert normalise(r"\leftarrow") == "leftarrow"  # not eaten by \left
    assert normalise("𝑥 ﬁle 1,000 3.14") == "x file 1000 3.14"
    assert normalise("a <b and c> d [unclear]") == "a b and c d"
    assert normalise("<table><tr><td>Speed</td><td>5</td></tr></table>") == "speed 5"


def test_devanagari_words_stay_whole():
    assert tokens("मैट्रिक्स का व्युत्क्रम क्या है।") == ["मैट्रिक्स", "का", "व्युत्क्रम", "क्या", "है"]
    assert content_tokens("मैट्रिक्स का व्युत्क्रम क्या है।") == ["मैट्रिक्स", "व्युत्क्रम"]
    assert tokens("अध्याय १२") == ["अध्याय", "12"]


def test_query_of_only_filler_survives():
    assert query_tokens("what is this") == ["what", "is", "this"]


# ---------- blocks and de-duplication ----------

def test_parse_blocks():
    md = "# Title\nsome text\n\n$$\nE = mc^2\n$$\n- one\n- two\n\n| a | b |\n|---|---|\n| 1 | 2 |\nafter\n<table><tr><td>x</td></tr></table>\n$x=1$"
    assert [b["kind"] for b in notes.parse_blocks(md)] == ["heading", "text", "formula", "list", "table", "text", "table", "formula"]
    cut = notes.parse_blocks("$$ a + b\nmore\n\nplain words")  # "$$" never closed: must not swallow the page
    assert [b["kind"] for b in cut] == ["formula", "text"]


def _frames(states, step=30.0):
    out = []
    for i, lines in enumerate(states):
        kf = {"idx": i, "t0": i * step, "t1": (i + 1) * step, "t": (i + 1) * step - 1}
        out.append((kf, [{"kind": "text", "md": x, "plain": normalise(x)} for x in lines]))
    return out


def test_accumulating_board_is_kept_once():
    a, b, c = "Laplace transform of f", "F(s) equals integral of f times exp", "Region of convergence"
    es, _ = notes.dedupe(_frames([[a], [a, b], [a, b.replace("integral", "lntegral"), c], ["A new clean board"]]))
    assert [(e["t0"], e["t1"], e["kfs"]) for e in es] == [(0, 90, [0, 1, 2]), (30, 90, [1, 2]), (60, 90, [2]), (90, 120, [3])]
    assert es[1]["kf"] == 2 and "lntegral" in es[1]["md"]  # text and picture come from the same frame


def test_return_after_a_gap_is_a_new_moment():
    a = "Definition of a group"
    es, _ = notes.dedupe(_frames([[a], ["Other writing here"], ["More other things"], ["Still not it"], [a]]))
    assert [(e["t0"], e["t1"]) for e in es if e["md"] == a] == [(0, 30), (120, 150)]


def test_examples_with_other_numbers_are_not_merged():
    assert notes.similar("solved example number 3", "solved example number 4") < notes.SAME
    assert notes.similar("thrust variation at constant air mass flow", "thrust variation with variable air mass flow") < notes.SAME
    assert notes.similar("requirements analysis and specification", "requirernents analysis and specificatlon") >= notes.SAME


def test_running_footer_is_dropped_and_logo_is_noise():
    es, dropped = notes.dedupe(_frames([[f"{'abcdefghij'[i] * 6} {'klmnopqrst'[i] * 6} slide", "Prof X, Dept of Y"] for i in range(10)]))
    assert dropped == 1 and len(es) == 10
    assert notes.is_noise("text", "nptel") and notes.is_noise("text", "12 40") and notes.is_noise("text", "i")
    assert not notes.is_noise("text", "nptel offers this course on heat") and not notes.is_noise("text", "y m x c", "y = m x + c")
    assert notes.is_noise("text", "ep 2 5 7 9 o", "ep 2 -5-7-9-O") and notes.is_noise("text", "iit kharagpur nptel online certification courses")


# ---------- search ----------

def _m(i, text, kf=0, source="board"):
    return {"id": f"L:{i}:0", "lec": "L", "kf": kf if source == "board" else None, "t0": kf * 10, "t1": kf * 10 + 10, "t": kf * 10, "source": source,
            "reader": "tesseract" if source == "board" else "captions", "prompt": None, "kind": "text", "md": text,
            "plain": normalise(text), "kfs": [kf] if source == "board" else []}


def test_bm25_is_a_share_of_the_question():
    b = BM25([["bayes", "theorem"], ["merge", "sort"], ["quick", "sort"]])
    s = b.score(["bayes", "theorem"])
    assert 0.9 < s[0] <= 1 and s[1] == 0
    assert b.score(["bayes", "zebra"])[0] < 0.5  # a word nobody wrote counts against the match


def test_one_board_appears_once_and_filters_work():
    s = Searcher([_m(0, "merge sort cost", 0), _m(1, "merge sort memory", 0), _m(2, "sort by heap", 1), _m(3, "now merge sort", source="speech")], model=None)
    r = s.rank("merge sort", sources="board")
    assert [s.m[x["i"]]["kf"] for x in r] == [0, 1] and len(r[0]["also"]) == 1
    assert {s.m[x["i"]]["source"] for x in s.rank("merge sort", sources="speech")} == {"speech"}
    assert s.search("zebra crossing")["status"] == "not_found"
    assert s.rank("merge sort", exclude=("L",)) == []


# ---------- readers ----------

def test_missing_patram_answers_are_counted(tmp_path, monkeypatch):
    from PIL import Image
    d = tmp_path / "x" / "keyframes"
    d.mkdir(parents=True)
    for i in range(3):
        Image.new("RGB", (8, 8), (i, 0, 0)).save(d / f"{i}.jpg")
    (tmp_path / "x" / "keyframes.json").write_text(__import__("json").dumps([{"idx": i, "t": i, "t0": i, "t1": i + 1, "file": f"keyframes/{i}.jpg"} for i in range(3)]))
    monkeypatch.setattr(readers, "LECTURES", tmp_path)
    monkeypatch.setattr(readers.patram, "CACHE", tmp_path / "cache")
    monkeypatch.delenv("PATRAM_URL", raising=False)
    r = readers.read_lecture("x", "patram", "board")
    assert r["missing"] == [0, 1, 2] and r["readings"] == {}
    ms, rep = notes.board_moments("x", "patram", "board")
    assert ms == [] and rep["missing"] == 3 and rep["reader"] == "patram-1.5"
    with pytest.raises(readers.NotCached):
        readers.read_keyframe("x", readers.keyframes("x")[0], "patram", "board")


def test_answer_status_rule():
    assert server.answer_status("Not found.") == server.answer_status("**not found**") == "not_found"
    assert server.answer_status(" ") == "failed"
    assert server.answer_status("404 Not Found is an HTTP status") == "answered" == server.answer_status("हाँ") == server.answer_status("$x=1$")


def test_cache_key_scheme_is_unchanged():
    from shyampatt import reader
    want = "5b00eee131a8ee0d2dbab84f0b67f07d02ab43932719b3be2a4bfde793a8ea1d"
    assert reader._key([b"abc", b"def"], "p", 2048) == want
    hashes = [__import__("hashlib").sha256(x).hexdigest() for x in (b"abc", b"def")]
    assert reader.key_for_hashes(hashes, "p", 2048) == want


def test_looped_answer_is_not_read():
    loop = "a title\n" + "same line\n" * 20
    assert readers.looped({"finish": "length", "text": loop})
    assert not readers.looped({"finish": "stop", "text": loop})
    assert not readers.looped({"finish": "length", "text": "\n".join(f"line {i}" for i in range(20))})


def test_unlisted_lecture_is_an_error():
    import splits
    with pytest.raises(SystemExit):
        splits.of("no-such-lecture")


def test_clean_up_drops_descriptions_and_keeps_writing():
    raw = ('```markdown\n<img alt="NPTEL logo"/>The logo for NPTEL is in the corner.\n\nA man in a shirt is standing.\n\n'
           '# Ohm law [Figure: a circuit]\n<math display="block">V = IR</math>\nA person writes a program\n```')
    got = readers.clean(raw)
    assert got == "# Ohm law  \n$$V = IR$$\nA person writes a program"


def test_handwriting_tokens():
    import handwriting as h
    a = h.counts(r"Heat flux $q = \frac{\partial T}{\partial x}$ [hidden]", "heat FLUX q = ∂T/∂x")
    assert a["words"] == (2, 2, 2) and a["symbols"][0] == a["symbols"][1] == a["symbols"][2]
    assert h.counts("$U$ $\\partial$", "u d")["symbols"][0] == 0
    assert h.counts("$U$ $\\partial$", "u d", lenient=True)["symbols"][0] == 2


def test_interval_resamples_whole_groups():
    lo, hi = run.cluster_ci([1, 1, 1, 0, 0, 0], ["a"] * 6, ["g"] * 3 + ["h"] * 3)
    assert lo == 0.0 and hi == 1.0  # two independent things, not six
