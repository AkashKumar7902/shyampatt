"""The static site: its word search, and the promises about what its data files may hold."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from shyampatt import frozen  # noqa: E402

DATA = ROOT / "web" / "data"
load = lambda name: json.loads((DATA / name).read_text(encoding="utf-8"))  # noqa: E731


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_browser_search():
    r = subprocess.run(["node", ROOT / "tests" / "web_search.mjs"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_checked_answers_follow_the_cut_off():
    c = load("checked.json")
    lectures = {l["lec_id"]: {s["kf"]: s for s in l["states"]} for l in load("corpus.json")["lectures"]}
    assert c["cut"] == frozen.CHECK_CUT
    for q in c["questions"]:
        assert (q["status"] == "found") == bool(q["results"]), q["question"]
        assert 0 < len(q["looked"]) <= frozen.CHECK_BOARDS
        assert not {b["lec"] for b in q["looked"]} & set(q.get("without", []))
        for r in q["results"]:
            assert r["p"] >= round(c["cut"], 3)
            assert {k: r[k] for k in ("lec", "kf", "t")} in q["looked"]
        for r in q["looked"] + ([q["answer"]] if "answer" in q else []):
            s = lectures[r["lec"]][r["kf"]]
            assert s["t0"] <= r["t"] <= s["t1"]


def test_counts_on_the_page_are_those_of_the_evaluation():
    """The site works the answers out again; eval/results/heldout.json is what the evaluation counted."""
    qs = load("checked.json")["questions"]
    text = (ROOT / "eval" / "results" / "heldout.json").read_text()
    rows = {r["label"]: (r["n"], r["m"]) for t in json.loads(text)["tables"] if t["id"] == "E0" for r in t["rows"] if "n" in r}
    ans, none = [q for q in qs if q["answerable"]], [q for q in qs if not q["answerable"]]
    who = "Patram boards + captions: "
    assert rows[who + "shown, and right"] == (sum(q["right"] for q in ans), len(ans))
    assert rows[who + "shown, but the wrong board"] == (sum(q["status"] == "found" and not q["right"] for q in ans), len(ans))
    assert rows[who + "unanswerable question given a result (should be 0)"] == (sum(q["status"] == "found" for q in none), len(none))


def test_a_wrong_answer_says_where_the_right_one_is():
    for q in load("checked.json")["questions"]:
        assert ("answer" in q) == (q["answerable"] and not q["right"]), q["question"]


def test_examples_were_answered_rightly():
    asked = {q["question"]: q for q in load("checked.json")["questions"]}
    examples = [asked[q] for q in load("corpus.json")["examples"]["queries"]]
    assert len(examples) == 4 and all(q["right"] for q in examples)
    assert [q["status"] for q in examples].count("not_found") == 1
    assert {"en", "hi", "hinglish"} == {q["lang"] for q in examples}


def test_gate_page_data():
    g = load("gate.json")
    assert g["questions"] and {q["split"] for q in g["questions"]} == set(g["splits"])
    if "heldout" in g["splits"]:
        assert getattr(frozen, "GATE_RULE", None)
    for q in g["questions"]:
        # no answer area found means no picture at all, never the whole frame
        assert (ROOT / "web" / "gate" / f"{q['id']}.webp").exists() == ("size" in q)
        assert q["official"] and q["state"] in ("match", "differ", "review")
        assert not {"title", "question", "question_sha256"} & set(q)  # the papers are all rights reserved


def test_every_lecture_is_attributed():
    for l in load("corpus.json")["lectures"]:
        assert l["professor"] and l["institute"] and l["licence"] and l["url"].startswith("https://"), l["lec_id"]


def test_no_placeholder_figures():
    assert not list(DATA.glob("*example*"))
    assert "fixture" not in (DATA / "moments.json").read_text(encoding="utf-8")


def test_screens_do_not_talk_about_themselves():
    """No model names and no account of how an answer was made or tested, in any string a visitor sees."""
    words = (ROOT / "web" / "strings.js").read_text(encoding="utf-8")
    shown = "\n".join(line for line in words.split("const tables")[0].splitlines() if not line.lstrip().startswith("//"))
    inside = re.findall(r"(?i)patram|qwen|claude|tesseract|whisper|model|not checked|checked:|unchecked|evaluation|held.out|hackathon|जाँच|मॉडल", shown)
    assert not inside, inside
