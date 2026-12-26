"""The word-spotting benchmark: the query rules, the scoring, and the committed files. The mistakes
guarded against: a wrong word becoming a query, a frame that was never read scored as a blank one,
and committed queries that no longer match the rule that claims to have made them."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval"), str(ROOT / "scripts")]

import make_lvdb_retrieval as make  # noqa: E402
import score_lvdb_retrieval as score  # noqa: E402
from shyampatt import bench  # noqa: E402


def box(word, x, y, w=60, h=20):
    return (word, x, y, x + w, y + h)


# ---------- making queries ----------

def test_reading_order_and_neighbours():
    boxes = [box("delta", 80, 42), box("beta", 80, 12), box("alpha", 0, 10), box("gamma", 0, 40),
             box("faraway", 900, 41), box("bottom", 0, 300)]
    assert [[b[0] for b in line] for line in make.reading_lines(boxes)] == [
        ["alpha", "beta"], ["gamma", "delta", "faraway"], ["bottom"]]
    pairs = {(a[0], b[0]) for a, b in make.neighbours(boxes)}
    # side by side, or end of one line to the start of the line just below; nothing across a big gap
    assert pairs == {("alpha", "beta"), ("beta", "gamma"), ("gamma", "delta")}


def test_toolbar_strip():
    boxes = [box("insert", 0, 5, h=20), box("lattice", 0, 60)]
    assert [b[0] for b in make.below_toolbar(boxes, 1000)] == ["lattice"]


def test_query_rules():
    frames = [f"lvdb/test/1/v{i // 2}/f{i:02d}" for i in range(40)]  # two frames per video
    boxes = {f: [box("common", 0, 100)] for f in frames}
    boxes[frames[0]] += [box("lattice", 0, 0), box("vector", 80, 0), box("excharge", 0, 200),
                         box("volubly", 0, 300), box("cell", 0, 400)]
    boxes[frames[1]] += [box("lattice", 0, 0), box("vector", 80, 0), box("excharge", 0, 200)]
    known = {"common", "lattice", "vector", "volubly", "cell"}
    confirmed = make.confirmed_words(make.token_sets(boxes))
    queries = make.make_queries({"paper": frames}, boxes, known, confirmed, per_type=10)
    # "excharge": not a word. "volubly": on one frame only. "cell": short. "common": on every frame.
    assert sorted(q["text"] for q in queries) == ["lattice", "lattice vector", "vector"]
    for q in queries:
        assert q["relevant"] == frames[:2] and q["source"] in q["relevant"] and q["n_relevant"] == 2


# ---------- scoring ----------

def query(qid, text, relevant, medium="paper"):
    return {"qid": qid, "text": text, "relevant": relevant, "medium": medium, "type": "word",
            "video": f"v/{qid}", "course": qid}


def test_only_frames_holding_a_query_word_are_returned():
    index = score.BM25({"a": ["lattice", "vector"], "b": ["lattice"] + ["noise"] * 20, "c": ["noise"], "d": []})
    assert index.search(["lattice"]) == ["a", "b"]
    assert index.search(["absent"]) == []
    m = score.query_metrics(["x", "y", "a"], {"a", "z"})
    assert (m["hit@1"], m["hit@5"], m["recall@10"], round(m["mrr@10"], 3)) == (0, 1, 0.5, 0.333)


def test_a_frame_not_read_is_left_out_not_blank():
    corpus = ["a", "b", "c"]
    queries = [query("1", "lattice", ["a"]), query("2", "vector", ["b"]), query("3", "phonon", ["c"])]
    full = {"a": "lattice", "b": "vector", "c": ""}  # "" is an answer: read, nothing seen
    part = {"a": "lattice", "b": "vector"}           # c was never read
    r = score.evaluate(full, queries, corpus)
    assert (r["n_frames"], r["n_queries"], r["n_empty_frames"], r["missing_frames"]) == (3, 3, 1, [])
    assert r["sets"]["overall"]["metrics"]["hit@1"]["value"] == pytest.approx(2 / 3)
    r = score.evaluate(part, queries, corpus)
    assert (r["n_frames"], r["n_queries"], r["n_queries_dropped"], r["missing_frames"]) == (2, 2, 1, ["c"])
    both = score.compare(full, part, queries, corpus)  # c leaves the comparison for BOTH readers
    assert both["excluded_frames"] == ["c"] and both["n_queries"] == 2
    d = both["sets"]["overall"]["hit@1"]
    assert (d["a"], d["b"], d["diff"]) == (1, 1, 0)


def test_paired_difference_has_the_right_sign():
    corpus = ["a", "b"]
    queries = [query("1", "lattice", ["a"]), query("2", "vector", ["b"])]
    d = score.compare({"a": "", "b": ""}, {"a": "lattice", "b": "vector"}, queries, corpus)
    assert d["sets"]["overall"]["hit@1"]["diff"] == 1  # second file minus first


# ---------- the committed files ----------

def test_committed_corpus_and_queries_hang_together():
    corpus, queries = set(bench.lvdb_corpus_ids()), bench.lvdb_retrieval_queries()
    assert len(corpus) == 800 and set(bench.load_sample_ids("lecturevideodb")["ids"]) <= corpus
    assert len({frozenset(q["text"].split()) for q in queries}) == len(queries)
    for q in queries:
        words = q["text"].split()
        assert len(set(words)) == len(words) == (1 if q["type"] == "word" else 2)
        assert all(len(w) >= 5 and w.isalpha() for w in words)
        assert q["source"] in q["relevant"] and set(q["relevant"]) <= corpus
        assert q["n_relevant"] == len(q["relevant"])
    kind = {f"lvdb/{r}": k for r, k in bench.lvdb_kinds().items()} if bench.LVDB_ROOT.exists() else {}
    for q in queries if kind else []:
        assert q["own_medium_only"] == all(kind[f] == q["medium"] for f in q["relevant"])


@pytest.mark.skipif(not (bench.LVDB_ROOT / "Frames").exists() or not make.DICTIONARY.exists(),
                    reason="needs the downloaded dataset and the system word list")
def test_committed_queries_are_what_the_rule_makes():
    def boxes_of(f):
        return bench.lvdb_boxes(bench.LVDB_ROOT / "Frames" / f"{f.removeprefix('lvdb/')}.xml")

    corpus = make.draw_corpus()
    ids = sorted(f for frames in corpus.values() for f in frames)
    assert ids == bench.lvdb_corpus_ids()
    boxes = {f: boxes_of(f) for f in ids}
    content = dict(boxes)
    for f in corpus["whiteboard"]:
        with make.Image.open(bench.LVDB_ROOT / "Frames" / f"{f.removeprefix('lvdb/')}.png") as image:
            content[f] = make.below_toolbar(boxes[f], image.height)
    every = make.token_sets({f"lvdb/{r}": boxes_of(f"lvdb/{r}") for r in bench.lvdb_list("test")})
    made = make.make_queries(corpus, boxes, make.dictionary(), make.confirmed_words(every), content_boxes=content)
    assert made == bench.lvdb_retrieval_queries()
