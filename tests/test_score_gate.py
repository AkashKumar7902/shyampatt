"""The GATE score rests on turning a copied answer into a number, so that step is tested on its own."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import score_gate as g  # noqa: E402


@pytest.mark.parametrize("text, want", [
    ("0.9", 0.9), ("47.9 kJ/mol", 47.9), ("= 0.63", 0.63), ("1/2 = 0.5", 0.5), ("0.5 = 1/2", 0.5), ("1/2", 0.5),
    (r"\frac{3}{4}", 0.75), (r"-\frac{3}{4}", -0.75), ("243 - 48 = 195", 195), ("E = 47902.2 J/mol ≈ 47.9 kJ/mol", 47.9),
    (r"2.5 \times 10^{-3}", 0.0025), ("0.53×10^-6 m", 0.53e-6), ("1,200 N", 1200), ("−4", -4), ("- 4 V", -4),
    (r"$14.95\,\text{Amps}$", 14.95), (".25", 0.25), ("x = 3 m/s", 3), ("no answer", None), ("", None), (None, None),
    ("25 N/mm", 25),
])
def test_number(text, want):
    got = g.number(text)
    assert got is None if want is None else got == pytest.approx(want)


@pytest.mark.parametrize("text, want", [
    ('{"final_answer": "0.9"}', "0.9"), ('```json\n{"final_answer": "47.9 kJ/mol"}\n```', "47.9 kJ/mol"),
    ('{"final_answer": null}', None), ('{"final_answer": "null"}', None), ('{"final_answer": 5}', "5"),
    (r'{"final_answer": "\frac{1}{2}"}', r"\frac{1}{2}"), ("I cannot see one", None), ("", None),
])
def test_answer_of(text, want):
    assert g.answer_of(text) == want


def r(v, written=()):
    return {"said": str(v), "value": v, "written": set(written)}


def test_rules_send_doubt_to_a_person():
    mine, other = [r(None), r(5.0, {5.0}), r(None)], [r(5.0), r(6.0)]
    assert g.decide("last", mine, other)["value"] == 5.0  # a later frame without an answer does not erase it
    assert g.decide("twice", mine, other) is None
    assert g.decide("backed", mine, other)["value"] == 5.0
    assert g.decide("two", mine, other) is None  # the other model ends on 6
    assert all(g.decide(x, [r(None)], other) is None for x in g.RULES)
    assert g.decide("frame", [r(5.0), r(7.0), r(None)], [r(5.0), r(8.0), r(2.0)])["value"] == 5.0  # agreed one frame earlier
    assert g.decide("frame", [r(5.0), r(6.0)], [r(6.0), r(5.0)]) is None  # the same numbers, but never on the same frame


def test_choice_prefers_coverage_only_among_safe_rules():
    rows = {"last": {"inside": 80, "outside": 20}, "twice": {"inside": 40, "outside": 1}, "two": {"inside": 58, "outside": 2}}
    assert g.choose(rows) == "two"
    assert g.choose({"last": {"inside": 80, "outside": 20}, "twice": {"inside": 9, "outside": 1}}) == "twice"


def test_inside_uses_every_official_range():
    assert g.inside(0.9, {"ranges": [[0.89, 0.91]]}) and not g.inside(0.92, {"ranges": [[0.89, 0.91]]})
    assert g.inside(-2, {"ranges": [[2, 2], [-2, -2]]})


def test_a_power_of_ten_may_stand_in_the_blank():
    q = {"ranges": [[200, 210]]}
    assert g.front("205 \u00d7 10^6 J") == 205 and g.front("205 MJ") is None
    assert g.right({"value": g.number("205 x 10^6 J"), "front": g.front("205 x 10^6 J")}, q)
    assert not g.right({"value": 2050.0, "front": None}, q)  # a slipped decimal point stays wrong


def test_an_unread_video_stops_the_scoring(monkeypatch):
    """It once passed for "sent to a person", which would have looked like caution."""
    monkeypatch.setattr(g, "frames", lambda q: [{"file": "0.jpg"}])
    with pytest.raises(g.reader.NotCached):
        g.reading({"id": "no such video"}, "patram")


def test_the_reported_rows_use_the_frozen_rule_and_wordings():
    label, mine, other, rule = g.ROWS[0]
    assert rule == g.frozen.GATE_RULE and dict([mine, other]) == g.frozen.GATE_WORDING
