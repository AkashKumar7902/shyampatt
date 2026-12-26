"""The second look must never turn a doubtful answer into a result."""
import pytest

from shyampatt import second_look as s


@pytest.mark.parametrize("text, shown, line", [
    (r'{"shown": true, "line": "\frac{a}{b} = \theta"}', True, r"\frac{a}{b} = \theta"),  # json.loads would corrupt both
    (r'{"shown": true, "line": "\\frac{a}{b}"}', True, r"\frac{a}{b}"),
    ('```json\n{"shown": "yes", "line": "V = IR"}\n```', True, "V = IR"),
    ('{"line": "V = IR", "shown": true}', True, "V = IR"),
    ('{"shown": false, "line": null}', False, None),
    ('{"shown": true, "line": null}', False, None),  # yes, but nothing copied: not shown
    ('{"shown": true, "line": "null"}', False, None),
    ("true", False, None),
    ("", False, None),
])
def test_json_answers(text, shown, line):
    assert s.parse(text, "json") == {"shown": shown, "line": line}


@pytest.mark.parametrize("text, shown", [("NOT ON THIS BOARD", False), ("Not on this board.", False), ("", False), ("$V=IR$", True)])
def test_copied_answers(text, shown):
    assert s.parse(text, "copy")["shown"] is shown


def test_support_is_the_share_of_the_line_seen_before():
    assert s.support("charge is conserved", "Total charge is conserved here") == 1.0
    assert s.support("charge vanishes", "Total charge is conserved here") == 0.5
    assert s.support(None, "anything") == 0.0


def test_a_question_with_braces_does_not_break_the_prompt():
    for style in s.PROMPTS:
        assert "{x : x > 0}" in s.prompt("the set {x : x > 0}", style)
