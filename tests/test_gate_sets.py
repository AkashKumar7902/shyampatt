"""A paper set without an official key must never borrow another set's answers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gate  # noqa: E402


def test_second_set_without_a_key_is_left_out():
    assert gate.sets_without_key({0: 65, 1: 65}, 1) == {1}  # CE 2022
    assert gate.sets_without_key({0: 65, 1: 65}, 2) == set()
    assert gate.sets_without_key({0: 10, 1: 55}, 1) == set()  # General Aptitude, then the subject
    assert gate.sets_without_key({0: 10, 1: 55, 2: 10, 3: 55}, 2) == set()
    assert gate.sets_without_key({0: 64, 1: 3}, 1) == set()  # numbers misread by OCR are not a set
