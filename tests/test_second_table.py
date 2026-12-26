"""The headline table must not count the board next to the right one."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import second  # noqa: E402


def test_the_next_board_is_not_right():
    q = {"truth": [["lec", 100, 160]]}
    assert second.right(q, "lec", {"t0": 100, "t1": 160})
    assert second.right(q, "lec", {"t0": 0, "t1": 500, "visible": [[0, 50], [150, 170]]})
    assert not second.right(q, "lec", {"t0": 160, "t1": 220})  # starts as the right one ends
    assert not second.right(q, "lec", {"t0": 40, "t1": 100})
    assert not second.right(q, "lec", {"t0": 0, "t1": 500, "visible": [[0, 50], [300, 400]]})  # away at that time
    assert not second.right(q, "other", {"t0": 100, "t1": 160})
