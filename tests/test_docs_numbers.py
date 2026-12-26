"""Every "N of M" in the README and the write-up must be printed by eval/run.py (eval/results/heldout.txt).

A number typed by hand into a document is the easiest thing to get wrong and the first thing a reader checks.
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PRINTED = set(re.findall(r"(\d+) of (\d+)", re.sub(r" +", " ", (ROOT / "eval" / "results" / "heldout.txt").read_text())))
# Counts of something else than a printed rate, each with where it comes from.
OTHER = {("13", "20"): "8 + 5 of the causes in table E8b", ("4", "12"): "data/lectures/catalog.json, youtube_licence",
         ("14", "513"): "12 + 2 + 0 looped readings in table E5", ("73", "204"): "204 less the 112 right and 19 wrong shown in E0"}


@pytest.mark.parametrize("name", ["README.md", "docs/writeup.html", "docs/deck.html", "docs/submission.md", "scripts/film.mjs"])  # slides and film captions too
def test_counts_in_documents_are_printed_by_the_evaluation(name):
    text = re.sub(r"<[^>]+>|\*\*", " ", (ROOT / name).read_text())
    found = set(re.findall(r"\b(\d+) of (?:the )?(\d+)\b", text))
    assert len(found) >= (2 if name.endswith((".mjs", "submission.md")) else 8 if "deck" in name else 10)  # not a pattern that quietly matches nothing
    assert not {x for x in found if x not in PRINTED and x not in OTHER}


def test_sums_behind_the_other_counts():
    said = re.sub(r" +", " ", (ROOT / "eval" / "results" / "heldout.txt").read_text())
    causes = [int(n) for n in re.findall(r"of the rule's wrong answers: [^\n]*? (\d+) of 20 ", said)]
    assert sum(causes) == 20 and causes[2] + causes[3] == 13
    looped = [int(n) for n in re.findall(r"Patram 1\.5 \(strict prompt, prepared\): not read, answer looped \(\w+\) (\d+) of", said)]
    assert sum(looped) == 14 and looped[0] == 12
    assert 112 + 19 + 73 == 204
