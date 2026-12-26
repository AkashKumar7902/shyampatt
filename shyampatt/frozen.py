"""Every constant that was CHOSEN BY MEASURING, in one place.

Rule: these may only be set from the dev split (`python eval/tune.py` prints the grid and never
opens a held-out lecture). After the tag `frozen-v1` they do not change.
"""
FROZEN_AT = "2026-12-26"
# Set to True in the commit that makes the freeze (eval/PREREGISTRATION.md). Until then eval/run.py
# shows no held-out row and no model reader's score on the public test frames.
FROZEN = True
# The lectures whose questions the numbers below were chosen on. eval/run.py stops if one of them is
# ever marked "heldout" in the catalog.
TUNED_ON = ("ee-basic-electronics", "cs-software-engg", "mech-convective-heat", "math-galois",
            "phys-linear-response", "civil-mechanics-solids")

DENSE_MODEL = "intfloat/multilingual-e5-small"

# score = W_LEX * lex + (1 - W_LEX) * dense, both in 0..1.
# On dev (64 slide lines, Tesseract text) everything from 0.3 to 0.8 gave the same Hit@1; words
# alone and meaning alone were both worse. 0.6 is inside that flat stretch.
W_LEX = 0.6
# lex = (1 - W_STATE) * (this block's word match) + W_STATE * (word match of the whole board).
# 0 to 0.4 made no difference on dev, so it is off. Worth another look once there are questions that
# join two lines of a board; the present ones are single lines.
W_STATE = 0.0

# E5 cosines live in a narrow band (unrelated text is already near 0.75), so raw cosine would
# hardly move the sum. (low, high) maps to 0..1; low is about the median cosine of a random
# question and a random moment, high about that of a question and its own answer.
DENSE_RANGE = {
    "intfloat/multilingual-e5-small": (0.76, 0.92),
    "intfloat/multilingual-e5-base": (0.74, 0.90),
    "BAAI/bge-m3": (0.35, 0.75),
    "bharatgenai/Param2-Embedding-1.4B": (0.2, 0.8),
}

# Best board score below this = "not found" where no second look is possible. It works badly (docs/findings.md):
# the product decides with the second look instead.
# On dev at 0.50: 63 of 64 answerable questions kept, 2 of 70 unanswerable accepted (at 0.35: 29 of 70).
# The answerable ones are lines copied from slides and score higher than a student's own words will,
# so expect fewer kept with real questions, and choose again on dev when those exist.
THRESHOLD = 0.50
# Which reader's text the threshold was chosen on. Shown wherever the threshold is used with
# another reader, because a better reader shifts the scores and the rule must be re-checked.
THRESHOLD_READER = "tesseract"

# ---------- the product's settings, chosen on the six development lectures, 26 December 2026 ----------

# What the boards are read with: (model, prompt, picture). Among Patram's settings this one gave the most
# first-place hits (100 of 204 with captions; the others 96 to 99) and the most symbols on paper.
READING = ("patram", "strict", "prepared")

# The second look (shyampatt/second_look.py). Qwen2.5-VL-7B separated answerable from unanswerable
# questions better than Patram checking its own reading (area under the curve 0.84 against 0.77).
# Five boards gave more right answers than three (103 against 94) at the same cost in false ones.
CHECKER, CHECK_STYLE, CHECK_BOARDS = "qwen", "json", 5

# A board counts when the checker's probability of "yes, it is here" is above the cut-off. One rule set
# them all: at most 10 % of the 175 unanswerable development questions get through. Each search in the
# comparison has its own, so that none is judged at another's setting.
CHECK_CUTS = {"captions": 0.4417, "tesseract": 0.4533, "patram": 0.465, "patram-self": 0.831}
CHECK_CUT = CHECK_CUTS["patram"]

# ---------- GATE final answers, chosen on 149 development videos, 26 December 2026 ----------

# An answer is accepted when both models give the same number on the same frame (the last such frame).
# Patram is asked with the wording that offers "null", Qwen with the plain one. Of nine pairs of wordings
# and five rules this accepted the most videos (108 of 149) with at most 5 % outside the official range (3).
GATE_RULE = "frame"
GATE_WORDING = {"patram": "null", "qwen": "plain"}
