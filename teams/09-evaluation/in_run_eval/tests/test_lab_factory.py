"""lab_factory.py (from a comment on #1370): the dry run 2 model as a metric_v1 score_fn. CPU, untrained model ("random-init").

Needs the run's manifest.json and the frozen p1536 tokenizer, so it runs only when both are named:
    MODEL_CONFIG=<manifest.json> TOKENIZER=<tokenizer.json> python -m pytest -q -rs teams/09-evaluation/in_run_eval/tests/test_lab_factory.py
"""
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytestmark = pytest.mark.skipif(not (os.environ.get("MODEL_CONFIG") and os.environ.get("TOKENIZER")),
                                reason="set MODEL_CONFIG (the run's manifest.json) and TOKENIZER (the p1536 tokenizer.json)")


def test_an_untrained_model_scores_near_log_vocab_and_zero_where_not_valid():
    import lab_factory
    score = lab_factory.score_fn_for("random-init", "cpu")
    rng = np.random.default_rng(0)
    inp, tgt = rng.integers(0, 1000, size=(2, 16)), rng.integers(0, 1000, size=(2, 16))
    valid = np.ones((2, 16), dtype=bool)
    valid[1, 10:] = False
    out = score(inp, tgt, valid)
    assert out.shape == (2, 16) and np.isfinite(out).all() and (out[~valid] == 0).all()
    assert abs(float(out[valid].mean()) - math.log(131072)) < 2.0   # an untrained model is close to uniform over its vocabulary
