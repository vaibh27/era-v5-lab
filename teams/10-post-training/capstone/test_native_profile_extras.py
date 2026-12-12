"""V7-PT-003 / V8-PT-001: the run's performance controls come from its own train config, limited to the allowlist. The workload identity is no longer
read from a hand-written file: the producer derives it from the run's artifacts (test_profile_report_identity.py)."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import native_profile as np_  # noqa: E402


def test_the_controls_come_from_the_train_config_and_only_the_allowlisted_ones():
    train = {"micro_rows": 4, "head_checkpoint": True, "sampler_max_rows": 32, "lr": 0.1, "k": 8}
    assert np_.controls_from_train(train) == {"micro_rows": 4, "head_checkpoint": True, "sampler_max_rows": 32}
    assert np_.controls_from_train({"lr": 0.1}) == {}


def test_a_hand_written_workload_file_is_no_longer_a_way_to_make_a_profile():
    assert not hasattr(np_, "profile_extras")
