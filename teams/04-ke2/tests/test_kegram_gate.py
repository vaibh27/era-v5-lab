"""T04 R1: the KE-gram gate (teams/04-ke2/kegram_gate) passes on CPU, at a small synthetic table and at the p1536 table.

Width and depth are inputs: KE2_KEGRAM_D_MODEL, KE2_KEGRAM_N_LAYER, KE2_KEGRAM_BATCH, KE2_KEGRAM_SEQ (defaults keep the suite
fast; the PR log is the CLI run at the briefing's numbers). KE2_V5_REVIEW points at a review checkout; without it the pinned copy runs.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kegram_gate"))

from kegram_gate import DEFAULT_TABLE, GATED, GateConfig, run

pytestmark = pytest.mark.no_kronecker


def _env(name, default):
    return int(os.environ.get(name, default))


def _assert_gate(report):
    failed = {k: {kk: vv for kk, vv in report[k].items() if kk not in ("params", "parameters")} for k in GATED if not report[k]["pass"]}
    assert not failed, failed
    assert report["overall"]["pass"]


@pytest.mark.parametrize("kegram_n", [2, 3])
def test_small_synthetic_table(kegram_n):
    cfg = GateConfig(d_model=64, n_layer=4, kegram_n=kegram_n, batch=2, seq=16, table=None, vocab=300, speed_steps=1)
    _assert_gate(run(cfg))


@pytest.mark.skipif(not DEFAULT_TABLE.is_file(), reason="p1536 raw byte table not in this checkout")
def test_p1536_table_at_configured_width_and_depth():
    cfg = GateConfig(d_model=_env("KE2_KEGRAM_D_MODEL", 256), n_layer=_env("KE2_KEGRAM_N_LAYER", 8),
                     batch=_env("KE2_KEGRAM_BATCH", 2), seq=_env("KE2_KEGRAM_SEQ", 64), speed_steps=1)
    report = run(cfg)
    assert report["source"]["V"] == 131072 and report["config"]["D"] == 8192
    _assert_gate(report)
