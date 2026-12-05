"""T04 R1: the layer-attention gate (teams/04-ke2/kegram_gate/lattn_gate.py) passes on CPU, single head and 4 heads.

Width and depth are inputs: KE2_LATTN_D_MODEL, KE2_LATTN_N_LAYER (defaults keep the suite fast). KE2_V5_REVIEW points at a review
checkout; without it the pinned copy of lattn.py (402885f) runs.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kegram_gate"))

from lattn_gate import GATED, LattnConfig, run

pytestmark = pytest.mark.no_kronecker


@pytest.mark.parametrize("n_heads", [1, 4])
def test_lattn_gate(n_heads):
    cfg = LattnConfig(d_model=int(os.environ.get("KE2_LATTN_D_MODEL", "64")), n_layer=int(os.environ.get("KE2_LATTN_N_LAYER", "6")),
                      n_heads=n_heads, batch=2, seq=16, speed_steps=1)
    report = run(cfg)
    failed = {k: report[k] for k in GATED if not report[k]["pass"]}
    assert not failed, failed
    assert report["overall"]["pass"]
