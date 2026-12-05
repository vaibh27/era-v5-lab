"""Team 4's check of kas_v10 with vocabulary dropout on (handoff/kas_v2_speed/check_kas_v10_dropout.py).

The float64 reference with a row mask is Team 6's KASHead.forward(h, keep) in training mode; these tests show that
chunking it changes nothing, that it equals the head's own masked cross-entropy, and that a dropped row gets no tok_u
gradient. On CUDA the script runs end to end at a small shape: the kernel's own mask draw gives the keep arm's bits,
dropped rows get zero gradient, and every arm repeats bit for bit. (The loss gate is TSAI's at N 8,192, not here.)
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

SPEED = Path(__file__).resolve().parents[1] / "handoff" / "kas_v2_speed"
pytestmark = pytest.mark.no_kronecker


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def drop():
    return _load(SPEED / "check_kas_v10_dropout.py", "check_kas_v10_dropout")


@pytest.fixture(scope="module")
def spec(drop):
    ctx = drop.CHECK.load_context(drop.REPO, "cpu")
    return drop.REF.make_spec(ctx, table=False, d=32, n=8)


@pytest.fixture(scope="module")
def keep(spec):
    k = torch.ones(spec["shape"]["V"], 1, dtype=torch.bool)
    k[[0, 3, 7, 11]] = False  # four dropped rows
    return k


def test_masked_reference_chunked_equals_one_piece(drop, spec, keep):
    r = drop.masked_chunking_check(spec, keep, 2, n=8)
    assert r["pass"], r


def test_masked_reference_is_the_heads_masked_cross_entropy(drop, spec, keep):
    head = drop.REF._head(spec, spec["t6"].KASHead, torch.float64)
    head.tok_dropout = drop.P_DROP
    with torch.no_grad():
        direct = float(F.cross_entropy(head(spec["h"].double(), keep=keep), spec["y"]))
    loss, grads = drop.reference_fp64(spec, None, 3, keep)
    assert abs(loss - direct) <= 1e-14
    assert abs(grads["tok_u"][~keep.reshape(-1).numpy()]).max() == 0.0  # a dropped row gets no gradient
    assert abs(grads["tok_u"][keep.reshape(-1).numpy()]).max() > 0.0
    plain, _ = drop.reference_fp64(spec, None, 3, None)  # no mask: the referee's reference
    assert plain != loss


def test_reference_pairs_weights_the_mtp_head(drop, spec, keep):
    pairs = [(spec["h"], spec["y"], 1.0), (spec["h"].flip(0), spec["y"].flip(0), drop.MTP_WEIGHT)]
    total, grads, heads, first = drop.reference_pairs(spec, pairs, None, 3, keep)
    assert abs(total - (heads[0] + drop.MTP_WEIGHT * heads[1])) <= 1e-14
    l0, g0 = drop.reference_fp64(spec, None, 3, keep)
    l1, g1 = drop.reference_fp64(dict(spec, h=pairs[1][0], y=pairs[1][1]), None, 3, keep)
    assert heads == [l0, l1] and (first["tok_u"] == g0["tok_u"]).all()
    assert abs(grads["tok_c"] - (g0["tok_c"] + drop.MTP_WEIGHT * g1["tok_c"])).max() <= 1e-15
    assert abs(grads["h_mtp1"] - drop.MTP_WEIGHT * g1["h"]).max() == 0.0


def _triton_ok():
    if not torch.cuda.is_available():
        return False
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.skipif(not _triton_ok(), reason="kas_v10 needs CUDA and Triton")
def test_kernel_draw_and_dropped_rows_on_cuda(drop, tmp_path):
    out = tmp_path / "drop.json"
    drop.main(["--widths", "64", "--tokens", "64", "--scales", "init", "--out", str(out)])
    rep = json.loads(out.read_text())
    rows = {r["arm"]: r for r in rep["rows"]}
    assert rep["mask"]["rows_dropped"] > 0
    for name in ("kas_v10_keep", "v4_kas_v10_keep", "v4_kas_v10_fp32_keep", "v4_kas_v10_drawn"):
        assert rows[name]["dropped_rows_zero"] and rows[name]["dropped_rows_tok_u_grad_max_abs_fp64"] == 0.0, name
    assert rows["v4_kas_v10_drawn"]["bitwise_equal_to"] == {"arm": "v4_kas_v10_keep", "equal": True}
    assert rows["v4_kas_v10_nomask"]["dropped_rows_zero"] is None
    assert all(r["bit_equal_default"] and r["bit_equal_deterministic"] for r in rep["rows"])
    assert rows["v4_kas_v10_fp32_keep"]["tsai_gate_pass"]  # fp32 cells: well inside the gate at any N
    assert all(v["pass"] for v in rep["R1_masked_reference_chunked_equals_one_piece"].values())
