"""The shared fold (kas_fold.shared_fold), the fold's memory variants and the determinism referee (handoff/kas_v2_speed).

TSAI's head-speed task (30 Nov, 1 Dec): one fold per step shared by the main and MTP heads, a deterministic backward,
bf16 or chunked folds for memory. These tests run on CPU, numpy and torch only, so they are marked no_kronecker.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

HANDOFF = Path(__file__).resolve().parents[1] / "handoff"
pytestmark = pytest.mark.no_kronecker


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def referee():
    return _load(HANDOFF / "kas_v2_speed" / "check_determinism.py", "check_determinism")


@pytest.fixture(scope="module")
def ctx(referee):
    return referee.CHECK.load_context(referee.REPO, "cpu")


@pytest.fixture(scope="module")
def spec(referee, ctx):
    return referee.make_spec(ctx, table=False, d=32, n=8)


def _folded(referee, spec, dtype=torch.float64):
    return referee._head(spec, referee.FOLD.folded_class(spec["t6"].KASHead), dtype)


def test_shared_fold_equals_two_separate_folds_and_builds_once(referee, spec):
    folded = _folded(referee, spec)
    keep = torch.from_numpy(spec["keep"])
    h1, h2 = spec["h"].clone(), spec["h"].roll(1, 0).clone()
    with torch.no_grad():
        a1, a2 = folded(h1, keep=keep), folded(h2, keep=keep)
        calls = []
        real = referee.FOLD.fold_kas_head
        referee.FOLD.fold_kas_head = lambda head, k=None: (calls.append(1), real(head, k))[1]
        try:
            with folded.shared_fold(keep):
                b1, b2 = folded(h1), folded(h2)
        finally:
            referee.FOLD.fold_kas_head = real
    assert torch.equal(a1, b1) and torch.equal(a2, b2)
    assert len(calls) == 1
    assert "_shared_fold" not in folded.__dict__


def test_shared_fold_gradients_equal_separate_folds(referee, spec):
    folded = _folded(referee, spec)
    keep = torch.from_numpy(spec["keep"])
    y1, y2 = spec["y"], (spec["y"] + 5) % spec["shape"]["V"]
    hs = [spec["h"].clone().requires_grad_(True) for _ in range(4)]
    (F.cross_entropy(folded(hs[0], keep=keep), y1) + 0.3 * F.cross_entropy(folded(hs[1], keep=keep), y2)).backward()
    g_sep = {n: getattr(folded, n).grad.clone() for n in referee.PARAMS}
    folded.zero_grad()
    with folded.shared_fold(keep):
        (F.cross_entropy(folded(hs[2]), y1) + 0.3 * F.cross_entropy(folded(hs[3]), y2)).backward()
    for n in referee.PARAMS:
        assert torch.allclose(getattr(folded, n).grad, g_sep[n], rtol=0, atol=1e-10), n
    assert torch.allclose(hs[2].grad, hs[0].grad, atol=1e-10) and torch.allclose(hs[3].grad, hs[1].grad, atol=1e-10)


def test_shared_fold_refuses_another_mask_and_does_not_nest(referee, spec):
    folded = _folded(referee, spec)
    keep = torch.from_numpy(spec["keep"])
    with folded.shared_fold(keep):
        with pytest.raises(RuntimeError):
            folded(spec["h"], keep=torch.roll(keep, 1))
        with pytest.raises(RuntimeError), folded.shared_fold():
            pass
        folded.eval()
        with pytest.raises(RuntimeError):
            folded(spec["h"])
        folded.train()


@pytest.mark.parametrize("chunk", [7, 16, 48])
def test_chunked_fold_ce_equals_plain_ce(referee, spec, chunk):
    folded = _folded(referee, spec)
    keep = torch.from_numpy(spec["keep"])
    y = spec["y"].clone()
    y[0] = -100
    h1, h2 = spec["h"].clone().requires_grad_(True), spec["h"].clone().requires_grad_(True)
    ref = F.cross_entropy(folded(h1, keep=keep), y, ignore_index=-100)
    ref.backward()
    g_ref = {n: getattr(folded, n).grad.clone() for n in referee.PARAMS}
    folded.zero_grad()
    loss = referee.VARIANTS.chunked_fold_ce(folded, h2, y, keep, chunk=chunk)
    loss.backward()
    assert abs(float(loss) - float(ref)) < 1e-12
    for n in referee.PARAMS:
        assert torch.allclose(getattr(folded, n).grad, g_ref[n], rtol=0, atol=1e-10), n
    assert torch.allclose(h2.grad, h1.grad, atol=1e-10)


def test_kernel_numerics_match_fp64_head_within_tsai_bf16_tolerances(referee, spec):
    ref_loss, ref_g = referee.reference(spec)
    folded = _folded(referee, spec, torch.float32)
    h = spec["h"].to(torch.float32).clone().requires_grad_(True)
    loss = F.cross_entropy(referee.VARIANTS.kernel_numerics_logits(folded, h, torch.from_numpy(spec["keep"])), spec["y"])
    loss.backward()
    assert abs(float(loss) - ref_loss) <= referee.TOL["bf16"]["loss_abs"]
    for n in referee.PARAMS:
        rel = referee.CHECK.rel_tensor_max(getattr(folded, n).grad.double().numpy(), ref_g[n])
        assert rel <= referee.TOL["bf16"]["grad_rel"], (n, rel)


def test_referee_passes_every_builtin_and_fold_paths_are_deterministic(referee):
    rep = referee.run(referee.REPO, "cpu", table=False)
    assert rep["pass"], {k: v["pass"] for k, v in rep["candidates"].items()}
    for name in ("fold_fp32", "fold_fused_ce_fp32", "fold_chunked_over_V", "kernel_numerics_bf16_fp32_acc"):
        assert rep["candidates"][name]["bit_equal_twice"]["deterministic_algorithms"], name


def _noisy_factory(spec):
    """Negative control: a head whose backward adds fresh noise to one gradient; the referee must flag it."""
    head = spec["fold"].folded_class(spec["t6"].KASHead)(spec["rows"], spec["lengths"], spec["width"], spec["codec"])
    with torch.no_grad():
        for n in spec["values"]:
            getattr(head, n).copy_(spec["values"][n])
    head.train()

    def loss(h, y, keep):
        noise = torch.randn(()) * 1e-3  # torch.randn, so FixedKeep (which stands in for torch.rand) does not fix it
        return F.cross_entropy(head(h, keep=keep), y) + noise * head.beta.sum()

    return head, loss, "fp32"


def test_referee_flags_a_non_repeatable_backward(referee, tmp_path):
    rep = referee.run(referee.REPO, "cpu", table=False, extra=[f"noisy={Path(__file__)}:_noisy_factory"])
    noisy = rep["candidates"]["noisy"]
    assert not noisy["bit_equal_twice"]["deterministic_algorithms"]
    assert "beta" in noisy["determinism_detail"]["deterministic_algorithms"]["tensors_that_differ_max_abs"]
    assert not noisy["pass"]


def test_fp64_reference_is_bit_repeatable(referee, spec):
    a, ga = referee.reference(spec)
    b, gb = referee.reference(spec)
    assert float(a).hex() == float(b).hex() and all(np.array_equal(ga[k], gb[k]) for k in ga)
