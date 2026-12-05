"""T04 R1 follow-up: the saved-bytes count for the layer-attention mix (teams/04-ke2/kegram_gate/lattn_saved_bytes.py) behaves as documented."""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kegram_gate"))

import lattn_saved_bytes
from kegram_gate import resolve_source
from lattn_gate import load_lattn
from lattn_saved_bytes import measure_block, rms_eps

pytestmark = pytest.mark.no_kronecker


def test_measure_block_frees_the_graphs_it_counts():
    """Nothing measure_block counted stays alive afterwards: no k-deep stack [B, T, k, d] survives the call. A pack hook that returns
    the saved tensor itself keeps them (a reference cycle through the autograd graph), which ran a 16 GiB GPU out of memory at
    TSAI's proxy with --all-blocks."""
    lattn, mod, x, y, deltas, n_heads, eps = setup(torch.bfloat16)
    k = len(deltas)
    stack_shape = (*x.shape[:2], k, x.shape[-1])

    def live_stacks():
        gc.collect()
        # type(), not isinstance(): isinstance reads __class__, which on some torch objects in gc's list raises a FutureWarning
        return sum(1 for o in gc.get_objects() if issubclass(type(o), torch.Tensor) and tuple(o.shape) == stack_shape)

    before = live_stacks()
    measure_block(lattn, mod, k, x, y, deltas, n_heads, eps)
    assert live_stacks() == before


def test_allocator_check_needs_cuda(monkeypatch, capsys):
    with pytest.raises(SystemExit, match="needs --device cuda"):
        lattn_saved_bytes.main(["--allocator-check", "--d-model", "64", "--n-layer", "3", "--seq", "8"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert lattn_saved_bytes.main(["--device", "cuda", "--allocator-check", "--d-model", "64", "--n-layer", "3", "--seq", "8"]) == 2
    assert "needs GPU run" in capsys.readouterr().out


def setup(dtype, d=64, n_layer=6, n_heads=4, B=2, T=16, seed=0):
    root, _ = resolve_source(None)
    lattn, _ = load_lattn(root)
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, T, d, generator=g).to(dtype).requires_grad_(True)
    y = torch.randn(B, T, d, generator=g).to(dtype).requires_grad_(True)
    deltas = [(torch.randn(B, T, d, generator=g) * 0.3).to(dtype).requires_grad_(True) for _ in range(n_layer - 1)]
    return lattn, lattn.LayerAttention(n_layer, n_heads), x, y, deltas, n_heads, rms_eps(lattn)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_production_keeps_three_k_deep_stacks_and_recompute_keeps_only_the_tail(dtype):
    lattn, mod, x, y, deltas, n_heads, eps = setup(dtype)
    k = len(deltas)
    unit = x.numel() * 1.0 / 2**20  # one (B, T, d) tensor at one byte per element, in MiB
    out = measure_block(lattn, mod, k, x, y, deltas, n_heads, eps)
    prod, slice_, rec = (
        out["production"]["saved_mib"],
        out["per_head_slice"]["saved_mib"],
        out["recompute"]["saved_mib"],
    )
    assert (
        out["analytic_three_k_stacks_mib"] <= prod <= out["analytic_three_k_stacks_mib"] + 20 * unit
    )  # the rest is O(B T d)
    # slicing by head changes the transient peak, not what is kept for backward: never more than production; in fp32 a little
    # less, because production's F.rms_norm path keeps one extra fp32 copy that the per-head variant does not need
    assert 2 / 3 * out["analytic_three_k_stacks_mib"] <= slice_ <= 1.05 * prod
    assert rec <= 20 * unit  # checkpoint keeps only the inputs (excluded) plus the rn(mix) tail
    shallow = measure_block(lattn, mod, 1, x, y, deltas, n_heads, eps)["recompute"]["saved_mib"]
    assert rec == shallow  # independent of depth


def test_alternatives_match_production():
    lattn, mod, x, y, deltas, n_heads, eps = setup(torch.float32)
    out = measure_block(lattn, mod, len(deltas), x, y, deltas, n_heads, eps)
    assert out["recompute"]["bit_identical"]
    assert out["per_head_slice"]["max_abs_diff_vs_production"] < 1e-5


def test_saved_bytes_grow_with_depth():
    lattn, mod, x, y, deltas, n_heads, eps = setup(torch.bfloat16)
    saved = [measure_block(lattn, mod, k, x, y, deltas, n_heads, eps)["production"]["saved_mib"] for k in (1, 3, 5)]
    assert saved[0] < saved[1] < saved[2]
