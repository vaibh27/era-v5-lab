"""T05 R6: layer attention in the midpoint stack, CPU, organised by TSAI's eight gates (review of #1327, 4 Dec 22:50 IST).

WHAT THIS TEST COVERS
  * era-v5-review-team-04 v5/model/lattn.py (LayerAttention, rn), the production layer attention, at 402885f (sha256 of
    the file, LF endings: 7d32fb36...). Loaded from $V5_REVIEW04, else a clone beside the lab
    (../era-v5-review-team-04), else the pinned copy tests/r6_pin/lattn.py. Every source is hash-checked.
  * tests/r6_reference_stack.py: a midpoint stack written to the interface TSAI named (MidpointBlock.forward and
    forward_stored with deltas, config field lattn_midpoint), with the production design TSAI described (blend a = 0.5,
    p_prev and p_cur kept per layer, the force recomputed in the backward). The production MidpointBlock is not public;
    KE2 points make_stack() at it and these tests run unchanged.

"stored" = MidpointBlock.forward_stored (ordinary autograd); "reversible" = MidpointBlock.forward (memory-saving).

THE EIGHT GATES
  1. stored vs reversible: same output and gradients (input, every weight), fp32 and float64.
  2. finite differences in float64: the reversible backward against central differences (input: full Jacobian via
     gradcheck; every weight: a random direction).
  3. heads = 0 / lattn_midpoint off: both modes equal the stack as it is today (no layer attention).
  4. checkpoint resume in the middle of training: save after 3 of 6 optimizer steps, restore into a fresh model,
     continue; parameters bit-identical to the run that never stopped, both modes, dropout on.
  5. saved memory: the reversible mode keeps L - 1 extra tensors with layer attention (the last delta has no reader).
  6. layer 0 and 1: layer 0 has no delta (bit-identical to off); layer 1 takes its one delta with weight 1.
  7. bit-identical recompute: the backward's recompute equals the forward's update bit for bit, with dropout (RNG
     state) and under bf16 autocast (autocast state); without restoring either, the test sees the difference.
  8. masked per-layer gradients: for every k and j < k, the gradient that reaches layer j through layer k's read of
     delta j (other paths masked) is non-zero and equals stored.
  + bf16: the whole stack in bf16, reversible as close to float64 as stored is.

    python -m pytest teams/05-architecture/tests/test_r6_lattn_reversible.py -v -s
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import sys

import pytest
import torch

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
from r6_reference_stack import StackConfig, current_stack, make_stack  # noqa: E402

LATTN_SHA256 = "7d32fb36b94d88322ba0f2fe1678382205e7eee90f6b531d1099b511a26dbd14"   # 402885f, LF endings


def _load_lattn():
    """The production lattn.py: $V5_REVIEW04, else the clone beside the lab, else the pin. Hash-checked."""
    cands = []
    if os.environ.get("V5_REVIEW04"):
        cands.append(("$V5_REVIEW04", Path(os.environ["V5_REVIEW04"]) / "v5/model/lattn.py"))
    cands.append(("clone beside the lab", TESTS.parents[3] / "era-v5-review-team-04/v5/model/lattn.py"))
    cands.append(("pinned copy", TESTS / "r6_pin/lattn.py"))
    for label, path in cands:
        if path.is_file():
            sha = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            spec = importlib.util.spec_from_file_location("v5_lattn", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod, label, path, sha
    raise FileNotFoundError("lattn.py not found")


LATTN, SOURCE, SOURCE_PATH, SOURCE_SHA = _load_lattn()
LayerAttention, rn = LATTN.LayerAttention, LATTN.rn


def _load_lattn_float64():
    """For gate 2 only: lattn.py computes its RMS norms and softmax in fp32 by design (rn: t.float(); query, keys and
    logits: .float()), so a float64 finite difference would measure fp32 rounding, not the backward. This loads the same file
    with exactly those five fp32 casts raised to float64 (text substitution, counted), so the whole function is float64."""
    src = SOURCE_PATH.read_text(encoding="utf-8")
    assert src.count(".float()") == 5, "lattn.py's fp32 casts changed; update the float64 build for gate 2"
    ns = {"__name__": "v5_lattn_float64"}
    exec(compile(src.replace(".float()", ".double()"), str(SOURCE_PATH) + " [float64 build]", "exec"), ns)
    return ns["LayerAttention"]


LayerAttention64 = _load_lattn_float64()

D, B, T = 64, 2, 16
HEADS = [(1, False), (4, False), (4, True)]


def cfg(n_layers, n_heads=1, per_slice_norm=False, **kw):
    return StackConfig(n_layers=n_layers, d_model=kw.pop("d_model", D), lattn_heads=n_heads,
                       per_slice_norm=per_slice_norm, **kw)


def stack(c, dtype=torch.float32, seed=0, lattn_cls=None):
    return make_stack(c, lattn_cls or LayerAttention, dtype, seed)


def data(dtype=torch.float32, seed=1, b=B, t=T, d=D):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, t, d, generator=g).to(dtype), torch.randn(b, t, d, generator=g).to(dtype)


def grads(s, x, w, stored, **kw):
    """(output, input grad, [every block weight grad]) for loss = sum(stack(x) * w)."""
    s.zero_grad(set_to_none=True)
    xi = x.clone().requires_grad_(True)
    out = s(xi, stored=stored, **kw)
    (out * w).sum().backward()
    return out.detach(), xi.grad, [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in s.parameters()]


def _rel(a, r):
    return ((a.double() - r.double()).norm() / r.double().norm().clamp_min(1e-300)).item()


def test_source_is_the_production_file():
    print(f"\n  lattn.py from {SOURCE} ({SOURCE_PATH.name}), sha256 {SOURCE_SHA[:8]}..., torch {torch.__version__}")
    assert SOURCE_SHA == LATTN_SHA256, f"lattn.py changed: {SOURCE_SHA} (pinned 402885f is {LATTN_SHA256})"


def test_layer_attention_adds_no_parameters():
    lat = LayerAttention(8, 4)
    assert list(lat.parameters()) == [] and list(lat.buffers()) == []
    s_on, s_off = stack(cfg(4)), stack(cfg(4, lattn_midpoint=False))
    assert sum(p.numel() for p in s_on.parameters()) == sum(p.numel() for p in s_off.parameters())


# Gate 1. stored vs reversible ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("n_layers", [4, 8, 16])
@pytest.mark.parametrize("n_heads,per_slice_norm", HEADS)
def test_g1_stored_vs_reversible_fp32(n_layers, n_heads, per_slice_norm):
    """Outputs bit-identical; gradients within fp32 rounding, and no further from float64 than stored is."""
    s = stack(cfg(n_layers, n_heads, per_slice_norm))
    x, w = data()
    o_s, gx_s, gp_s = grads(s, x, w, stored=True)
    o_r, gx_r, gp_r = grads(s, x, w, stored=False)
    assert torch.equal(o_s, o_r), "outputs differ between modes"
    s64 = copy.deepcopy(s).double()
    _, gx64, gp64 = grads(s64, x.double(), w.double(), stored=True)
    worst, e_s, e_r = 0.0, 0.0, 0.0
    for a, r, t in zip([gx_r] + gp_r, [gx_s] + gp_s, [gx64] + gp64):
        worst, e_s, e_r = max(worst, _rel(a, r)), max(e_s, _rel(r, t)), max(e_r, _rel(a, t))
    print(f"\n  g1 fp32 L={n_layers} heads={n_heads} slice={per_slice_norm}: reversible vs stored {worst:.1e}; "
          f"vs float64: stored {e_s:.1e}, reversible {e_r:.1e}")
    assert worst < 1e-5 and e_r <= 1.5 * e_s + 1e-7


@pytest.mark.parametrize("n_heads,per_slice_norm", HEADS)
def test_g1_stored_vs_reversible_float64(n_heads, per_slice_norm):
    s = stack(cfg(8, n_heads, per_slice_norm), dtype=torch.float64)
    x, w = data(torch.float64)
    _, gx_s, gp_s = grads(s, x, w, stored=True)
    _, gx_r, gp_r = grads(s, x, w, stored=False)
    for a, r in zip([gx_r] + gp_r, [gx_s] + gp_s):
        torch.testing.assert_close(a, r, rtol=1e-10, atol=1e-12)


def test_g1_layer_attention_changes_the_gradients():
    """So gate 1 does not pass trivially: with layer attention the gradients differ from off."""
    x, w = data()
    _, g_on, _ = grads(stack(cfg(4)), x, w, stored=False)
    _, g_off, _ = grads(stack(cfg(4, lattn_midpoint=False)), x, w, stored=False)
    assert (g_on - g_off).abs().max().item() > 1e-4


# Gate 2. finite differences in float64 ---------------------------------------------------------------------------------

SMALL = dict(d_model=8, hidden=16)


@pytest.mark.parametrize("n_heads,per_slice_norm", [(1, False), (2, False), (2, True)])
def test_g2_finite_differences_input_gradcheck(n_heads, per_slice_norm):
    """torch.autograd.gradcheck: the reversible backward's full Jacobian against central finite differences."""
    s = stack(cfg(3, n_heads, per_slice_norm, **SMALL), dtype=torch.float64, lattn_cls=LayerAttention64)
    x = torch.randn(1, 4, 8, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: s(t, stored=False), (x,), eps=1e-6, atol=1e-8, rtol=1e-6)


@pytest.mark.parametrize("n_heads,per_slice_norm", [(1, False), (2, True)])
def test_g2_finite_differences_every_weight(n_heads, per_slice_norm):
    """For every weight tensor W: (L(W + eps v) - L(W - eps v)) / 2 eps against <dL/dW, v>, v random, float64."""
    s = stack(cfg(3, n_heads, per_slice_norm, **SMALL), dtype=torch.float64, lattn_cls=LayerAttention64)
    x, w = data(torch.float64, b=1, t=4, d=8)
    _, _, gp = grads(s, x, w, stored=False)
    gen, eps, worst = torch.Generator().manual_seed(7), 1e-6, 0.0
    for p, g in zip(s.parameters(), gp):
        v = torch.randn(p.shape, generator=gen, dtype=torch.float64)
        with torch.no_grad():
            p.add_(eps * v)
            lp = (s(x, stored=True) * w).sum().item()
            p.sub_(2 * eps * v)
            lm = (s(x, stored=True) * w).sum().item()
            p.add_(eps * v)
        fd, an = (lp - lm) / (2 * eps), (g * v).sum().item()
        worst = max(worst, abs(fd - an) / max(abs(fd), 1e-12))
    print(f"\n  g2 float64 heads={n_heads} slice={per_slice_norm}: worst relative gap, finite difference vs "
          f"reversible backward, over {len(gp)} weights: {worst:.1e}")
    assert worst < 1e-6


# Gate 3. heads = 0 / lattn_midpoint off = the current stack, both modes ------------------------------------------------

@pytest.mark.parametrize("off", [dict(lattn_heads=0), dict(lattn_midpoint=False)])
def test_g3_off_equals_the_current_stack_both_modes(off):
    c = StackConfig(n_layers=6, d_model=D, **off)
    s = stack(c)
    assert s.lattn is None
    x, w = data()
    xi = x.clone().requires_grad_(True)
    s.zero_grad(set_to_none=True)
    ref = current_stack(xi, s.blocks, c.step_size, c.a)
    (ref * w).sum().backward()
    g_ref, gp_ref = xi.grad, [p.grad.clone() for p in s.parameters()]
    o_s, gx_s, gp_s = grads(s, x, w, stored=True)
    o_r, gx_r, gp_r = grads(s, x, w, stored=False)
    assert torch.equal(o_s, ref.detach()) and torch.equal(o_r, ref.detach())
    # Outputs are bit-identical. Gradients agree to fp32 rounding only: x feeds both p_prev and p_cur, and autograd
    # adds those two paths in a different order in each graph, so the last bits may differ.
    for a, r in zip([gx_s] + gp_s + [gx_r] + gp_r, [g_ref] + gp_ref + [g_ref] + gp_ref):
        assert _rel(a, r) < 1e-6
    s64 = copy.deepcopy(s).double()
    xd = x.double().requires_grad_(True)
    (current_stack(xd, s64.blocks, c.step_size, c.a) * w.double()).sum().backward()
    _, gx_r64, _ = grads(s64, x.double(), w.double(), stored=False)
    torch.testing.assert_close(gx_r64, xd.grad, rtol=1e-10, atol=1e-12)


# Gate 4. checkpoint resume in the middle of training --------------------------------------------------------------------

def _train(s, opt, steps, start, stored):
    s.train()
    for step in range(start, start + steps):
        x, w = data(seed=100 + step)
        opt.zero_grad(set_to_none=True)
        (s(x.requires_grad_(True), stored=stored) * w).sum().div(x.numel()).backward()
        opt.step()


@pytest.mark.parametrize("stored", [False, True], ids=["reversible", "stored"])
def test_g4_resume_in_the_middle_is_bit_identical(stored):
    c = cfg(6, 4, True, dropout=0.1)
    torch.manual_seed(11)
    a = stack(c, seed=3)
    opt_a = torch.optim.AdamW(a.parameters(), lr=1e-2)
    _train(a, opt_a, 6, 0, stored)                               # the run that never stops

    torch.manual_seed(11)
    b = stack(c, seed=3)
    opt_b = torch.optim.AdamW(b.parameters(), lr=1e-2)
    _train(b, opt_b, 3, 0, stored)
    buf = io.BytesIO()
    torch.save({"model": b.state_dict(), "opt": opt_b.state_dict(), "rng": torch.get_rng_state()}, buf)
    buf.seek(0)
    ck = torch.load(buf, weights_only=False)

    torch.manual_seed(999)                                       # a fresh process: other weights, other RNG
    r = stack(c, seed=42)
    opt_r = torch.optim.AdamW(r.parameters(), lr=1e-2)
    r.load_state_dict(ck["model"])
    opt_r.load_state_dict(ck["opt"])
    torch.set_rng_state(ck["rng"])
    _train(r, opt_r, 3, 3, stored)
    for (n, pa), pr in zip(a.named_parameters(), r.parameters()):
        assert torch.equal(pa, pr), f"{n} differs after resume"

    torch.manual_seed(999)                                       # control: without the RNG state, dropout diverges
    r2 = stack(c, seed=42)
    opt_r2 = torch.optim.AdamW(r2.parameters(), lr=1e-2)
    r2.load_state_dict(ck["model"])
    opt_r2.load_state_dict(ck["opt"])
    _train(r2, opt_r2, 3, 3, stored)
    assert any(not torch.equal(pa, pr) for pa, pr in zip(a.parameters(), r2.parameters()))


# Gate 5. saved memory: L - 1 extra tensors -------------------------------------------------------------------------------

def _saved_states(s, x):
    """Distinct [B, T, d] tensors the reversible forward keeps for the backward (by storage)."""
    seen = {}

    def pack(t):
        if t.dim() == 3 and t.shape == x.shape:
            seen[t.untyped_storage().data_ptr()] = t.numel() * t.element_size()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        s(x.clone().requires_grad_(True), stored=False)
    return seen


@pytest.mark.parametrize("n_layers", [1, 2, 4, 8])
def test_g5_saved_memory_is_l_minus_1_extra_tensors(n_layers):
    x, _ = data()
    on = _saved_states(stack(cfg(n_layers)), x)
    off = _saved_states(stack(cfg(n_layers, lattn_midpoint=False)), x)
    state = x.numel() * x.element_size()
    print(f"\n  g5 L={n_layers}: reversible keeps {len(off)} states without layer attention, {len(on)} with it "
          f"(+{len(on) - len(off)} = L - 1 deltas, {sum(on.values()) - sum(off.values()):,} B)")
    assert len(off) == n_layers                                   # x and the states after layers 0 .. L-2
    assert len(on) - len(off) == n_layers - 1
    assert sum(on.values()) - sum(off.values()) == (n_layers - 1) * state


def test_g5_stored_keeps_far_more():
    x, _ = data()
    s = stack(cfg(8))
    rev = _saved_states(s, x)
    seen = {}

    def pack(t):
        seen[t.untyped_storage().data_ptr()] = 1
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        s(x.clone().requires_grad_(True), stored=True)
    print(f"\n  g5 L=8: tensors saved, stored mode {len(seen)}, reversible mode {len(rev)} ([B, T, d] states)")
    assert len(seen) > 3 * len(rev)


# Gate 6. layer 0 and layer 1 ---------------------------------------------------------------------------------------------

def test_g6_layer0_is_unchanged_by_layer_attention():
    x, w = data()
    s_on, s_off = stack(cfg(1)), stack(cfg(1, lattn_midpoint=False))
    for stored in (True, False):
        o1, g1, p1 = grads(s_on, x, w, stored)
        o0, g0, p0 = grads(s_off, x, w, stored)
        assert torch.equal(o1, o0) and torch.equal(g1, g0) and all(torch.equal(a, b) for a, b in zip(p1, p0))


def test_g6_layer1_takes_its_one_delta_whole():
    """softmax over one delta is 1: layer 1's update = f_1 + alpha * rn(D_0), bit for bit, both modes."""
    c = cfg(2)
    s = stack(c)
    x, w = data()
    with torch.no_grad():
        d0 = s.blocks[0].force(x)
        p1 = x + 2 * c.step_size * d0                             # a*x + (1-a)*x + 2h*g_0, g_0 = d0
        expected = c.a * x + (1 - c.a) * p1 + 2 * c.step_size * (s.blocks[1].force(p1) + s.lattn.alpha * rn(d0))
    for stored in (True, False):
        with torch.no_grad():
            assert torch.equal(s(x, stored=stored), expected)
    _, gs, _ = grads(s, x, w, True)
    _, gr, _ = grads(s, x, w, False)
    assert _rel(gr, gs) < 1e-6


def test_g6_heads_matter_and_bad_width_is_refused():
    x, _ = data()
    with torch.no_grad():
        assert not torch.equal(stack(cfg(4, 1))(x), stack(cfg(4, 4))(x))
        with pytest.raises(ValueError):
            stack(cfg(4, 3))(x)                                   # 64 is not divisible by 3


# Gate 7. bit-identical recompute, with RNG and autocast state ---------------------------------------------------------

def _recompute_matches(s, x, w, autocast=False):
    trace = {}
    s.set_trace(trace)
    xi = x.clone().requires_grad_(True)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        out = s(xi, stored=False)
    (out.float() * w).sum().backward()
    s.set_trace(None)
    return [torch.equal(trace["fwd_g"][i], trace["bwd_g"][i]) for i in range(len(s.layers))]


@pytest.mark.parametrize("n_heads,per_slice_norm", HEADS)
def test_g7_recompute_bit_identical_plain(n_heads, per_slice_norm):
    s = stack(cfg(8, n_heads, per_slice_norm))
    x, w = data()
    assert all(_recompute_matches(s, x, w))


def test_g7_recompute_bit_identical_with_dropout_rng():
    s = stack(cfg(8, 4, True, dropout=0.2))
    s.train()
    x, w = data()
    torch.manual_seed(5)
    assert all(_recompute_matches(s, x, w)), "with the RNG state restored, every recompute must be bit-identical"
    s.set_recompute_state(rng=False)
    torch.manual_seed(5)
    assert not all(_recompute_matches(s, x, w)), "control: without the RNG state the masks differ"
    s.set_recompute_state(rng=True)
    torch.manual_seed(5)                                          # and the gradients: stored == reversible, same masks
    _, gs, _ = grads(s, x, w, True)
    torch.manual_seed(5)
    _, gr, _ = grads(s, x, w, False)
    assert _rel(gr, gs) < 1e-5


def test_g7_recompute_bit_identical_under_bf16_autocast():
    s = stack(cfg(8, 4, True))
    x, w = data()
    assert all(_recompute_matches(s, x, w, autocast=True)), "with the autocast state restored: bit-identical"
    s.set_recompute_state(autocast=False)
    assert not all(_recompute_matches(s, x, w, autocast=True)), "control: recomputed in fp32, the update differs"
    s.set_recompute_state(autocast=True)


# Gate 8. masked per-layer gradients -------------------------------------------------------------------------------------

@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-10), (torch.float32, 1e-5)], ids=["float64", "fp32"])
def test_g8_masked_per_layer_gradients(dtype, tol):
    """Path (k, j): layer k's read of delta j. Its contribution to every weight = grads with only that path open minus
    grads with every delta path closed (forward values are the same; gradients add over paths). For each k and j < k:
    the contribution reaches layer j's force (non-zero on block j's weights), and reversible equals stored."""
    L = 5
    s = stack(cfg(L, 4, True), dtype=dtype)
    x, w = data(dtype)
    blocks_params = [list(b.parameters()) for b in s.blocks]
    idx, start = [], 0
    for ps in blocks_params:
        idx.append(range(start, start + len(ps)))
        start += len(ps)
    base = {m: grads(s, x, w, m, grad_paths=set())[2] for m in (True, False)}
    worst, checked = 0.0, 0
    for k in range(1, L):
        for j in range(k):
            contrib = {}
            for m in (True, False):
                _, _, gp = grads(s, x, w, m, grad_paths={(k, j)})
                contrib[m] = [a - b for a, b in zip(gp, base[m])]
            on_j = torch.cat([contrib[True][i].flatten() for i in idx[j]])
            assert on_j.abs().max().item() > 0, f"path ({k}, {j}) does not reach layer {j}'s force"
            for a, r in zip(contrib[False], contrib[True]):
                if r.abs().max() > 0:
                    worst = max(worst, _rel(a, r))
            checked += 1
    print(f"\n  g8 {dtype}: {checked} paths (k, j<k), each reaches layer j; worst reversible vs stored {worst:.1e}")
    assert checked == L * (L - 1) // 2 and worst < tol


# bf16 ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("n_heads,per_slice_norm", [(1, False), (4, True)])
def test_bf16_reversible_as_close_to_float64_as_stored(n_heads, per_slice_norm):
    s = stack(cfg(8, n_heads, per_slice_norm), dtype=torch.bfloat16)
    x, w = data(torch.bfloat16)
    o_s, gx_s, gp_s = grads(s, x, w, True)
    o_r, gx_r, gp_r = grads(s, x, w, False)
    assert torch.equal(o_s, o_r), "bf16 outputs differ between modes"
    s64 = copy.deepcopy(s).double()
    _, gx64, gp64 = grads(s64, x.double(), w.double(), True)
    e_s = max(_rel(a, t) for a, t in zip([gx_s] + gp_s, [gx64] + gp64))
    e_r = max(_rel(a, t) for a, t in zip([gx_r] + gp_r, [gx64] + gp64))
    print(f"\n  bf16 heads={n_heads} slice={per_slice_norm}: gradient error vs float64, stored {e_s:.1e}, "
          f"reversible {e_r:.1e}")
    assert e_r <= 1.5 * e_s and e_r < 5e-2
