"""newton_schulz_fast: the Newton-Schulz orthogonalisation used by Muon, faster and leaner.

Drop-in for the functions in `Exp/v5-growth/optim_diff/orig_optim.py`:

    zeropower(G, steps=5, eps=1e-7)              # 2-D matrix, same maths as zeropower_via_newtonschulz5
    zeropower_batched(G, steps=5, eps=1e-7, ...)  # stack [n, rows, cols], same maths as zeropower_batched

The default call does exactly the maths that is running today -- five steps, coefficients
(3.4445, -4.7750, 2.0315), bf16 on a device with native bf16, Frobenius normalisation,
iterate on the smaller Gram matrix.  Everything new is a keyword argument that is off or
neutral by default:

    chunk=      matrices per batched matmul. None = all at once (today). 8 keeps the peak
                temporaries at ~1/5 of today's for the 4096-square group.
    dtype=      "bf16" | "fp16" | "fp32" | None (today's rule).  This is *not* a speed
                lever on a card that already runs bf16 near its tensor peak (KE2 measured
                64 TFLOPs, ~90% of peak, on the real 174 matrices): it buys accuracy, not
                time. "fp16" carries a longer mantissa and, because the Frobenius
                normalisation happens before the cast, |X| <= 1 by construction so the
                smaller exponent range cannot bite.
    coefs=      "muon5" (today), or a fitted schedule from SCHEDULES, or an explicit
                sequence of (a, b, c) triples, one per step. When `coefs` is given it
                decides the number of steps and the `steps` argument is ignored, so a
                4-step schedule cannot silently run as 5 steps.
    fuse=       True (default) writes the elementwise work into preallocated buffers with
                baddbmm/in-place ops instead of allocating 3-4 full-size temporaries per
                iteration.
    out_scale=  multiply the result by a constant. The five-step Muon schedule does not
                converge to the polar factor: it maps the band a 4096-square gradient
                occupies (normalised singular values 0.01 .. 0.02) to 0.68 .. 0.95, median
                0.86. A schedule fitted to reach 1 therefore gives an update ~1.16x larger
                at the same learning rate. Pass out_scale=SCALE_MUON to keep the update
                magnitude of the current optimiser run. See SCALE_MUON.

Whole-step entry points, for callers that keep one stack per shape (what Muon.step has):

    muon_update(gs, ps, alpha)       # orthogonalise a shape group and add the update into the
                                     # parameters chunk by chunk: neither the gradient stack
                                     # nor the update stack is ever materialised
    muon_update_groups([(gs, ps)], alpha)   # every shape group of one step, small ones merged
    zeropower_list(tensors, ...)     # no full stack of the gradients is ever built
    zeropower_groups([stack, ...])   # all shape groups of one optimizer step, with the
                                     # small ones merged into one padded batch (group_small)

The Python-side contract (dtype in, dtype out, batch order, no mutation of the input) is the
same as today; `test_ns.py` checks it against an fp32 reference and against the current
implementation.
"""

from __future__ import annotations

import torch

__all__ = [
    "NS_COEFFS",
    "MUON5",
    "SCHEDULES",
    "POLAR_EXPRESS",
    "NORM_MARGIN",
    "schedule_margin",
    "SCALE_MUON",
    "zeropower",
    "zeropower_batched",
    "zeropower_via_newtonschulz5",  # old name, same function
    "zeropower_list",
    "zeropower_groups",
    "group_dtype",
    "muon_update",
    "muon_update_groups",
    "plan_chunks",
    "schedule",
]

# ---------------------------------------------------------------------------------------
# Coefficients
# ---------------------------------------------------------------------------------------

# The coefficients Muon has always used (five steps, same triple every step).
NS_COEFFS = (3.4445, -4.7750, 2.0315)

#: today's schedule, exactly: five steps of the same triple
MUON5 = (NS_COEFFS,) * 5

# Fitted schedules, one (a, b, c) triple per step. Each is the min-max fit of the composition
# to 1 over the singular-value range [lo, 1] of the Frobenius-normalised input, produced by
# `_analysis/fit_coefs.py` (CPU only, reproducible, no GPU involved). `lo` in the name is the
# smallest normalised singular value the schedule was fitted for: 1/sqrt(min(rows, cols)) is
# 0.0156 for a 4096-square gradient, and a gradient with condition number 1000 sits at 2e-5,
# so lo=0.005 covers anything realistic. `polar5_*` costs the same as today's five steps,
# `polar4_*` is one matmul triple cheaper.
#
# max |output - 1| over the fitted range [lo, 1] (and the spread of the output, which is what
# decides orthogonality; the shipped schedule is scored here too for comparison):
#
#   schedule        max|o-1| @[lo,1]   output spread @[lo,1]   same for today's muon5 @that lo
#   muon5           --                 --                      3.2e-01 / 6.6e-01
#   polar5_lo01     5.0e-05            1.0e-04                 3.2e-01 / 6.6e-01
#   polar4_lo01     1.6e-02            3.3e-02                 3.2e-01 / 7.6e-01
#   polar4_lo02     8.4e-04            1.7e-03                 3.2e-01 / 6.6e-01
#   polar5_lo005    2.5e-03            5.0e-03                 3.2e-01 / 6.9e-01
#   polar3_lo02     9.6e-02            2.1e-01                 3.2e-01 / 7.6e-01
#   polar3_lo01     2.7e-01            7.5e-01                 6.0e-01 / 2.0e+00
SCHEDULES = {
    "polar5_lo01": (
        (4.6102482695, -7.7486077769, 3.1854754629),
        (3.0469104205, -4.2116692348, 1.5189579016),
        (2.7454540270, -4.5576625304, 2.2047786762),
        (2.3408300707, -4.2435553558, 2.9884487038),
        (2.6663852710, -3.5898130608, 2.1708607391),
    ),
    "polar4_lo01": (
        (4.5452051385, -11.8009451128, 8.3326555444),
        (4.4929505985, -9.4194118966, 5.1857663537),
        (2.5399690821, -3.5357618644, 1.4996017141),
        (2.8628056150, -4.1431593037, 2.4869085998),
    ),
    "polar5_lo005": (
        (5.0021848127, -10.1301413045, 5.7634950963),
        (3.8721024208, -4.5960431909, 1.4244738189),
        (2.5970534194, -3.3226761832, 1.1569396989),
        (2.4678910502, -4.5963835100, 2.8627180345),
        (2.9382075480, -4.7182979810, 3.3269299321),
    ),
    "polar4_lo02": (
        (4.6069564378, -12.0252699078, 8.0334637583),
        (4.1907066056, -7.7536449732, 3.9552603421),
        (2.0772745979, -2.1984988801, 0.8224697135),
        (2.4892502757, -2.8979971877, 1.5000560249),
    ),
    "polar3_lo02": (
        (4.0121734632, -11.5328414755, 8.4940432361),
        (3.9723529723, -10.6665562778, 7.9278246437),
        (3.4237443650, -5.8198750475, 3.5331897173),
    ),
    "polar3_lo01": (
        (6.0091694813, -17.5255129263, 12.9353613903),
        (4.2810280137, -5.7327197323, 2.0409439772),
        (3.0257582384, -2.8880479629, 0.8475793353),
    ),
}


# ---------------------------------------------------------------------------------------
# Polar Express (arXiv:2505.16932)
# ---------------------------------------------------------------------------------------

#: The published Polar Express coefficient series: ten quintic steps, each the minimax
#: (Remez) fit of 1 over the current interval, built for normalised singular values in
#: [1e-3, 1] with a 0.02 cushion and a 1% safety factor, exactly as in the authors' reference
#: implementation. `t` iterations take the first `t` triples (that is what the reference does:
#: `coeffs_list[:steps]`). Reproduced CPU-only, to machine precision, by
#: `_analysis/polar_express_coefs.py`; `_analysis/check_against_reference.py` shows the 30
#: numbers agree with the reference code to 0.0e+00.
POLAR_EXPRESS = (
    (8.237312490496, -23.157747414558, 16.680568411446),
    (4.082441999065, -2.893047735333, 0.525284925698),
    (3.926347992255, -2.854746803477, 0.531802242289),
    (3.298218713309, -2.424541981027, 0.486320083588),
    (2.297036943455, -1.636625581259, 0.400262845595),
    (1.876380535144, -1.234789657772, 0.358918875017),
    (1.856442348562, -1.213244988093, 0.356800348783),
    (1.856437405700, -1.213241139724, 0.356801326215),
    (1.856431167496, -1.213228909186, 0.356795331459),
    (1.874995477567, -1.249990955156, 0.374995477589),
)

#: Polar Express divides by `||G||_F * 1.01 + eps` rather than `||G||_F + eps`: the 1% margin
#: keeps rounding from pushing a singular value above 1 and out of the fitted interval. It is
#: part of the method, so it travels with the schedule *name*; if you pass the triples
#: explicitly instead of by name, pass `norm_margin=1.01` too, or you are not running Polar
#: Express.
NORM_MARGIN = {"polar_express3": 1.01, "polar_express4": 1.01, "polar_express5": 1.01}
for _t in (3, 4, 5):
    SCHEDULES[f"polar_express{_t}"] = POLAR_EXPRESS[:_t]
del _t


def schedule_margin(name_or_coefs):
    """The normalisation margin that belongs to a schedule (1.0 unless it is Polar Express)."""
    if isinstance(name_or_coefs, str):
        return NORM_MARGIN.get(name_or_coefs.lower(), 1.0)
    return 1.0

#: Today's five-step Muon does not converge to the polar factor: over the band a 4096-square
#: gradient occupies (normalised singular values 0.01 .. 0.02) it returns 0.68x .. 0.95x the
#: polar factor, median 0.86x, because q(s) = 3.4445s - 4.7750s^3 + 2.0315s^5 has attracting
#: fixed points away from 1. A schedule fitted to reach 1 therefore gives an update ~1.16x
#: larger at the same learning rate. Pass out_scale=SCALE_MUON to keep the update magnitude of
#: the current run when switching schedules, so a 49M A/B changes only the shape of the update
#: and not the effective step size.
SCALE_MUON = 0.86


def schedule(name_or_coefs, steps=None):
    """Return a tuple of (a, b, c) triples: a schedule name, "muonN", or an explicit list."""
    if isinstance(name_or_coefs, str):
        name = name_or_coefs.lower()
        if name in SCHEDULES:
            sched = SCHEDULES[name]
        elif name == "muon5" or name == "muon":
            sched = MUON5
        elif name.startswith("muon") and name[4:].isdigit():
            sched = (NS_COEFFS,) * int(name[4:])
        else:
            raise ValueError(
                f"unknown Newton-Schulz schedule {name_or_coefs!r}; "
                f"known: muon<t>, {sorted(SCHEDULES)}"
            )
    else:
        sched = tuple(tuple(float(v) for v in c) for c in name_or_coefs)
        for c in sched:
            if len(c) != 3:
                raise ValueError("each Newton-Schulz step is an (a, b, c) triple")
    if steps is not None and steps != len(sched):
        # "muonN" is generated, so truncating it is still the same family; a fitted schedule
        # is a composition that was fitted as a whole, so truncating it would silently run a
        # schedule nobody fitted. Refuse that.
        if isinstance(name_or_coefs, str) and name_or_coefs.lower().startswith("muon") \
                and steps < len(sched):
            sched = sched[:steps]
        else:
            raise ValueError(
                f"steps={steps} but the schedule has {len(sched)} steps; "
                "pass one or the other"
            )
    return sched


# ---------------------------------------------------------------------------------------
# dtype and shape helpers
# ---------------------------------------------------------------------------------------


def _native_bf16() -> bool:
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # very old torch
        return torch.cuda.get_device_capability()[0] >= 8


def resolve_dtype(G: torch.Tensor, dtype):
    """The compute dtype. None reproduces today's rule exactly."""
    if dtype is None:
        return torch.bfloat16 if (not G.is_cuda or _native_bf16()) else torch.float32
    if isinstance(dtype, torch.dtype):
        return dtype
    d = str(dtype).lower().replace("torch.", "")
    table = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
        "float": torch.float32,
    }
    if d not in table:
        raise ValueError(f"unknown compute dtype {dtype!r}")
    return table[d]


def group_dtype(rows, cols, dtype=None, dtype_small=None, small_n=64):
    """The compute dtype for one shape group.

    bf16's relative error grows as the smaller dimension shrinks, because the normalised
    singular values move up to ~0.5 where the quintic is steep: measured against an fp32 run
    of the same maths, bf16 is 1.9-2.8% for the 4096/2048/512-square groups but 6.1% for
    32x4096, 11.9% for 4x4096 and 7.6% for 4x16384 (fp16 stays at 0.3-1.2% everywhere). Those
    groups carry a few thousandths of the FLOPs, so running them in fp16 costs nothing and is
    the difference between meeting a 4% error limit and not.
    """
    if dtype is None and dtype_small is None:
        return None
    if dtype_small is not None and min(rows, cols) <= small_n:
        return dtype_small
    return dtype


def _frobenius(G, dims, eps):
    """Per-matrix Frobenius norm (fp32 accumulation) plus eps, shaped for broadcasting."""
    n = torch.linalg.vector_norm(G, dim=dims, dtype=torch.float32)
    return n + eps


def _normalised(G, out_dtype, eps, margin=1.0):
    """Copy G into a fresh contiguous `out_dtype` tensor, normalised per matrix by ||G||_F.

    The norm is taken in fp32 from the *input* tensor, before the cast, so a float16 run
    cannot overflow on a gradient with entries above 65504 and the fp32 head matrices are
    not rounded to bf16 first. Then |X| <= 1 by construction, which is what makes the
    float16 path safe.
    """
    b, n, m = G.shape
    scale = _frobenius(G, (1, 2), eps).to(torch.float32).view(b, 1, 1)
    if margin != 1.0:
        scale = scale * margin
    out = torch.empty((b, n, m), dtype=out_dtype, device=G.device)
    # promotes to fp32 internally, then casts once into `out`: one pass over the data
    torch.div(G, scale, out=out)
    return out


# ---------------------------------------------------------------------------------------
# the core: one normalised stack, n <= m
# ---------------------------------------------------------------------------------------


def _ns_core(X, sched, fuse=True):
    """Newton-Schulz on X[b, n, m] (already normalised, n <= m). Returns a new tensor."""
    b, n, m = X.shape
    a_s = [c[0] for c in sched]
    b_s = [c[1] for c in sched]
    c_s = [c[2] for c in sched]

    if not fuse:  # keep the reference's shape of the computation
        out = X
        for a, bb, c in zip(a_s, b_s, c_s):
            A = out @ out.transpose(1, 2)
            B = bb * A + c * (A @ A)
            out = a * out + B @ out
        return out

    cur = X
    if not sched:
        return cur
    nxt = torch.empty_like(X)
    A = torch.empty((b, n, n), dtype=X.dtype, device=X.device)
    B = torch.empty((b, n, n), dtype=X.dtype, device=X.device)
    for i in range(len(a_s)):
        torch.bmm(cur, cur.transpose(1, 2), out=A)      # A = X X^T
        torch.bmm(A, A, out=B)                          # B = A A
        B.mul_(c_s[i]).add_(A, alpha=b_s[i])            # B = b A + c A^2
        torch.baddbmm(cur, B, cur, beta=a_s[i], out=nxt)  # X' = a X + B X
        cur, nxt = nxt, cur
    return cur


def _ns_stack(G, steps, eps, dtype, coefs, fuse, out_scale, out=None, norm_margin=None):
    """The whole batched path for one group: normalise, decide the transpose, iterate.

    `out`, when given, is a preallocated destination of G's shape (compute dtype): the
    chunked caller allocates the answer once instead of holding a list of per-chunk results
    plus the `cat` of them, which for the 42 4096-square matrices is two extra 1.4 GiB
    tensors.
    """
    sched = (NS_COEFFS,) * steps if coefs is None else schedule(coefs)
    transposed = G.size(1) > G.size(2)
    X = G.transpose(1, 2) if transposed else G
    cd = resolve_dtype(G, dtype)
    margin = schedule_margin(coefs) if norm_margin is None else float(norm_margin)
    W = _normalised(X, cd, eps, margin=margin)
    U = _ns_core(W, sched, fuse=fuse)
    if out_scale is not None and out_scale != 1.0:
        U = U * out_scale
    if transposed:
        U = U.transpose(1, 2)
    if out is not None:
        out.copy_(U)
        return out
    return U


# ---------------------------------------------------------------------------------------
# public entry points
# ---------------------------------------------------------------------------------------


def zeropower(G, steps=5, eps=1e-7, *, dtype=None, coefs=None, fuse=True, out_scale=None,
              dtype_small=None, small_n=64, norm_margin=None):
    """Approximately orthogonalise the 2-D matrix G: same contract as zeropower_via_newtonschulz5."""
    if G.ndim != 2:
        raise ValueError(f"zeropower expects a 2-D matrix, got shape {tuple(G.shape)}")
    dtype = group_dtype(G.size(0), G.size(1), dtype, dtype_small, small_n)
    U = _ns_stack(G.unsqueeze(0), steps, eps, dtype, coefs, fuse, out_scale,
                  norm_margin=norm_margin)
    return U.squeeze(0)


#: the name the optimiser in Exp/v5-growth/optim_diff/orig_optim.py uses
zeropower_via_newtonschulz5 = zeropower


def zeropower_batched(
    G, steps=5, eps=1e-7, *, chunk=None, dtype=None, coefs=None, fuse=True, out_scale=None,
    dtype_small=None, small_n=64, norm_margin=None
):
    """zeropower for a stack G[n, rows, cols] of same-shape matrices.

    `chunk` is how many matrices go through one batched matmul. None = all of them, which is
    what the current optimiser does and what sets the peak memory: one chunk holds four
    buffers, 2 * chunk * min(rows, cols) * max(rows, cols) plus 2 * chunk * min^2 elements,
    so the temporaries scale linearly with `chunk` (see `plan_chunks`). Small chunks trade a
    few extra kernel launches for a much lower peak.
    """
    if G.ndim != 3:
        raise ValueError(f"zeropower_batched expects a stack, got shape {tuple(G.shape)}")
    dtype = group_dtype(G.size(1), G.size(2), dtype, dtype_small, small_n)
    N = G.size(0)
    if N == 0:
        return G.clone()
    if chunk is None or chunk >= N:
        return _ns_stack(G, steps, eps, dtype, coefs, fuse, out_scale,
                         norm_margin=norm_margin)
    out = torch.empty(G.shape, dtype=resolve_dtype(G, dtype), device=G.device)
    for i in range(0, N, chunk):
        _ns_stack(G[i : i + chunk], steps, eps, dtype, coefs, fuse, out_scale,
                  out=out[i : i + chunk], norm_margin=norm_margin)
    return out


def zeropower_list(gs, steps=5, eps=1e-7, *, chunk=None, dtype_small=None, small_n=64,
                   **kw):
    """zeropower over a list of 2-D tensors, never building the stack of all of them.

    Muon.step has the list already (one gradient per parameter of a shape group); the stack
    it builds today is another full-size copy of the gradients. This path stacks only one
    chunk at a time, so the peak drops by that stack.
    """
    if len(gs) == 0:
        return []
    shapes = {tuple(g.shape) for g in gs}
    if len(shapes) != 1:
        raise ValueError(
            "zeropower_list takes one Muon shape group at a time (all tensors the same "
            f"shape); got {sorted(shapes)}. Use zeropower_groups for several groups."
        )
    chunk = len(gs) if chunk is None else max(1, int(chunk))
    outs = []
    for i in range(0, len(gs), chunk):
        part = gs[i : i + chunk]
        U = zeropower_batched(torch.stack(part), steps, eps, chunk=None, dtype_small=None,
                              small_n=small_n, **kw)
        outs.extend(U.unbind(0))
    return outs


def muon_update(
    gs, ps, alpha, steps=5, eps=1e-7, *, chunk=8, dtype=None, coefs=None,
    fuse=True, out_scale=None, dtype_small=None, small_n=64, norm_margin=None,
):
    """The step Muon actually performs: orthogonalise a shape group and add the update in.

        p += alpha * NS(g)   for every (g, p) pair

    done one chunk at a time, so **neither the stacked gradients nor the stacked update is
    ever materialised**. With today's code the two stacks are 1.4 GiB each for the 42
    4096-square matrices, on top of ~5.6 GiB of matmul temporaries; here the peak is one
    chunk: `chunk` x 134 MB of buffers plus 2 x `chunk` x 67 MB. Nothing is returned, so the
    caller cannot accidentally hold on to the update either.

    `gs` and `ps` are the per-parameter gradient and parameter lists of one shape group (what
    `Muon.step` builds with `by_shape`), `alpha` the signed step size. Returns the number of
    parameters updated, which is handy for an assert in the optimiser.
    """
    if len(gs) != len(ps):
        raise ValueError(f"{len(gs)} gradients but {len(ps)} parameters")
    chunk = max(1, int(chunk))
    at = 0
    for i in range(0, len(gs), chunk):
        part = gs[i : i + chunk]
        U = zeropower_batched(torch.stack(part), steps, eps, chunk=None, dtype=dtype,
                              coefs=coefs, fuse=fuse, out_scale=out_scale,
                              dtype_small=dtype_small, small_n=small_n,
                              norm_margin=norm_margin)
        for u, p in zip(U.unbind(0), ps[i : i + chunk]):
            p.add_(u.to(p.dtype), alpha=alpha)
            at += 1
        del U, part
    return at


def muon_update_groups(
    groups, alpha, steps=5, eps=1e-7, *, group_small=True, small_n=256,
    max_pad_waste=1.5, chunk=8, dtype_small=None, tiny="ns", tiny_n=4, **kw
):
    """`muon_update` over every shape group of one optimiser step.

    `groups` is a list of (gradients, parameters) pairs, one per shape. Small groups are
    merged into one padded batch first (exact: every step is a polynomial in G G^T, so a zero
    row or column stays zero), which is what makes the 18 x 4x4 and 36 x 4x16384 matrices cost
    a handful of kernel launches instead of one group each.

    `tiny="skip"` goes further and does not orthogonalise a group whose smaller dimension is
    at most `tiny_n` (4 by default: the 18 x 4x4, 3 x 4x4096 and 36 x 4x16384 tensors) at
    all: it adds the Frobenius-normalised gradient, scaled so that the
    update's Frobenius norm matches what Newton-Schulz would have produced
    (`SCALE_MUON * sqrt(min(rows, cols))`, which is what a full-rank orthogonal matrix of that
    shape has). Justification is measurement, not taste: for n <= 4 the bf16 iteration carries
    4-11% error (see `test_ns.py` 2d) so there is little orthogonality to lose, and those
    groups are ~0.01% of the FLOPs. It is a maths change for those tensors and needs the 49M
    loss run like any other; `tiny="ns"` (the default) keeps today's behaviour.
    """
    total = 0
    work = []
    for gs, ps in groups:
        rows, cols = gs[0].shape
        n_small = min(rows, cols)
        if tiny == "skip" and n_small <= tiny_n:
            scale = SCALE_MUON * n_small ** 0.5
            for g, p in zip(gs, ps):
                u = g / g.norm().clamp_min(eps) * scale
                p.add_(u.to(p.dtype), alpha=alpha)
                total += 1
            continue
        if group_small and n_small <= small_n:
            work.append((gs, ps))
        else:
            total += muon_update(gs, ps, alpha, steps, eps, chunk=chunk,
                                 **dict(kw, dtype=group_dtype(rows, cols,
                                                              kw.get("dtype"),
                                                              dtype_small)))
    if not work:
        return total

    small = [(i, min(*gs[0].shape), max(*gs[0].shape), gs[0].shape[0] > gs[0].shape[1])
             for i, (gs, _) in enumerate(work)]
    for bucket in _bucket_small(small, waste=max_pad_waste):
        n_pad, m_pad = bucket["n"], bucket["m"]
        parts, spans, at = [], [], 0
        for (i, n, m, tr) in bucket["items"]:
            Xs = torch.stack(work[i][0])
            Xs = Xs.transpose(1, 2) if tr else Xs
            parts.append(_pad_to(Xs, n_pad, m_pad))
            spans.append((i, at, at + Xs.size(0), n, m, tr))
            at += Xs.size(0)
            del Xs
        U = zeropower_batched(torch.cat(parts, dim=0), steps, eps, chunk=None,
                              **dict(kw, dtype=group_dtype(n_pad, m_pad, kw.get("dtype"),
                                                           dtype_small)))
        for (i, lo, hi, n, m, tr) in spans:
            piece = U[lo:hi, :n, :m]
            if tr:
                piece = piece.transpose(1, 2)
            for u, p in zip(piece.unbind(0), work[i][1]):
                p.add_(u.to(p.dtype), alpha=alpha)
                total += 1
        del U, parts
    return total


def _pad_to(Xs, n_pad, m_pad):
    if Xs.size(1) == n_pad and Xs.size(2) == m_pad:
        return Xs
    out = Xs.new_zeros((Xs.size(0), n_pad, m_pad))
    out[:, : Xs.size(1), : Xs.size(2)].copy_(Xs)
    return out


def _as_stack(g):
    return g if isinstance(g, torch.Tensor) else torch.stack(list(g))


def _shape_of(g):
    """(rows, cols) of one group, whether it arrives as a stack or as a list of matrices."""
    s = tuple(g.shape) if isinstance(g, torch.Tensor) else tuple(g[0].shape)
    return s[-2], s[-1]


def _apply_group(g, steps, eps, chunk, kw):
    if isinstance(g, torch.Tensor):
        return zeropower_batched(g, steps, eps, chunk=chunk, **kw)
    return zeropower_list(list(g), steps, eps, chunk=chunk, **kw)


def _bucket_small(small, waste=1.5):
    """Group the small shape groups into padded buckets whose work stays within `waste` of
    the unpadded work. Padding to a common (n, m) makes the small matmuls worth launching,
    but padding a 4x4096 next to a 64x131072 would multiply its work by 500; the cap stops
    that. The cost measure is n * (n + m) per matrix, i.e. one Newton-Schulz step."""
    buckets = []
    for item in sorted(small, key=lambda t: (t[1], t[2])):
        _, n_i, m_i, _ = item
        for b in buckets:
            n2, m2 = max(b["n"], n_i), max(b["m"], m_i)
            natural = b["work"] + n_i * (n_i + m_i)
            padded = (len(b["items"]) + 1) * n2 * (n2 + m2)
            if padded <= waste * natural:
                b["items"].append(item)
                b["n"], b["m"], b["work"] = n2, m2, natural
                break
        else:
            buckets.append(dict(items=[item], n=n_i, m=m_i, work=n_i * (n_i + m_i)))
    return buckets


def zeropower_groups(
    groups, steps=5, eps=1e-7, *, group_small=True, small_n=256, chunk=None,
    max_pad_waste=1.5, dtype_small=None, **kw
):
    """Orthogonalise every shape group of one optimiser step; returns them in input order.

    `groups` is a list with one entry per shape group, exactly what Muon.step has: a
    [count, rows, cols] stack, or a plain list of 2-D tensors (then a list comes back and
    the full stack is never built). With `group_small`, groups whose smaller dimension is at
    most `small_n` are merged into padded batches: zero padding rows and columns is exact
    here, because every step is a polynomial in G G^T, so a zero row or column stays zero.
    The merge is capped by `max_pad_waste` so the padding cannot cost more time than it saves
    in kernel launches (see `_bucket_small`).
    """
    outs = [None] * len(groups)
    small = []
    for i, g in enumerate(groups):
        rows, cols = _shape_of(g)
        tr = rows > cols
        n, m = (cols, rows) if tr else (rows, cols)
        if group_small and n <= small_n:
            small.append((i, n, m, tr))
        else:
            outs[i] = _apply_group(g, steps, eps, chunk,
                                   dict(kw, dtype=group_dtype(rows, cols,
                                                              kw.get("dtype"), dtype_small)))
    if not small:
        return outs

    for bucket in _bucket_small(small, waste=max_pad_waste):
        n_pad, m_pad = bucket["n"], bucket["m"]
        parts, spans = [], []
        at = 0
        for (i, n, m, tr) in bucket["items"]:
            Xs = _as_stack(groups[i])
            Xs = Xs.transpose(1, 2) if tr else Xs
            parts.append(_pad_to(Xs, n_pad, m_pad))
            spans.append((i, at, at + Xs.size(0), n, m, tr))
            at += Xs.size(0)
        U = zeropower_batched(torch.cat(parts, dim=0), steps, eps, chunk=chunk,
                              **dict(kw, dtype=group_dtype(n_pad, m_pad, kw.get("dtype"),
                                                           dtype_small)))
        for (i, lo, hi, n, m, tr) in spans:
            piece = U[lo:hi, :n, :m]
            outs[i] = (piece.transpose(1, 2) if tr else piece).clone()
    return outs


def plan_chunks(n_matrices, rows, cols, bytes_budget, itemsize=2):
    """How many matrices fit in `bytes_budget` of temporaries for one batched call.

    A guide for the optimiser, not a guarantee: one chunk of the fused path holds four
    buffers, two of the matrix shape (n x m) and two of the Gram shape (n x n) with
    n = min(rows, cols).
    """
    n = min(rows, cols)
    m = max(rows, cols)
    per = itemsize * (2 * n * m + 2 * n * n)
    return max(1, min(int(n_matrices), int(bytes_budget // max(1, per))))
