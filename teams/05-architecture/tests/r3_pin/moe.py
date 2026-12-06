"""V5 mixture-of-experts FFN: loss-free router + routed experts + shared expert.  [v5prod/v5/model/moe.py]

SOURCES (read-only copies in $V5_ROOT/_v4_ref/models/): recurrence_model_3b_moe.py MoEGate 1471-1593 and MoEFFN 1594-1861 (structure,
shared expert, sort/dispatch), recurrence_model_120b_moe.py MoEGate 1532-1759 and MoEFFN 1760-2037 (the router V5 takes).
DIFF 3B vs 120B (done 29 Nov): the 120B router is a different router, DeepSeek-V3 loss-free: sigmoid scores, top-k on score + bias buffer,
gate values from UNBIASED scores, tiered bias controller with EMA, null slots with frozen null_logit, optional multinomial selection,
env-var knobs read inside forward, W_* = torch.empty. 3B: softmax over [experts + null], learned logit_bias parameter, balance loss.
DECISIONS (the lead D01, 29 Nov): router = 120B loss-free; top-8 on score + bias; gate values = unbiased sigmoid scores normalised over the selected 8;
bias is a buffer, never trained; router weight is an ordinary matrix (Muon); bias rule = DeepSeek-V3 b_i += rate * sign(mean_load - load_i), once per
OPTIMIZER step via update_balance(); V4 tiered controller kept as an option, default OFF; sequence-wise balance loss (weight 1e-4) on by default;
balance and z-loss reported as metrics; NO null experts (V4 feature; variable active params, breaks EP=8, frozen null_logit crashes reversible
backward); all knobs come from MoEConfig, no environment variable is read anywhere.

NOTE (R03 N2): DeepSeek-V3's routed scaling factor is NOT applied (gate weights sum to 1 over the selected 8); the shared expert and routed
branch are added with weight 1 each. N3: index_add_ on CUDA is non-deterministic in summation order: bit-exact-resume gate (gate 6) must run with the
deterministic dispatch or compare within a tolerance; planned, not done.
R03 CHANGES: M1 buffer dtype guard (_apply: logit_bias and _ema_usage fp32, accumulators fp64, never bf16); M2 balance-loss gradient is INJECTED
into the output (AddAuxLoss) so it survives the reversible no_grad first forward and reaches the router in the recompute pass; S1 router matmul in fp32 with
autocast off; S2 metrics kept as detached tensors (no per-layer GPU syncs); S3 world size > 1 without all_reduce raises, moe_ddp_ignore_names() for DDP
broadcast_buffers; S4 moe_checkpoint() wraps torch.utils.checkpoint with recompute_context on the recompute pass.

CHANGES vs V4: (1) bias update moved OUT of forward (V4 updated inside forward under `if self.training`; with the reversible stack the forward runs
twice, once under no_grad and once for the recompute, and under accumulation once per micro-batch: gate test_moe.py::v4_double_update shows it).
Routing statistics are counted in ONE forward per micro-batch: not while a reversible recompute is running (recompute_context()).
(2) routed expert weights are initialised explicitly (never torch.empty). (3) torch dispatch path only in this file version; the Triton grouped-GEMM
path with FusedScatterFn (V4 fused_weighted_scatter_add has no autograd: routed experts and router got no gradient, X19/X20) is the NEXT step and
needs the GPU for its gate (torch vs fused, forward and backward).

INIT RULES (rule, source):
  router.gate.weight  N(0, (0.05/sqrt(d_model))^2): step-0 logit std 0.05 so sigmoid scores are near 0.5 (D01). Source: my choice from the D01
                      requirement; V4 used N(0, 0.02^2) (logit std 0.02*sqrt(d) = 1.3 at d 4096, scores far from 0.5). Untested in training.
  routed experts      W_gate, W_up [E, d, h] and W_down [E, h, d]: N(0, 0.02^2) ONLY for standalone tests and the 8-expert fallback (3B rule). Production
                      experts are cloned from the trained dense FFN and perturbed at upcycling (arch doc section 5 step 2): init.py, not this file.
  shared width        d_shared_hidden 2048: V4 value, cited in Exp/v5-growth/STAGES.md line 6 (line 6, corrected 29 Nov from top-2 to top-8: top-8 is decided, ERA_V5_120B_Architecture_PRIVATE_26Nov2026.md section 4; top-k held fixed through growth).
  shared expert       N(0, 0.02^2) as V4 (_init_shared_weights); also replaced by the dense FFN clone at upcycling.
"""
from __future__ import annotations

import contextlib
import contextvars
import math
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

_RECOMPUTE = contextvars.ContextVar("v5_moe_recompute", default=False)


@contextlib.contextmanager
def recompute_context():
    """Wrap a reversible-stack recompute: routing statistics are not counted again inside it."""
    tok = _RECOMPUTE.set(True)
    try:
        yield
    finally:
        _RECOMPUTE.reset(tok)


def moe_checkpoint(fn, *args, **kw):
    """torch.utils.checkpoint with the routing statistics NOT counted again in the recompute pass (R03 S4). The reversible stack calls recompute_context() itself."""
    return _torch_checkpoint(fn, *args, use_reentrant=False,
                             context_fn=lambda: (contextlib.nullcontext(), recompute_context()), **kw)


AUX_GRAD_SCALE = [1.0]   # gradient handed to every injected auxiliary loss; the trainer sets 1/accum so aux terms are averaged over micro-batches like the CE (process-global)


# CRITIQUE3-infra P0.1 (CRITICAL, 30 Nov): the combine index_add_(0, tok, ye) with every token index repeated K times is non-deterministic on CUDA (atomic adds in
# arbitrary order), and the dispatch gather flat_x[tok] has the same index_add in its backward. A same-layout restore demands a bit-exact probe, so both are now
# fixed-order: dispatch = expand [N, K, d] then a permutation gather (its backward is a sum over K plus a unique-index scatter); combine = inverse permutation
# gather into [N, K, d] and a sum over K in fp32 (fixed order). Gate: tests/gpu/gpu_moe_bf16.py (same forward twice and backward twice bitwise, under
# torch.use_deterministic_algorithms(True)); CPU: tests/gates/test_moe_combine_det.py.
def dispatch_rows(flat_x: torch.Tensor, K: int, order: torch.Tensor, dtype=None) -> torch.Tensor:
    """rows of flat_x [N, d] for the N*K assignments in `order` (a permutation of the token-major n*K + k slots), cast to dtype; deterministic forward and backward"""
    N, d = flat_x.shape
    x = flat_x if dtype is None else flat_x.to(dtype)
    return x.unsqueeze(1).expand(N, K, d).reshape(N * K, d)[order]


def combine_rows(ye: torch.Tensor, order: torch.Tensor, N: int, K: int) -> torch.Tensor:
    """sum over the K slots of each token of ye [N*K, d] (rows in `order`), fp32, in a fixed order; returns [N, d] fp32"""
    inv = torch.empty_like(order); inv[order] = torch.arange(order.numel(), device=order.device)
    return ye.float()[inv].view(N, K, ye.shape[-1]).sum(1)


class _AddAuxLoss(torch.autograd.Function):
    """DeepSeek AddAuxiliaryLoss: y passes through unchanged; backward hands gradient 1 to the (already weighted) aux loss, so the balance-loss gradient
    flows into the router whenever y's backward runs, including a reversible recompute pass whose own returned aux is never summed into the loss."""

    @staticmethod
    def forward(ctx, y, aux):
        ctx.aux_dtype = aux.dtype
        return y

    @staticmethod
    def backward(ctx, gy):
        return gy, torch.full((), AUX_GRAD_SCALE[0], device=gy.device, dtype=ctx.aux_dtype)    # red-team M1: 1/accum, set by the trainer (model.set_loss_scale)


@dataclass
class MoEConfig:
    d_model: int = 4096
    d_hidden: int = 1024            # routed expert FFN width (locked spec)
    d_shared_hidden: int = 2048     # shared expert width (V4 value; spec only fixes 1 shared expert)
    num_experts: int = 96           # routed (384 at the 4x stage)
    top_k: int = 8
    bias_update_rate: float = 1e-3  # DeepSeek-V3 gamma
    balance_loss_weight: float = 1e-4   # DeepSeek-V3 sequence-wise balance loss
    router_logit_std: float = 0.05
    expert_init_std: float = 0.02
    down_init_std: Optional[float] = None   # None = expert_init_std; 0.0 = zero-init expert and shared down projections (X24 arm, paper 2609.19107 recipe)
    tiered_controller: bool = False     # V4 controller (EMA band, quadratic boost), default OFF
    tier_cap_lo: float = 0.02
    tier_cap_hi: float = 0.15
    tier_k_guard: float = 50.0
    tier_boost_max: float = 20.0
    tier_ema: float = 0.01
    dropout: float = 0.0
    dispatch: str = "grouped"       # FLIPPED 30 Nov (the lead rule: part 1 numerics + sync PASS, part 2 grouped 196.7 ms vs loop 2167.4 ms bf16, 11.0x). CRITIQUE2 H5: "torch" (per-expert loop, the reference) | "grouped" (device offsets + grouped GEMM, no host sync); grouped becomes the default after its GPU gate


class MoERouter(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.cfg = cfg
        E = cfg.num_experts
        self.gate = nn.Linear(cfg.d_model, E, bias=False)
        nn.init.normal_(self.gate.weight, mean=0.0, std=cfg.router_logit_std / math.sqrt(cfg.d_model))
        self.register_buffer("logit_bias", torch.zeros(E))                      # persistent, never a Parameter
        self.register_buffer("_acc_load", torch.zeros(E, dtype=torch.float64), persistent=False)
        self.register_buffer("_acc_assign", torch.zeros((), dtype=torch.float64), persistent=False)
        self.register_buffer("_ema_usage", torch.full((E,), 1.0 / E), persistent=True)   # used only by the tiered option
        self.last_metrics: dict = {}                                            # detached tensors, read at log time (R03 S2)

    def _apply(self, fn, recurse=True):
        keep = {n: self._buffers[n] for n in ("logit_bias", "_ema_usage", "_acc_load", "_acc_assign")}
        super()._apply(fn, recurse=recurse)
        want = {"logit_bias": torch.float32, "_ema_usage": torch.float32, "_acc_load": torch.float64, "_acc_assign": torch.float64}
        for n, v in keep.items():                                               # model.to(bf16) must not round the 1e-3 bias steps away (R03 M1)
            self._buffers[n] = v.to(device=self._buffers[n].device, dtype=want[n])
        return self

    def forward(self, x: torch.Tensor, keep: Optional[torch.Tensor] = None):
        """x [B, T, d] -> topk_idx [B, T, K], topk_weight [B, T, K] (sums to 1), aux (sequence-wise balance loss * weight).
        keep [B, T] bool (red-team L5): masked positions (padding, skipped documents) are left out of the balance loss and of the load counts; they are still routed."""
        B, T, _ = x.shape
        E, K = self.cfg.num_experts, self.cfg.top_k
        with torch.autocast(device_type=x.device.type, enabled=False):          # fp32 router matmul (R03 S1)
            raw = F.linear(x.float(), self.gate.weight.float())                 # [B, T, E]
        scores = torch.sigmoid(raw)                                             # unbiased gate values, in (0, 1)
        _, topk_idx = torch.topk(scores + self.logit_bias.to(scores.dtype), K, dim=-1)   # bias affects selection only
        sel = torch.gather(scores, -1, topk_idx)
        topk_weight = sel / sel.sum(-1, keepdim=True).clamp_min(1e-9)           # normalised over the selected K
        # DeepSeek-V3 sequence-wise balance loss: sum_i f_i P_i per sequence, f_i = E/(K T) * count_i, P_i = mean_t s_i / sum_j s_j
        one_hot = torch.zeros_like(scores).scatter_(-1, topk_idx, 1.0)
        if keep is None:
            f = one_hot.sum(1) * (E / (K * T))                                  # [B, E]
            P = (scores / scores.sum(-1, keepdim=True).clamp_min(1e-9)).mean(1) # [B, E]
            n_tok = float(B * T)
        else:
            kf = keep.to(scores.dtype).unsqueeze(-1); Tk = kf.sum(1).clamp_min(1.0)   # [B,1,1] -> [B,1]
            one_hot = one_hot * kf
            f = one_hot.sum(1) * (E / K) / Tk
            P = ((scores / scores.sum(-1, keepdim=True).clamp_min(1e-9)) * kf).sum(1) / Tk
            n_tok = kf.sum()                                                    # CRITIQUE3 M3: a device tensor, no host sync (production always passes keep)
        l_bal = (f * P).sum(-1).mean()
        aux = self.cfg.balance_loss_weight * l_bal if self.training else raw.new_zeros(())
        with torch.no_grad():
            lse = torch.logsumexp(raw, dim=-1)
            self.last_metrics = {"balance_loss": l_bal.detach(), "z_loss": (lse ** 2).mean(),
                                 "max_load_frac": one_hot.sum((0, 1)).max() / ((n_tok * K).clamp_min(1.0) if torch.is_tensor(n_tok) else max(n_tok * K, 1.0)) * E}
            if self.training and not _RECOMPUTE.get():                          # count ONCE per micro-batch
                self._acc_load += one_hot.sum((0, 1)).double()
                self._acc_assign += n_tok * K
        return topk_idx, topk_weight, aux

    @torch.no_grad()
    def update_balance(self, all_reduce: Optional[Callable[[torch.Tensor], torch.Tensor]] = None) -> torch.Tensor:
        """Once per OPTIMIZER step. all_reduce (sum over DP and EP ranks) is applied to the accumulated counts. Returns the load fractions used."""
        self._require_reduce(all_reduce)
        load, assign = self._acc_load.clone(), self._acc_assign.clone()
        if all_reduce is not None:
            load, assign = all_reduce(load), all_reduce(assign)
        frac = (load / assign.clamp_min(1.0)).float()                           # [E], sums to 1 when assign > 0
        E, c = self.cfg.num_experts, self.cfg
        if float(assign) > 0:
            if not c.tiered_controller:                                         # plain DeepSeek-V3
                self.logit_bias += c.bias_update_rate * torch.sign(1.0 / E - frac)
            else:                                                               # V4 tiered controller, default off
                self._ema_usage.mul_(1 - c.tier_ema).add_(c.tier_ema * frac)
                u = self._ema_usage
                below, above = u < c.tier_cap_lo, u > c.tier_cap_hi
                up = (1.0 + c.tier_k_guard * ((c.tier_cap_lo - u) / c.tier_cap_lo).clamp(min=0) ** 2).clamp(max=c.tier_boost_max)
                dn = (1.0 + c.tier_k_guard * ((u - c.tier_cap_hi) / c.tier_cap_hi).clamp(min=0) ** 2).clamp(max=c.tier_boost_max)
                sign = torch.where(u < 1.0 / E, torch.ones_like(u), -torch.ones_like(u))
                step = torch.where(below, c.bias_update_rate * up, torch.where(above, -c.bias_update_rate * dn, c.bias_update_rate * sign))
                self.logit_bias += step
        self._acc_load.zero_(); self._acc_assign.zero_()
        return frac

    def _require_reduce(self, all_reduce):
        if all_reduce is None and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            raise RuntimeError("update_balance needs all_reduce when world size > 1 (counts must be summed over DP and EP ranks)")


def grouped_gemm_ref(a: torch.Tensor, b: torch.Tensor, offsets: torch.Tensor, bound: int) -> torch.Tensor:
    """Torch reference of triton_grouped_gemm_offsets: rows offsets[e]:offsets[e+1] of a times b[e]. CPU stand-in for the Triton kernel (reads offsets on the host,
    which is free on CPU); the CUDA path never calls it."""
    off = offsets.tolist()
    return torch.cat([a[off[e]:off[e + 1]] @ b[e] for e in range(b.shape[0])], 0) if a.shape[0] else a.new_zeros(0, b.shape[2])


class MoEFFN(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.cfg = cfg
        E, d, h = cfg.num_experts, cfg.d_model, cfg.d_hidden
        self.router = MoERouter(cfg)
        self.W_gate = nn.Parameter(torch.randn(E, d, h) * cfg.expert_init_std)
        self.W_up = nn.Parameter(torch.randn(E, d, h) * cfg.expert_init_std)
        dstd = cfg.expert_init_std if cfg.down_init_std is None else cfg.down_init_std
        self.W_down = nn.Parameter(torch.randn(E, h, d) * dstd)
        self.shared_gate = nn.Linear(d, cfg.d_shared_hidden, bias=False)
        self.shared_up = nn.Linear(d, cfg.d_shared_hidden, bias=False)
        self.shared_down = nn.Linear(cfg.d_shared_hidden, d, bias=False)
        for m in (self.shared_gate, self.shared_up):
            m.weight.data.normal_(mean=0.0, std=cfg.expert_init_std)
        self.shared_down.weight.data.normal_(mean=0.0, std=dstd)

    def _routed_grouped(self, flat_x, topk_idx, topk_weight):
        """CRITIQUE2 H5: sort by expert on the device, offsets by cumsum, three grouped GEMMs, weighted fp32 index_add. No host sync on CUDA (the bound is N)."""
        N, d = flat_x.shape; K = topk_idx.shape[-1]; E = self.cfg.num_experts; dev = flat_x.device
        tok = torch.arange(N, device=dev).repeat_interleave(K)
        exp, w = topk_idx.reshape(-1), topk_weight.reshape(-1)
        order = exp.argsort(stable=True)
        tok, exp, w = tok[order], exp[order], w[order]
        offsets = torch.zeros(E + 1, dtype=torch.int64, device=dev)
        torch.cumsum(torch.zeros(E, dtype=torch.int64, device=dev).scatter_add_(0, exp, torch.ones_like(exp)), 0, out=offsets[1:])   # GPU gate 30 Nov: bincount synced (data-dependent size)
        if flat_x.is_cuda:
            from v5.kernels.triton_moe_grouped_gemm import triton_grouped_gemm_offsets as gg
        else:
            gg = grouped_gemm_ref
        # CRITIQUE3 H1 (30 Nov): the MoE input is fp32 (fp32 stream since CRITIQUE2 H1) and the Triton grouped GEMM is a custom autograd Function that autocast does not
        # reach, so the routed experts ran fp32 (TF32 / IEEE) with fp32 saved activations. Cast to the autocast dtype here; the weighted sum stays fp32 (index_add_ below).
        dt = torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else flat_x.dtype
        xs = dispatch_rows(flat_x, K, order, dt)                                 # P0.1: deterministic gather (was flat_x[tok])
        he = F.silu(gg(xs, self.W_gate.to(dt), offsets, N)) * gg(xs, self.W_up.to(dt), offsets, N)
        if self.training and self.cfg.dropout > 0:
            he = F.dropout(he, p=self.cfg.dropout)
        ye = gg(he, self.W_down.to(dt), offsets, N) * w.unsqueeze(-1).to(dt)
        return combine_rows(ye, order, N, K).to(flat_x.dtype)                   # P0.1: fixed-order fp32 combine (was index_add_ with repeated indices)

    def _routed(self, flat_x, topk_idx, topk_weight):
        """Torch path: sort assignments by expert, per-expert SwiGLU on its token group, weighted index_add. Reference for the fused path."""
        N, d = flat_x.shape
        K = topk_idx.shape[-1]
        tok = torch.arange(N, device=flat_x.device).repeat_interleave(K)
        exp, w = topk_idx.reshape(-1), topk_weight.reshape(-1)
        order = exp.argsort()
        tok, exp, w = tok[order], exp[order], w[order]
        counts = torch.bincount(exp, minlength=self.cfg.num_experts).tolist()
        out = torch.zeros(N, d, device=flat_x.device, dtype=torch.float32)       # CRITIQUE2 H5: the 8 expert outputs of a token are summed in fp32
        start = 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            ti, we = tok[start:start + c], w[start:start + c]
            xe = flat_x[ti]
            he = F.silu(xe @ self.W_gate[e].to(xe.dtype)) * (xe @ self.W_up[e].to(xe.dtype))
            if self.training and self.cfg.dropout > 0:
                he = F.dropout(he, p=self.cfg.dropout)
            ye = (he @ self.W_down[e].to(xe.dtype)) * we.unsqueeze(-1).to(xe.dtype)
            out.index_add_(0, ti, ye.float())
            start += c
        return out.to(flat_x.dtype)

    def forward(self, x: torch.Tensor, keep: Optional[torch.Tensor] = None):
        B, T, d = x.shape
        sh = F.silu(self.shared_gate(x)) * self.shared_up(x)
        if self.training and self.cfg.dropout > 0:
            sh = F.dropout(sh, p=self.cfg.dropout)
        shared_out = self.shared_down(sh)
        topk_idx, topk_weight, aux = self.router(x, keep)
        if getattr(self, "ep", None) is not None:                                 # X38.2: expert parallel (v5/dist/ep.py, set by apply_ep)
            from v5.dist.ep import ep_routed
            routed = ep_routed(self, x.reshape(B * T, d), topk_idx, topk_weight).view(B, T, d)
        else:
            routed = (self._routed_grouped if self.cfg.dispatch == "grouped" else self._routed)(x.reshape(B * T, d), topk_idx, topk_weight).view(B, T, d)
        y = shared_out + routed
        if self.training and torch.is_grad_enabled() and aux.requires_grad:
            y = _AddAuxLoss.apply(y, aux)                                       # balance-loss gradient injected into the router (R03 M2)
        return y, aux.detach()                                                  # aux returned for logging only; do NOT add it to the loss again


def moe_ddp_ignore_names(model: nn.Module) -> list[str]:
    """Buffer names DDP must not broadcast from rank 0 (logit_bias is updated identically on every rank from all-reduced counts). Pass the result to
    DistributedDataParallel._set_params_and_buffers_to_ignore_for_model, or construct DDP with broadcast_buffers=False (R03 S3)."""
    return [n for n, _ in model.named_buffers() if n.split(".")[-1] in ("logit_bias", "_ema_usage", "_acc_load", "_acc_assign", "_acc_n", "variance_ema", "_var_acc", "_var_n")]   # red-team H1: every per-rank accumulator
