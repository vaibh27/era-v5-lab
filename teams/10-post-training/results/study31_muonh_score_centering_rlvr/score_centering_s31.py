"""Study 31: Top-k=128 Score Centering, SkyRL CISPO, and FP32 LM-head helpers for Muon-only MoE RLVR."""
from __future__ import annotations

from contextlib import contextmanager
import math
import torch
import torch.nn.functional as F


class TopKScoreCapture:
    """Capture exact FP32 rollout token log-probs AND top-k sampler distribution with zero decode-loop CPU syncs.

    Used as a HuggingFace LogitsProcessor during `model.generate()`.
    Mirrors `LPCapture`: gathers each sampled token's FP32 log-prob on GPU on the subsequent call (keeping only
    the last two [B, V] log-softmax tensors in VRAM) and buffers compact (int32 indices, float16 probs) of shape
    [B, T, k] (~4.7 MB for B=16, T=384, k=128) on GPU until a single transfer in `finish()`.
    """

    def __init__(self, temperature: float, top_k: int = 128, capture_topk: bool = True):
        if temperature <= 0.0:
            raise ValueError("temperature must be > 0")
        self.temperature = float(temperature)
        self.top_k = int(top_k)
        self.capture_topk = bool(capture_topk)
        self._calls: int = 0
        self._last_lsm: tuple[int, torch.Tensor] | None = None
        self._prev_last_lsm: tuple[int, torch.Tensor] | None = None
        self._gathered_lps: list[torch.Tensor] = []
        self._topk_idx: list[torch.Tensor] = []
        self._topk_probs: list[torch.Tensor] = []

    def __call__(self, input_ids: torch.Tensor | None, scores: torch.Tensor) -> torch.Tensor:
        if self._last_lsm is not None and input_ids is not None:
            self._gathered_lps.append(self._last_lsm[1].gather(-1, input_ids[:, -1:]).squeeze(-1))
        tempered = scores.float() / self.temperature
        lsm = F.log_softmax(tempered, dim=-1)
        self._prev_last_lsm, self._last_lsm = self._last_lsm, (self._calls, lsm)
        if self.capture_topk:
            k = min(self.top_k, tempered.shape[-1])
            top_vals, top_idx = torch.topk(tempered, k=k, dim=-1)
            top_probs = torch.softmax(top_vals, dim=-1).to(torch.float16)
            self._topk_idx.append(top_idx.to(torch.int32))
            self._topk_probs.append(top_probs)
        self._calls += 1
        return scores

    def finish(
        self,
        seq: torch.Tensor,
        width: int,
        horizon: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Extract exact FP32 sampled token log-probs [B, T] and optional top-k [B, T, k] where T = min(gen, horizon)."""
        bsz = seq.shape[0]
        n_gen = max(0, min(seq.shape[1] - width, horizon))
        device = seq.device
        if n_gen == 0:
            self._last_lsm = self._prev_last_lsm = None
            self._gathered_lps.clear()
            self._topk_idx.clear()
            self._topk_probs.clear()
            empty_lp = torch.zeros((bsz, 0), dtype=torch.float32, device=device)
            if not self.capture_topk:
                return empty_lp, None, None
            return (
                empty_lp,
                torch.zeros((bsz, 0, self.top_k), dtype=torch.int32),
                torch.zeros((bsz, 0, self.top_k), dtype=torch.float16),
            )

        if len(self._gathered_lps) >= n_gen:
            out_lp = torch.stack(self._gathered_lps[:n_gen], dim=1).to(device=device, dtype=torch.float32)
        else:
            lps = list(self._gathered_lps[: n_gen - 1])
            src = next(
                (x for x in (self._last_lsm, self._prev_last_lsm) if x is not None and x[0] == n_gen - 1),
                None,
            )
            if src is None:
                raise RuntimeError(
                    f"TopKScoreCapture missing step {n_gen - 1} (calls={self._calls}, gathered={len(self._gathered_lps)})"
                )
            tok = seq[:, width + n_gen - 1 : width + n_gen].to(src[1].device)
            lps.append(src[1].gather(-1, tok).squeeze(-1))
            out_lp = torch.stack(lps, dim=1).to(device=device, dtype=torch.float32)
        self._last_lsm = self._prev_last_lsm = None
        self._gathered_lps.clear()

        if not self.capture_topk:
            self._topk_idx.clear()
            self._topk_probs.clear()
            return out_lp, None, None

        idx_buf = torch.stack(self._topk_idx[:n_gen], dim=1).cpu()
        prob_buf = torch.stack(self._topk_probs[:n_gen], dim=1).cpu()
        self._topk_idx.clear()
        self._topk_probs.clear()
        return out_lp, idx_buf, prob_buf


def tis_token_loss(
    lp: torch.Tensor,
    old_lp: torch.Tensor,
    adv: torch.Tensor,
    valid: torch.Tensor,
    tis_w: torch.Tensor,
    denom: torch.Tensor,
    clip_eps: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard Dr. GRPO + TIS PPO-clipped token loss (matches train_s17.token_loss)."""
    log_ratio = (lp - old_lp).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    adv_b = adv.unsqueeze(1)
    surr1 = ratio * adv_b
    surr2 = clipped_ratio * adv_b
    loss = -(tis_w * torch.minimum(surr1, surr2) * valid).sum() / denom
    clipped = (((adv_b > 0) & (ratio > 1.0 + clip_eps)) | ((adv_b < 0) & (ratio < 1.0 - clip_eps))) & valid
    return loss, clipped.sum()


def cispo_token_loss(
    lp: torch.Tensor,
    old_lp: torch.Tensor,
    adv: torch.Tensor,
    valid: torch.Tensor,
    tis_w: torch.Tensor,
    denom: torch.Tensor,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SkyRL CISPO clipped-IS policy gradient loss (matches merged rl-loop/grpo.py #1739)."""
    log_ratio = (lp - old_lp).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    clipped_is = ratio.clamp(1.0 - eps_low, 1.0 + eps_high).detach()
    adv_b = adv.unsqueeze(1)
    loss = -(tis_w * clipped_is * adv_b * lp * valid).sum() / denom
    clipped = ((ratio < 1.0 - eps_low) | (ratio > 1.0 + eps_high)) & valid
    return loss, clipped.sum()


def score_centered_tis_loss(
    lsm: torch.Tensor,
    targets: torch.Tensor,
    old_lp: torch.Tensor,
    adv: torch.Tensor,
    valid: torch.Tensor,
    tis_w: torch.Tensor,
    top_idx: torch.Tensor,
    top_probs: torch.Tensor,
    denom: torch.Tensor,
    clip_eps: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Top-k Score-Centered PPO policy gradient loss (Nathan Lambert / Tufa Labs / Tinker StableReinforce).

    Centers each token's score `log pi_theta(y_t | s_t)` by its stopgrad sampler-weighted top-k expectation
    `sum_{v in S_k} mu_tilde(v) * log pi_theta(v | s_t)` so execution-mismatch drift vanishes identically
    while preserving exact zero bias when `mu == pi_theta` (for full vocab / high-mass top-k).

    Crucially, Score Centering REPLACES quantization mismatch TIS (`tis_w` is intentionally not multiplied
    onto `centered_lp`, because token-dependent `tis_w(y_t) ~ pi/mu` would break exact zero-drift cancellation
    by leaving `-E_mu[grad log pi] != 0`), while retaining the staleness PPO ratio `pi_theta / pi_theta_old`
    for Epoch-2 weight staleness clipping.

    Returns (loss, clipped_count, selected_lp).
    """
    _ = tis_w
    lp = lsm.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    expected_lp = (lsm.gather(-1, top_idx.long()) * top_probs.float()).sum(dim=-1)
    centered_lp = lp - expected_lp

    log_ratio = (lp.detach() - old_lp).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    adv_b = adv.unsqueeze(1)
    # Staleness PPO clip gating (Epoch 1: ratio == 1.0 identically; Epoch 2: clips stale steps)
    active_clip = ((adv_b > 0) & (ratio > 1.0 + clip_eps)) | ((adv_b < 0) & (ratio < 1.0 - clip_eps))
    eff_w = torch.where(active_clip, torch.zeros_like(ratio), ratio)
    loss = -(eff_w.detach() * adv_b * centered_lp * valid).sum() / denom
    clipped = active_clip & valid
    return loss, clipped.sum(), lp


def mismatch_telemetry(trainer_lp: torch.Tensor, rollout_lp: torch.Tensor, valid: torch.Tensor) -> dict:
    """Measure rollout-vs-trainer logprob correlation and absolute drift on valid completion tokens."""
    mask = valid.bool()
    n = int(mask.sum().item())
    if n == 0:
        return {"tokens": 0, "mean_abs_lp_diff": 0.0, "max_abs_lp_diff": 0.0, "lp_corr": 1.0}
    a = trainer_lp[mask].float()
    b = rollout_lp[mask].float()
    diff = (a - b).abs()
    mean_abs = float(diff.mean().item())
    max_abs = float(diff.max().item())
    if n < 2:
        corr = 1.0
    else:
        a0 = a - a.mean()
        b0 = b - b.mean()
        denom = float((a0.norm() * b0.norm()).item())
        corr = float((a0 * b0).sum().item() / denom) if denom > 1e-12 else 1.0
    return {
        "tokens": n,
        "mean_abs_lp_diff": mean_abs,
        "max_abs_lp_diff": max_abs,
        "lp_corr": corr,
    }


@contextmanager
def fp32_lm_head_context(model: torch.nn.Module, enabled: bool):
    """Temporarily compute `model.lm_head` in FP32 without altering stored parameter dtype or training grads."""
    if not enabled or not hasattr(model, "lm_head"):
        yield
        return
    head = model.lm_head
    orig_forward = head.forward

    def _fp32_forward(x: torch.Tensor) -> torch.Tensor:
        w = head.weight.float()
        b = head.bias.float() if head.bias is not None else None
        return F.linear(x.float(), w, b)

    head.forward = _fp32_forward
    try:
        yield
    finally:
        head.forward = orig_forward
