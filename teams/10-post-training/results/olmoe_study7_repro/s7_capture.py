"""Study 7 capture: sampler log-probabilities and routing during decode, teacher-forced routing on the same tokens,
and the routing comparison. Pure tensor code; nothing here syncs the
host inside a decode loop (no .item(), .cpu(), or Python loop over tokens or experts per step).

Alignment (brief 3.2). Index j of every [.., T] tensor below is "the input position that predicts completion token
j": j = 0 is the last prompt token, j >= 1 is completion token j - 1. In `generate` that is forward number j (the
prefill forward is j = 0). In the trainer's unpadded teacher-forced forward over seq [k, P + T] it is position
P - 1 + j. Positions are compared only where completion token j is real (cmask[:, j]), which excludes padded and
post-end positions; the last sampled token is never fed back, so it has no input position of its own.

rollout_lp uses the arithmetic of policy.completion_logprobs: log_softmax(logits.float()).gather(token). In
`generate` the logits are `outputs.logits[:, -1].to(float32)`; the trainer's are `logits.float()`. So any difference
between rollout_lp and old_lp is the engine (left padding + KV cache vs one unpadded full-sequence forward), not the
arithmetic.
"""
from __future__ import annotations

import re

import torch

from transformers import LogitsProcessor

ROUTER_MODULE = re.compile(r"(^|\.)mlp\.gate$")


def router_modules(model) -> list:
    return [m for n, m in model.named_modules() if ROUTER_MODULE.search(n)]


# --- decode capture --------------------------------------------------------------------------------------------

class LPCapture(LogitsProcessor):
    """Logits processor that returns the scores unchanged and gathers, at call f, the log-probability of token f - 1
    under the forward of call f - 1. Keeps only the last two [B, V] log-softmax tensors (no output_logits)."""

    def __init__(self):
        self.calls = 0
        self.lps: list[torch.Tensor] = []
        self.last = None
        self.prev_last = None

    def __call__(self, input_ids, scores):
        if self.last is not None:
            self.lps.append(self.last[1].gather(-1, input_ids[:, -1:]).squeeze(-1))
        lsm = torch.log_softmax(scores.float(), -1)
        self.prev_last, self.last = self.last, (self.calls, lsm)
        self.calls += 1
        return scores

    def finish(self, sequences: torch.Tensor, width: int, n_gen: int) -> torch.Tensor:
        """[B, n_gen] log-probabilities of the generated tokens (sequences[:, width:width + n_gen])."""
        if n_gen <= 0:
            return torch.zeros(sequences.shape[0], 0, device=sequences.device)
        lps = self.lps[:n_gen - 1]
        src = next(x for x in (self.last, self.prev_last) if x is not None and x[0] == n_gen - 1)
        lps.append(src[1].gather(-1, sequences[:, width + n_gen - 1:width + n_gen]).squeeze(-1))
        self.last = self.prev_last = None
        return torch.stack(lps, 1)


class RouterCapture:
    """Forward hooks on every router (mlp.gate) for the forwards of one `generate` call. Per forward and layer keeps
    the top-k ids (uint8) and weights (fp32) of the LAST input position of each row: the prompt's last token in the
    prefill forward, the single fed token in a decode forward. All tensor ops, no host sync."""

    def __init__(self, model, batch: int):
        self.mods = router_modules(model)
        self.B = batch
        self.ids = [[] for _ in self.mods]
        self.w = [[] for _ in self.mods]
        self.handles = []

    def _hook(self, li):
        def h(mod, _inp, out):
            w, idx = out[1], out[2]
            k = idx.shape[-1]
            self.ids[li].append(idx.reshape(self.B, -1, k)[:, -1].to(torch.uint8, copy=True))
            self.w[li].append(w.reshape(self.B, -1, k)[:, -1].to(torch.float32, copy=True))
        return h

    def __enter__(self):
        self.handles = [m.register_forward_hook(self._hook(i)) for i, m in enumerate(self.mods)]
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []

    def finish(self, n_gen: int, max_new: int):
        """(ids [L, B, max_new, k] uint8, w [L, B, max_new, k] fp32); forward j at index j, zero beyond n_gen."""
        if not self.mods or not self.ids[0]:
            return None, None
        ids = torch.stack([torch.stack(x[:n_gen], 1) for x in self.ids])  # [L, B, n_gen, k]
        w = torch.stack([torch.stack(x[:n_gen], 1) for x in self.w])
        if n_gen < max_new:
            pad = max_new - n_gen
            ids = torch.cat([ids, ids.new_zeros(ids.shape[0], ids.shape[1], pad, ids.shape[3])], 2)
            w = torch.cat([w, w.new_zeros(w.shape[0], w.shape[1], pad, w.shape[3])], 2)
        self.ids = self.w = None
        return ids, w


class TFRouterCapture:
    """Router hooks for a teacher-forced forward over seq [rows, S] (one or more micro chunks, in row order). Keeps
    positions P - 1 .. P - 2 + T of every row: index j predicts completion token j."""

    def __init__(self, model, plen: int, T: int):
        self.mods = router_modules(model)
        self.plen, self.T = plen, T
        self.ids = [[] for _ in self.mods]
        self.w = [[] for _ in self.mods]
        self.handles = []

    def _hook(self, li):
        def h(mod, _inp, out):
            w, idx = out[1], out[2]
            k = idx.shape[-1]
            S = self.plen + self.T
            sl = slice(self.plen - 1, self.plen - 1 + self.T)
            self.ids[li].append(idx.reshape(-1, S, k)[:, sl].to(torch.uint8, copy=True))
            self.w[li].append(w.reshape(-1, S, k)[:, sl].to(torch.float32, copy=True))
        return h

    def __enter__(self):
        self.handles = [m.register_forward_hook(self._hook(i)) for i, m in enumerate(self.mods)]
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []

    def result(self):
        if not self.mods or not self.ids[0]:
            return None, None
        return (torch.stack([torch.cat(x, 0) for x in self.ids]),   # [L, rows, T, k]
                torch.stack([torch.cat(x, 0) for x in self.w]))


# --- teacher-forced forward (mirrors policy.completion_logprobs exactly, optionally with entropy) ---------------

def tf_forward(policy, seq: torch.Tensor, plen: int, micro_rows: int | None, entropy: bool = False,
               routing: bool = False, row_order: torch.Tensor | None = None):
    """Log-probabilities [rows, T] computed exactly as train.chunked_logprobs (same chunking, same arithmetic), plus
    optional token entropy [rows, T] and teacher-forced routing (ids, w [L, rows, T, k]). row_order permutes the rows
    before chunking; the outputs are returned in the original row order."""
    rows, T = seq.shape[0], seq.shape[1] - plen
    perm = row_order if row_order is not None else None
    s = seq[perm] if perm is not None else seq
    step = micro_rows if micro_rows and micro_rows < rows else rows
    lps, ents = [], []
    cap = TFRouterCapture(policy.model, plen, T) if routing else None
    with torch.no_grad():
        if cap is not None:
            cap.__enter__()
        try:
            for i in range(0, rows, step):
                logits = policy.logits(s[i:i + step])[:, plen - 1:-1, :].float()
                lsm = torch.log_softmax(logits, -1)
                lps.append(lsm.gather(-1, s[i:i + step, plen:, None]).squeeze(-1))
                if entropy:
                    ents.append(-(lsm.exp() * lsm).sum(-1))
                del logits, lsm
        finally:
            if cap is not None:
                cap.__exit__()
    lp = torch.cat(lps, 0)
    ent = torch.cat(ents, 0) if entropy else None
    ids = w = None
    if cap is not None:
        ids, w = cap.result()
    if perm is not None:
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(rows, device=perm.device)
        lp = lp[inv]
        ent = ent[inv] if ent is not None else None
        if ids is not None:
            ids, w = ids[:, inv], w[:, inv]
    return lp, ent, ids, w


# --- routing comparison ------------------------------------------------------------------------------------------

def top1_of(ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return ids.long().gather(-1, w.argmax(-1, keepdim=True)).squeeze(-1)


def set_mask(ids: torch.Tensor) -> torch.Tensor:
    """64-bit mask of the top-k set (distinct ids; bit 63 wraps to the sign bit, equality still exact)."""
    return torch.bitwise_left_shift(torch.ones_like(ids, dtype=torch.long), ids.long()).sum(-1)


def compare(a_ids, a_w, b_ids, b_w, valid: torch.Tensor):
    """Per-layer top-1 and top-k set flip counts over real completion positions."""
    mask = valid[None]
    top1_diff = top1_of(a_ids, a_w) != top1_of(b_ids, b_w)
    set_diff = set_mask(a_ids) != set_mask(b_ids)
    return (top1_diff & mask).sum((1, 2)), (set_diff & mask).sum((1, 2))
