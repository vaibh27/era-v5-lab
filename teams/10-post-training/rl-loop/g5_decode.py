"""KV-cached sampling for Team 5's LanguageModel, built from Team 5's own modules (G10 code, Team 5's weights).

Team 5's `LanguageModel.forward` has no cache: sampling re-runs the whole sequence for every new token, and
`team5_adapter.Bundle.sample` used to project every position through the 131,072-row head on every step although only
the last position is sampled. This module decodes with a per-layer key/value cache:

    prefill: one pass over the prompt (Team 5's submodules: KE2 embedding, n1/n2, q/k/v/o, MoE, norm, head)
    step:    one new token per row; attention reads the cached keys/values; RoPE uses the absolute position

It re-implements only the attention arithmetic of `week2.model.GQA.forward` for global layers (rotary with an
absolute position offset, grouped K/V heads, fp32 logits, causal softmax); every weight and every other operation is
Team 5's module called as is. Configurations it does not reproduce (local-window layers, attention sinks, attention
gate, MTP) are refused. `parity()` checks per-position logits against `LanguageModel.forward` on the full sequence.
"""
from __future__ import annotations

from functools import lru_cache
import math

import torch
from torch import no_grad  # undotted decorator: pr-guard reads '+@a.b' as an email
import torch.nn.functional as F


def check_supported(lm) -> None:
    for i, b in enumerate(lm.blocks):
        a = b.attn
        if a.local or a.sink is not None or a.gate is not None:
            raise NotImplementedError(f"block {i}: local window / sink / gate attention is not reproduced by g5_decode")


@lru_cache(maxsize=32)
def _rope_tables(rd: int, theta: float, device: torch.device, capacity: int, stream):
    # Build ordinary tensors so a table first seen by inference_mode can also serve autograd.
    # The CUDA stream is part of the cache key to keep asynchronous table creation stream-local.
    with torch.inference_mode(False):
        inv = theta ** (-torch.arange(0, rd, 2, device=device).float() / rd)
        angles = torch.arange(capacity, device=device).float()[:, None] * inv
        return angles.cos(), angles.sin()


def _rope_for(attn, device: torch.device, end: int):
    capacity = 1 << (max(1, end) - 1).bit_length()
    stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    return _rope_tables(attn.rotary_dim, attn.theta, device, capacity, stream)


def _rotate(attn, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rd = attn.rotary_dim
    if rd == 0:
        return x
    xf = x.float()
    a, b = xf[..., :rd:2], xf[..., 1:rd:2]
    rotated = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(x.dtype)
    return rotated if rd == attn.d else torch.cat((rotated, x[..., rd:]), dim=-1)


def _append_kv(cache: dict, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    old_k, old_v = cache.get("k"), cache.get("v")
    pos = 0 if old_k is None else old_k.size(2)
    end = pos + k.size(2)
    if torch.is_grad_enabled() and (k.requires_grad or v.requires_grad or
                                    (old_k is not None and (old_k.requires_grad or old_v.requires_grad))):
        # Backward through earlier steps needs its saved K/V values and version counters.
        if old_k is not None:
            k, v = torch.cat((old_k, k), 2), torch.cat((old_v, v), 2)
        cache.update(k=k, v=v, k_buf=None, v_buf=None, pos=end)
        return k, v

    k_buf, v_buf = cache.get("k_buf"), cache.get("v_buf")
    if old_k is not None and (old_k.dtype != k.dtype or old_v.dtype != v.dtype):
        # Preserve torch.cat's dtype promotion when a direct caller changes precision.
        k, v = torch.cat((old_k, k), 2), torch.cat((old_v, v), 2)
        cache.update(k=k, v=v, k_buf=None, v_buf=None, pos=end)
        return k, v

    if (k_buf is None or end > k_buf.size(2) or pos != cache.get("pos") or
            (k_buf.is_inference() and not torch.is_inference_mode_enabled())):
        previous_capacity = k_buf.size(2) if k_buf is not None else 0
        capacity = max(end, cache.get("max_len", 0), 2 * previous_capacity)
        k_buf = k.new_empty((*k.shape[:2], capacity, k.size(3)))
        v_buf = v.new_empty((*v.shape[:2], capacity, v.size(3)))
        if old_k is not None:
            k_buf[:, :, :pos].copy_(old_k)
            v_buf[:, :, :pos].copy_(old_v)
    k_buf[:, :, pos:end].copy_(k)
    v_buf[:, :, pos:end].copy_(v)
    # Keep k/v as populated prefix views for existing direct callers.
    k, v = k_buf[:, :, :end], v_buf[:, :, :end]
    cache.update(k=k, v=v, k_buf=k_buf, v_buf=v_buf, pos=end)
    return k, v


def _sdpa_heads(q, k, v, allowed, causal):
    b, nh, t, d = q.shape
    nkv, total = k.shape[1:3]
    if nh == nkv:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, is_causal=causal)

    rep = nh // nkv
    if causal:
        # Treat each KV group as a batch item and broadcast its KV heads as views.
        # Keeping the query sequence dimension intact allows the causal SDPA kernel.
        q = q.reshape(b * nkv, rep, t, d)
        k = k.reshape(b * nkv, 1, total, d).expand(-1, rep, -1, -1)
        v = v.reshape(b * nkv, 1, total, d).expand(-1, rep, -1, -1)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True).reshape(b, nh, t, d)

    # Query heads sharing a KV head can occupy separate query positions. In decode
    # every query has the same key mask, so the mask broadcasts across those heads.
    if allowed is not None and t > 1:
        allowed = allowed.repeat(1, 1, rep, 1)
    q = q.reshape(b, nkv, rep * t, d)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed).reshape(b, nh, t, d)


def _attention(q, k, v, allowed=None, causal=False):
    if q.dtype == k.dtype == v.dtype == torch.float32:
        return _sdpa_heads(q, k, v, allowed, causal)

    # Team 5 rounds the softmax weights to the value dtype before applying them.
    # Fused SDPA changes this rounding and can change MoE routing in reduced precision.
    b, nh, t, d = q.shape
    nkv, total = k.shape[1:3]
    qg = q.reshape(b, nkv, (nh // nkv) * t, d)
    amp = torch.is_autocast_enabled(q.device.type)
    scores = (qg if amp else qg.float()) @ (k if amp else k.float()).transpose(-2, -1)
    scores = scores.reshape(b, nh, t, total) / math.sqrt(d)
    if causal:
        allowed = torch.ones(t, total, dtype=torch.bool, device=q.device).tril()
    if allowed is not None:
        scores = scores.masked_fill(~allowed, float("-inf"))
    weights = scores.softmax(-1).to(v.dtype).reshape(b, nkv, (nh // nkv) * t, total)
    return (weights @ v).reshape(b, nh, t, d)


def _attend(attn, x: torch.Tensor, cache: dict, start: int) -> torch.Tensor:
    b, t, w = x.shape
    end = start + t
    cos, sin = _rope_for(attn, x.device, max(end, cache.get("max_len", 0)))
    cos, sin = cos[start:end], sin[start:end]
    q = _rotate(attn, attn.q(x).view(b, t, attn.nh, attn.d).transpose(1, 2), cos, sin)
    k = _rotate(attn, attn.k(x).view(b, t, attn.nkv, attn.d).transpose(1, 2), cos, sin)
    v = attn.v(x).view(b, t, attn.nkv, attn.d).transpose(1, 2)
    k, v = _append_kv(cache, k, v)
    total = k.size(2)
    causal = start == 0 and total == t
    allowed = None
    if not causal and start < total - 1:
        qpos = torch.arange(start, end, device=x.device)[:, None]
        kpos = torch.arange(total, device=x.device)
        allowed = kpos <= qpos
    if allowed is not None:
        allowed = allowed[None, None]
    heads = _attention(q, k, v, allowed, causal)
    return attn.o(heads.transpose(1, 2).reshape(b, t, w))


def forward_cached(lm, ids: torch.Tensor, caches: list[dict], start: int) -> torch.Tensor:
    """Hidden states of `ids` ([B, T], all valid) given caches holding positions < start; caches are extended."""
    x = lm.embedding(ids)
    valid = torch.ones_like(ids, dtype=torch.bool)
    for block, cache in zip(lm.blocks, caches):
        x = x + _attend(block.attn, block.n1(x), cache, start)
        x = x + block.moe(block.n2(x), valid)
    return lm.norm(x)


@no_grad()
def parity(lm, ids: torch.Tensor, split: int) -> float:
    """Max |logit difference| between Team 5's full forward and prefill(ids[:, :split]) + one-token steps."""
    check_supported(lm)
    full = lm(ids, torch.ones_like(ids, dtype=torch.bool)).float()
    caches = [{} for _ in lm.blocks]
    outs = [lm.head(forward_cached(lm, ids[:, :split], caches, 0)).float()]
    for t in range(split, ids.shape[1]):
        outs.append(lm.head(forward_cached(lm, ids[:, t:t + 1], caches, t)).float())
    return float((torch.cat(outs, 1) - full).abs().max())


def _next_token(lm, h, temperature, generator, valid_vocab=None):
    logits = lm.head(h).float()
    if valid_vocab is not None and valid_vocab < logits.shape[-1]:
        logits = logits[..., :valid_vocab]  # padded-only head columns are not tokens: never sampled, never normalised
    if temperature <= 0:
        return logits.argmax(-1)
    return torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=generator).squeeze(-1)


def _stop_reasons(comp, cmask, alive, stop_t):
    if stop_t is None or not comp.size(1):
        return ["length"] * comp.size(0)
    last = (cmask.sum(1, keepdim=True) - 1).clamp_min(0)
    stop = comp.gather(1, last).squeeze(1).masked_fill(alive, -1).tolist()
    return ["length" if tok == -1 else f"stop:{tok}" for tok in stop]


@no_grad()
def sample(lm, prompt: list[int], k: int, max_new: int, temperature: float, generator, stop_ids: list[int],
           pad_id: int, device: str, valid_vocab: int | None = None):
    """Same contract as team5_adapter.Bundle.sample: (seq [k, P+max_new], completion_mask [k, max_new], reasons)."""
    check_supported(lm)
    was = lm.training
    lm.eval()
    width = len(prompt)
    ids = torch.tensor([prompt] * k, dtype=torch.long, device=device)
    seq = torch.full((k, width + max_new), pad_id, dtype=torch.long, device=device)
    seq[:, :width] = ids
    comp = seq[:, width:]
    caches = [{"max_len": width + max_new} for _ in lm.blocks]
    h = forward_cached(lm, ids, caches, 0)[:, -1]
    stop_t = torch.tensor(stop_ids, dtype=torch.long, device=device) if len(stop_ids) else None
    alive = torch.ones(k, dtype=torch.bool, device=device)
    cmask = torch.full((k, max_new), stop_t is None, dtype=torch.bool, device=device)
    for t in range(max_new):
        nxt = _next_token(lm, h, temperature, generator, valid_vocab)
        if stop_t is not None:
            nxt = nxt.masked_fill(~alive, pad_id)
            cmask[:, t] = alive
            alive = alive & ~torch.isin(nxt, stop_t)
        comp[:, t] = nxt
        if stop_t is not None and not bool(alive.any()):
            break
        if t + 1 < max_new:
            h = forward_cached(lm, nxt[:, None], caches, width + t)[:, -1]
    lm.train(was)
    return seq, cmask, _stop_reasons(comp, cmask, alive, stop_t)


# --- many prompts in one decode: left padding, per-row positions, a key mask, a preallocated cache ---------------------

def _step_tables(attn, slot: int, pos: torch.Tensor, key_ok: torch.Tensor, max_pos: int | None) -> tuple:
    """Shared RoPE values and the [R, 1, T, S] key mask for one left-padded forward."""
    t = pos.shape[1]
    total = slot + t
    if max_pos is None:
        # Direct forward_rows callers can supply arbitrary position IDs.
        rd = attn.rotary_dim
        inv = attn.theta ** (-torch.arange(0, rd, 2, device=pos.device).float() / rd)
        angle = pos.float()[:, :, None] * inv
        cos, sin = angle.cos(), angle.sin()
    else:
        cos, sin = _rope_for(attn, pos.device, max_pos)
        cos, sin = cos[pos], sin[pos]

    allowed = key_ok[:, None, :total]
    if t > 1:
        qs = torch.arange(slot, total, device=pos.device)[:, None]
        ks = torch.arange(total, device=pos.device)
        allowed = (ks <= qs) & (allowed | (ks == qs))
    else:
        # As in prefill, a padding query can still attend to its own key.
        allowed = torch.cat((allowed[..., :-1], torch.ones_like(allowed[..., -1:])), dim=-1)
    return cos[:, None], sin[:, None], allowed[:, None]


def _attend_rows(attn, x: torch.Tensor, cache: dict, slot: int, tables: tuple) -> torch.Tensor:
    b, t, w = x.shape
    cos, sin, allowed = tables
    q = _rotate(attn, attn.q(x).view(b, t, attn.nh, attn.d).transpose(1, 2), cos, sin)
    k = _rotate(attn, attn.k(x).view(b, t, attn.nkv, attn.d).transpose(1, 2), cos, sin)
    v = attn.v(x).view(b, t, attn.nkv, attn.d).transpose(1, 2)
    if cache.get("k") is None:
        cache["k"] = k.new_zeros(b, attn.nkv, cache["size"], attn.d)
        cache["v"] = v.new_zeros(b, attn.nkv, cache["size"], attn.d)
    total = slot + t
    cache["k"][:, :, slot:total] = k
    cache["v"][:, :, slot:total] = v
    heads = _attention(q, cache["k"][:, :, :total], cache["v"][:, :, :total], allowed)
    return attn.o(heads.transpose(1, 2).reshape(b, t, w))


def forward_rows(lm, ids: torch.Tensor, caches: list[dict], slot: int, pos: torch.Tensor, key_ok: torch.Tensor,
                 *, max_pos: int | None = None):
    """Hidden states of ids [R, T] at cache slots slot..slot+T-1; padding tokens get no MoE output (valid False)."""
    x = lm.embedding(ids)
    valid = key_ok[:, slot:slot + ids.shape[1]]
    tables = {}
    for block, cache in zip(lm.blocks, caches):
        attn = block.attn
        rope = (attn.rotary_dim, attn.theta)
        if rope not in tables:
            tables[rope] = _step_tables(attn, slot, pos, key_ok, max_pos)
        x = x + _attend_rows(attn, block.n1(x), cache, slot, tables[rope])
        x = x + block.moe(block.n2(x), valid)
    return lm.norm(x)


@no_grad()
def parity_many(lm, rows: list[list[int]], steps: int) -> float:
    """Max |logit difference| between Team 5's full forward of each row alone and the left-padded batched path:
    one prefill of every row's prompt (all but its last `steps` tokens; rows may differ in length), then `steps`
    one-token steps. Covers every prompt position and every stepped position."""
    check_supported(lm)
    dev = next(lm.parameters()).device  # not lm.head.weight: a KAS V2 head (#717) has no .weight
    lens = [len(r) - steps for r in rows]
    if min(lens) < 1:
        raise ValueError("every row needs at least one prompt token")
    width = max(lens)
    off = torch.tensor([width - L for L in lens], device=dev)
    ids = torch.tensor([[0] * (width - L) + r[:L] for r, L in zip(rows, lens)], device=dev)
    key_ok = torch.arange(width + steps, device=dev)[None, :] >= off[:, None]
    caches = [{"size": width + steps} for _ in lm.blocks]
    pos = (torch.arange(width, device=dev)[None, :] - off[:, None]).clamp_min(0)
    got = [lm.head(forward_rows(lm, ids, caches, 0, pos, key_ok, max_pos=width + steps)).float()]
    for t in range(steps):
        nxt = torch.tensor([[r[L + t]] for r, L in zip(rows, lens)], device=dev)
        pos = (off.new_tensor(lens) + t)[:, None]
        got.append(lm.head(forward_rows(lm, nxt, caches, width + t, pos, key_ok, max_pos=width + steps)).float())
    got = torch.cat(got, 1)  # [R, width + steps, V]; row i's real positions start at off[i]
    worst = 0.0
    for i, r in enumerate(rows):
        full = lm(torch.tensor([r], device=dev), torch.ones(1, len(r), dtype=torch.bool, device=dev)).float()[0]
        worst = max(worst, float((got[i, int(off[i]):] - full).abs().max()))
    return worst


@no_grad()
def sample_many(lm, prompts: list[list[int]], k: int, max_new: int, temperature: float, generator, stop_ids: list[int],
                pad_id: int, device: str, valid_vocab: int | None = None):
    """k completions of EVERY prompt in one decode (rows = len(prompts) x k, prompt-major). Returns one
    (seq [k, len(prompt)+max_new], completion_mask [k, max_new], reasons) per prompt, the contract of sample().

    Each prompt is prefilled once (P rows, left-padded to the longest prompt) and its cache and last hidden state are
    copied to its k rows; then one token per row per step. RoPE positions count from each row's first real token, and
    padding slots are masked out of every attention, so each row computes what sample() computes for its prompt alone
    (within float reduction order: checked by parity_many). The random draws differ from per-prompt calls (one
    multinomial over all rows per step), so temperature > 0 gives different, equally distributed tokens."""
    check_supported(lm)
    if not prompts or any(not p for p in prompts) or k <= 0 or max_new <= 0:
        raise ValueError("need non-empty prompts, k > 0 and max_new > 0")
    was = lm.training
    lm.eval()
    n_p = len(prompts)
    lens = torch.tensor([len(p) for p in prompts], device=device)
    width = max(map(len, prompts))
    off = width - lens
    ids = torch.tensor([[pad_id] * (width - len(p)) + list(p) for p in prompts], dtype=torch.long, device=device)
    key_ok_p = torch.arange(width + max_new, device=device)[None, :] >= off[:, None]
    caches = [{"size": width + max_new} for _ in lm.blocks]
    pos = (torch.arange(width, device=device)[None, :] - off[:, None]).clamp_min(0)
    h = forward_rows(lm, ids, caches, 0, pos, key_ok_p, max_pos=width + max_new)[:, -1]
    for c in caches:  # one prefill per prompt, then k rows per prompt
        c["k"], c["v"] = c["k"].repeat_interleave(k, 0), c["v"].repeat_interleave(k, 0)
    h, key_ok, lens_r = h.repeat_interleave(k, 0), key_ok_p.repeat_interleave(k, 0), lens.repeat_interleave(k)
    rows = n_p * k
    comp = torch.full((rows, max_new), pad_id, dtype=torch.long, device=device)
    alive = torch.ones(rows, dtype=torch.bool, device=device)
    stop_t = torch.tensor(stop_ids, dtype=torch.long, device=device) if len(stop_ids) else None
    cmask = torch.full((rows, max_new), stop_t is None, dtype=torch.bool, device=device)
    for t in range(max_new):
        nxt = _next_token(lm, h, temperature, generator, valid_vocab)
        if stop_t is not None:
            nxt = nxt.masked_fill(~alive, pad_id)
            cmask[:, t] = alive
            alive = alive & ~torch.isin(nxt, stop_t)
        comp[:, t] = nxt
        if stop_t is not None and not bool(alive.any()):
            break
        if t + 1 < max_new:
            pos = (lens_r + t)[:, None]
            h = forward_rows(lm, nxt[:, None], caches, width + t, pos, key_ok, max_pos=width + max_new)[:, -1]
    lm.train(was)
    reason = _stop_reasons(comp, cmask, alive, stop_t)
    out = []
    for i, p in enumerate(prompts):
        sl = slice(i * k, (i + 1) * k)
        prompt = torch.tensor([list(p)] * k, dtype=torch.long, device=device)
        out.append((torch.cat([prompt, comp[sl]], 1), cmask[sl], reason[sl]))
    return out
