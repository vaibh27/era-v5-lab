"""V5 multi-token-prediction (MTP) block: ONE dense block shared across all MTP depths.  [v5prod/v5/model/mtp.py]

SPEC (DECIDED 27 Nov, Exp/v5-growth/STAGES.md): MTP is ONE dense block with parameters shared across the 3 MTP depths (GLM-5 style), NOT V4's MTPTransformerBlock
(2193-2319, a full MoE layer per stage). Block = [h ; emb] concat projection (2d -> d, 33.5M at d 4096) + sliding-window GQA attention (about 42M: 32 q heads x 128, 8 kv heads,
window W) + dense SwiGLU FFN 2048 (25.2M) + RMSNorms: about 0.10B, copied verbatim through every growth stage (never depth- or expert-grown, no router).
Structure ported from V4 MTPTransformerBlock (the [h_t ; emb_{t+1}] concat idea); everything else is new code. Depth j (1..n_depths) predicts token t+1+j:
    h^0_t = h_t (final hidden of the main model),  h^j_t = block( [ norm(h^{j-1}_t) ; norm(emb(x_{t+j})) ] ),  logits^j_t = head(h^j_t) vs target x_{t+1+j}
(the same block weights at every depth; the embedding is the model's KAS input embedding, passed in, not owned here).
OPEN CHOICES, set as config defaults and flagged for the lead (not specified in the spec): window = 4096 tokens; kv heads 8; head_dim 128; depth count 3; loss weights are the
trainer's business (V4: 1.0 NTP + 0.3 MTP). Document mask: attention never crosses documents (ctx.doc_ids) and honours attention_mask.
CHANGES / NEW vs V4: V4's MTP block had its own MoE FFN, router and indexer tensors (the indexer got no gradient, X18-class); none of that exists here.
INIT RULES (rule, source): all projections N(0, 0.02^2) (V4 convention); out_proj_std / down_std = 0.0 switch gives a zero-init output projection (X24 arm); RMSNorm gains 1.
Parameter groups (decided): matrices Muon, RMSNorm gains AdamW.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from v5.model.block import SwiGLUMLP
from v5.model.norms import RMSNorm
from v5.model.rope import RotaryEmbedding


class SlidingWindowGQA(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 32, n_kv_heads: int = 8, head_dim: int = 128, window: int = 4096, out_proj_std: float = 0.02, rope_base: float = 10000.0):
        super().__init__()
        if n_heads % n_kv_heads:
            raise ValueError("n_heads must be a multiple of n_kv_heads")
        self.H, self.Hk, self.hd, self.window = n_heads, n_kv_heads, head_dim, window
        self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)
        for m in (self.q_proj, self.k_proj, self.v_proj):
            nn.init.normal_(m.weight, std=0.02)
        nn.init.normal_(self.o_proj.weight, std=out_proj_std)
        self.rotary_emb = RotaryEmbedding(head_dim, base=rope_base)

    block_q = 1024     # CRITIQUE2 M3: query block; the mask per block is [B, block_q, block_q + window - 1], never [B, T, T]

    def forward(self, x, attention_mask=None, doc_ids=None):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.H, self.hd); k = self.k_proj(x).view(B, T, self.Hk, self.hd); v = self.v_proj(x).view(B, T, self.Hk, self.hd)
        cos, sin = self.rotary_emb.tables(T, x.device)
        q, k = self.rotary_emb.apply(q.float(), cos, sin), self.rotary_emb.apply(k.float(), cos, sin)
        from v5.model.gsa import use_sdpa
        sdpa, rep, dev = use_sdpa(x), self.H // self.Hk, x.device
        keep = attention_mask.to(dev, torch.bool) if attention_mask is not None else None
        pos = torch.arange(T, device=dev); C = min(self.block_q, T); outs = []
        for t0 in range(0, T, C):
            t1 = min(T, t0 + C); s0 = max(0, t0 - self.window + 1)
            qp, kp = pos[t0:t1], pos[s0:t1]
            d_ = qp[:, None] - kp[None, :]
            al = ((d_ >= 0) & (d_ < self.window)).unsqueeze(0).expand(B, -1, -1)                              # [B, C, S] causal and inside the window
            if doc_ids is not None:
                al = al & (doc_ids[:, t0:t1, None] == doc_ids[:, None, s0:t1])
            if keep is not None:
                al = al & keep[:, None, s0:t1]
            qb, kb, vb = q[:, t0:t1], k[:, s0:t1], v[:, s0:t1]
            if sdpa:
                dt = v.dtype
                als = al | ((~al.any(-1, keepdim=True)) & (d_ == 0).unsqueeze(0))                              # empty row (padding query): itself, as safe_mask did; no host sync
                o = F.scaled_dot_product_attention(qb.transpose(1, 2).to(dt), kb.transpose(1, 2).to(dt), vb.transpose(1, 2), attn_mask=als.unsqueeze(1),
                                                   scale=1.0 / math.sqrt(self.hd), enable_gqa=rep > 1).transpose(1, 2)
            else:
                kf, vf = kb.repeat_interleave(rep, dim=2), vb.float().repeat_interleave(rep, dim=2)          # block-sized copies only
                sc = torch.einsum("bthd,bshd->bhts", qb, kf) / math.sqrt(self.hd)
                pr = torch.nan_to_num(torch.softmax(sc.masked_fill(~al.unsqueeze(1), float("-inf")), dim=-1), nan=0.0)   # empty rows -> 0, as before
                o = torch.einsum("bhts,bshd->bthd", pr, vf)
            outs.append(o)
        o = torch.cat(outs, 1).reshape(B, T, self.H * self.hd).to(x.dtype)
        return self.o_proj(o)


class MTPBlock(nn.Module):
    def __init__(self, d_model: int, d_ffn: int = 2048, n_heads: int = 32, n_kv_heads: int = 8, head_dim: int = 128, window: int = 4096, out_proj_std: float = 0.02, down_std: float = 0.02):
        super().__init__()
        self.norm_h, self.norm_e = RMSNorm(d_model), RMSNorm(d_model)
        self.proj = nn.Linear(2 * d_model, d_model, bias=False)
        nn.init.normal_(self.proj.weight, std=0.02)
        self.attn_norm, self.ffn_norm = RMSNorm(d_model), RMSNorm(d_model)
        self.attn = SlidingWindowGQA(d_model, n_heads, n_kv_heads, head_dim, window, out_proj_std)
        self.ffn = SwiGLUMLP(d_model, d_ffn, down_std)

    def forward(self, h, emb, attention_mask=None, doc_ids=None):
        x = self.proj(torch.cat([self.norm_h(h), self.norm_e(emb)], dim=-1))
        x = x + self.attn(self.attn_norm(x), attention_mask, doc_ids)
        return x + self.ffn(self.ffn_norm(x))


class MTP(nn.Module):
    """Runs the shared block n_depths times. forward(h, emb_all, ctx): h [B,T,d] final hidden, emb_all [B,T+D,d] embeddings of x_{0..T+D-1} (D extra future tokens)."""

    def __init__(self, d_model: int, n_depths: int = 3, **block_kw):
        super().__init__()
        self.n_depths = n_depths
        self.block = MTPBlock(d_model, **block_kw)

    def forward(self, h: torch.Tensor, emb_all: torch.Tensor, attention_mask=None, doc_ids=None):
        B, T, _ = h.shape
        if emb_all.shape[1] < T + self.n_depths:
            raise ValueError(f"emb_all must cover T + n_depths = {T + self.n_depths} positions, got {emb_all.shape[1]}")
        outs = []
        for j in range(1, self.n_depths + 1):
            h = self.block(h, emb_all[:, j:j + T], attention_mask, doc_ids)                  # depth j reads the embedding of x_{t+j}
            outs.append(h)                                                                   # predicts x_{t+1+j}
        return outs
