"""V5 KE-gram: an n-gram memory built from KAS byte cells, injected through an Engram-style gate.  [v5prod/v5/model/kegram.py]

SOURCE: $V5_BENCH/x14/src/kronecker_v2/kegram.py (KE2 research code; the kg-g2/g3 experiments, g2 -0.0081 bpb across seeds, DECIDED 27 Nov) and jtok_ke2.py
KE2TokenTables (token -> cell indices and 1/sqrt(len) weights). Maths unchanged. For position t the memory reads the last n tokens x_{t-n+1..t}; offset o owns a byte
codebook G_o [256, C] and a position basis Phi_o [L, L] (both TRAINABLE, started from the codec: identity for the onehot8192 codec) and all offsets share one projection
W [C*L, d]. Cell table A_o[b, p] = sum_{c,q} G_o[b, c] Phi_o[p, q] W[c, q, :]  (the lab einsum order), and
    e_t = sum_o sum_{p < len(x_{t-o})} A_o[byte_p(x_{t-o}), p] / sqrt(len(x_{t-o}))
optionally + C( U[hash2(x_{t-1}, x_t)] + U[hash3(x_{t-2}, x_{t-1}, x_t)] ). Gate (Engram): a = sigmoid(rn(h) . rn(Wk e) / sqrt(d)); increment = (1 / sqrt(2 N_l)) * s * a * rn(e),
with rn = RMS-normalisation (fp32) and N_l the number of layers of the model.
CHANGES vs the lab code: (1) built from the KAS byte table (rows, lengths) shared with KASInput, no `packed` object, no model.wte lookup; (2) DOCUMENT RESET: an offset
whose token lies in a different document is masked (ctx.doc_ids), as in deltanet.py / gsa.py (the lab version read across document boundaries); (3) cells are computed in fp32
whatever the parameter dtype and cast once; (4) tokens longer than L bytes would be truncated: asserted against the table; (5) where the increment is added is decided by
model.py (collapsed sublayer input of the chosen blocks; V4/lab added it to the block input of a single-stream model): this file only provides memory() and gate().
INIT RULES (rule, source): G, Phi = codec (identity for onehot8192), repeated for each offset; W N(0, D^-1/2) (lab); Wk nn.Linear default (lab); s = ones (lab); hash table U
nn.Embedding default N(0,1) and C nn.Linear default (lab, hash option off by default; untested at 8192 codec).
Parameter groups (decided): G, Phi (3-D), W, Wk, C matrices Muon -- the 3-D G and Phi must be treated as batches of matrices like the experts (groups.py); s and U: AdamW.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from v5.model.norms import RN_EPS

_P1, _P2 = 1000003, 998244353


def rn(t: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(t.float(), (t.size(-1),), eps=RN_EPS[0]).to(t.dtype)


class KEGramTables(nn.Module):
    """Per-token cell indices (byte * L + position) and 1/sqrt(len) weights, from the KAS byte table."""

    def __init__(self, rows: torch.Tensor, lengths: torch.Tensor, L: int = 32):
        super().__init__()
        V, P = rows.shape
        if P > L or int(lengths.max()) > L:
            raise ValueError("token longer than L bytes")
        pos = torch.arange(L).view(1, L)
        valid = pos < lengths.view(V, 1)
        rowsL = F.pad(rows.long(), (0, L - P))
        self.register_buffer("cell", torch.where(valid, rowsL * L + pos, torch.zeros_like(rowsL)), persistent=False)
        self.register_buffer("w", torch.where(valid, lengths.double().rsqrt().view(V, 1).expand(V, L), torch.zeros(V, L, dtype=torch.float64)).float(), persistent=False)


def _keep_fp32_apply(self, fn, recurse=True):
    w = self.w
    out = nn.Module._apply(self, fn, recurse)
    self.w = w.to(device=self.w.device, dtype=torch.float32)          # red-team M11: 1/sqrt(len) weights stay fp32 under model.to(bf16)
    return out


KEGramTables._apply = _keep_fp32_apply


class KEGram(nn.Module):
    def __init__(self, G0: torch.Tensor, Phi0: torch.Tensor, d_model: int, n_layer: int, n: int, hash_slots: int = 0, hash_rank: int = 32):
        super().__init__()
        self.n, self.L, self.C = n, Phi0.shape[0], G0.shape[1]
        self.G = nn.Parameter(G0.float().repeat(n, 1, 1))
        self.Phi = nn.Parameter(Phi0.float().repeat(n, 1, 1))
        D = self.C * self.L
        self.W = nn.Parameter(torch.randn(D, d_model) * D ** -0.5)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.M = hash_slots
        if hash_slots:
            self.U = nn.Embedding(2 * hash_slots, hash_rank)
            self.Cproj = nn.Linear(hash_rank, d_model, bias=False)
        self.s = nn.Parameter(torch.ones(d_model))
        self.scale = 1.0 / math.sqrt(2 * n_layer)

    def cells(self) -> torch.Tensor:
        Wr = self.W.float().view(self.C, self.L, -1)
        H = torch.einsum("opq,cqm->ocpm", self.Phi.float(), Wr)
        A = torch.einsum("obc,ocpm->obpm", self.G.float(), H)
        return A.reshape(self.n * 256 * self.L, -1)

    def memory(self, ids: torch.Tensor, tables: KEGramTables, doc_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T = ids.shape
        span = 256 * self.L
        bags, wts = [], []
        for o in range(self.n):
            src = F.pad(ids, (o, 0))[:, :T] if o else ids
            c, w = tables.cell[src], tables.w[src]                                      # (B, T, L)
            if o:
                valid = (torch.arange(T, device=ids.device) >= o).view(1, T)
                if doc_ids is not None:
                    valid = valid & (F.pad(doc_ids, (o, 0), value=-1)[:, :T] == doc_ids)   # R04-style document reset
                w = w * valid.unsqueeze(-1)
            bags.append(c + o * span); wts.append(w)
        bag = torch.cat(bags, -1).reshape(B * T, -1)
        bw = torch.cat(wts, -1).reshape(B * T, -1)
        with torch.autocast(device_type=ids.device.type, enabled=False):       # D12: the byte-cell memory is built in fp32 (embedding_bag needs weight and per-sample weights of one dtype)
            e = F.embedding_bag(bag, self.cells().float(), per_sample_weights=bw.float(), mode="sum").view(B, T, -1)
        if self.M:
            p1 = F.pad(ids, (1, 0))[:, :T]; p2 = F.pad(ids, (2, 0))[:, :T]
            M = self.M                                    # red-team L8: reduce modulo M before every product, so nothing overflows int64
            h2 = ((p1 % M) * (_P1 % M) + ids) % M
            h3 = ((((p2 % M) * (_P1 % M) + p1) % M) * (_P2 % M) + ids) % M + M
            e = e + self.Cproj(self.U(h2) + self.U(h3))
        return e

    def gate(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        """Increment to add to h: (1/sqrt(2 N_l)) * s * a * rn(e)."""
        k = self.Wk(e.to(self.Wk.weight.dtype))
        a = torch.sigmoid((rn(h).float() * rn(k).float()).sum(-1, keepdim=True) / math.sqrt(h.size(-1)))
        return self.scale * self.s.to(h.dtype) * a.to(h.dtype) * rn(e).to(h.dtype)
