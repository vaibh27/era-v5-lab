"""The D6 proxy model: a small dense decoder LM in plain PyTorch.

8 layers, d=512, 8 heads (head dim 64), SwiGLU MLP (hidden 1,344 = 8d/3 = 1,365 rounded to a multiple of 64), RoPE
(theta 10,000, as Team 5's runtime.yaml), RMSNorm (eps 1e-5), tied input/output embedding, no biases. Vocabulary = the
frozen p1536 tokenizer's (131,072). With that vocabulary: 67.1M embedding + 24.9M blocks = 92.0M parameters.

Initialisation: embedding N(0, 0.02) (a default N(0,1) embedding starts the tied head at loss ~486), every other matrix
N(0, 0.02), residual output projections (attention `o`, MLP `down`) N(0, 0.02/sqrt(2 L)). The initial loss is
ln(vocab) + ~0.1.

Attention takes a per-position segment id: a position attends only to earlier positions of the same segment, so a
packed row never mixes documents (see mixture.py). Without segment ids it is plain causal attention.

The loss is computed in chunks of tokens under activation checkpointing, so the full [tokens, 131072] logits tensor
(8.6 GB in fp32 for a 16,384-token step) is never alive.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 131072
    n_layer: int = 8
    d_model: int = 512
    n_head: int = 8
    ffn_hidden: int = 1344
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    init_std: float = 0.02

    def as_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight.to(x.dtype)


def rope_tables(seq, head_dim, theta, device):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    ang = torch.outer(torch.arange(seq, device=device, dtype=torch.float32), inv)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    """x: [B, H, T, D]; rotate the (even, odd) pairs by position. Done in fp32, returned in x's dtype."""
    xf = x.float()
    x1, x2 = xf[..., 0::2], xf[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
    return out.to(x.dtype)


class Attention(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.h, self.dh = c.n_head, c.d_model // c.n_head
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model, bias=False)
        self.o = nn.Linear(c.d_model, c.d_model, bias=False)

    def forward(self, x, cos, sin, mask):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos[:T], sin[:T]), apply_rope(k, cos[:T], sin[:T])
        if mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class SwiGLU(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.gate_up = nn.Linear(c.d_model, 2 * c.ffn_hidden, bias=False)
        self.down = nn.Linear(c.ffn_hidden, c.d_model, bias=False)

    def forward(self, x):
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class Block(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.n1, self.attn = RMSNorm(c.d_model, c.norm_eps), Attention(c)
        self.n2, self.mlp = RMSNorm(c.d_model, c.norm_eps), SwiGLU(c)

    def forward(self, x, cos, sin, mask):
        x = x + self.attn(self.n1(x), cos, sin, mask)
        return x + self.mlp(self.n2(x))


def _chunk_nll(h, w, y):
    """Summed fp32 NLL of one chunk of positions; targets -100 are ignored."""
    return F.cross_entropy(F.linear(h, w).float(), y, ignore_index=-100, reduction="sum")


class ProxyLM(nn.Module):
    def __init__(self, c: ModelConfig = ModelConfig()):
        super().__init__()
        if c.d_model % c.n_head or (c.d_model // c.n_head) % 2:
            raise ValueError("d_model must split into heads of even size")
        self.c = c
        self.embed = nn.Embedding(c.vocab_size, c.d_model)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.norm = RMSNorm(c.d_model, c.norm_eps)
        self.apply(self._init)
        for b in self.blocks:  # residual output projections: smaller by 1/sqrt(2 L)
            nn.init.normal_(b.attn.o.weight, std=c.init_std / math.sqrt(2 * c.n_layer))
            nn.init.normal_(b.mlp.down.weight, std=c.init_std / math.sqrt(2 * c.n_layer))

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=self.c.init_std)

    def n_params(self):
        total = sum(p.numel() for p in self.parameters())
        return {"total": total, "embedding": self.embed.weight.numel(), "non_embedding": total - self.embed.weight.numel()}

    def hidden(self, x, seg=None):
        """x: [B, T] token ids; seg: [B, T] segment ids or None (plain causal). Returns [B, T, d] after the final norm."""
        B, T = x.shape
        cos, sin = rope_tables(T, self.c.d_model // self.c.n_head, self.c.rope_theta, x.device)
        mask = None
        if seg is not None:
            causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            mask = ((seg[:, :, None] == seg[:, None, :]) & causal)[:, None]
        h = self.embed(x)
        for b in self.blocks:
            h = b(h, cos, sin, mask)
        return self.norm(h)

    def loss_sum(self, x, y, seg=None, chunk=4096):
        """(summed fp32 NLL over the positions with y != -100, their count). Differentiable; the head runs in chunks
        under checkpointing."""
        h = self.hidden(x, seg).reshape(-1, self.c.d_model)
        y = y.reshape(-1)
        total = h.new_zeros((), dtype=torch.float32)
        for hc, yc in zip(h.split(chunk), y.split(chunk)):
            if torch.is_grad_enabled():
                total = total + checkpoint(_chunk_nll, hc, self.embed.weight, yc, use_reentrant=False)
            else:
                total = total + _chunk_nll(hc, self.embed.weight, yc)
        return total, int((y != -100).sum())

    def _head_fp32(self, hc):
        """Logits of a chunk of final hidden states, computed in fp32 even under autocast (the evaluation head: bits per
        byte is a difference of small numbers, bf16 logits would add noise)."""
        with torch.autocast(device_type=hc.device.type, enabled=False):
            return F.linear(hc.float(), self.embed.weight.float())

    @torch.no_grad()
    def token_nll(self, x, y, chunk=4096):
        """Per-position NLL in nats (fp32 head and log-softmax) for y [B, T], 0 where y == -100. Plain causal attention
        (eval windows are one document each with right padding, which causal attention never lets reach back)."""
        h = self.hidden(x, None).reshape(-1, self.c.d_model)
        yf = y.reshape(-1)
        out = []
        for hc, yc in zip(h.split(chunk), yf.split(chunk)):
            out.append(F.cross_entropy(self._head_fp32(hc), yc, ignore_index=-100, reduction="none"))
        return torch.cat(out).reshape(y.shape)

    @torch.no_grad()
    def logits(self, x, seg=None):
        """fp32 logits [B, T, V] (evaluation head); for the device self-test."""
        B, T = x.shape
        return self._head_fp32(self.hidden(x, seg).reshape(-1, self.c.d_model)).reshape(B, T, -1)


def autocast_ctx(device, mode):
    use = mode == "bf16" or (mode == "auto" and device in ("cuda", "mps"))
    return torch.autocast(device_type=device, dtype=torch.bfloat16) if use else torch.autocast(device_type="cpu", enabled=False)


# ----------------------------------------------------------------------------------------------- device self-test
def sdpa_backend(device, dtype=torch.bfloat16, T=1024, heads=8, head_dim=64):
    """Which scaled_dot_product_attention backend PyTorch uses for a boolean mask of the training shape.

    Each backend is tried alone, in PyTorch's priority order (flash, cudnn, efficient, math); the first that accepts the
    call is the one the dispatcher picks. Only meaningful on cuda; elsewhere returns {"selected": "n/a"}."""
    if device != "cuda":
        return {"selected": "n/a", "device": device}
    from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: PLC0415
    q = torch.randn(2, heads, T, head_dim, device=device, dtype=dtype)
    mask = torch.ones(T, T, dtype=torch.bool, device=device).tril()[None, None].expand(2, 1, T, T)
    ok = {}
    for name in ("FLASH_ATTENTION", "CUDNN_ATTENTION", "EFFICIENT_ATTENTION", "MATH"):
        be = getattr(SDPBackend, name, None)
        if be is None:
            continue
        try:
            with sdpa_kernel([be]):
                F.scaled_dot_product_attention(q, q, q, attn_mask=mask)
            ok[name] = True
        except Exception:  # noqa: BLE001 - a backend that refuses the call raises
            ok[name] = False
    selected = next((k for k, v in ok.items() if v), "none")
    return {"selected": selected, "accepts_boolean_mask": ok, "device": device, "dtype": str(dtype)}


@torch.no_grad()
def segment_mask_selftest(device, cfg=None, seg_lens=(300, 400, 324), seed=0, autocast="bf16"):
    """A packed row of 3 segments under the segment mask must give the same per-token logits and loss as each segment run
    alone (plain causal attention). Reported: the largest absolute logit difference and the loss difference

    * in fp32 (no autocast): must be tiny, this tests the mask logic itself;
    * under bf16 autocast, packed vs alone, next to the bf16 noise floor (each of the two against the fp32 reference).
    A bf16 pass needs max|packed - alone| <= 4 x max(noise floor of the two, 1e-3 x logit scale) -- bf16 has 8 bits of mantissa, so
    two correct runs differ at that scale, a wrong mask differs by O(logit scale).
    """
    cfg = cfg or ModelConfig(init_std=0.04)  # a bit above the training init (0.02): logits ~5 in size, bf16 noise ~0.1, a wrong mask differs by ~7
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = ProxyLM(cfg).to(device).eval()
    T = int(sum(seg_lens))
    x = torch.randint(0, cfg.vocab_size, (1, T), generator=g).to(device)
    y = torch.randint(0, cfg.vocab_size, (1, T), generator=g).to(device)
    seg = torch.cat([torch.full((n,), i, dtype=torch.int32) for i, n in enumerate(seg_lens)])[None].to(device)
    bounds = [0, *torch.cumsum(torch.tensor(seg_lens), 0).tolist()]

    def run(mode):
        ctx = (lambda: autocast_ctx(device, "bf16")) if mode == "bf16" else (lambda: autocast_ctx(device, "none"))
        with ctx():
            packed = model.logits(x, seg)[0]
            alone = torch.cat([model.logits(x[:, a:b])[0] for a, b in zip(bounds[:-1], bounds[1:])])
        return packed.float(), alone.float()

    def loss(lg):
        return float(F.cross_entropy(lg, y[0], reduction="mean"))

    p32, a32 = run("fp32")
    p16, a16 = run("bf16")
    scale = float(a32.abs().max())
    d32 = float((p32 - a32).abs().max())
    d16 = float((p16 - a16).abs().max())
    floor = max(float((p16 - a32).abs().max()), float((a16 - a32).abs().max()))
    tol16 = 4 * max(floor, 1e-3 * scale)
    out = {"device": device, "seg_lens": list(seg_lens), "logit_scale_max_abs": scale, "fp32_max_abs_logit_diff": d32,
           "fp32_loss_diff": abs(loss(p32) - loss(a32)), "bf16_max_abs_logit_diff": d16,
           "bf16_loss_diff": abs(loss(p16) - loss(a16)), "bf16_noise_floor_vs_fp32": floor, "bf16_tolerance": tol16,
           "sdpa": sdpa_backend(device)}
    out["pass"] = bool(d32 <= 1e-3 * max(scale, 1.0) and d16 <= tol16)
    return out


if __name__ == "__main__":  # python model.py --selftest --device cuda [--out selftest.json]
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    r = segment_mask_selftest(a.device)
    print("SELFTEST", json.dumps(r), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(r, f, indent=1)
    raise SystemExit(0 if r["pass"] else 1)
