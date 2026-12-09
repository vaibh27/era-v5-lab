"""Reference GQA/RoPE/SwiGLU MoE with G4-compatible projected byte codes.

Historical arms use the dense untied head; kas_v2 selects the public #765 codec/head.
No fused kernels, reversible layers or expert parallelism are claimed.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F

from .arch_arms import DepthMix, NGramMemory


def codec(rows, lengths):
    """Independent dense FP32 reference; same unbiased-std convention as G4."""
    p = rows.shape[1]
    n = len(rows)
    lengths = lengths.long()
    positions = torch.arange(p, device=rows.device).expand(n, -1)
    indices = rows.long() * p + positions
    source = (positions < lengths[:, None]).float() * lengths.clamp_min(
        1
    ).float().rsqrt()[:, None]
    out = torch.zeros(n, 256 * p, device=rows.device)
    # Each position has a distinct flattened column, including padded positions.
    out.scatter_(1, indices, source)
    centered = out - out.mean(-1, keepdim=True)
    return centered / (centered.std(-1, keepdim=True, correction=1) + 1e-6)



PACKED_QUERY_BLOCK = 2048      # V2-LD-008: query rows per block; the mask is B x 1 x block x T, never B x 1 x T x T
PACKED_MAX_T = 65536           # a packed row longer than this is refused until a long-context profile is qualified (memory, dispatch, throughput)


def packed_sdpa(q, k, v, doc_ids, enable_gqa=False, block=None):
    """Exact causal, document-isolated attention for packed rows. Keys after a query block's last row are never
    visible, so each block of queries is masked against keys [0, block end) only: peak mask memory is B x block x T
    bool, not B x T x T. The result equals the dense T x T mask (test_packed_sdpa_blocked.py)."""
    t = q.shape[2]
    if t > PACKED_MAX_T:
        raise ValueError(f"packed attention row length {t} is above PACKED_MAX_T={PACKED_MAX_T}: this profile is not qualified "
                         "(V2-LD-008); qualify its memory, kernel dispatch and throughput, then raise the limit on purpose")
    block = block or PACKED_QUERY_BLOCK
    outs = []
    for s in range(0, t, block):
        e = min(s + block, t)
        rows = torch.arange(s, e, device=q.device)[:, None]
        cols = torch.arange(0, e, device=q.device)[None, :]
        allowed = (cols <= rows)[None, None] & (doc_ids[:, None, s:e, None] == doc_ids[:, None, None, :e])
        outs.append(F.scaled_dot_product_attention(q[:, :, s:e], k[:, :, :e], v[:, :, :e], attn_mask=allowed, enable_gqa=enable_gqa))
    return torch.cat(outs, dim=2)


class KE2(nn.Module):
    def __init__(self, rows, lengths, width):
        super().__init__()
        self.register_buffer("rows", torch.as_tensor(rows, dtype=torch.uint8).clone())
        self.register_buffer(
            "lengths", torch.as_tensor(lengths, dtype=torch.long).clone()
        )
        self.p = rows.shape[1]
        self.vocab = len(rows)
        self.width = width
        self.projection = nn.Linear(256 * self.p, width, bias=False)
        nn.init.normal_(self.projection.weight, std=1 / math.sqrt(256 * self.p))

    def projected(self, ids):
        """Sparse closed-form application of the same normalized G4 code.

        Avoid allocating V x (256P) raw codes. Equivalent in real arithmetic;
        FP32 reduction ordering differs and is tested against the dense reference.
        """
        shape = ids.shape
        flat = ids.reshape(-1)
        lengths = self.lengths[flat]
        positions = torch.arange(self.p, device=ids.device)
        indices = self.rows[flat].long() * self.p + positions
        weight = self.projection.weight.float().t()
        selected = weight[indices]  # [tokens, P, d_model]
        valid = positions[None, :] < lengths[:, None]
        selected_sum = (selected * valid[:, :, None]).sum(1)
        dim = 256 * self.p
        l = lengths.float()
        scale = l.clamp_min(1).rsqrt()
        mean = l * scale / dim
        variance = (l * (scale - mean).square() + (dim - l) * mean.square()) / (dim - 1)
        denom = variance.sqrt() + 1e-6
        high = (scale - mean) / denom
        low = -mean / denom
        result = (high - low)[:, None] * selected_sum + low[:, None] * weight.sum(0)
        return result.reshape(*shape, self.width)

    def forward(self, ids):
        return self.projected(ids)


class RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        return (
            x.float()
            * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
            * self.weight
        ).to(x.dtype)


class GQA(nn.Module):
    def __init__(self, m, layer_index=0):
        super().__init__()
        w = m["n_embd"]
        self.nh = m["n_head"]
        self.nkv = m["n_kv_head"]
        self.d = w // self.nh
        # Each query head has its own projection. Groups of queries share K and V.
        self.q = nn.Linear(w, w, bias=False)
        self.k = nn.Linear(w, self.nkv * self.d, bias=False)
        self.v = nn.Linear(w, self.nkv * self.d, bias=False)
        self.o = nn.Linear(w, w, bias=False)
        self.theta = m["rope_theta"]
        self.rotary_dim = 2 * math.floor(m.get("rotary_fraction", 1.0) * self.d / 2)
        pattern = m.get("attn_pattern", ["G"] * m["n_layer"])
        self.local = pattern[layer_index] == "L"
        # SDPA covers causal global layers only; local layers keep the eager window and sink.
        self.sdpa = m.get("attn_impl", "eager") == "sdpa" and not self.local
        self.window = m.get("attn_window") if self.local else None
        self.sink = (
            nn.Parameter(torch.zeros(self.nh, dtype=torch.float32))
            if self.local and m.get("attn_sink", False)
            else None
        )
        # T4 proposal (#893): QK-norm, an RMS norm on each head's query and key before RoPE (Wortsman et al. 2023;
        # OLMo 2).
        qk = m.get("qk_norm")
        self.q_norm = RMSNorm(self.d, m.get("norm_eps", 1e-5)) if qk else None
        self.k_norm = RMSNorm(self.d, m.get("norm_eps", 1e-5)) if qk else None
        # SCREEN ONLY (TSAI's review of #893): model.track_attn_scores records the largest attention score per
        # layer on the eager path. It reads the value back to the host in every layer, which syncs the device each
        # step, so it is off by default and the trainer refuses it outside smoke runs.
        self.track_scores = bool(m.get("track_attn_scores", False))
        self.max_score = None
        self.gate = None
        if m.get("attn_gate", False):
            required = ["attn_gate_input", "attn_gate_bias", "attn_gate_init"]
            if any(m.get(k) is None for k in required):
                raise ValueError("Gate choices must be explicit")
            if m["attn_gate_input"] not in ("normalized", "residual"):
                raise ValueError("Invalid gate input")
            self.gate_input = m["attn_gate_input"]
            self.gate = nn.Linear(w, w, bias=m["attn_gate_bias"])
            if m["attn_gate_init"] == "zero":
                nn.init.zeros_(self.gate.weight)
                if self.gate.bias is not None:
                    nn.init.zeros_(self.gate.bias)
            elif m["attn_gate_init"] != "linear_default":
                raise ValueError("Invalid gate initialization")

    def rotary(self, x, pos_ids=None):
        if self.rotary_dim == 0:
            return x  # position-free: attention sees order only through the causal mask
        # One window per document; position offset zero for each independent window.
        # Packed rows pass pos_ids [B, T], which restart at 0 for each window in the row.
        inv = self.theta ** (
            -torch.arange(0, self.rotary_dim, 2, device=x.device).float()
            / self.rotary_dim
        )
        if pos_ids is None:
            angle = (
                torch.arange(x.shape[-2], device=x.device).float()[:, None] * inv[None, :]
            )
        else:
            angle = pos_ids.float()[:, None, :, None] * inv  # [B, 1, T, rotary_dim / 2]
        a, b = (
            x.float()[..., : self.rotary_dim : 2],
            x.float()[..., 1 : self.rotary_dim : 2],
        )
        rotated = (
            torch.stack(
                (a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()),
                -1,
            )
            .flatten(-2)
            .to(x.dtype)
        )
        return (
            rotated
            if self.rotary_dim == self.d
            else torch.cat((rotated, x[..., self.rotary_dim :]), dim=-1)
        )

    def forward(self, x, residual=None, segments=None):
        b, t, w = x.shape
        doc_ids, pos_ids = segments if segments is not None else (None, None)
        q = self.q(x).view(b, t, self.nh, self.d).transpose(1, 2)
        k = self.k(x).view(b, t, self.nkv, self.d).transpose(1, 2)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = self.rotary(q, pos_ids), self.rotary(k, pos_ids)
        v = self.v(x).view(b, t, self.nkv, self.d).transpose(1, 2)
        if segments is not None and self.sdpa:
            # Packed rows on SDPA: pass the causal document mask (True = may attend) explicitly.
            # A custom mask rules out the flash kernel, so PyTorch picks another fused kernel or
            # the math path; the speed is measured in lab5/packed_rows/measure_attention.py.
            heads = packed_sdpa(q, k, v, doc_ids, enable_gqa=self.nh != self.nkv)
        elif segments is not None:
            heads = self.eager_attention(q, k, v, doc_ids)
        elif self.sdpa:
            # Fused causal attention on the shared K/V heads, without a T x T score matrix.
            heads = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, enable_gqa=self.nh != self.nkv
            )
        else:
            heads = self.eager_attention(q, k, v)
        out = heads.transpose(1, 2).reshape(b, t, w)
        # Apply the channel gate before mixing heads with the output projection.
        if self.gate is not None:
            gate_input = x if self.gate_input == "normalized" else residual
            if gate_input is None:
                raise ValueError("Residual gate input requires the pre-norm residual")
            out = out * torch.sigmoid(self.gate(gate_input))
        return self.o(out)

    def eager_attention(self, q, k, v, doc_ids=None):
        b, _, t, _ = q.shape
        k = k.repeat_interleave(self.nh // self.nkv, dim=1)
        v = v.repeat_interleave(self.nh // self.nkv, dim=1)
        logits = q.float() @ k.float().transpose(-2, -1) / math.sqrt(self.d)
        mask = torch.ones(t, t, dtype=torch.bool, device=q.device).tril()
        # Intersect the causal mask with the local window on local layers.
        if self.local:
            positions = torch.arange(t, device=q.device)
            mask = mask & ((positions[:, None] - positions[None, :]) < self.window)
        # Packed rows: a token attends only to earlier tokens of its own window. Padding (id 0)
        # attends to earlier padding and itself, so no score row is fully masked.
        if doc_ids is not None:
            mask = mask & (doc_ids[:, None, :, None] == doc_ids[:, None, None, :])
        logits = logits.masked_fill(~mask, float("-inf"))
        if self.track_scores and self.training:
            score = float(logits.detach().max())
            self.max_score = score if self.max_score is None else max(self.max_score, score)
        # A disabled (-inf) sink takes the exact legacy softmax path. This also
        # avoids changing reduction shape in the equivalence regression test.
        if self.sink is not None and not bool(torch.isneginf(self.sink).all()):
            sink = self.sink.float().view(1, self.nh, 1, 1).expand(b, -1, t, -1)
            a = torch.cat((logits, sink), dim=-1).softmax(-1)[..., :t].to(v.dtype)
        else:
            a = logits.softmax(-1).to(v.dtype)
        return a @ v


class SwiGLU(nn.Module):
    def __init__(self, w, h, bias=False):
        super().__init__()
        self.gate = nn.Linear(w, h, bias=bias)
        self.up = nn.Linear(w, h, bias=bias)
        self.down = nn.Linear(h, w, bias=bias)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MoE(nn.Module):
    DRIFT_SAMPLE = 4096  # router inputs kept per layer for the A8 drift log

    def __init__(self, m):
        super().__init__()
        w = m["n_embd"]
        h = m["moe"]["ffn_hidden"]
        cfg = m["moe"]
        self.topk = cfg["top_k"]
        self.expert_load = None
        self.balance_gamma = float(cfg.get("bias_gamma") or 0.0)
        self._balance_load = None
        # Router-balance test arms (#892, Lab 5 design task 4); all off by default, so dry run 2's path is unchanged.
        # A3 fast start: a larger bias step for the first steps (moe.bias_gamma_start, moe.bias_gamma_start_steps).
        self.balance_gamma_start = float(cfg.get("bias_gamma_start") or 0.0)
        self.balance_gamma_start_steps = int(cfg.get("bias_gamma_start_steps") or 0)
        # A4 sampling window: pick the top-k experts by sampling from the router probabilities (no replacement)
        # instead of taking the top k, while the trainer says so (moe.route_sample_steps; start_route_sampling).
        self.route_sample = False
        # A4b (second screen, 29 Nov): in the sampling window, sample from the router probabilities plus the bias,
        # so the bias can push back on a layer that drifts during the window (moe.route_sample_bias).
        self.route_sample_bias = bool(cfg.get("route_sample_bias") or False)
        # A5 small auxiliary loss (moe.aux_loss_weight): the Switch Transformer load-balancing term, kept per forward.
        self.aux_weight = float(cfg.get("aux_loss_weight") or 0.0)
        self.aux_loss = None
        # A7x (moe.gate_over_chosen): the same gate values, computed as a softmax over the chosen experts' logits only
        # (exp z_i / sum over the chosen of exp z_k, which is the softmax probability renormalised over the chosen).
        # An expert that no token chose is then not in the graph, so its router row gets an exactly-zero gradient
        # instead of rounding-level noise (about 1e-8 of the largest row), and Muon's exact idle-row mask can find it.
        self.gate_over_chosen = bool(cfg.get("gate_over_chosen") or False)
        # A8 router-drift log (#1093): when on, the last training forward keeps up to DRIFT_SAMPLE router inputs
        # (detached), so the trainer can measure std(x . (W_new - W_old)) after the optimizer step.
        self.drift_inputs = None
        self.keep_drift_inputs = False
        # Loss-free balancer (Session 14). A buffer, not a parameter: it is added only when choosing
        # the experts. It is not part of the gate that multiplies the expert output.
        self.register_buffer("router_bias", torch.zeros(cfg["num_experts"]))
        self.router = nn.Linear(w, cfg["num_experts"], bias=False)
        self.experts = nn.ModuleList(
            SwiGLU(w, h, cfg["bias"]) for _ in range(cfg["num_experts"])
        )
        self.shared = nn.ModuleList(
            SwiGLU(w, cfg.get("shared_ffn_hidden", h), cfg["bias"]) for _ in range(cfg["num_shared"])
        )

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        # A checkpoint from before this buffer has no router_bias. Zeros are the
        # starting value, and gamma 0 never reads the bias, so the old run stays exact.
        key = prefix + "router_bias"
        if key not in state_dict:
            state_dict[key] = self.router_bias.detach().clone().zero_()
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, x, valid):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        active = valid.reshape(-1)
        if self.keep_drift_inputs and self.training:
            real = flat[active].detach()
            self.drift_inputs = real[: self.DRIFT_SAMPLE].float().clone()
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = F.linear(flat.float(), self.router.weight.float())
            scores = logits.softmax(-1)
        if self.route_sample and self.training:
            # A4: experts drawn in proportion to the router probabilities, without replacement. The bias is not
            # used for the choice in the window (it keeps updating from the load); gates stay the probabilities.
            weights = scores.detach()
            if self.route_sample_bias:
                # Probability plus bias, as the choice outside the window; a negative sum gets a tiny weight.
                weights = (weights + self.router_bias.to(weights.dtype)).clamp_min(1e-9)
            choice = torch.multinomial(weights, self.topk, replacement=False)
            gates = scores.gather(-1, choice)
        elif self.balance_gamma != 0.0:
            # Bias changes which experts are chosen. The gate values stay the unbiased softmax.
            choice = (scores.detach() + self.router_bias.to(scores.dtype)).topk(self.topk, dim=-1).indices
            gates = scores.gather(-1, choice)
        else:
            gates, choice = scores.topk(self.topk, dim=-1)
        if self.aux_weight != 0.0 and self.training:
            # A5: Switch Transformer load-balancing loss, E * sum_i f_i * P_i over real tokens, where f_i is expert
            # i's share of the top-k choices and P_i its mean router probability. Equals 1 when perfectly even.
            picked = torch.zeros_like(scores).scatter(-1, choice, 1.0) * active[:, None]
            n = active.sum().clamp(min=1)
            f = picked.sum(0) / (n * self.topk)
            p = (scores * active[:, None]).sum(0) / n
            self.aux_loss = scores.shape[-1] * (f.detach() * p).sum()
        if self.balance_gamma != 0.0 and self.training:
            selected = torch.zeros_like(scores, dtype=torch.bool)
            selected.scatter_(-1, choice, True)
            counts = (selected & active[:, None]).sum(dim=0)
            self._balance_load = counts if self._balance_load is None else self._balance_load + counts
        if self.expert_load is not None and self.training:
            selected = torch.zeros_like(scores, dtype=torch.bool)
            selected.scatter_(-1, choice, True)
            self.expert_load.add_((selected & active[:, None]).sum(dim=0))
        if self.gate_over_chosen:
            gates = logits.gather(-1, choice).softmax(-1)  # A7x: equal to the line below, exact zeros for unchosen rows
        else:
            gates = gates / gates.sum(-1, keepdim=True)
        output = torch.zeros_like(flat)
        # Execution-only fast path (TSAI): every expert runs on every token in one batched product, then each
        # token keeps only its selected experts with their normalised gates. Same value as the loop below,
        # with no data-dependent shapes and no host synchronisation. Padding rows get gate 0.
        gate_dense = torch.zeros_like(scores).scatter(-1, choice, gates) * active[:, None]
        Wg = torch.stack([e.gate.weight for e in self.experts])   # [E, h, w]
        Wu = torch.stack([e.up.weight for e in self.experts])
        Wd = torch.stack([e.down.weight for e in self.experts])   # [E, w, h]
        dt = flat.dtype
        if torch.is_autocast_enabled():
            dt = torch.get_autocast_dtype("cuda")
        xe = flat.to(dt)
        hg = torch.einsum("td,ehd->teh", xe, Wg.to(dt))
        hu = torch.einsum("td,ehd->teh", xe, Wu.to(dt))
        y = torch.einsum("teh,edh->ted", F.silu(hg) * hu, Wd.to(dt))
        output = torch.einsum("te,ted->td", gate_dense.float(), y.float()).to(flat.dtype)
        for expert in self.shared:
            output = output + expert(flat) * active[:, None]
        return output.reshape(shape)

    def apply_balance_update(self, step=None):
        load = self._balance_load
        self._balance_load = None
        if load is None or self.balance_gamma == 0.0:
            return
        load = load.float()
        gamma = self.balance_gamma
        # A3: the larger start step applies to steps 1 .. bias_gamma_start_steps (1-based, as the trainer counts).
        if self.balance_gamma_start and step is not None and step <= self.balance_gamma_start_steps:
            gamma = self.balance_gamma_start
        self.router_bias.add_(gamma * torch.sign(load.mean() - load))


class Block(nn.Module):
    def __init__(self, m, layer_index=0):
        super().__init__()
        self.n1 = RMSNorm(m["n_embd"], m["norm_eps"])
        self.n2 = RMSNorm(m["n_embd"], m["norm_eps"])
        self.attn = GQA(m, layer_index)
        self.moe = MoE(m)

    def forward(self, x, valid, segments=None):
        # Normalize before attention, then add its output to the residual stream.
        x = x + self.attn(self.n1(x), residual=x, segments=segments)
        # Feed the updated residual through the pre-norm MoE sublayer.
        return x + self.moe(self.n2(x), valid)


class SharedMTPBlock(nn.Module):
    """Team 4 design task 4 (Lab 5): a multi-token-prediction block that shares the model's output head.

    model.mtp_mode "shared_block": instead of a second V x width matrix (about 50M parameters at width 384), one
    extra pre-norm block (attention plus a dense SwiGLU of the expert width (moe.ffn_hidden)) reads the final
    hidden states and the shared head scores the second-next token. The head is held without registering it, so
    its parameters appear once in the checkpoint (under head.*), and the trainer's MTP loss (train_week2.py,
    ntp + mtp_weight * mtp) is unchanged. The shared KAS head draws its own vocabulary-dropout mask in this call
    (a second draw per step)."""

    def __init__(self, m, head):
        super().__init__()
        w = m["n_embd"]
        object.__setattr__(self, "head_ref", head)
        self.n1 = RMSNorm(w, m["norm_eps"])
        self.attn = GQA(m, m["n_layer"] - 1)  # the last layer's attention pattern (global unless the arm says L)
        self.n2 = RMSNorm(w, m["norm_eps"])
        self.ffn = SwiGLU(w, m["moe"]["ffn_hidden"])
        self.n3 = RMSNorm(w, m["norm_eps"])

    def forward(self, h, segments=None):
        x = h + self.attn(self.n1(h), residual=h, segments=segments)
        x = x + self.ffn(self.n2(x))
        return self.head_ref(self.n3(x))


class LanguageModel(nn.Module):
    def __init__(self, m, rows, lengths):
        super().__init__()
        self.spec = m
        kas = m.get("head_mode") == "kas_v2"
        if kas:
            from .kas_v2 import KASCodec, KASInput, KASHead, initialize_prior
            if len(rows) != m["vocab_size"]:
                raise ValueError("KAS model/token table vocabulary mismatch")
            self.codec = KASCodec()
            self.embedding = KASInput(rows, lengths, m["n_embd"], self.codec)
        else:
            self.embedding = KE2(rows, lengths, m["n_embd"])
        self.blocks = nn.ModuleList(Block(m, i) for i in range(m["n_layer"]))
        # Team 4 design task 4 (Lab 5): attention across earlier layers' outputs, off unless model.cross_layer is "dwa".
        self.depth_mix = DepthMix(m["n_layer"]) if m.get("cross_layer") == "dwa" else None
        self.norm = RMSNorm(m["n_embd"], m["norm_eps"])
        mtp_mode = m.get("mtp_mode", "linear")
        # Linear MTP head first, as before, so the baseline's initialisation order (and RNG draws) is unchanged.
        self.mtp_head = (
            nn.Linear(m["n_embd"], m["vocab_size"], bias=False) if m["mtp"] and mtp_mode == "linear" else None
        )
        if kas:
            self.head = KASHead(rows, lengths, m["n_embd"], self.codec, tok_dropout=m.get("kas_tok_dropout", 0.05))
            self.prior_identity = initialize_prior(self.head, m.get("kas_prior", {}))
        else:
            self.head = nn.Linear(m["n_embd"], m["vocab_size"], bias=False)
        # Team 4 design task 4 (Lab 5): the shared MTP block reuses self.head, so it is built after the head.
        if m["mtp"] and mtp_mode == "shared_block":
            self.mtp_head = SharedMTPBlock(m, self.head)
        # Team 4 design task 4 (Lab 5): n-gram memory on the input side, off unless model.ngram_memory is set. Built last,
        # although it acts first in hidden(): its table and projection draw from the RNG, so building it earlier
        # would give every later module (blocks, norm, head) different initial values than the base at the same seed.
        g = m.get("ngram_memory")
        self.ngram = NGramMemory(g["n"], g["buckets"], g["dim"], m["n_embd"]) if g else None

    def hidden(self, ids, valid, segments=None):
        x = self.embedding(ids)
        if self.ngram is not None:
            x = x + self.ngram(ids, None if segments is None else segments[0])
        return self.hidden_from_embeddings(x, valid, segments)

    def hidden_from_embeddings(self, x, valid, segments=None):
        """Run the normal stack on caller-supplied [B, T, n_embd] inputs.

        Recipe code owns any embedding aggregation and its validity mask. This
        path applies no additional embedding lookup or aggregation. Positions
        retain the stack's existing RoPE treatment at the supplied sequence length.
        With model.cross_layer "dwa" every block reads a learned mix of all earlier outputs (Team 4 design task 4).
        """
        if self.depth_mix is None:
            for block in self.blocks:
                x = block(x, valid) if segments is None else block(x, valid, segments)
            return self.norm(x)
        outputs = [x]
        for i, block in enumerate(self.blocks, start=1):
            x_in = self.depth_mix(outputs, i)
            outputs.append(block(x_in, valid) if segments is None else block(x_in, valid, segments))
        return self.norm(self.depth_mix(outputs, len(self.blocks) + 1))

    def forward(self, ids, valid, return_mtp=False, segments=None):
        h = self.hidden(ids, valid, segments)
        logits = self.head(h)
        if not return_mtp:
            return logits
        if self.mtp_head is None:
            return logits, None
        if isinstance(self.mtp_head, SharedMTPBlock):
            return logits, self.mtp_head(h, segments)
        return logits, self.mtp_head(h)

    def start_router_drift(self):
        """A8 (#1093): keep each layer's router inputs from the next training forward and its router weights now."""
        snap = []
        for b in self.blocks:
            moe = getattr(b, "moe", None)
            if moe is None:
                snap.append(None)
                continue
            moe.keep_drift_inputs, moe.drift_inputs = True, None
            snap.append(moe.router.weight.detach().float().clone())
        return snap

    def finish_router_drift(self, before):
        """Per layer, std of the router-logit change x . (W_after - W_before) over the kept inputs (None where no MoE
        or no inputs). Called after the optimizer step, with what start_router_drift returned."""
        out = []
        for b, w0 in zip(self.blocks, before):
            moe = getattr(b, "moe", None)
            if moe is None or w0 is None or moe.drift_inputs is None or moe.drift_inputs.numel() == 0:
                out.append(None)
            else:
                change = moe.drift_inputs @ (moe.router.weight.detach().float() - w0).t()
                out.append(float(change.std()))
            if moe is not None:
                moe.keep_drift_inputs, moe.drift_inputs = False, None
        return out

    def start_expert_load(self):
        for block in self.blocks:
            moe = block.moe
            moe.expert_load = moe.router.weight.new_zeros(len(moe.experts), dtype=torch.long)

    def attention_max_scores(self):
        """T4 QK-norm screen (#893): the largest attention score per layer in the last training forward (eager
        attention; None where not recorded), or None when model.track_attn_scores is off (screen-only switch)."""
        if not any(b.attn.track_scores for b in self.blocks):
            return None
        scores = [b.attn.max_score for b in self.blocks]
        for b in self.blocks:
            b.attn.max_score = None  # the next step records afresh
        return scores

    def finish_expert_load(self):
        counts = []
        for block in self.blocks:
            counts.append(block.moe.expert_load)
            block.moe.expert_load = None
        return torch.stack(counts).tolist()

    def clear_router_bias_load(self):
        for block in self.blocks:
            block.moe._balance_load = None

    def update_router_bias(self, step=None):
        """One whole-batch update after the step's forwards. Not once per microbatch.

        step (1-based) selects the A3 start step size; None keeps the plain bias_gamma (dry run 2's path)."""
        for block in self.blocks:
            block.moe.apply_balance_update(step)

    def set_route_sampling(self, on):
        """A4: turn sampled routing on or off in every MoE layer (training forwards only)."""
        for block in self.blocks:
            block.moe.route_sample = bool(on)

    def start_route_sampling(self, steps, from_step):
        """A4 for growth (Udit, #897): sample routes for `steps` steps after `from_step` (e.g. right after experts are
        added). The trainer asks route_sampling_active(step) each step. Team 7 checkpoints carry the window in the
        trainer's history, so an ordinary resume continues it (steps counted as completed optimizer updates)."""
        self._route_window = (int(from_step), int(from_step) + int(steps))

    def route_sampling_active(self, step, configured_steps=0):
        """True while step <= moe.route_sample_steps, or inside a window opened by start_route_sampling."""
        a, b = getattr(self, "_route_window", (0, 0))
        return step <= configured_steps or a < step <= b

    def moe_aux_loss(self):
        """A5: the sum of the MoE layers' load-balancing losses from the last forward (0 when off), then cleared."""
        parts = []
        for block in self.blocks:
            if block.moe.aux_loss is not None:
                parts.append(block.moe.aux_loss)
                block.moe.aux_loss = None
        return torch.stack(parts).sum() if parts else None

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())
