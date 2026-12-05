#!/usr/bin/env python3
"""Router and gate precision after quantization: which tensors stay in full precision, and what a lower precision would cost (G12, T12 R1).

    python router_precision.py --checkpoint <run dir | model.safetensors> --tokenizer tokenizer.json --texts <dir of <lang>.txt> \\
        --gguf bf16=<f.gguf> --gguf Q4_K_M=<f.gguf> ... --out result.json [--tokens 8000]

Three parts, all on the dry-run-2 checkpoint (G5's own model, fp32, router inputs from held-out text):
  1. TYPES. The stored type of every router and gate tensor in each GGUF: `ffn_gate_inp` (the router, selects the experts), `ffn_gate_exps` /
     `ffn_up_exps` / `ffn_down_exps` (the experts' SwiGLU matrices; the gate projection is the "gate" of llama.cpp's names) and the output layer.
     `check_router_f32` fails when a router tensor is not F32 (llama.cpp never quantizes `ffn_gate_inp`).
  2. ROUTING. If the router weight were stored at a lower precision (BF16, F16, Q8_0, Q5_1, Q5_0, Q4_1, Q4_0, the block formats `gguf-py` quantizes), or
     the selection bias `router_bias` at bf16 / fp16: per layer, how often the same top-k experts are chosen as with the fp32 router, how often the top-1
     expert is the same, and how far the gate values move (G5's rule: softmax scores, the k best of scores + router_bias, gates = their unbiased scores renormalized).
  3. COST. The same precisions put into the model (every layer), the held-out bits per byte against the fp32 router.
The K-quants (Q6_K, Q5_K, Q4_K, ...) are not simulated: `gguf-py` has no quantizer for them, and llama.cpp keeps the router out of them.
"""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))

WEIGHT_PRECISIONS = ["BF16", "F16", "Q8_0", "Q5_1", "Q5_0", "Q4_1", "Q4_0"]
BIAS_PRECISIONS = ["BF16", "F16"]
CLASSES = {"router (ffn_gate_inp)": "ffn_gate_inp.weight", "expert gate (ffn_gate_exps)": "ffn_gate_exps.weight", "expert up (ffn_up_exps)": "ffn_up_exps.weight",
           "expert down (ffn_down_exps)": "ffn_down_exps.weight", "shared expert gate (ffn_gate_shexp)": "ffn_gate_shexp.weight", "output": "output.weight"}


def round_trip(t, precision: str):
    """The fp32 tensor after being stored at `precision` and read back (BF16 / F16 by casting, the block formats by gguf-py)."""
    import torch
    if precision == "F32":
        return t.float().clone()
    if precision == "BF16":
        return t.float().to(torch.bfloat16).float()
    if precision == "F16":
        return t.float().to(torch.float16).float()
    from gguf import GGMLQuantizationType as Q
    from gguf.quants import dequantize, quantize
    q = Q[precision]
    return torch.from_numpy(dequantize(quantize(t.float().numpy(), q), q).astype("float32"))


def route(x, weight, bias, topk: int, use_bias: bool = True):
    """G5's routing (week2/model.py MoE.forward): scores = softmax(x W^T) in fp32; the k best of scores + router_bias are chosen; the gates are the
    unbiased scores of the chosen experts, renormalized. Returns (choice [N, k], dense gates [N, E])."""
    import torch
    scores = torch.nn.functional.linear(x.float(), weight.float()).softmax(-1)
    pick = scores + bias.float() if use_bias else scores
    choice = pick.topk(topk, dim=-1).indices
    gates = scores.gather(-1, choice)
    gates = gates / gates.sum(-1, keepdim=True)
    return choice, torch.zeros_like(scores).scatter(-1, choice, gates)


def compare_routing(ref, var) -> dict:
    """ref, var: (choice, dense gates) of the fp32 router and of a variant on the same inputs."""
    import torch
    (c0, g0), (c1, g1) = ref, var
    same_set = (c0.sort(-1).values == c1.sort(-1).values).all(-1)
    same_top1 = g0.argmax(-1) == g1.argmax(-1)
    l1 = (g0 - g1).abs().sum(-1)
    n = len(c0)
    return dict(tokens=n, same_topk_set=float(same_set.float().mean()), same_top1=float(same_top1.float().mean()),
                gate_l1_when_same_set=float(l1[same_set].mean()) if bool(same_set.any()) else None, gate_l1_all=float(l1.mean()))


def gguf_tensor_types(path) -> dict:
    """{class name: sorted set of stored types} of the router and gate tensors in one GGUF."""
    from gguf import GGUFReader
    tensors = GGUFReader(str(path), "r").tensors
    out = {}
    for label, suffix in CLASSES.items():
        types = {t.tensor_type.name for t in tensors if t.name == suffix or t.name.endswith("." + suffix)}   # "output.weight" is not "attn_output.weight"
        if types:
            out[label] = sorted(types)
    return out


def check_router_f32(path) -> list:
    """The `ffn_gate_inp.weight` tensors of a GGUF that are not stored as F32 (empty = the router is in full precision)."""
    from gguf import GGUFReader
    return [(t.name, t.tensor_type.name) for t in GGUFReader(str(path), "r").tensors if t.name.endswith("ffn_gate_inp.weight") and t.tensor_type.name != "F32"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--spec", type=Path)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--texts", type=Path, required=True)
    ap.add_argument("--gguf", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--tokens", type=int, default=8000, help="ids per language of the fold's split; the held-out part is used")
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--cost-variants", default="BF16,Q8_0,Q5_0,Q4_0,bias_BF16", help="precisions put into the whole model for the bits-per-byte cost")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    import torch
    import export_hf
    sys.path.insert(0, str(export_hf.HARNESS))
    from week2.model import LanguageModel
    result = dict(types={}, router_not_f32={})
    for item in a.gguf:
        name, path = item.split("=", 1)
        result["types"][name] = gguf_tensor_types(path); result["router_not_f32"][name] = check_router_f32(path)
        print(name, result["types"][name], "router not F32:", result["router_not_f32"][name], flush=True)

    weights, manifest = export_hf.find_checkpoint(a.checkpoint)
    state = export_hf.load_state(weights)
    spec = export_hf.resolve_spec(state, export_hf.load_spec(a.spec or manifest))
    ref = LanguageModel(dict(spec, mtp="mtp_head.weight" in state), state["embedding.rows"].numpy(), state["embedding.lengths"].numpy()).float().eval()
    export_hf.load_reference(ref, state)
    _, held, nbytes = export_hf.split_fold_texts(a.texts, a.tokenizer, a.tokens, 0.3, with_bytes=True)
    moes = [blk.moe for blk in ref.blocks]
    topk = moes[0].topk
    result.update(model=dict(layers=len(moes), experts=int(moes[0].router.weight.shape[0]), topk=topk, d_model=int(moes[0].router.weight.shape[1]),
                             balance_gamma=moes[0].balance_gamma, layers_with_router_bias=[i for i, m in enumerate(moes) if float(m.router_bias.abs().max()) > 0],
                             router_bias_max_abs=max(float(m.router_bias.abs().max()) for m in moes)))
    print(result["model"], flush=True)

    # router inputs of every layer on the held-out text, and the fp32 bits per byte
    inputs = [[] for _ in moes]
    hooks = [blk.n2.register_forward_hook(lambda m, i, o, k=k: inputs[k].append(o.detach().reshape(-1, o.shape[-1]).float())) for k, blk in enumerate(ref.blocks)]

    def bits_per_byte(model, capture=False) -> float:
        total, nb = 0.0, sum(nbytes)
        with torch.no_grad():
            for ids in held:
                for i in range(0, len(ids) - 1, a.window):
                    chunk = ids[i:i + a.window + 1]
                    if len(chunk) < 2:
                        continue
                    x, y = torch.tensor(chunk[:-1])[None], torch.tensor(chunk[1:])
                    logp = model(x, torch.ones_like(x, dtype=torch.bool))[0].float().log_softmax(-1)
                    total += float(-logp.gather(1, y[:, None]).sum())
        return total / (math.log(2) * nb)

    base_bpb = bits_per_byte(ref)
    for h in hooks:
        h.remove()
    X = [torch.cat(v) for v in inputs]
    print("fp32 router: held-out bpb", round(base_bpb, 4), "| router inputs", X[0].shape, flush=True)
    W0 = [m.router.weight.detach().clone() for m in moes]; B0 = [m.router_bias.detach().clone() for m in moes]
    use_bias = moes[0].balance_gamma != 0.0
    ref_routes = [route(X[k], W0[k], B0[k], topk, use_bias) for k in range(len(moes))]

    variants = [(p, p, "F32") for p in WEIGHT_PRECISIONS] + [("bias_" + p, "F32", p) for p in BIAS_PRECISIONS]
    result["routing"] = {}
    for label, wp, bp in variants:
        per_layer = []
        for k in range(len(moes)):
            w = round_trip(W0[k], wp) if wp != "F32" else W0[k]
            b = round_trip(B0[k], bp) if bp != "F32" else B0[k]
            per_layer.append(compare_routing(ref_routes[k], route(X[k], w, b, topk, use_bias)))
        n = sum(r["tokens"] for r in per_layer)
        result["routing"][label] = dict(
            per_layer=per_layer, pooled=dict(same_topk_set=sum(r["same_topk_set"] * r["tokens"] for r in per_layer) / n,
                                             same_top1=sum(r["same_top1"] * r["tokens"] for r in per_layer) / n, gate_l1_all=sum(r["gate_l1_all"] * r["tokens"] for r in per_layer) / n,
                                             worst_layer_same_topk_set=min(r["same_topk_set"] for r in per_layer)))
        print(label, {k: round(v, 5) for k, v in result["routing"][label]["pooled"].items()}, flush=True)

    result["cost"] = dict(fp32_router_bpb=base_bpb, variants={})
    for label in [v for v in a.cost_variants.split(",") if v]:
        wp, bp = ("F32", label[5:]) if label.startswith("bias_") else (label, "F32")
        for k, m in enumerate(moes):
            m.router.weight.data.copy_(round_trip(W0[k], wp) if wp != "F32" else W0[k]); m.router_bias.copy_(round_trip(B0[k], bp) if bp != "F32" else B0[k])
        bpb = bits_per_byte(ref)
        result["cost"]["variants"][label] = dict(bpb=bpb, delta_bpb=bpb - base_bpb)
        print("cost", label, round(bpb, 4), "delta", round(bpb - base_bpb, 5), flush=True)
    for k, m in enumerate(moes):
        m.router.weight.data.copy_(W0[k]); m.router_bias.copy_(B0[k])
    a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
