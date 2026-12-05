#!/usr/bin/env python3
"""Give a GGUF of the dry-run Granite MoE Shared export its exact head: the output bias and the final logit softcap (G12, T12 R1).

    python gguf_add_head.py --gguf model-bf16.gguf --checkpoint <run dir | model.safetensors> --out model-head-bf16.gguf [--softcap 15]

G5's KAS head computes `logits = cap * tanh((W h + b) / cap)` (b = head.unigram, one value per token; cap 15 in training and eval). Stock
llama.cpp b11669 has neither in its granite graphs, so `export_hf.py --fold-head-bias` approximates b through W and a scorer has to cap
the logits it reads. With the patch in `llama_cpp_patch/granite_head.patch` the granite graph reads an optional `output.bias` tensor and an
optional `granite.final_logit_softcapping` key; this script writes both into a GGUF that `convert_hf_to_gguf.py` made from an export WITHOUT the
head bias (`export_hf.py --drop-head-bias`): every other key and tensor is copied unchanged, the bias is written as F32, the cap as F32.
Stock llama.cpp refuses such a file (more tensors than the architecture creates) instead of silently scoring it wrong.
Needs gguf-py (the one of the llama.cpp checkout, or `pip install gguf`).
"""
from __future__ import annotations

import argparse, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def add_head(src: Path, dst: Path, bias, softcap: float | None) -> dict:
    """Copy `src` to `dst` with an `output.bias` tensor (float32 [n_vocab]) and, if softcap, `<arch>.final_logit_softcapping`."""
    import numpy as np
    from gguf import GGUFReader, GGUFValueType, GGUFWriter, GGMLQuantizationType, Keys
    reader = GGUFReader(str(src), "r")
    arch = reader.get_field(Keys.General.ARCHITECTURE).contents()
    names = {t.name for t in reader.tensors}
    if "output.bias" in names:
        raise SystemExit(f"{src} already has an output.bias tensor")
    weight = next((t for t in reader.tensors if t.name == "output.weight" or t.name == "token_embd.weight"), None)
    n_vocab = int(next(t for t in reader.tensors if t.name == "token_embd.weight").shape[1])
    bias = np.asarray(bias, dtype=np.float32).reshape(-1)
    if bias.shape[0] != n_vocab:
        raise SystemExit(f"the bias has {bias.shape[0]} values, the GGUF has {n_vocab} tokens")
    key = f"{arch}.final_logit_softcapping"
    if softcap is not None and reader.get_field(key) is not None:
        raise SystemExit(f"{src} already has {key}")
    writer = GGUFWriter(str(dst), arch=arch)
    for field in reader.fields.values():
        if field.name == Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        sub = field.types[-1] if field.types[0] == GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), field.types[0], sub_type=sub)
    if softcap is not None:
        writer.add_key_value(key, float(softcap), GGUFValueType.FLOAT32)
    for t in reader.tensors:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    writer.add_tensor_info("output.bias", bias.shape, bias.dtype, bias.nbytes, GGMLQuantizationType.F32)
    writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_ti_data_to_file()
    for t in reader.tensors:
        writer.write_tensor_data(t.data)
    writer.write_tensor_data(bias)
    writer.close()
    return dict(arch=arch, n_vocab=n_vocab, tensors_copied=len(names), softcap=softcap, bias_max_abs=float(abs(bias).max()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gguf", type=Path, required=True, help="a GGUF made from an export without the head bias (--drop-head-bias)")
    ap.add_argument("--checkpoint", type=Path, required=True, help="the G5 run folder or model.safetensors that holds head.unigram")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--softcap", type=float, default=15.0, help="final logit softcap (15 in training and eval); 0 writes no key")
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"{a.out} exists", file=sys.stderr); return 2
    import export_hf
    weights, _ = export_hf.find_checkpoint(a.checkpoint)
    state = export_hf.load_state(weights)
    if "head.unigram" not in state:
        print("the checkpoint has no head.unigram", file=sys.stderr); return 2
    r = add_head(a.gguf, a.out, state["head.unigram"].float().numpy(), a.softcap or None)
    print(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
