"""Load a draft head from <name>.safetensors + <name>.card.json onto the dry run 2 base, and check it on a few prompts.

    python -I load_head.py --model <ernie export folder> --head <path to dryrun2-1234-...-headB-s1234> \\
        [--data data.npz | --text "Some English text"] [--dtype fp32|bf16] [--cpu]

In code:

    base = load_base(model_dir)                    # Ernie4_5_MoeForCausalLM, router bias and head bias kept
    head = load_head(path, base)                   # path with or without .safetensors; the sha256 in the card is checked
    h = base.model(input_ids=ids).last_hidden_state            # h_t, after the final norm
    draft_logits = head(h, next_ids)               # logits for token t+2, given h_t and the true or greedy token t+1
    base_logits = base.lm_head(h)                  # the base's own logits: the verifier (bias kept)

Heads B and Bh share the base's embedding and lm_head (not stored in the head file); head A carries a frozen copy of
lm_head.bias. Bh ignores next_ids. Prompts start with BOS 130725. One draft token per checking forward.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mtp_heads_dryrun2 as dr  # noqa: E402

mh = dr.mh


def load_base(model_dir, dtype=torch.float32, device=None):
    return mh.load_base(str(model_dir), device or mh.device(), dtype)


def load_head(path, base, device=None):
    path = str(path)
    prefix = path[:-len(".safetensors")] if path.endswith(".safetensors") else path
    card = json.loads(Path(prefix + ".card.json").read_text())
    got = hashlib.sha256(Path(prefix + ".safetensors").read_bytes()).hexdigest()
    if got != card["safetensors_sha256"]:
        raise ValueError(f"{prefix}.safetensors: sha256 {got} is not the card's {card['safetensors_sha256']}")
    return dr.load_head_files(prefix, base, device or base.lm_head.weight.device)[1]


def check_base_files(model_dir, card):
    """The sha256 of the export's model.safetensors against the card's (fp32 or bf16 export)."""
    got = hashlib.sha256((Path(model_dir) / "model.safetensors").read_bytes()).hexdigest()
    want = {card["base"]["export_fp32_sha256"], card["base"]["export_bf16_sha256"]}
    return got in want, got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--data", help="data.npz with a `prompts` array (BOS + 127 tokens each)")
    ap.add_argument("--text", help="English text for one prompt (tokenized with the export's tokenizer.json, BOS first)")
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--new-tokens", type=int, default=64)
    a = ap.parse_args()
    dev = torch.device("cpu") if a.cpu else mh.device()
    base = load_base(a.model, torch.float32 if a.dtype == "fp32" else torch.bfloat16, dev)
    prefix = a.head[:-len(".safetensors")] if a.head.endswith(".safetensors") else a.head
    card = json.loads(Path(prefix + ".card.json").read_text())
    ok, got = check_base_files(a.model, card)
    print(f"base model.safetensors sha256 {got[:16]}...: {'matches the card' if ok else 'NOT the card base'}")
    head = load_head(prefix, base, dev)
    print(f"head {card['arm']} seed {card['seed']}, {card['trainable_params']:,} trainable parameters")
    if a.data:
        prompts = [torch.from_numpy(p.astype(np.int64))[None] for p in np.load(a.data)["prompts"][:4]]
    elif a.text:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(Path(a.model) / "tokenizer.json"))
        prompts = [torch.tensor([[dr.BOS] + tok.encode(a.text, add_special_tokens=False).ids])]
    else:
        raise SystemExit("give --data or --text")
    drafts = accepted = same = 0
    for p in prompts:
        p = p.to(dev)
        plain = mh.plain_greedy(base, p, a.new_tokens)
        spec, st = mh.spec_greedy(base, head, p, a.new_tokens)
        drafts += st["forwards"]
        accepted += st["accepted"]
        same += plain == spec
    print(f"{len(prompts)} prompts, {a.new_tokens} new tokens: acceptance {accepted}/{drafts} = {accepted / max(drafts, 1):.3f}; "
          f"speculative text equals plain greedy on {same}/{len(prompts)} prompts")


if __name__ == "__main__":
    main()
