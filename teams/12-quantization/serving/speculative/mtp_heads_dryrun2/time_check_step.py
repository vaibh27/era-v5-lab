"""Cost of the 2-token checking step against a plain 1-token step on the real base (no draft head: the second token is the
base's own next greedy token, so nothing is rejected). The 2-token step is followed by a cache crop of one entry, as in
spec_greedy after a rejection. Batch 1, a 128-token prompt from data.npz, 128 steps of each, alternating blocks, after a warm-up.

    python -I time_check_step.py --model <ernie export folder> --data data.npz --dtype fp32|bf16 [--cpu] --out FILE
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mtp_heads_dryrun2 as dr  # noqa: E402

mh = dr.mh


@torch.no_grad()
def run(base, prompt, mode, n):
    from transformers import DynamicCache
    out = base.model(input_ids=prompt, past_key_values=DynamicCache(), use_cache=True)
    nxt = base.lm_head(out.last_hidden_state[:, -1:]).argmax(-1)
    cache, dev = out.past_key_values, prompt.device
    mh.sync(dev)
    t = time.perf_counter()
    for _ in range(n):
        if mode == "plain":
            o = base.model(input_ids=nxt, past_key_values=cache, use_cache=True)
            nxt = base.lm_head(o.last_hidden_state).argmax(-1)[:, -1:]
        else:
            o = base.model(input_ids=torch.cat([nxt, nxt], 1), past_key_values=cache, use_cache=True)
            g = base.lm_head(o.last_hidden_state).argmax(-1)
            o.past_key_values.crop(-1)
            nxt = g[:, 0:1]
        cache = o.past_key_values
    mh.sync(dev)
    return (time.perf_counter() - t) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32"); ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--steps", type=int, default=128); ap.add_argument("--prompts", type=int, default=4)
    a = ap.parse_args()
    dev = torch.device("cpu") if a.cpu else mh.device()
    base = mh.load_base(a.model, dev, torch.float32 if a.dtype == "fp32" else torch.bfloat16)
    prompts = np.load(a.data)["prompts"]
    run(base, torch.from_numpy(prompts[-1].astype(np.int64))[None].to(dev), "plain", 16)
    run(base, torch.from_numpy(prompts[-1].astype(np.int64))[None].to(dev), "check", 16)
    plain, check = [], []
    for p in range(a.prompts):
        x = torch.from_numpy(prompts[p].astype(np.int64))[None].to(dev)
        for mode in (("plain", "check") if p % 2 == 0 else ("check", "plain")):
            (plain if mode == "plain" else check).append(run(base, x, mode, a.steps))
    res = {"device": "cpu" if dev.type == "cpu" else "gpu", "dtype": a.dtype, "steps_per_block": a.steps, "prompts": a.prompts, "prompt_len": dr.PROMPT_LEN,
           "plain_step_ms": 1e3 * float(np.mean(plain)), "check_step_ms": 1e3 * float(np.mean(check)),
           "check_over_plain": float(np.mean(check) / np.mean(plain)), "torch": torch.__version__}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
