"""How repetitive is the base's greedy text on the 32 timed prompts? Share of generated 4-grams that already occurred
earlier in prompt + generated text, and the share of 128 new tokens that are distinct. (A weak base loops under greedy
decoding, which makes the next-next token easier to draft than teacher-forced text does.)

    python -I greedy_repetition.py --model <ernie export folder> --data data.npz --out FILE
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mtp_heads_dryrun2 as dr  # noqa: E402

mh = dr.mh
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--prompts", type=int, default=32); ap.add_argument("--new-tokens", type=int, default=128)
a = ap.parse_args()
dev = mh.device()
base = mh.load_base(a.model, dev, torch.float32)
prompts = np.load(a.data)["prompts"]
seen_share, distinct, n4 = [], [], 0
for p in range(a.prompts):
    x = torch.from_numpy(prompts[p].astype(np.int64))[None].to(dev)
    gen = mh.plain_greedy(base, x, a.new_tokens)
    seq = prompts[p].tolist() + gen
    start = len(prompts[p])
    grams = [tuple(seq[i:i + 4]) for i in range(start - 3, len(seq) - 3)]
    old = set(tuple(seq[i:i + 4]) for i in range(0, start - 3))
    hits = 0
    for g in grams:
        hits += g in old
        old.add(g)
    seen_share.append(hits / len(grams))
    distinct.append(len(set(gen)) / len(gen))
res = {"prompts": a.prompts, "new_tokens": a.new_tokens, "mean_share_of_4grams_seen_before": float(np.mean(seen_share)),
       "mean_distinct_token_share": float(np.mean(distinct)), "prompts_with_over_half_4grams_repeated": int(sum(s > 0.5 for s in seen_share))}
Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps(res))
