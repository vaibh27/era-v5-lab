"""Toy CPU baseline for the long-context plan (Lab 5 lead addition 11): train a tiny week2 model on needle episodes
at one length, then score it with needle.py at 1x, 2x, 4x and 8x that length.

What this is: a mechanism check. The model is trained on the recall task itself at the training length, so the
question it answers is whether the recall skill, once learned, still works at lengths it never saw, with RoPE
(this baseline) and later with the position-free switch and QK-norm. What this is not: language-model
pretraining. There is no natural text, no tokenizer, and no 49M to 100M parameter model here. A result on this
toy does not say what happens at the real scale; it says whether the arms and the test behave as expected.

    python teams/05-architecture/lab5/long_context/train_toy.py --seed 1234 --out /tmp/needle_rope_1234.json

Arms are plain overrides on the model config: --rotary-fraction 0 (position-free, trained from scratch), --qk-norm.
--save keeps the trained weights so longer lengths can be scored later without retraining.
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
TEAM = HERE.parents[1]
sys.path[:0] = [str(TEAM / "harness"), str(TEAM / "tests")]
_spec = importlib.util.spec_from_file_location("needle", HERE / "needle.py")
needle = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(needle)


def build(args):
    from test_week2_model import fixture
    from week2.config import validate
    from week2.model import LanguageModel

    c, _, _ = fixture()
    rng = np.random.default_rng(7)
    rows = rng.integers(0, 256, (args.vocab, 4), dtype=np.uint8)
    lengths = rng.integers(1, 5, args.vocab, dtype=np.int16)
    m = c["model"]
    m.update(vocab_size=args.vocab, n_embd=args.width, n_layer=args.layers, n_head=4, n_kv_head=2,
             block_size=args.train_len, rotary_fraction=args.rotary_fraction, qk_norm=args.qk_norm)
    m["moe"].update(num_experts=4, top_k=2, num_shared=1, ffn_hidden=2 * args.width)
    errors = validate(c)
    if errors:
        raise SystemExit(f"config invalid: {errors}")
    torch.manual_seed(args.seed)
    return LanguageModel(m, rows, lengths), m


def batch(args, rng):
    ids, pos = [], None
    for _ in range(args.batch):
        e, pos = needle.episode(args.train_len, rng.uniform(0, 1), args.vocab, rng, args.key_len, args.val_len)
        ids.append(e)
    return torch.as_tensor(np.stack(ids), dtype=torch.long), pos


def train(model, args):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    rng = np.random.default_rng([args.seed, 99])
    r = needle.ranges(args.vocab)
    lo = r["value"][0]
    log = []
    t0 = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        lr = args.lr * min(1.0, step / args.warmup) * (0.5 * (1 + np.cos(np.pi * step / args.steps)) * 0.9 + 0.1)
        for g in opt.param_groups:
            g["lr"] = lr
        ids, pos = batch(args, rng)
        h = model.hidden(ids, torch.ones_like(ids, dtype=torch.bool))
        logits = model.head(h[:, [p - 1 for p in pos]])[..., lo:r["value"][1]]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), (ids[:, pos] - lo).reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.log_every == 0 or step == args.steps:
            log.append({"step": step, "loss": float(loss), "lr": float(lr), "seconds": round(time.time() - t0, 1)})
            print(f"step {step} loss {float(loss):.4f} ({time.time() - t0:.0f}s)", flush=True)
    return log


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--vocab", type=int, default=64)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--train-len", type=int, default=64)
    ap.add_argument("--key-len", type=int, default=3)
    ap.add_argument("--val-len", type=int, default=2)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--rotary-fraction", type=float, default=1.0)
    ap.add_argument("--qk-norm", action="store_true")
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--multiples", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--out")
    ap.add_argument("--save", help="write the trained state_dict and arguments here (kept out of the repo)")
    a = ap.parse_args(argv)

    model, m = build(a)
    params = sum(p.numel() for p in model.parameters())
    print(f"params {params}, rotary_fraction {a.rotary_fraction}, qk_norm {a.qk_norm}", flush=True)
    log = train(model, a)
    if a.save:
        torch.save({"state": model.state_dict(), "args": vars(a)}, a.save)
    model.eval()
    res = needle.evaluate(needle.model_predictor(model), a.train_len, a.vocab, a.multiples, episodes=a.episodes,
                          seed=a.seed + 1000)
    res.update(arm={"rotary_fraction": a.rotary_fraction, "qk_norm": a.qk_norm}, seed=a.seed, params=params,
               train={k: getattr(a, k) for k in ("steps", "batch", "lr", "train_len", "width", "layers")}, log=log)
    sys.stdout.write(needle.render(res))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
