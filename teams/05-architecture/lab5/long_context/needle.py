"""Synthetic needle test for the long-context plan (Lab 5 lead addition 11).

A needle is a key (a few token ids) followed by a value (a few token ids), hidden once at a chosen depth inside
filler. The sequence ends with the same key and then the value, and the model is scored on the value tokens
(teacher-forced: top-1 accuracy and mean NLL). It tests one thing: can the model still find and copy a fact that
sits far back, at 1x, 2x, 4x and 8x the training length. Short-context bits per byte cannot show that.

It works on token ids, so it needs no tokenizer and no natural long text (the frozen held-out set has only 15
documents of 4K tokens or more). Three disjoint id ranges keep the key unique: filler, keys, values.

Controls built in (a number without them is not evidence):
  * chance      = 1 / (number of value ids). A model at chance has not retrieved anything.
  * no_needle   = the same episodes with the needle replaced by filler. Accuracy must fall to chance, or the
                  model is guessing the value from something other than the needle.
  * 1x row      = at the training length the RoPE baseline must score clearly above chance. If it does not, a
                  long-length score of zero says nothing about the method; use a simpler task or loss-by-position.

Usage (needs a model; with none, --selftest runs the tiny test fixture at random init, which should be at chance):

    python teams/05-architecture/lab5/long_context/needle.py --selftest --train-len 32 --episodes 4

Attention memory grows with length squared (eager attention), so 8x of a 4,096 training length needs a GPU.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

DEFAULT_MULTIPLES = (1, 2, 4, 8)
DEFAULT_DEPTHS = (0.1, 0.3, 0.5, 0.7, 0.9)


def ranges(vocab):
    """Disjoint (lo, hi) id ranges: filler 50%, keys 25%, values 25% of the vocabulary."""
    a, b = vocab // 2, vocab // 2 + vocab // 4
    if vocab < 16:
        raise ValueError("vocab too small for three disjoint id ranges")
    return {"filler": (0, a), "key": (a, b), "value": (b, vocab)}


def episode(length, depth, vocab, rng, key_len=3, val_len=2, needle=True):
    """Return (ids [length], value_positions). The last val_len tokens are the value to predict.

    Layout: filler ... KEY VALUE ... filler KEY VALUE_TARGET. The needle sits so that its key starts at
    int(depth * (length - 2 * (key_len + val_len))) from the start of the sequence."""
    r = ranges(vocab)
    tail = key_len + val_len
    if length < 4 * tail:
        raise ValueError(f"length {length} too short for key_len {key_len} and val_len {val_len}")
    ids = rng.integers(*r["filler"], size=length)
    key = rng.integers(*r["key"], size=key_len)
    value = rng.integers(*r["value"], size=val_len)
    ids[-tail:] = np.concatenate([key, value])
    if needle:
        room = length - 2 * tail
        start = int(round(depth * room))
        ids[start:start + tail] = np.concatenate([key, value])
    return ids, list(range(length - val_len, length))


def evaluate(predict, train_len, vocab, multiples=DEFAULT_MULTIPLES, depths=DEFAULT_DEPTHS, episodes=20,
             key_len=3, val_len=2, seed=1234, control=True):
    """predict(ids: LongTensor[1, T], positions: list[int]) -> logits [len(positions), vocab], where row i is the
    prediction OF ids[positions[i]] (i.e. computed from ids[:positions[i]])."""
    r = ranges(vocab)
    nvals = r["value"][1] - r["value"][0]
    out = {"train_len": train_len, "vocab": vocab, "episodes": episodes, "key_len": key_len, "val_len": val_len,
           "chance_acc": 1.0 / nvals, "chance_nll": math.log(nvals), "cells": []}
    for mult in multiples:
        length = train_len * mult
        for depth in depths:
            for needle in ((True, False) if control else (True,)):
                rng = np.random.default_rng([seed, length, int(depth * 1000)])
                hits = tokens = 0
                nll = 0.0
                for _ in range(episodes):
                    ids, pos = episode(length, depth, vocab, rng, key_len, val_len, needle)
                    x = torch.as_tensor(ids, dtype=torch.long)[None]
                    with torch.no_grad():
                        logits = predict(x, pos).float()
                    # restrict to the value range: the task is choosing the value, not rejecting filler ids
                    lo, hi = r["value"]
                    lp = torch.log_softmax(logits[:, lo:hi], -1)
                    tgt = x[0, pos] - lo
                    hits += int((lp.argmax(-1) == tgt).sum())
                    nll += float(-lp.gather(1, tgt[:, None]).sum())
                    tokens += len(pos)
                out["cells"].append({"mult": mult, "length": length, "depth": depth, "needle": needle,
                                     "acc": hits / tokens, "nll": nll / tokens, "tokens": tokens})
    return out


def model_predictor(model):
    """Adapter for week2 LanguageModel: hidden states for the whole sequence, head on the answer positions only."""
    def predict(ids, positions):
        valid = torch.ones_like(ids, dtype=torch.bool)
        h = model.hidden(ids, valid)
        # logits for token p come from the hidden state at p - 1
        return model.head(h[0, [p - 1 for p in positions]])
    return predict


def render(res):
    c = res["cells"]
    lines = [f"# Needle test, train length {res['train_len']}, {res['episodes']} episodes per cell, "
             f"key {res['key_len']} tokens, value {res['val_len']} tokens", "",
             f"chance accuracy {res['chance_acc']:.3f}, chance NLL {res['chance_nll']:.3f}", "",
             "| length | mult | depth | acc (needle) | NLL (needle) | acc (no needle) |", "|---|---|---|---|---|---|"]
    by = {(x["length"], x["depth"], x["needle"]): x for x in c}
    for x in c:
        if not x["needle"]:
            continue
        ctl = by.get((x["length"], x["depth"], False))
        lines.append(f"| {x['length']} | {x['mult']}x | {x['depth']:.1f} | {x['acc']:.3f} | {x['nll']:.3f} | "
                     f"{'-' if ctl is None else format(ctl['acc'], '.3f')} |")
    mults = sorted({x["mult"] for x in c})
    lines += ["", "| mult | mean acc (needle) | mean acc (no needle) |", "|---|---|---|"]
    for m in mults:
        a = [x["acc"] for x in c if x["mult"] == m and x["needle"]]
        b = [x["acc"] for x in c if x["mult"] == m and not x["needle"]]
        lines.append(f"| {m}x | {np.mean(a):.3f} | {'-' if not b else format(np.mean(b), '.3f')} |")
    return "\n".join(lines) + "\n"


def _selftest_model(seed):
    team = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(team / "harness"), str(team / "tests")]
    from test_week2_model import fixture
    from week2.model import LanguageModel
    c, rows, lengths = fixture()
    torch.manual_seed(seed)
    return LanguageModel(c["model"], rows, lengths).eval(), c["model"]["vocab_size"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true", help="tiny fixture model at random init (expect chance)")
    ap.add_argument("--train-len", type=int, required=True)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--multiples", type=int, nargs="+", default=list(DEFAULT_MULTIPLES))
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--json", help="write the raw result here")
    a = ap.parse_args(argv)
    if not a.selftest:
        ap.error("only --selftest is wired so far; checkpoint loading comes with the first trained arm")
    model, vocab = _selftest_model(a.seed)
    res = evaluate(model_predictor(model), a.train_len, vocab, a.multiples, episodes=a.episodes, seed=a.seed,
                   depths=(0.3, 0.7))
    sys.stdout.write(render(res))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
