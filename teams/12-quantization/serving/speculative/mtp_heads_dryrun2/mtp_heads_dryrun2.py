"""Draft heads A, Bh and B (the #1076 designs) trained after the fact on a frozen dry run 2 checkpoint (dryrun2-1234).

PROXY. Heads trained after the fact on a frozen dry run 2 checkpoint (dryrun2-1234, step 1,221, final_model_sha256
8d1600b2..., mtp false; 1,221 steps on about 8.4M English tokens). Not the production MTP. See PROXY_LABEL below, which is
copied into every card and into the README.

This is a thin adapter over ../mtp_heads/mtp_heads.py (#1076, not edited): it reuses that file's head B, its decoding
loops (plain_greedy, spec_greedy), its timed comparison (speculative) and its report. What differs from #1076:

  * the base is dry run 2 as the Hugging Face ERNIE 4.5 MoE export with the router bias AND the head bias kept (the base's
    own logits include the unigram prior), loaded in PyTorch; the exports and their checks are in check_base.py;
  * head A gets a frozen copy of the base's lm_head.bias (otherwise it would not start by re-drafting the base's token);
  * the base was trained on one document per row, each row starting with BOS 130725 and right-padded, never on packed
    EOS-joined text, so rows here are [BOS] + document tokens (long documents are windowed as harness/week2/data.py
    does) and padding positions are not scored; prompts are BOS + the first 127 tokens of a held-out document;
  * heads are saved as safetensors + a JSON card, not a pickled .pt.

Subcommands (all paths are arguments):
  prepare    --tokenizer tokenizer.json --train PARQUET --heldout-jsonl JSONL --heldout-sources JSONL --out DIR
  data-check --train PARQUET --heldout-jsonl JSONL --heldout-sources JSONL --data DIR --out FILE
  train      --model DIR --data DIR --arm A|Bh|B --seed S --out PREFIX [--steps N] [--lr LR] [--dtype fp32|bf16]
  eval       --model DIR --data DIR --head PREFIX --out FILE [--dtype fp32|bf16] [--cpu] [--prompts N] [--new-tokens N]
  diverge    --model DIR --data DIR --head PREFIX --out FILE [--dtype fp32|bf16] [--cpu]
  package    --heads PREFIX [PREFIX ...] --out DIR --base-info FILE ...   (safetensors + card + SHA256SUMS)
  report     results/*.json
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mtp_heads"))
import mtp_heads as mh  # noqa: E402  (#1076's file, unchanged)

T = 1024            # tokens per row (as #1076 and the base's training rows)
B = 4               # rows per training step
PROMPT_LEN = 128    # BOS + 127 held-out tokens
BOS, EOS, PAD = 130725, 130822, 130726     # frozen p1536 tokenizer; prepare checks these against tokenizer.json
SOFTCAP_NOTE = "no softcap (dry run 2 was trained without it; greedy argmax is unaffected by it)"

PROXY_LABEL = (
    "Proxy. Draft heads trained after the fact on a frozen dry run 2 checkpoint (dryrun2-1234, step 1,221, "
    "`final_model_sha256 8d1600b2...`, `mtp: false`; 1,221 steps on ~8.4M English tokens). Not the production MTP: "
    "production trains MTP jointly (NTP + 0.3 MTP), uses a 3-depth shared block with sliding-window attention (#1291 / "
    "review-repo `v5/model/mtp.py`), 96 experts top-8, EOS start token and softcap 15. Verifier = the checkpoint's own "
    "logits (ERNIE export, router bias and head bias kept, no softcap; greedy unaffected). Greedy, batch 1, one draft "
    "token, English held-out prompts. Tokens/s are specific to the runtime and hardware they were measured on."
)


def sha256_file(path):
    return mh.sha256(path)


def sha256_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


# ---------------------------------------------------------------- heads
class HeadA(mh.HeadA):
    """Team 5's mtp_head, started from the base output head. Differs from #1076 only in the bias: the base's
    lm_head.bias (the KAS unigram prior, max abs 10.69 on dry run 2) is kept as a frozen buffer, so the untrained head
    re-drafts the base's own next token instead of dropping the prior."""

    def __init__(self, base, bias="frozen"):
        super().__init__(base)
        b = getattr(base.lm_head, "bias", None)
        if bias == "frozen" and b is not None:
            self.register_buffer("lm_bias", b.detach().float().clone())
        else:
            self.lm_bias = None

    def forward(self, h, next_ids=None):
        z = h.to(self.W.dtype) @ self.W.t()
        if self.lm_bias is not None:
            z = z + self.lm_bias
        return z.float()


def make_head(arm, base):
    return {"A": lambda: HeadA(base), "B": lambda: mh.HeadB(base),
            "Bh": lambda: mh.HeadB(base, use_next=False)}[arm]()


# ---------------------------------------------------------------- data
def encode_doc(tok, text):
    return tok.encode(text, add_special_tokens=False).ids


def windows(ids, T=T):
    """One document -> rows [prev] + up to T-1 document tokens, as harness/week2/data.py windows it (the first row starts
    with BOS, a later one with the token before it)."""
    out = []
    for start in range(0, len(ids), T - 1):
        prev = BOS if start == 0 else ids[start - 1]
        out.append([prev] + ids[start:start + T - 1])
    return out


def to_matrix(rows, T=T):
    arr = np.full((len(rows), T), PAD, dtype=np.int32)
    lens = np.zeros(len(rows), dtype=np.int32)
    for i, r in enumerate(rows):
        arr[i, :len(r)] = r
        lens[i] = len(r)
    return arr, lens


def read_heldout_en(jsonl, sources):
    ids_en = {json.loads(l)["id"] for l in open(sources) if json.loads(l)["slice"] == "en"}
    return [json.loads(l)["text"] for l in open(jsonl) if json.loads(l)["id"] in ids_en]


def prepare(a):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    assert (tok.token_to_id("<|begin_of_text|>"), tok.token_to_id("<|endoftext|>"), tok.token_to_id("<|pad|>")) == (BOS, EOS, PAD)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # training windows: whole documents in file order until the scored-token budget is met
    rows, docs, scored = [], 0, 0
    for batch in pq.ParquetFile(a.train).iter_batches(columns=["text"], batch_size=256):
        for text in batch.column(0).to_pylist():
            ids = encode_doc(tok, text)
            if not ids:
                continue
            w = windows(ids)
            rows += w
            scored += sum(len(r) - 2 for r in w if len(r) > 2)
            docs += 1
            if scored >= a.train_tokens:
                break
        if scored >= a.train_tokens:
            break
    train, train_len = to_matrix(rows)
    # held-out: every window of the English held-out documents, and prompts = BOS + first 127 tokens of the first
    # documents that have at least 127 + new_tokens tokens
    texts = read_heldout_en(a.heldout_jsonl, a.heldout_sources)
    held_rows, prompts, prompt_docs = [], [], []
    for i, text in enumerate(texts):
        ids = encode_doc(tok, text)
        held_rows += windows(ids)
        if len(ids) >= (PROMPT_LEN - 1) + a.new_tokens and len(prompts) < a.n_prompts:
            prompts.append([BOS] + ids[:PROMPT_LEN - 1])
            prompt_docs.append(i)
    held, held_len = to_matrix(held_rows)
    prompts = np.asarray(prompts, dtype=np.int32)
    np.savez(out / "data.npz", train=train, train_len=train_len, held=held, held_len=held_len, prompts=prompts)
    meta = {"tokenizer_sha256": sha256_file(a.tokenizer), "bos": BOS, "eos": EOS, "pad": PAD, "row_len": T,
            "train_source_sha256": sha256_file(a.train), "train_docs": docs, "train_rows": int(len(train)),
            "train_scored_tokens_in_file": int(scored),
            "heldout_jsonl_sha256": sha256_file(a.heldout_jsonl), "heldout_sources_sha256": sha256_file(a.heldout_sources),
            "heldout_en_docs": len(texts), "heldout_rows": int(len(held)), "prompts": int(len(prompts)),
            "prompt_docs": prompt_docs, "prompt_len": PROMPT_LEN, "npz_sha256": sha256_file(out / "data.npz"),
            "row_rule": "[BOS 130725 or the previous token] + up to 1,023 document tokens, one document per row, "
                        "right-padded with <|pad|>; padding is not scored"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "prompt_docs"}))


def doc_key(text):
    return sha256_text(" ".join(text.split()).lower())


def data_check(a):
    """Whether any English held-out document is in the training parquet (all its documents): sha256 of the
    whitespace-normalised, lower-cased text, as #1076's data check."""
    import pyarrow.parquet as pq
    meta = json.loads((Path(a.data) / "meta.json").read_text())
    keys = []
    for batch in pq.ParquetFile(a.train).iter_batches(columns=["text"], batch_size=1024):
        keys += [doc_key(t) for t in batch.column(0).to_pylist()]
    used = set(keys[:meta["train_docs"]])
    allk = set(keys)
    held = [doc_key(t) for t in read_heldout_en(a.heldout_jsonl, a.heldout_sources)]
    res = {"train_source_sha256": sha256_file(a.train), "heldout_jsonl_sha256": sha256_file(a.heldout_jsonl),
           "train_docs_in_file": len(keys), "train_docs_used": len(used), "heldout_docs_used": len(held),
           "heldout_docs_in_training_slice": sum(k in used for k in held),
           "heldout_docs_in_training_file": sum(k in allk for k in held),
           "rule": "sha256 of the whitespace-normalised, lower-cased document text"}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


# ---------------------------------------------------------------- training
def draft_batch(base, head, ids, lens):
    """Teacher-forced drafts with the padding masked: from position t (hidden state h_t, true next token ids[t+1]) the
    logits for ids[t+2]; the target is -100 where t+2 is not a real token of the row."""
    with torch.no_grad():
        h = base.model(input_ids=ids).last_hidden_state          # after the final norm; causal, so right padding is harmless
    logits = head(h[:, :-2], ids[:, 1:-1])
    target = ids[:, 2:].clone()
    pos = torch.arange(2, ids.shape[1], device=ids.device)[None]
    target[pos >= lens[:, None]] = -100
    return logits, target, h


def head_tensors(head):
    return {k: v.contiguous() for k, v in mh.head_state(head).items()}


def save_head(prefix, head, card):
    from safetensors.torch import save_file
    prefix = Path(prefix)
    save_file(head_tensors(head), str(prefix) + ".safetensors")
    Path(str(prefix) + ".card.json").write_text(json.dumps(card, indent=1))


def load_head_files(prefix, base, dev):
    """(card, head) from <prefix>.safetensors + <prefix>.card.json, onto `base`."""
    from safetensors.torch import load_file
    card = json.loads(Path(str(prefix) + ".card.json").read_text())
    head = make_head(card["arm"], base).to(dev)
    res = head.load_state_dict({k: v.to(dev) for k, v in load_file(str(prefix) + ".safetensors").items()}, strict=False)
    assert not [k for k in res.missing_keys if not k.startswith(("embed.", "head."))], res
    assert not res.unexpected_keys, res
    return card, head.eval()


def train(a):
    dev = mh.device()
    torch.manual_seed(a.seed)
    dtype = torch.float32 if a.dtype == "fp32" else torch.bfloat16
    base = mh.load_base(a.model, dev, dtype)
    head = make_head(a.arm, base).to(dev)
    d = np.load(Path(a.data) / "data.npz")
    rows, lens = d["train"], d["train_len"]
    order = np.random.default_rng(a.seed).permutation(len(rows))
    steps = min(a.steps, len(order) // B)
    params = mh.trainable(head)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0) if params else None
    warm = max(1, steps // 20)
    log, scored = [], 0
    t0 = time.time()
    for step in range(steps):
        lr = a.lr * min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * step / steps))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = order[step * B:(step + 1) * B]
        ids = torch.from_numpy(rows[idx].astype(np.int64)).to(dev)
        ln = torch.from_numpy(lens[idx].astype(np.int64)).to(dev)
        logits, target, _ = draft_batch(base, head, ids, ln)
        scored += int((target != -100).sum())
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 25 == 0 or step == steps - 1:
            mh.sync(dev)
            log.append({"step": step, "loss": round(loss.item(), 4), "lr": lr, "s": round(time.time() - t0, 1)})
            print(json.dumps(log[-1]), flush=True)
    mh.sync(dev)
    import transformers
    card = {"arm": a.arm, "seed": a.seed, "steps": steps, "rows": steps * B, "scored_tokens": scored, "lr": a.lr,
            "train_dtype_of_base": a.dtype, "final_train_loss": log[-1]["loss"] if log else None,
            "log": log, "train_seconds": round(time.time() - t0, 1), "device": "cpu" if dev.type == "cpu" else "gpu", "torch": torch.__version__,
            "transformers": transformers.__version__,
            "trainable_params": sum(p.numel() for p in params),
            "data_meta": json.loads((Path(a.data) / "meta.json").read_text())}
    save_head(a.out, head, card)


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def teacher_forced(base, head, held, held_len, n_rows=48):
    """As #1076's, with padding masked: how often the draft for t+2 is the true t+2 token, and the base's own greedy choice
    for t+2 after the true t+1; and the base's own top-1 for t+1."""
    dev = base.lm_head.weight.device
    hit2 = hit_g = n2 = hit1 = n1 = 0
    for i in range(0, min(n_rows, len(held)), B):
        ids = torch.from_numpy(held[i:i + B].astype(np.int64)).to(dev)
        ln = torch.from_numpy(held_len[i:i + B].astype(np.int64)).to(dev)
        logits, target, h = draft_batch(base, head, ids, ln)
        draft = logits.argmax(-1)
        greedy = base.lm_head(h[:, :-1]).argmax(-1)
        m2 = target != -100
        hit2 += ((draft == target) & m2).sum().item()
        hit_g += ((draft == greedy[:, 1:]) & m2).sum().item()
        n2 += m2.sum().item()
        pos = torch.arange(1, ids.shape[1], device=dev)[None]
        m1 = pos < ln[:, None]
        hit1 += ((greedy == ids[:, 1:]) & m1).sum().item()
        n1 += m1.sum().item()
    return {"heldout_positions": n2, "draft_top1_t2": hit2 / n2, "draft_top1_vs_base_greedy_t2": hit_g / n2,
            "base_top1_t1": hit1 / n1}


def prompt_matrix(prompts):
    """#1076's speculative() takes a flat held-out token array and cuts 4,096-token rows whose first 128 tokens are the
    prompts; hand it our prompts in that layout (the rest of each row is never read). The last row is its untimed warm-up."""
    rows = np.zeros((len(prompts), mh.ROW), dtype=np.int32)
    rows[:, :PROMPT_LEN] = prompts
    return rows.reshape(-1)


def pick_device(cpu):
    return torch.device("cpu") if cpu else mh.device()


def evaluate(a):
    import transformers
    dev = pick_device(a.cpu)
    dtype = torch.float32 if a.dtype == "fp32" else torch.bfloat16
    base = mh.load_base(a.model, dev, dtype)
    card, head = load_head_files(a.head, base, dev)
    d = np.load(Path(a.data) / "data.npz")
    prompts = d["prompts"]
    if a.prompts + 1 > len(prompts):
        raise SystemExit(f"--prompts {a.prompts}: only {len(prompts)} prompts are prepared (one is the warm-up)")
    res = {"arm": card["arm"], "seed": card["seed"], "train_tokens": card["scored_tokens"], "lr": card["lr"],
           "draft_dtype": "fp32", "base_dtype": a.dtype, "final_train_loss": card["final_train_loss"],
           "train_seconds": card["train_seconds"], "trainable_params": card["trainable_params"],
           **teacher_forced(base, head, d["held"], d["held_len"]),
           **mh.speculative(base, head, prompt_matrix(prompts[:a.prompts + 1]), a.prompts, a.new_tokens),
           "device": "cpu" if dev.type == "cpu" else "gpu", "torch": torch.__version__, "transformers": transformers.__version__,
           "data": json.loads((Path(a.data) / "meta.json").read_text())}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_prompt", "data")}))


@torch.no_grad()
def diverge(a):
    """Where speculative and plain greedy text first differ (see mtp_heads.diverge); our prompts."""
    dev = pick_device(a.cpu)
    dtype = torch.float32 if a.dtype == "fp32" else torch.bfloat16
    base = mh.load_base(a.model, dev, dtype)
    _, head = load_head_files(a.head, base, dev)
    prompts = np.load(Path(a.data) / "data.npz")["prompts"]
    out_rows = []
    for p in range(a.prompts):
        prompt = torch.from_numpy(prompts[p].astype(np.int64))[None].to(dev)
        g_plain, g_spec = [], []
        plain = mh.plain_greedy(base, prompt, a.new_tokens, g_plain)
        spec, _ = mh.spec_greedy(base, head, prompt, a.new_tokens, g_spec)
        first = next((i for i, (x, y) in enumerate(zip(plain, spec)) if x != y), None)
        out_rows.append({"prompt": p, "first_difference": first,
                         "gap_plain_at_first": g_plain[first] if first is not None else None,
                         "gap_spec_at_first": g_spec[first] if first is not None else None,
                         "median_gap_plain": float(np.median(g_plain))})
    diverged = [r for r in out_rows if r["first_difference"] is not None]
    summary = {"prompts": a.prompts, "new_tokens": a.new_tokens, "diverged": len(diverged),
               "max_gap_at_first_difference": max((max(r["gap_plain_at_first"], r["gap_spec_at_first"])
                                                   for r in diverged), default=None),
               "median_of_median_gap_plain": float(np.median([r["median_gap_plain"] for r in out_rows])),
               "dtype": a.dtype, "device": "cpu" if dev.type == "cpu" else "gpu", "torch": torch.__version__}
    Path(a.out).write_text(json.dumps({"summary": summary, "rows": out_rows}, indent=1))
    print(json.dumps(summary))


# ---------------------------------------------------------------- packaging
def package(a):
    """Copy the heads to a folder outside git as <name>.safetensors + <name>.card.json, finish each card (hashes, base
    hashes, the evaluation results, the proxy label) and write one SHA256SUMS."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base_info = json.loads(Path(a.base_info).read_text())
    evals = {Path(f).stem.replace(".eval", ""): json.loads(Path(f).read_text()) for f in a.evals}
    names = []
    for prefix in a.heads:
        card = json.loads(Path(str(prefix) + ".card.json").read_text())
        src = Path(str(prefix) + ".safetensors")
        name = f"dryrun2-1234-8d1600b2-head{card['arm']}-s{card['seed']}"
        if card["arm"] == "A" and card["lr"] != 1e-4:
            name += f"-lr{card['lr']:g}"
        if card["steps"] == 0:
            name += "-untrained"
        dst = out / f"{name}.safetensors"
        dst.write_bytes(src.read_bytes())
        from safetensors import safe_open
        with safe_open(str(dst), "pt") as f:
            shapes = {k: [list(f.get_slice(k).get_shape()), f.get_slice(k).get_dtype()] for k in f.keys()}
        ev, ev_bf16, dv = evals.get(src.stem), evals.get(src.stem + "-bf16"), evals.get(src.stem + "-fp32-cpu.diverge")
        card.update({"file": dst.name, "safetensors_sha256": sha256_file(dst), "tensors": shapes,
                     "base": base_info, "proxy_label": PROXY_LABEL, "softcap": SOFTCAP_NOTE,
                     "how_to_load": "load_head.py: load_head(path, base) -> module; draft = head(h_t, x_{t+1}); "
                                    "h_t = base.model(ids).last_hidden_state; verify with the base's own lm_head (bias kept)",
                     "evaluation": {k: v for k, v in (ev or {}).items() if k not in ("per_prompt", "data")}})
        if ev_bf16:
            card["evaluation_bf16_base"] = {k: v for k, v in ev_bf16.items() if k not in ("per_prompt", "data")}
        if dv:
            card["spec_vs_plain_fp32_cpu"] = dv["summary"]
        (out / f"{name}.card.json").write_text(json.dumps(card, indent=1))
        names.append(name)
    lines = []
    for p in sorted(out.iterdir()):
        if p.name != "SHA256SUMS":
            lines.append(f"{sha256_file(p)}  {p.name}")
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--tokenizer", required=True); p.add_argument("--train", required=True)
    p.add_argument("--heldout-jsonl", required=True); p.add_argument("--heldout-sources", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--train-tokens", type=int, default=3_000_000)
    p.add_argument("--n-prompts", type=int, default=33, help="32 timed prompts + 1 warm-up")
    p.add_argument("--new-tokens", type=int, default=128)
    p = sub.add_parser("data-check")
    p.add_argument("--train", required=True); p.add_argument("--heldout-jsonl", required=True)
    p.add_argument("--heldout-sources", required=True); p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("train")
    p.add_argument("--model", required=True); p.add_argument("--data", required=True)
    p.add_argument("--arm", choices=["A", "B", "Bh"], required=True); p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out", required=True, help="prefix: writes <out>.safetensors and <out>.card.json")
    p.add_argument("--steps", type=int, default=700); p.add_argument("--lr", type=float, default=None)
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32", help="dtype of the frozen base while training")
    for name in ("eval", "diverge"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True); p.add_argument("--data", required=True)
        p.add_argument("--head", required=True, help="prefix of <head>.safetensors / <head>.card.json")
        p.add_argument("--out", required=True)
        p.add_argument("--prompts", type=int, default=32); p.add_argument("--new-tokens", type=int, default=128)
        p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32"); p.add_argument("--cpu", action="store_true")
    p = sub.add_parser("package")
    p.add_argument("--heads", nargs="+", required=True); p.add_argument("--out", required=True)
    p.add_argument("--base-info", required=True); p.add_argument("--evals", nargs="*", default=[])
    p = sub.add_parser("report")
    p.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "train" and a.lr is None:
        a.lr = 1e-4 if a.arm == "A" else 1e-3
    if a.cmd == "report":                      # #1076's tables, with the dtype of the base in each label
        label = mh.label
        mh.label = lambda r: label(r) + f" [{r.get('base_dtype', 'bf16')} base]"
        return mh.report(a)
    {"prepare": prepare, "data-check": data_check, "train": train, "eval": evaluate, "diverge": diverge,
     "package": package}[a.cmd](a)


if __name__ == "__main__":
    main()
