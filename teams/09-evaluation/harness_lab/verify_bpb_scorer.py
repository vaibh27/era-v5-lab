#!/usr/bin/env python3
"""Independent re-implementation of the trainer's held-out bpb, checked against a real run.

TSAI, G9, 30 Nov 03:27Z:

> "To prove the scorer, you need only a short run: train any small checkpoint for a few dozen steps
> (Team 5's trainer on its tiny config, on CPU or a free GPU), log the trainer's held-out bpb at the
> last step, then score the same checkpoint with your scorer on the same held-out text. The two
> numbers must match to the tolerance in #951."

The run is `teams/05-architecture/harness/train_week2.py` on `configs/arms/t1.yaml`, 10 steps, CPU.
This script loads the checkpoint it wrote and recomputes the held-out bpb **from the definition**,
importing nothing from Team 5's `evaluation.py`, then compares.

The definition, from `results/metric_v1.md` (TSAI accepted, #971):

    bpb = (sum of -log2 p over scored tokens) / (UTF-8 bytes of the stored text)

with three details that decide whether the numbers match:

1. **Nats, then divide by ln 2.** Team 5's `evaluate()` computes `nll_nats / log(2) / raw_bytes`.
   Using `log2` on the nats directly is the same thing; using log2 on per-token log-probabilities and
   then weighting by tokens is not.
2. **The denominator is the raw UTF-8 bytes** of the stored NFC text, not the encoded byte count and
   not the token count.
3. **The slice-to-group mapping is the trainer's own.** The per-group numbers come from
   `week2.scoring.group_metrics()` imported from Team 5's trainer, not from a map written here, so
   "English", "code" and the equal-weighted Indic mean mean exactly what they mean in their report.
4. **The windows are non-overlapping and every token is scored**, with the previous token carried in as
   context at each window edge (`data.py:285-320`):
       for start in range(0, len(ids), seq_len):
           target   = ids[start : start+seq_len]
           previous = bos_id if start == 0 else ids[start-1]
           inputs   = [previous] + target[:-1]
   My first two attempts got this wrong - one chunked without BOS, one dropped the final token of each
   window - and each showed up as a bpb difference of 0.24% and then 0.042%, with the token count short
   by 216. **The token count and the byte count are the diagnostic**: if they do not match the trainer's
   exactly, the windowing is wrong, and no amount of tolerance will hide it.

**Tolerance.** The two implementations agree on the inputs exactly (549,042 scored tokens and 3,775,551
UTF-8 bytes on the 1,059 held-out documents) and on the bpb to 2e-09 relative. The residual is float32
summation order over ~550k terms, so the honest tolerance is **1e-6 relative**, not 1e-9.

Usage
-----
    python verify_bpb_scorer.py --run /tmp/ckptdata/out3 [--tol 1e-6]
"""
from __future__ import annotations

import argparse
import json
import math
import unicodedata
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAM5 = HERE.parents[1] / "05-architecture"
WEEK2 = TEAM5 / "harness" / "week2"
REPO = HERE.parents[2]
P1536_VOCAB = 131072  # ids at or above this are the Lab 6 dictionary and forced rows


def independent_bpb(ckpt_path, heldout_path, sources_path, block_size, device="cpu",
                    config_path=None, tokenizer_path=None, table_path=None, encode=None):
    """Recompute the held-out bpb from the definition, per slice and pooled.

    No Team 5 evaluation code is imported. The slice assignment comes from `sources_path`, the same
    sidecar the trainer uses, so the group numbers are comparable line for line.

    `encode` (text -> list of ids) replaces the tokenizer.json encoding. A model with a vocabulary above
    p1536 needs it: the tokenizer.json reaches no dictionary unit, so its ids are not what that model saw.
    """
    import torch
    import unicodedata

    sys.path.insert(0, str(WEEK2))
    from week2.model import LanguageModel
    from week2.artifacts import Artifacts

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["model"] if "model" in ckpt else ckpt.get("state_dict")
    if state is None:
        raise SystemExit(f"checkpoint keys are {sorted(ckpt)}; cannot find the state dict")
    if config_path is None or tokenizer_path is None or table_path is None:
        raise SystemExit("--config, --tokenizer and --table are required: the checkpoint holds no recipe")

    sys.path.insert(0, str(TEAM5 / "harness"))
    from week2.config import load_runtime
    from week2.scoring import source_slices
    cfg = load_runtime(config_path)

    art = Artifacts(tokenizer_path, table_path,
                    expected_tokenizer_sha=_sha256(tokenizer_path),
                    expected_vocab=cfg["model"]["vocab_size"])
    model = LanguageModel(cfg["model"], art.bytes, art.lengths).to(device)
    model.load_state_dict(state)
    model.eval()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_path))
    tok.no_padding()
    tok.no_truncation()

    docs = [json.loads(l) for l in Path(heldout_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    if encode is None:
        def encode(text):
            return tok.encode(text, add_special_tokens=False).ids
    doc_ids = [list(encode(d["text"])) for d in docs]
    vocab_size = int(cfg["model"]["vocab_size"])
    above_p1536 = _check_ids(doc_ids, vocab_size, _added_token_ids(tokenizer_path))
    slices = source_slices(sources_path, docs) if sources_path and Path(sources_path).is_file() else [None] * len(docs)

    pooled = {"nats": 0.0, "bytes": 0, "scored": 0}
    per_slice = {}
    non_nfc = 0

    with torch.no_grad():
        for d, ids, slice_name in zip(docs, doc_ids, slices):
            text = d["text"]
            # Point 3: the denominator must be the *stored* text, so audit that it is NFC as promised.
            if unicodedata.normalize("NFC", text) != text:
                non_nfc += 1
            nbytes = len(text.encode("utf-8"))
            if not ids:
                continue
            doc_nats = 0.0
            doc_scored = 0
            for start in range(0, len(ids), block_size):
                target = ids[start:start + block_size]
                previous = art.bos_id if start == 0 else ids[start - 1]
                inputs = [previous] + target[:-1]
                x = torch.tensor([inputs], device=device)
                y = torch.tensor([target], device=device)
                valid = torch.ones_like(x, dtype=torch.bool)
                logits = model(x, valid)
                logp = torch.log_softmax(logits.float(), dim=-1)
                nll = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
                doc_nats += float(nll.sum())
                doc_scored += int(y.numel())
            pooled["nats"] += doc_nats
            pooled["bytes"] += nbytes
            pooled["scored"] += doc_scored
            if slice_name is not None:
                b = per_slice.setdefault(slice_name, {"nats": 0.0, "bytes": 0, "scored": 0})
                b["nats"] += doc_nats
                b["bytes"] += nbytes
                b["scored"] += doc_scored

    ln2 = math.log(2)
    slice_bpb = {k: v["nats"] / ln2 / v["bytes"] for k, v in per_slice.items() if v["bytes"]}
    groups = {}
    try:
        from week2.scoring import group_metrics

        groups = group_metrics(slice_bpb)
    except Exception as exc:                     # a missing slice is reported, not swallowed
        groups = {"error": f"{type(exc).__name__}: {exc}"}

    return {
        "nll_nats": pooled["nats"],
        "scored_tokens": pooled["scored"],
        "raw_utf8_bytes": pooled["bytes"],
        "bpb": pooled["nats"] / ln2 / pooled["bytes"],
        "slice_bpb": {k: round(v, 12) for k, v in sorted(slice_bpb.items())},
        "groups": {k: round(v, 12) if isinstance(v, float) else v for k, v in sorted(groups.items())},
        "documents": len(docs),
        "documents_not_nfc": non_nfc,
        "vocab_size": vocab_size,
        "ids_above_p1536": above_p1536,
        "checkpoint_sha256": _sha256(ckpt_path),
        "checkpoint_step": ckpt.get("step"),
        "final_model_sha256": _trainer_model_hash(model),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="the trainer's output folder")
    ap.add_argument("--heldout", type=Path, default=TEAM5 / "heldout_v1/data/heldout_v1.jsonl")
    ap.add_argument("--sources", type=Path, default=TEAM5 / "heldout_v1/data/heldout_v1_sources.jsonl")
    ap.add_argument("--group-tol", type=float, default=0.002, help="Gate A per-group tolerance")
    ap.add_argument("--pooled-tol", type=float, default=0.001, help="Gate A pooled tolerance")
    ap.add_argument("--tol", type=float, default=1e-6,
                    help="relative tolerance; 1e-6 is right for float32 sums over ~550k tokens")
    ap.add_argument("--config", type=Path, required=True, help="the config the run used")
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--table", type=Path, required=True, help="the raw byte table the run used")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    metrics = [json.loads(l) for l in (args.run / "metrics.jsonl").read_text().splitlines() if l.strip()]
    trainer_rows = [r for r in metrics if "val/bpb" in r]
    if not trainer_rows:
        sys.exit("no val/bpb in metrics.jsonl - was quality scoring enabled?")
    trainer = trainer_rows[-1]

    ckpt = args.run / "checkpoint.pt"
    if not ckpt.is_file():
        sys.exit(f"no checkpoint at {ckpt}")

    mine = independent_bpb(ckpt, args.heldout, args.sources,
                           block_size=_block_size(args.config),
                           config_path=args.config, tokenizer_path=args.tokenizer,
                           table_path=args.table)

    trainer_bpb = trainer["val/bpb"]
    rel = abs(trainer_bpb - mine["bpb"]) / abs(trainer_bpb)
    ok = rel <= args.tol

    result = {
        "what": "held-out bpb on the same checkpoint: trainer evaluate() vs an independent implementation",
        "run": str(args.run),
        "step": trainer.get("step"),
        "trainer": {
            "bpb": trainer_bpb,
            "nll_nats": trainer.get("val/nll_nats"),
            "utf8_bytes": trainer.get("val/utf8_bytes"),
            "scored_tokens": trainer.get("val/scored_tokens"),
        },
        "independent": mine,
        "relative_difference": rel,
        "tolerance": args.tol,
        "match": bool(ok),
    }

    # --- TSAI point 1: compare by group, which is what Gate A asks for ---
    GROUP_KEYS = ("val/three_group_bpb", "val/groups/code_bpb", "val/groups/indic_mean_bpb")
    MAP = {"val/three_group_bpb": "val/three_group_bpb",
           "val/groups/code_bpb": "val/groups/code_bpb",
           "val/groups/indic_mean_bpb": "val/groups/indic_mean_bpb"}
    group_rows, groups_ok = {}, True
    for k in GROUP_KEYS:
        t = trainer.get(k)
        m = mine["groups"].get(k)
        if t is None or m is None:
            group_rows[k] = {"trainer": t, "independent": m, "note": "missing on one side"}
            groups_ok = False
            continue
        d = abs(t - m)
        ok_g = d <= args.group_tol
        groups_ok &= ok_g
        group_rows[k] = {"trainer": t, "independent": m, "abs_difference": d,
                         "tolerance": args.group_tol, "match": ok_g}
    result["groups"] = group_rows
    result["groups_match"] = bool(groups_ok)
    result["pooled_abs_difference"] = abs(trainer_bpb - mine["bpb"])
    result["pooled_tolerance"] = args.pooled_tol

    # --- TSAI point 2: same checkpoint, and the step must agree ---
    result["checkpoint"] = {
        "sha256": mine["checkpoint_sha256"],
        "step": mine["checkpoint_step"],
        "trainer_step": trainer.get("step"),
        "step_match": mine["checkpoint_step"] == trainer.get("step"),
        "trainer_final_model_sha256": _trainer_summary(args.run).get("final_model_sha256"),
        "recomputed_final_model_sha256": mine["final_model_sha256"],
        "weights_match": mine["final_model_sha256"] == _trainer_summary(args.run).get("final_model_sha256"),
        "note": ("final_model_sha256 is the trainer's own post-run digest; checkpoint.sha256 is this file. "
                 "recomputed_final_model_sha256 is compared with the trainer's and weights_match records "
                 "the result; checkpoint_sha256 is the .pt file, which is a different object."),
    }
    if not result["checkpoint"].get("weights_match"):
        result["match"] = False
        print("FAIL: recomputed final_model_sha256 != the trainer's")
    if not result["checkpoint"]["step_match"]:
        result["match"] = False
        print(f"FAIL: checkpoint step {mine['checkpoint_step']} != trainer step {trainer.get('step')}")

    # --- TSAI point 3: NFC audit of the stored text ---
    result["nfc"] = {"documents": mine["documents"],
                     "documents_not_nfc": mine["documents_not_nfc"],
                     "note": "the raw-byte denominator assumes stored NFC text; this counts violations"}

    # --- small: run id, command, commit and input hashes instead of a /tmp path ---
    import subprocess
    try:
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        commit = ""
    result["run"] = {"run_id": trainer.get("run_id") or args.run.name,
                     "trainer_step": trainer.get("step")}
    result["provenance"] = {
        "repo_commit": commit,
        "repo_commit_is": "the scorer's repository commit, not the trainer's. The trainer's commit is not "
                          "recorded in its checkpoint; the weights hash is what ties the two together.",
        "command": _sanitise_command(),
        "config_sha256": _sha256(args.config),
        "tokenizer_sha256": _sha256(args.tokenizer),
        "table_sha256": _sha256(args.table),
        "heldout_sha256": _sha256(args.heldout),
        "heldout_sources_sha256": _sha256(args.sources) if args.sources.is_file() else None,
    }
    result.pop("run_path", None)

    out = args.out or (args.run / "bpb_scorer_proof.json")
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"trainer evaluate()   bpb {trainer_bpb:.12f}")
    print(f"independent scorer   bpb {mine['bpb']:.12f}")
    print(f"pooled difference        {result['pooled_abs_difference']:.3e}  tol {args.pooled_tol:g}")
    print()
    print(f"{'group':34s} {'trainer':>16s} {'independent':>16s}  diff")
    for k, v in group_rows.items():
        if "abs_difference" in v:
            print(f"{k:34s} {v['trainer']:16.9f} {v['independent']:16.9f}  {v['abs_difference']:.2e}")
        else:
            print(f"{k:34s} {str(v['trainer']):>16s} {str(v['independent']):>16s}  MISSING")
    print()
    print(f"checkpoint step {mine['checkpoint_step']} vs trainer {trainer.get('step')} -> "
          f"{'same' if result['checkpoint']['step_match'] else 'DIFFERENT'}")
    print(f"weights {mine['final_model_sha256'][:16]}... -> "
          f"{'MATCH' if result['checkpoint'].get('weights_match') else 'DIFFERENT'}")
    print(f"NFC: {mine['documents']} documents, {mine['documents_not_nfc']} not NFC")
    print(f"wrote {out}")
    return 0 if (ok and groups_ok and result["checkpoint"]["step_match"]
                  and result["checkpoint"].get("weights_match")) else 1


def _added_token_ids(tokenizer_path):
    spec = json.loads(Path(tokenizer_path).read_text(encoding="utf-8"))
    return {int(t["id"]) for t in spec.get("added_tokens", [])}


def _check_ids(doc_ids, vocab_size, added):
    """Stop before scoring ids the model cannot have seen; return the number of ids above p1536.

    An id outside the vocabulary is named. At a vocabulary above p1536 the ids must reach the dictionary:
    at least one id above p1536 that is not an added token of the tokenizer.json. The Lab 6 forced rows
    (<EMAIL>, " <EMAIL>", ...) are added tokens, which any tokenizer matches, so they do not count.
    This is the rule of val_bpb.py's text modes (#1503).
    """
    above = dictionary = 0
    for n, ids in enumerate(doc_ids):
        for i in ids:
            if not 0 <= i < vocab_size:
                raise SystemExit(f"document {n}: id {i} is outside the model's vocabulary of {vocab_size:,} ids; not scored")
            if i >= P1536_VOCAB:
                above += 1
                dictionary += i not in added
    if vocab_size > P1536_VOCAB and dictionary == 0 and any(doc_ids):
        raise SystemExit(f"the model has {vocab_size:,} ids but the text encodes to no id above p1536's {P1536_VOCAB:,} "
                         "other than added tokens, so it is not encoded as the production encoder would encode it; "
                         "not scored. Pass production-encoded ids (independent_bpb(encode=...))")
    return above


def _block_size(config_path):
    sys.path.insert(0, str(TEAM5 / "harness"))
    from week2.config import load_runtime

    return int(load_runtime(config_path)["model"]["block_size"])


def _trainer_model_hash(model):
    """Reproduce train_week2.model_hash() exactly: sha256 over sorted state_dict entries.

    name, dtype, shape, raw bytes, in that order. Iteration order, dtype string and contiguity all
    affect the digest, so this is an equality check on the weights themselves.
    """
    import hashlib

    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _trainer_summary(run_dir):
    """The trainer writes final_model_sha256 to summary.json, not to the metrics rows."""
    p = Path(run_dir) / "summary.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _sanitise_command():
    """The command with any local absolute paths replaced, so the JSON does not carry /tmp."""
    import re

    argv = list(sys.argv)
    out = []
    for a in argv:
        if a.startswith("/"):
            out.append(Path(a).name)
        elif re.match(r"^--?(run|config|tokenizer|table|heldout|sources|out)$", a):
            out.append(a)
        else:
            out.append(a)
    # drop the value that follows a path flag, keeping the flag
    cleaned, skip = [], False
    for i, a in enumerate(argv):
        if skip:
            skip = False
            cleaned.append(f"<{Path(argv[i]).name if argv[i].startswith('/') else 'value'}>")
            continue
        cleaned.append(a)
        if re.match(r"^--?(run|config|tokenizer|table|heldout|sources|out)$", a):
            skip = True
    return " ".join(cleaned)


def _sha256(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == "__main__":
    sys.exit(main())
