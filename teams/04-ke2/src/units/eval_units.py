"""Score a trained unit-list run on held-out text: bits per byte, and how it does where units were never seen.

"Unseen positions" are fixed once for every arm by one canonical unit list (the 262k list): byte offsets in the
held-out text where that list starts a new unit whose count on the training text is 0 (and, separately, below m).
Every arm is scored at those same byte offsets, whatever its own tokenization (p1536, units, units with backoff):

* ``exact_top10``: the canonical unit itself is in the model's top 10 (only arms whose vocabulary has the unit).
* ``onpath_top10``: some id in the top 10 spells a correct next piece of the text (the unit, or any id whose bytes
  are a prefix of the text from that offset). Comparable across arms: it asks whether the model starts the escape.
* ``onpath_mass``: total probability of those correct next pieces, averaged over the positions.

Bits per byte comes from Team 5's ``week2.evaluation.evaluate`` (summed loss over the stored text's UTF-8 bytes), so
it matches the trainer's own number. Training speed and memory are read from the run's ``metrics.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from contextlib import nullcontext
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parents[1]
HARNESS = Path(__file__).resolve().parents[3] / "05-architecture" / "harness"
for p in (SRC, HARNESS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from units.methods import METHODS, UnitSettings, install, make_artifacts_class  # noqa: E402

TOP = 10


def build_model(settings, config, table, checkpoint, device):
    import train_week2
    from week2.model import LanguageModel

    install(settings, train_module=train_week2)
    cfg = train_week2.load_runtime(Path(config))
    art = make_artifacts_class(settings, training=False)(settings.tokenizer, table)
    model = LanguageModel(cfg["model"], art.bytes, art.lengths)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), art, cfg


def offsets(ids, lengths):
    out, pos = [], 0
    for i in ids:
        out.append(pos)
        pos += int(lengths[i])
    return out, pos


def unseen_offsets(canon, text, rare_mask):
    ids = canon.encode(text)
    starts, _ = offsets(ids, canon.lengths)
    return {s: i for s, i in zip(starts, ids, strict=True) if rare_mask[i]}


def score_positions(model, art, docs, targets_by_doc, block, device, autocast):
    """For each document, the arm's windows (Team 5's rule) and the head on the chosen positions only."""
    by_bytes = {art.bytes[i, : int(art.lengths[i])].tobytes(): i for i in range(len(art.lengths))}
    vocab = len(art.lengths)
    rows = []
    for text, wanted in zip(docs, targets_by_doc, strict=True):
        if not wanted:
            continue
        ids = art.encode(text)
        starts, _ = offsets(ids, art.lengths)
        data = art.tokenizer.normalizer.normalize_str(text).encode("utf8") if art.normalize_input else text.encode()
        for begin in range(0, len(ids), block):
            target = ids[begin : begin + block]
            picks = [t for t in range(len(target)) if starts[begin + t] in wanted]
            if not picks:
                continue
            prev = art.bos_id if begin == 0 else ids[begin - 1]
            x = torch.tensor([[prev, *target[:-1]]], device=device)
            with torch.no_grad(), autocast():
                hidden = model.hidden(x, torch.ones_like(x, dtype=torch.bool))[0, picks]
                logp = torch.log_softmax(model.head(hidden).float(), dim=-1).cpu()
            for row, t in zip(logp, picks, strict=True):
                off = starts[begin + t]
                canon_id = wanted[off]
                rest = data[off : off + 32]
                onpath = sorted({by_bytes[rest[:k]] for k in range(1, len(rest) + 1) if rest[:k] in by_bytes})
                top = set(torch.topk(row, TOP).indices.tolist())
                rows.append({
                    "exact_top10": (canon_id in top) if canon_id < vocab and art_has(art, canon_id, data, off)
                    else None,
                    "exact_logp": float(row[canon_id]) if canon_id < vocab else None,
                    "onpath_top10": bool(top & set(onpath)),
                    "onpath_mass": float(torch.logsumexp(row[onpath], 0).exp()) if onpath else 0.0,
                })
    return rows


def art_has(art, tid, data, off):
    """The arm's id ``tid`` is the canonical unit only if its bytes are the text's bytes at that offset."""
    raw = art.bytes[tid, : int(art.lengths[tid])].tobytes()
    return data[off : off + len(raw)] == raw


def summarize(rows):
    def mean(values):
        values = [v for v in values if v is not None]
        return (sum(values) / len(values)) if values else None

    return {
        "positions": len(rows),
        "exact_top10": mean(r["exact_top10"] for r in rows),
        "exact_prob_mean": mean(math.exp(r["exact_logp"]) if r["exact_logp"] is not None else None for r in rows),
        "onpath_top10": mean(r["onpath_top10"] for r in rows),
        "onpath_mass": mean(r["onpath_mass"] for r in rows),
    }


def training_speed(run_dir, train_bytes_per_token):
    path = Path(run_dir) / "metrics.jsonl"
    if not path.is_file():
        return None
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
    train = [r for r in rows if r.get("tokens_per_second")]
    if not train:
        return None
    tps = statistics.median(r["tokens_per_second"] for r in train[len(train) // 10 :] or train)
    return {
        "tokens_per_second_median": tps,
        "bytes_per_second_median": tps * train_bytes_per_token if train_bytes_per_token else None,
        "gpu_alloc_gb_max": max((r.get("gpu_alloc_gb") or 0.0) for r in rows),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--units-tokenizer", type=Path, required=True, help="this arm's tokenizer (p1536 for the baseline)")
    p.add_argument("--base-tokenizer", type=Path, required=True)
    p.add_argument("--counts", type=Path, required=True, help="this arm's training counts")
    p.add_argument("--method", choices=METHODS, default="plain")
    p.add_argument("--min-count", type=int, default=1)
    p.add_argument("--holdout-frac", type=float, default=0.0)
    p.add_argument("--holdout-seed", type=int, default=0)
    p.add_argument("--table", type=Path, required=True, help="this arm's raw byte table")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True, help="the run's --out folder (checkpoint.pt, metrics.jsonl)")
    p.add_argument("--heldout-data", type=Path, required=True)
    p.add_argument("--canonical-tokenizer", type=Path, required=True, help="unit list that fixes the unseen positions")
    p.add_argument("--canonical-table", type=Path, required=True)
    p.add_argument("--canonical-counts", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--eval-batch-tokens",
        type=int,
        required=True,
        help="Token budget for Team 5 evaluate() batches (no default)",
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    device = torch.device(a.device)
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device.type == "cuda" else nullcontext

    canon_settings = UnitSettings(a.canonical_tokenizer, a.base_tokenizer, a.canonical_counts,
                                  method="plain", min_count=a.min_count,
                                  holdout_frac=a.holdout_frac, holdout_seed=a.holdout_seed)
    canon_art = make_artifacts_class(canon_settings, training=False)(a.canonical_tokenizer, a.canonical_table)
    settings = UnitSettings(a.units_tokenizer, a.base_tokenizer, a.counts, method=a.method, min_count=a.min_count,
                            holdout_frac=a.holdout_frac if a.units_tokenizer == a.canonical_tokenizer else 0.0,
                            holdout_seed=a.holdout_seed)
    model, art, cfg = build_model(settings, a.config, a.table, a.run_dir / "checkpoint.pt", device)

    from week2.data import DocumentWindows, read_texts
    from week2.evaluation import evaluate

    if a.eval_batch_tokens < 1:
        raise SystemExit("--eval-batch-tokens must be at least 1; there is no default")
    val = DocumentWindows(a.heldout_data, art, cfg["model"]["block_size"])
    # Same call as the trainer's own held-out pass (bounded head workspace).
    bpb = evaluate(model, val, 1, device, autocast, max_batch_tokens=a.eval_batch_tokens)
    docs = list(read_texts(a.heldout_data))
    block = cfg["model"]["block_size"]
    result = {
        "arm": settings.identity(),
        "canonical": canon_settings.identity(),
        "heldout": {"docs": len(docs), "utf8_bytes": val.raw_bytes, "tokens": val.tokens,
                    "bytes_per_token": val.raw_bytes / val.tokens},
        "val_bpb": bpb["val/bpb"],
        "eval_batch_tokens": a.eval_batch_tokens,
    }
    groups = [("unseen", canon_settings.unseen), ("rare", canon_settings.rare)]
    if canon_settings.holdout.any():
        groups.append(("held_out_by_design", canon_settings.holdout))
    for name, mask in groups:
        wanted = [unseen_offsets(canon_art, t, mask) for t in docs]
        total = sum(len(w) for w in wanted)
        rows = score_positions(model, art, docs, wanted, block, device, autocast)
        result[name] = {"canonical_positions": total,
                        "share_of_canonical_positions": total / max(1, sum(len(canon_art.encode(t)) for t in docs)),
                        "matched_positions": len(rows), **summarize(rows)}
    counts = settings.counts
    src = next(iter(counts.identity()["sources"].values()))
    result["training"] = training_speed(a.run_dir, src["bytes"] / max(1, src["tokens"]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
