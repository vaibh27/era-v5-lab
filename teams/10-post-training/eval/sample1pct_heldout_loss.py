"""Held-out token loss per pack on the validation shards of `sample-1pct` (G10-14).

    python teams/10-post-training/eval/sample1pct_heldout_loss.py --sample-dir <unzipped sample-1pct-p1536-v1> \
        --adapter-config adapter.yaml --device cuda --out <dir>

The sample (TSAI, Data A, p1536 tokenizer) has 36 validation shards, one per pack. Each document is the shard's tokens
between two offsets of `<shard>.idx.npy` and ends with EOS (id 130822); a `.bin` is a 256-word uint32 header followed
by the tokens (`brahmic_u32_v2+doc_index`). G5 has no BOS and no language tag, so the first token of a document is
never a target. A document longer than the model's block size is read in windows that overlap by one token, so every
token except the first is predicted exactly once, with up to block_size - 1 tokens of context.

Loss is the mean next-token negative log-likelihood in nats per token, from `Bundle.token_nll` of
`rl-loop/team5_adapter.py` (float32 cross entropy over the main head). Per pack it is token-weighted; the report also
gives the token-weighted and the pack-averaged (macro) value over all packs. Packs with few scored tokens are flagged:
the validation split is 105,752 tokens in 114 documents, so a pack's value is a sample of a few documents.

Nothing here reads a benchmark item. The shards are checked against their recorded sha256 before any token is read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

HEADER_WORDS = 256
EOS = 130822
LOW_COUNT = 1000  # scored tokens below which a pack's value is flagged as a small sample


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def validation_shards(sample_dir: Path) -> list[dict]:
    """The validation shard descriptors of the manifest, in a fixed order (pack, shard id)."""
    manifest = json.loads((sample_dir / "shards_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("eos_token_id") != EOS or manifest.get("format") != "brahmic_u32_v2+doc_index":
        raise ValueError("unexpected sample format or EOS id")
    rows = []
    for ref in manifest["shards"]:
        meta_path = sample_dir / "shards" / f"{ref['shard_id']}.json" if "shard_id" in ref else None
        if meta_path is None:
            raise ValueError("a manifest shard entry has no shard_id")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("split") == "validation":
            rows.append(meta)
    if not rows:
        raise ValueError("no validation shards in the manifest")
    return sorted(rows, key=lambda m: (m["pack_id"], m["shard_id"]))


def read_shard(sample_dir: Path, meta: dict):
    """(tokens as a numpy uint32 array, doc offsets). Refuses a file whose sha256 is not the recorded one."""
    import numpy as np  # noqa: PLC0415
    shards = sample_dir / "shards"
    for uri, key in ((meta["payload_uri"], "payload_sha256"), (meta["index_uri"], "index_sha256")):
        if sha256_file(shards / uri) != meta[key]:
            raise ValueError(f"{uri} does not match its recorded sha256")
    raw = np.fromfile(shards / meta["payload_uri"], dtype=np.uint32)
    toks = raw[HEADER_WORDS:]
    idx = np.load(shards / meta["index_uri"], allow_pickle=False)
    ok = (toks.size == meta["token_count"] and len(idx) == meta["doc_count"] + 1 and int(idx[0]) == 0
          and int(idx[-1]) == toks.size)
    if not ok or any(int(toks[int(e) - 1]) != EOS for e in idx[1:]):
        raise ValueError(f"{meta['shard_id']}: tokens and index do not agree with the metadata")
    return toks, idx


def windows(doc, block_size: int):
    """Windows of one document: each token after the first is a target exactly once (windows overlap by one token)."""
    n = len(doc)
    if n < 2:
        return
    step = block_size - 1
    for start in range(0, n - 1, step):
        yield doc[start:start + block_size]


def score_windows(nll_fn, wins, batch_size: int):
    """(sum NLL, scored tokens) over `wins` (lists of token ids), batched by length with right padding."""
    import torch  # noqa: PLC0415
    total, count = 0.0, 0
    order = sorted(range(len(wins)), key=lambda i: len(wins[i]))
    for s in range(0, len(order), batch_size):
        batch = [wins[i] for i in order[s:s + batch_size]]
        width = max(len(w) for w in batch)
        ids = torch.zeros(len(batch), width, dtype=torch.long)
        valid = torch.zeros(len(batch), width, dtype=torch.bool)
        for r, w in enumerate(batch):
            ids[r, :len(w)] = torch.as_tensor([int(t) for t in w], dtype=torch.long)
            valid[r, :len(w)] = True
        nll, n = nll_fn(ids, valid)
        total += float(nll)
        count += int(n)
    return total, count


def run(sample_dir: Path, nll_fn, block_size: int, batch_size: int = 8, max_docs: int | None = None) -> dict:
    """Per-pack held-out loss for every validation shard of the sample."""
    packs: dict[str, dict] = {}
    for meta in validation_shards(sample_dir):
        toks, idx = read_shard(sample_dir, meta)
        n_docs = len(idx) - 1 if max_docs is None else min(max_docs, len(idx) - 1)
        wins = []
        for d in range(n_docs):
            wins.extend(windows(toks[int(idx[d]):int(idx[d + 1])].tolist(), block_size))
        total, count = score_windows(nll_fn, wins, batch_size)
        p = packs.setdefault(meta["pack_id"], {"pack": meta["pack_id"], "language": meta.get("language"),
                                                "domain": meta.get("domain"), "lane": meta.get("capability_lane"),
                                                "licence": meta.get("license"), "shards": [], "docs": 0, "tokens": 0,
                                                "windows": 0, "sum_nll": 0.0, "scored_tokens": 0})
        p["shards"].append({"shard_id": meta["shard_id"], "payload_sha256": meta["payload_sha256"]})
        p["docs"] += n_docs
        p["tokens"] += int(toks.size) if max_docs is None else int(idx[n_docs])
        p["windows"] += len(wins)
        p["sum_nll"] += total
        p["scored_tokens"] += count
    rows = sorted(packs.values(), key=lambda p: p["pack"])
    for p in rows:
        m = p["sum_nll"] / p["scored_tokens"] if p["scored_tokens"] else float("nan")
        p["mean_nll"], p["perplexity"] = m, (math.exp(m) if m < 700 else float("inf")) if m == m else float("nan")
        p["small_sample"] = p["scored_tokens"] < LOW_COUNT
    tot_n = sum(p["scored_tokens"] for p in rows)
    summary = {"packs": len(rows), "docs": sum(p["docs"] for p in rows), "scored_tokens": tot_n,
               "token_weighted_mean_nll": sum(p["sum_nll"] for p in rows) / tot_n if tot_n else float("nan"),
               "pack_averaged_mean_nll": sum(p["mean_nll"] for p in rows) / len(rows)}
    return {"block_size": block_size, "batch_size": batch_size, "low_count_flag": LOW_COUNT, "summary": summary, "packs": rows}


def to_markdown(result: dict, meta: dict) -> str:
    s = result["summary"]
    out = ["# sample-1pct held-out token loss per pack", "",
           f"Model: `{meta.get('model_label', 'unnamed')}`; block size {result['block_size']}; nats per token, float32 "
           "cross entropy over the main head. Each document token except the first is a target once.", "",
           f"All packs: {s['packs']}; documents {s['docs']:,}; scored tokens {s['scored_tokens']:,}; token-weighted mean "
           f"{s['token_weighted_mean_nll']:.4f}; pack-averaged mean {s['pack_averaged_mean_nll']:.4f}.", "",
           "| pack | lang | domain | docs | scored tokens | mean NLL | perplexity | note |", "|---|---|---|---:|---:|---:|---:|---|"]
    for p in result["packs"]:
        note = f"fewer than {result['low_count_flag']:,} tokens: small sample" if p["small_sample"] else ""
        out.append(f"| `{p['pack']}` | {p['language'] or ''} | {p['domain'] or ''} | {p['docs']} | {p['scored_tokens']:,} | "
                   f"{p['mean_nll']:.4f} | {p['perplexity']:.1f} | {note} |")
    out += ["", "Nothing here reads a benchmark item. Shard hashes are in the JSON."]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sample-dir", type=Path, required=True, help="the unzipped sample-1pct-p1536-v1 folder")
    ap.add_argument("--adapter-config", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-docs", type=int, help="TEST: only the first N documents of each shard")
    ap.add_argument("--model-label", default="", help="a short name for the model in the report (no paths)")
    ap.add_argument("--out", type=Path, required=True, help="folder for heldout_loss.json and heldout_loss.md")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rl-loop"))
    import team5_adapter as ta  # noqa: PLC0415
    import torch  # noqa: PLC0415
    bundle = ta.build(a.adapter_config, device=a.device).require_bundle()
    bundle.model.eval()

    def nll_fn(ids, valid):
        with torch.no_grad():
            return bundle.token_nll(ids, valid)

    result = run(a.sample_dir, nll_fn, bundle.spec["block_size"], a.batch_size, a.max_docs)
    meta = {"model_label": a.model_label, "adapter_config_sha256": sha256_file(Path(a.adapter_config)),
            "device": a.device, "torch": torch.__version__}
    if a.device.startswith("cuda") and torch.cuda.is_available():
        meta["gpu_class"] = {"compute_capability": list(torch.cuda.get_device_capability(0)),
                             "memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)}
    result["run"] = meta
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "heldout_loss.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    (a.out / "heldout_loss.md").write_text(to_markdown(result, meta), encoding="utf-8")
    print(json.dumps(result["summary"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
