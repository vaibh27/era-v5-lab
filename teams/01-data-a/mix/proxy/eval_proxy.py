"""Score a D6 proxy checkpoint with metric_v1 (Team 9, #971: the lab's bits per byte).

    bpb = sum over scored tokens of -log2 p(token | context)  /  UTF-8 bytes of the text as stored (NFC)

Every text token is scored, the EOS is not, and nothing crosses a document: a document is cut into windows of
--seq-len tokens; the first window starts from BOS, a later window starts from the one previous token (the window
cut counts as a "context reset"). This is Team 5's DocumentWindows (`bos_then_all_text_tokens_document_isolated`).
Scores are pooled: pooled bits over pooled bytes, never a mean of per-document or per-batch ratios.

H1  heldout_v1.jsonl (Team 5, 1,059 documents, 15 slices), per slice, per lane and pooled. With p1536 the run
    asserts the metric_v1 totals: 549,042 scored tokens and 3,775,551 bytes (independent of the window length).
H2  the validation shards (--val-shards), per pack and lane; the denominator is `n_raw_bytes` of docs.parquet (the stored
    text), not `n_bytes` (the normalized text).

Outputs (in --out): h1_docs.csv (doc_id, slice, bits, bytes, tokens: ids and numbers only), h1_summary.json,
h2_docs.csv.gz and h2_summary.json when --val-shards is given.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import P1536_SHA256, TEAMS, code_provenance, discover_shards, load_tokenizer_info, open_shard, sha256_file, shard_set_sha256  # noqa: E402

HELDOUT_DIR = TEAMS / "05-architecture" / "heldout_v1" / "data"
# metric_v1 (#971, results/metric_v1/tokenizer_units.json) for p1536 on heldout_v1. Tokens and bytes do not depend on
# the window length; the 66 resets are at 2,048-token windows (at 1,024 the count is larger, reported not asserted).
P1536_TOKENS, P1536_BYTES, P1536_RESETS_AT_2048 = 549_042, 3_775_551, 66
INDIC = ("hi", "bn", "ta", "te", "kn", "ml", "mr", "gu", "pa", "or", "as")
SLICES = ("en", "code", "math", "sci") + INDIC
SLICE_LANE = {"en": "english", "code": "code", "math": "math", "sci": "science", **{k: "indic" for k in INDIC}}
LN2 = math.log(2)


# ---------------------------------------------------------------------------------------------------- windows
def doc_windows(ids, seq_len, bos_id):
    """[(inputs, targets)] windows of one document's text tokens (no EOS)."""
    ids = np.asarray(ids, dtype=np.int64)
    out = []
    for s in range(0, len(ids), seq_len):
        tgt = ids[s:s + seq_len]
        prev = bos_id if s == 0 else int(ids[s - 1])
        out.append((np.concatenate([[prev], tgt[:-1]]), tgt))
    return out


@torch.no_grad()
def score_windows(model, windows, device, ctx, max_batch_tokens=16384):
    """Summed NLL in nats (float64) of every window, in the input order. `windows`: [(inputs, targets)]."""
    model.eval()
    order = sorted(range(len(windows)), key=lambda i: len(windows[i][1]))
    nats = np.zeros(len(windows), dtype=np.float64)
    batch = []

    def flush():
        if not batch:
            return
        width = max(len(windows[i][1]) for i in batch)
        x = torch.zeros(len(batch), width, dtype=torch.long)
        y = torch.full((len(batch), width), -100, dtype=torch.long)
        for r, i in enumerate(batch):
            x[r, :len(windows[i][0])] = torch.from_numpy(windows[i][0])
            y[r, :len(windows[i][1])] = torch.from_numpy(windows[i][1])
        x, y = x.to(device), y.to(device)
        with ctx():
            nll = model.token_nll(x, y)
        if not torch.isfinite(nll).all():
            raise ValueError("non-finite NLL in evaluation")
        nats[batch] = nll.cpu().double().sum(1).numpy()  # per-token fp32 values, summed in float64 on the CPU (mps has no float64)
        batch.clear()

    for i in order:
        width = len(windows[i][1])
        if batch and (len(batch) + 1) * width > max_batch_tokens:
            flush()
        batch.append(i)
    flush()
    return nats


def bits_per_doc(model, docs_ids, seq_len, bos_id, device, ctx, max_batch_tokens=16384):
    """bits per document for a list of token-id lists; returns (bits array, windows per doc array)."""
    windows, owner = [], []
    for d, ids in enumerate(docs_ids):
        w = doc_windows(ids, seq_len, bos_id)
        windows += w
        owner += [d] * len(w)
    nats = score_windows(model, windows, device, ctx, max_batch_tokens)
    bits = np.zeros(len(docs_ids))
    np.add.at(bits, np.array(owner, dtype=np.int64), nats)  # float64 sums
    counts = np.bincount(np.array(owner, dtype=np.int64), minlength=len(docs_ids)) if owner else np.zeros(len(docs_ids), int)
    return bits / LN2, counts


# ------------------------------------------------------------------------------------------------------ H1
def read_heldout(heldout_dir):
    """(records, slices) of heldout_v1.jsonl bound to its sources sidecar (id, order and text sha256 checked)."""
    d = Path(heldout_dir)
    docs_path, src_path = d / "heldout_v1.jsonl", d / "heldout_v1_sources.jsonl"
    sums = {}
    if (d / "SHA256SUMS").exists():
        for line in (d / "SHA256SUMS").read_text().splitlines():
            if line.strip():
                h, name = line.split()
                sums[name.lstrip("*")] = h
        for p in (docs_path, src_path):
            if p.name in sums and sha256_file(p) != sums[p.name]:
                raise ValueError(f"{p}: sha256 differs from SHA256SUMS")
    import hashlib  # noqa: PLC0415
    recs = [json.loads(line) for line in docs_path.read_text(encoding="utf8").splitlines() if line.strip()]
    srcs = [json.loads(line) for line in src_path.read_text(encoding="utf8").splitlines() if line.strip()]
    if len(recs) != len(srcs):
        raise ValueError("heldout / sources count mismatch")
    slices = []
    for r, s in zip(recs, srcs):
        if s.get("id") != r["id"] or s.get("text_sha256") != hashlib.sha256(r["text"].encode("utf8")).hexdigest():
            raise ValueError(f"sources sidecar does not bind to {r['id']}")
        if s.get("slice") not in SLICES:
            raise ValueError(f"unknown slice {s.get('slice')!r}")
        slices.append(s["slice"])
    return recs, slices


class HeldoutScorer:
    """heldout_v1 tokenized once; score(model) gives one row per document."""

    def __init__(self, heldout_dir, tok, seq_len=1024, check_totals=True):
        from tokenizers import Tokenizer  # noqa: PLC0415
        self.tok, self.seq_len = tok, seq_len
        self.recs, self.slices = read_heldout(heldout_dir)
        t = Tokenizer.from_file(str(tok.path))
        t.no_padding(), t.no_truncation()
        self.ids = [e.ids for e in t.encode_batch([r["text"] for r in self.recs], add_special_tokens=False)]
        self.bytes = np.array([len(r["text"].encode("utf8")) for r in self.recs], dtype=np.int64)  # stored text, as-is
        self.tokens = np.array([len(i) for i in self.ids], dtype=np.int64)
        self.resets = int(sum(max(math.ceil(n / seq_len) - 1, 0) for n in self.tokens))
        self.sha = sha256_file(Path(heldout_dir) / "heldout_v1.jsonl")
        self.totals_checked = False
        if check_totals and tok.sha256 == P1536_SHA256:
            if int(self.tokens.sum()) != P1536_TOKENS or int(self.bytes.sum()) != P1536_BYTES:
                raise ValueError(f"metric_v1 totals differ: {int(self.tokens.sum())} tokens / {int(self.bytes.sum())} bytes, "
                                 f"expected {P1536_TOKENS} / {P1536_BYTES}")
            if seq_len == 2048 and self.resets != P1536_RESETS_AT_2048:
                raise ValueError(f"{self.resets} context resets at 2,048, metric_v1 has {P1536_RESETS_AT_2048}")
            self.totals_checked = True

    def score(self, model, device, ctx):
        bits, nwin = bits_per_doc(model, self.ids, self.seq_len, self.tok.bos_id, device, ctx)
        return pd.DataFrame({"doc_id": [r["id"] for r in self.recs], "slice": self.slices, "bits": bits,
                             "bytes": self.bytes, "tokens": self.tokens})

    def pooled(self, model, device, ctx):
        s = summarize_h1(self.score(model, device, ctx))
        return {"bpb": s["pooled"]["bpb"], "indic_mean_bpb": s["lanes"]["indic"]["bpb_mean_of_slices"],
                "slices": {k: v["bpb"] for k, v in s["slices"].items()}}


def _agg(df):
    bits, nbytes, toks = float(df["bits"].sum()), int(df["bytes"].sum()), int(df["tokens"].sum())
    return {"docs": int(len(df)), "bits": bits, "bytes": nbytes, "tokens": toks, "bpb": bits / nbytes if nbytes else None}


def summarize_h1(df):
    out = {"pooled": _agg(df), "slices": {}, "lanes": {}}
    for name in SLICES:
        part = df[df["slice"] == name]
        if len(part):
            out["slices"][name] = _agg(part)
    for lane in ("english", "code", "math", "science", "indic"):
        names = [k for k in SLICES if SLICE_LANE[k] == lane and k in out["slices"]]
        if not names:
            continue
        part = df[df["slice"].isin(names)]
        out["lanes"][lane] = {**_agg(part), "bpb_mean_of_slices": float(np.mean([out["slices"][k]["bpb"] for k in names]))}
    return out


# ------------------------------------------------------------------------------------------------------ H2
def score_val_shards(model, shards, tok, seq_len, device, ctx, max_docs_per_pack=0, max_batch_tokens=16384):
    """One row per validation document: pack, lane, shard_id, doc_id, bits, bytes (n_raw_bytes), tokens."""
    rows, left = [], {}
    for s in shards:
        meta = pd.read_parquet(s.docs_path, columns=["doc_id", "n_tokens", "n_raw_bytes"])
        toks, idx = open_shard(s.bin_path), np.load(s.idx_path, mmap_mode="r")
        if len(meta) != len(idx) - 1 or not np.array_equal(meta["n_tokens"].to_numpy(), np.diff(np.asarray(idx))):
            raise ValueError(f"{s.shard_id}: docs.parquet does not match idx.npy")
        keep = left.setdefault(s.pack_id, max_docs_per_pack or 10**18)
        take = min(keep, len(meta))
        left[s.pack_id] = keep - take
        docs = []
        for j in range(take):
            a, b = int(idx[j]), int(idx[j + 1])
            if b - a < 2:  # EOS only: no text token to score
                continue
            if int(toks[b - 1]) != tok.eos_id:
                raise ValueError(f"{s.shard_id}: document {j} does not end in EOS")
            docs.append((j, np.asarray(toks[a:b - 1], dtype=np.int64)))
        bits, _ = bits_per_doc(model, [d[1] for d in docs], seq_len, tok.bos_id, device, ctx, max_batch_tokens)
        for (j, ids), bt in zip(docs, bits):
            rows.append((s.pack_id, s.lane, s.shard_id, str(meta["doc_id"].iloc[j]), float(bt),
                         int(meta["n_raw_bytes"].iloc[j]), len(ids)))
    return pd.DataFrame(rows, columns=["pack", "lane", "shard_id", "doc_id", "bits", "bytes", "tokens"])


def summarize_h2(df):
    out = {"packs": {}, "lanes": {}}
    for k, part in df.groupby("pack"):
        out["packs"][k] = {"lane": part["lane"].iloc[0], **_agg(part)}
    for lane, part in df.groupby("lane"):
        packs = [v["bpb"] for v in out["packs"].values() if v["lane"] == lane]
        out["lanes"][lane] = {**_agg(part), "bpb_pack_mean": float(np.mean(packs)), "packs": len(packs)}
    out["pooled"] = _agg(df)
    return out


# ---------------------------------------------------------------------------------------------------- loading
def load_checkpoint(path, device):
    from model import ModelConfig, ProxyLM  # noqa: PLC0415
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = ProxyLM(ModelConfig(**ck["config"]))
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="model.pt written by train_proxy.py")
    p.add_argument("--out", required=True)
    p.add_argument("--device", choices=["mps", "cuda", "cpu"], required=True)
    p.add_argument("--heldout", default=str(HELDOUT_DIR), help="folder with heldout_v1.jsonl (+ sources, SHA256SUMS)")
    p.add_argument("--val-shards", default=None, help="folder with validation shard-v1 files (H2)")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--allow-other-tokenizer", action="store_true")
    p.add_argument("--h2-max-docs-per-pack", type=int, default=0, help="score only the first N documents of each pack (0 = all)")
    p.add_argument("--max-batch-tokens", type=int, default=16384)
    p.add_argument("--autocast", choices=["auto", "bf16", "none"], default="auto")
    a = p.parse_args(argv)

    from model import autocast_ctx  # noqa: PLC0415
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer_info(a.tokenizer, expect_sha=None if a.allow_other_tokenizer else P1536_SHA256)
    model, ck = load_checkpoint(a.checkpoint, a.device)
    ctx = lambda: autocast_ctx(a.device, a.autocast)  # noqa: E731
    prov = {"checkpoint": str(a.checkpoint), "checkpoint_sha256": sha256_file(a.checkpoint), "tokenizer_sha256": tok.sha256,
            "seq_len": a.seq_len, "metric": "metric_v1: sum -log2 p over scored tokens / stored UTF-8 bytes; no EOS; no context across documents",
            "segmentation": f"bpb@tokwin{a.seq_len}", "torch": torch.__version__, "device": a.device,
            "weights_name": ck.get("weights_name"), "seed": ck.get("seed"), **code_provenance()}

    sc = HeldoutScorer(a.heldout, tok, a.seq_len)
    df = sc.score(model, a.device, ctx)
    df.to_csv(out / "h1_docs.csv", index=False)
    s = summarize_h1(df)
    s.update(prov, eval_file="heldout_v1.jsonl", eval_file_sha256=sc.sha, context_resets=sc.resets,
             metric_v1_totals_checked=sc.totals_checked)
    (out / "h1_summary.json").write_text(json.dumps(s, indent=1))
    print(f"H1 pooled bpb {s['pooled']['bpb']:.4f}  ({s['pooled']['tokens']} tokens, {s['pooled']['bytes']} bytes, "
          f"{sc.resets} context resets at {a.seq_len})", flush=True)

    if a.val_shards:
        shards = discover_shards(a.val_shards, "validation", tokenizer_sha=None if a.allow_other_tokenizer else tok.sha256)
        if not shards:
            raise SystemExit(f"no validation shard-v1 manifests under {a.val_shards}")
        d2 = score_val_shards(model, shards, tok, a.seq_len, a.device, ctx, a.h2_max_docs_per_pack, a.max_batch_tokens)
        d2.to_csv(out / "h2_docs.csv.gz", index=False)
        s2 = summarize_h2(d2)
        s2.update(prov, val_shards=len(shards), val_shard_set_sha256=shard_set_sha256(shards),
                  val_shard_manifests_sha256={x.shard_id: x.manifest_sha256 for x in shards}, max_docs_per_pack=a.h2_max_docs_per_pack,
                  denominator="n_raw_bytes of docs.parquet (stored text)")
        (out / "h2_summary.json").write_text(json.dumps(s2, indent=1))
        print(f"H2 pooled bpb {s2['pooled']['bpb']:.4f} over {len(shards)} shards", flush=True)


if __name__ == "__main__":
    main()
