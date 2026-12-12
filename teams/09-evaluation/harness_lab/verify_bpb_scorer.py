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

    # the final dictionary (#1510): a plain byte table folder, read by Team 5's Artifacts (#1528), with production ids
    python verify_bpb_scorer.py --run <run> --config <config> --tokenizer <tokenizer.json> --table <byte table folder> \\
        --duplicate-rows <duplicate_rows.tsv> --pos-dim <the model's ke_max_pos> --shards <production shards>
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
SHARD_MAGIC, SHARD_VERSION, SHARD_HEADER = 20261025, 2, 1024


def _contract():
    """Team 9's shard contract (val_bpb/shard_contract.py): the one rule, shared with val_bpb.py, for which manifests are
    scored and what each is bound to (V6-PA-002)."""
    sys.path.insert(0, str(HERE.parent / "val_bpb"))
    try:
        import shard_contract
    finally:
        sys.path.remove(str(HERE.parent / "val_bpb"))
    return shard_contract


def _load_shard_ids(shards_path, art, split="validation", manifest_list=None, allow_flat=False, dictionary_sha=None,
                    encoder_sha=None, eval_profile=None, checkpoint=None, legacy_profile=False, shard_tokenizer_sha=None):
    """Read production-encoded document token ids from Team 1's shard format (same as val_bpb.py --shards).

    The manifests come from the committed store or the pinned list (a flat folder only with allow_flat), and each is bound to
    the tokenizer, dictionary, encoder, EOS id and header stamp of the run before any document is read. Strips each
    document's trailing EOS token, because Team 5's DocumentWindows / evaluate() scores [bos_id] + target[:-1] without the
    trailing EOS. Returns ([(doc_id, ids, n_raw_bytes), ...], [manifest_sha256, ...], catalog identity).
    """
    import numpy as np
    import pyarrow.parquet as pq

    sc = _contract()
    try:
        catalog = sc.discover(shards_path, split, manifest_list, allow_flat)
    except sc.ShardContractError as e:
        raise SystemExit(f"shard set refused: {e}")
    manifests = catalog.items
    if not manifests:
        raise SystemExit(f"no {split} shard manifests under {shards_path}")
    try:
        profile, profile_source = sc.resolve_profile(art, dictionary_sha, encoder_sha, eval_profile=eval_profile, checkpoint=checkpoint,
                                                     fixture=allow_flat, legacy=legacy_profile, shard_tokenizer_sha=shard_tokenizer_sha)
    except sc.ShardContractError as e:
        raise SystemExit(f"shard set refused: {e}")

    records, manifest_hashes = [], []
    for mpath, j in manifests:
        root = mpath.parent
        for key in ("payload", "index", "sample_metadata"):
            if _sha256(root / j[f"{key}_uri"]) != j[f"{key}_sha256"]:
                raise ValueError(f"{mpath.name}: {key} file sha256 differs from its manifest")
        raw = (root / j["payload_uri"]).read_bytes()
        head = np.frombuffer(raw[:SHARD_HEADER], dtype="<i4")
        sc.check_binding(mpath.name, j, head, profile)
        toks = np.frombuffer(raw[SHARD_HEADER:], dtype="<u4")
        idx = np.load(root / j["index_uri"], allow_pickle=False)
        docs = pq.read_table(root / j["sample_metadata_uri"],
                             columns=["doc_id", "n_tokens", "n_bytes", "n_raw_bytes"]).to_pydict()
        sc.check_structure(mpath.name, j, len(raw), idx, docs, vocab=profile.vocab, tokens=toks)   # before any document is read
        if len(toks) != j["token_count"] or len(idx) != j["doc_count"] + 1 or len(docs["doc_id"]) != j["doc_count"]:
            raise ValueError(f"{mpath.name}: token, index or doc counts differ from the manifest")
        eos = j["eos_token_id"]
        for i in range(j["doc_count"]):
            doc = toks[idx[i]:idx[i + 1]]
            if len(doc) != docs["n_tokens"][i] or len(doc) < 2 or int(doc[-1]) != eos:
                raise ValueError(f"{mpath.name}: doc {docs['doc_id'][i]} does not end with EOS {eos}")
            top = int(doc.max())
            if top >= len(art.lengths):
                raise SystemExit(f"{mpath.name}: document {docs['doc_id'][i]}: id {top} is outside the model's "
                                 f"vocabulary of {len(art.lengths):,} ids; not scored")
            text_ids = [int(t) for t in doc[:-1]]
            size = sum(int(art.lengths[t]) for t in text_ids)
            if size != docs["n_bytes"][i]:
                raise ValueError(f"{mpath.name}: doc {docs['doc_id'][i]}: tokens are {size} bytes, n_bytes says "
                                 f"{docs['n_bytes'][i]}")
            records.append((str(docs["doc_id"][i]), text_ids, int(docs["n_raw_bytes"][i])))
        manifest_hashes.append(_sha256(mpath))
    return records, manifest_hashes, {**catalog.identity(), "profile": profile.identity(), "profile_source": profile_source}


def _load_jsonl_ids(ids_path, docs):
    """Read production-encoded document token ids from a JSONL file (either lists or {"ids": [...], ...})."""
    rows = [json.loads(l) for l in Path(ids_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        return []
    if all(isinstance(r, list) for r in rows):
        if len(rows) != len(docs):
            raise SystemExit(f"{ids_path}: {len(rows)} rows do not match {len(docs)} heldout documents")
        return [[int(x) for x in r] for r in rows]
    if all(isinstance(r, dict) and "ids" in r for r in rows):
        if all("id" in d for d in docs) and all("id" in r for r in rows):
            by_id = {str(r["id"]): [int(x) for x in r["ids"]] for r in rows}
            out = []
            for d in docs:
                key = str(d["id"])
                if key not in by_id:
                    raise SystemExit(f"{ids_path}: missing document id {key!r}")
                out.append(by_id[key])
            return out
        if len(rows) != len(docs):
            raise SystemExit(f"{ids_path}: {len(rows)} rows do not match {len(docs)} heldout documents")
        return [[int(x) for x in r["ids"]] for r in rows]
    raise SystemExit(f"{ids_path}: expected a JSON list or an object with 'ids' on each line")


def independent_bpb(ckpt_path, heldout_path, sources_path, block_size, device="cpu",
                    config_path=None, tokenizer_path=None, table_path=None, encode=None,
                    duplicate_rows=None, pos_dim=None, ids_path=None, shards_path=None,
                    split="validation", manifest_list=None, allow_flat_shards=False, dictionary_sha256=None,
                    encoder_sha256=None, heldout_subset=False, positional_fixture=False, eval_profile=None, legacy_eval_profile=False,
                    shard_tokenizer_sha256=None):
    """Recompute the held-out bpb from the definition, per slice and pooled.

    No Team 5 evaluation code is imported. The slice assignment comes from `sources_path`, the same
    sidecar the trainer uses, so the group numbers are comparable line for line.

    `encode` (text -> list of ids) replaces the tokenizer.json encoding. A model with a vocabulary above
    p1536 needs it, and is not scored without it: the tokenizer.json does not give the production encoder's ids. It
    reaches only the pieces that are a whole pre-token (p1536's file sets ignore_merges), splits a forced placeholder
    into p1536 pieces, and holds the lower id of a row that repeats an earlier row's bytes (duplicate_rows.tsv).

    `table_path` is Team 4's .npz or a plain byte table folder (the final dictionary, #1510); a folder is read by
    Team 5's Artifacts (#1528) with `duplicate_rows` (its duplicate_rows.tsv) and `pos_dim` (the head's bytes per row).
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

    if sum(x is not None for x in (encode, ids_path, shards_path)) > 1:
        raise ValueError("pass at most one of encode, ids_path, shards_path")

    sys.path.insert(0, str(TEAM5 / "harness"))
    from week2.config import load_runtime
    from week2.scoring import source_slices
    cfg = load_runtime(config_path)
    vocab_size = int(cfg["model"]["vocab_size"])
    if encode is None and ids_path is None and shards_path is None and vocab_size > P1536_VOCAB:
        raise SystemExit(f"the model has {vocab_size:,} ids, above p1536's {P1536_VOCAB:,}; the tokenizer.json does not "
                         "encode text as the production encoder does, so its ids are not scored. Pass "
                         "production-encoded ids (--shards, --ids, or independent_bpb(encode=...))")

    folder = {"duplicate_rows": duplicate_rows, "pos_dim": pos_dim}  # only those given: an .npz call is unchanged
    art = Artifacts(tokenizer_path, table_path,
                    expected_tokenizer_sha=_sha256(tokenizer_path),
                    expected_vocab=cfg["model"]["vocab_size"],
                    **{k: v for k, v in folder.items() if v is not None})
    model = LanguageModel(cfg["model"], art.bytes, art.lengths).to(device)
    model.load_state_dict(state)
    model.eval()

    if shards_path is not None:
        shard_records, _, shard_catalog = _load_shard_ids(
            shards_path, art, split=split, manifest_list=manifest_list, allow_flat=allow_flat_shards,
            dictionary_sha=dictionary_sha256, encoder_sha=encoder_sha256, eval_profile=eval_profile, checkpoint=ckpt_path, legacy_profile=legacy_eval_profile,
            shard_tokenizer_sha=shard_tokenizer_sha256)
        by_id = {doc_id: (ids, n_raw) for doc_id, ids, n_raw in shard_records}
        if len(by_id) != len(shard_records):
            raise SystemExit(f"{shards_path}: a document id appears twice among the shards; refusing")
        heldout_join = "shards-only"
        if heldout_path is not None and Path(heldout_path).is_file():
            # V8-PA-003: the VERIFIED shard record is the authority for document identity and the raw-byte denominator. An external held-out file only labels slices or
            # selects a subset: it is joined by unique id, and its text must have the shard's raw byte count.
            ext = [json.loads(l) for l in Path(heldout_path).read_text(encoding="utf-8").splitlines() if l.strip()]
            if all("id" in d for d in ext):
                ext_ids = [str(d["id"]) for d in ext]
                ext_id_set = set(ext_ids)    # V9-PA-003: built once; the ordered ext_ids list stays the order of the scored documents
                if len(ext_id_set) != len(ext_ids):
                    raise SystemExit(f"{heldout_path}: a held-out id appears twice; refusing")
                unknown = [i for i in ext_ids if i not in by_id]
                if unknown:
                    raise SystemExit(f"{heldout_path}: {len(unknown)} held-out id(s) are not in the shards (first: {unknown[0]!r}); refusing")
                missing = [i for i in by_id if i not in ext_id_set]
                if missing and not heldout_subset:
                    raise SystemExit(f"{heldout_path}: {len(missing)} shard document(s) are not in the held-out file (first: {missing[0]!r}); "
                                     "pass heldout_subset=True / --heldout-subset to score only the listed ids")
                for d in ext:
                    n_raw = by_id[str(d["id"])][1]
                    if d.get("text") is not None and len(d["text"].encode("utf-8")) != n_raw:
                        raise SystemExit(f"{heldout_path}: document {d['id']!r} has {len(d['text'].encode('utf-8'))} bytes but the shard records {n_raw}; refusing")
                    if d.get("text") is None:
                        d["n_raw_bytes"] = n_raw
                docs, doc_ids = ext, [by_id[str(d["id"])][0] for d in ext]
                heldout_join = "by-id-subset" if heldout_subset else "by-id"
            elif positional_fixture and len(shard_records) == len(ext):
                docs, doc_ids = ext, [ids for _, ids, _ in shard_records]    # a labeled fixture mode: no ids, same count
                heldout_join = "positional-fixture"
            else:
                raise SystemExit(f"{heldout_path}: the held-out documents carry no ids, so they cannot be joined to the shards (positional pairing is a fixture mode: "
                                 "--positional-fixture)")
        else:
            docs = [{"id": doc_id, "n_raw_bytes": n_raw} for doc_id, _, n_raw in shard_records]
            doc_ids = [ids for _, ids, _ in shard_records]
    elif ids_path is not None:
        docs = [json.loads(l) for l in Path(heldout_path).read_text(encoding="utf-8").splitlines() if l.strip()]
        doc_ids = _load_jsonl_ids(ids_path, docs)
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tokenizer_path))
        tok.no_padding()
        tok.no_truncation()

        docs = [json.loads(l) for l in Path(heldout_path).read_text(encoding="utf-8").splitlines() if l.strip()]
        if encode is None:
            def encode(text):
                return tok.encode(text, add_special_tokens=False).ids
        doc_ids = [list(encode(d["text"])) for d in docs]
    above_p1536 = _check_ids(doc_ids, vocab_size, _added_token_ids(tokenizer_path))
    slices = source_slices(sources_path, docs) if sources_path and Path(sources_path).is_file() else [None] * len(docs)

    pooled = {"nats": 0.0, "bytes": 0, "scored": 0}
    per_slice = {}
    non_nfc = 0

    with torch.no_grad():
        for d, ids, slice_name in zip(docs, doc_ids, slices):
            text = d.get("text")
            if text is not None:
                # Point 3: the denominator must be the *stored* text, so audit that it is NFC as promised.
                if unicodedata.normalize("NFC", text) != text:
                    non_nfc += 1
                nbytes = len(text.encode("utf-8"))
            else:
                nbytes = int(d["n_raw_bytes"])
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
        **({"shard_catalog": shard_catalog, "heldout_join": heldout_join} if shards_path is not None else {}),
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
    ap.add_argument("--table", type=Path, required=True,
                    help="the byte table the run used: Team 4's raw .npz, or a plain byte table folder (the final "
                         "dictionary, #1510) with --duplicate-rows and --pos-dim")
    ap.add_argument("--duplicate-rows", type=Path,
                    help="with a plain byte table folder: its duplicate_rows.tsv; no default")
    ap.add_argument("--pos-dim", type=int,
                    help="with a plain byte table folder: the head's bytes per row (the model's ke_max_pos); no default")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--shards", type=Path, default=None,
                     help="production-encoded shard folder (same format as val_bpb.py --shards)")
    src.add_argument("--ids", type=Path, default=None,
                     help="production-encoded ids JSONL (one {'id': ..., 'ids': [...]} or [...] per doc)")
    ap.add_argument("--split", default="validation",
                    help="with --shards: shard split to score (default: validation)")
    ap.add_argument("--manifest-list", type=Path, default=None,
                    help="with --shards: a JSON list of {path, sha256}; exactly these manifests are scored")
    ap.add_argument("--eval-profile", type=Path, default=None, help="with --shards: the eval profile pinned for this checkpoint (val_bpb/shard_contract.py make-profile)")
    ap.add_argument("--legacy-eval-profile", action="store_true", help="with --shards: a historical checkpoint without an eval profile (recorded as legacy-unbound)")
    ap.add_argument("--heldout-subset", action="store_true", help="with --shards and --heldout: score only the ids the held-out file lists (otherwise it must list every shard document)")
    ap.add_argument("--positional-fixture", action="store_true", help="with --shards and --heldout without ids: pair by position (a labeled fixture mode)")
    ap.add_argument("--allow-flat-shards", action="store_true",
                    help="with --shards: accept a flat folder of manifests (test packs); recorded as selection=flat")
    ap.add_argument("--dictionary-sha256", default=None, help="with --shards: the run's dictionary sha256")
    ap.add_argument("--shard-tokenizer-sha256", default=None,
                    help="with --shards, dictionary shards only: the tokenizer_sha256 their manifests record, when it is not "
                         "--tokenizer's (Team 1's writer records the dictionary's tokenizer_p1536.json); no default. With --eval-profile "
                         "the profile's shard_tokenizer_sha256 is used: leave it out or give the same value")
    ap.add_argument("--encoder-sha256", default=None, help="with --shards: the run's encoder binary sha256")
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
                           table_path=args.table, duplicate_rows=args.duplicate_rows, pos_dim=args.pos_dim,
                           ids_path=args.ids, shards_path=args.shards, split=args.split,
                           manifest_list=args.manifest_list, allow_flat_shards=args.allow_flat_shards,
                           dictionary_sha256=args.dictionary_sha256, encoder_sha256=args.encoder_sha256,
                           heldout_subset=args.heldout_subset, positional_fixture=args.positional_fixture,
                           eval_profile=args.eval_profile, legacy_eval_profile=args.legacy_eval_profile,
                           shard_tokenizer_sha256=args.shard_tokenizer_sha256)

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
        "table_sha256": _table_sha256(args.table),
        **({"duplicate_rows_sha256": _sha256(args.duplicate_rows)} if args.table.is_dir() else {}),
        "heldout_sha256": _sha256(args.heldout) if args.heldout and args.heldout.is_file() else None,
        "heldout_sources_sha256": _sha256(args.sources) if args.sources and args.sources.is_file() else None,
        **({"ids_sha256": _sha256(args.ids)} if args.ids is not None else {}),
        **({"shards_sha256": mine["shard_catalog"]["catalog_sha256"], "shard_catalog": mine["shard_catalog"]}
           if args.shards is not None else {}),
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

    An id outside the vocabulary is named. At a vocabulary above p1536 the ids come from the caller's encoder (the
    tokenizer.json is refused before this), and they must reach the dictionary: at least one id above p1536 that is
    not an added token of the tokenizer.json. Where the forced rows (<EMAIL>, " <EMAIL>", ...) are added tokens
    (#1503's form) they do not count, because any tokenizer matches them; where they are vocab pieces (the final
    dictionary, #1510) a forced id counts like any other row.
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
        raise SystemExit(f"the model has {vocab_size:,} ids but the ids given reach none above p1536's {P1536_VOCAB:,} "
                         "other than added tokens, so they are not what the production encoder would give; "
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
        elif re.match(r"^--?(run|config|tokenizer|table|duplicate-rows|heldout|sources|ids|shards|out)$", a):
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
        if re.match(r"^--?(run|config|tokenizer|table|duplicate-rows|heldout|sources|ids|shards|out)$", a):
            skip = True
    return " ".join(cleaned)


def _sha256(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _table_sha256(table):
    """The table's sha256 as Team 5's identity() names it (table_file_sha256): an .npz file's own; for a plain byte table
    folder (#1528), the sha256 of its byte_table.sha256 text, rebuilt from the three files by Team 5's own function."""
    import hashlib

    table = Path(table)
    if not table.is_dir():
        return _sha256(table)
    if str(TEAM5 / "harness") not in sys.path:
        sys.path.insert(0, str(TEAM5 / "harness"))
    from week2.artifacts import PLAIN_TABLE_FILES, plain_table_listing

    rows = (table / PLAIN_TABLE_FILES[0]).stat().st_size  # one length byte per row
    return hashlib.sha256(plain_table_listing(table, rows).encode("ascii")).hexdigest()


if __name__ == "__main__":
    sys.exit(main())
