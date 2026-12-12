#!/usr/bin/env python3
"""Team 9, Lab 5 task 2: bits per byte per pack and lane on held-out text, by metric_v1 (#971).

One scoring path for both modes: Team 5's own week2 code (DocumentWindows + evaluate), the code that gave dry run 2's
val/bpb 2.0561. This script only feeds it text and adds the totals per pack and lane.

  --packs DIR              the held-out parts of the sample packs (<pack>/Heldout/part-*.parquet or
                           heldout/<pack>/part-*.parquet): one score per pack, then per lane
  --shards DIR             validation shards (shard-v1: <id>.json manifest, .bin, .idx.npy, .docs.parquet): the
                           shard's own tokens are scored, divided by docs.parquet n_raw_bytes; one score per pack
  --jsonl FILE --sources F heldout_v1 and its sources file: one score per slice; with --reference-metrics, each
                           slice is compared with a run's metrics.jsonl (task 2's reference check)

metric_v1: bits = summed -log2 p of the scored tokens; bytes = UTF-8 bytes of the text as stored, before the
tokenizer's normalizer; no context crosses documents; long documents use Team 5's token windows of block_size tokens
(bpb@tokwin). A pack is pooled bits / pooled bytes. A lane is pooled bits / pooled bytes over its packs (main), with the
unweighted mean of its pack scores beside it. Two rules for the start and the end of a document (--rule):
  production (default; TSAI, G9 3 Dec): ONE leading EOS as context, and the final EOS is a scored target with 0 bytes,
             as in the packed training stream (v5/eval/metric_v1.py defaults);
  lab        (#971 as first written; Team 5's trainer held-out log): BOS as context, the final EOS not scored.
The reference check (--reference-metrics) compares with a trainer's held-out log, so it uses the lab rule.

Checks built in (review of #1051): the reference comparison gives PASS/FAIL per row (ALL within ±0.001, the
three-group mean and each group within ±0.002, scored tokens and bytes equal); the text modes count the documents
whose stored text is not NFC (unicodedata.is_normalized), so the denominator rule is checked, not assumed;
--shards checks the lane of every shard against the pack table and scores only --split (default validation).

Examples (Git Bash, from a folder next to a lab checkout):

  # 1. plumbing test on CPU: random weights, 3 docs per pack. The numbers mean nothing.
  python val_bpb.py --packs heldout_v0 --repo ../lab5_check --model-config dryrun2/manifest.json \\
      --tokenizer ../lab5_check/teams/03-tokenizer/release/tokenizer.json --random-init --max-docs-per-pack 3 \\
      --max-batch-tokens 4096 --out out_test

  # 2. the real run: dry run 2's step 1,221 weights
  python val_bpb.py --packs heldout_v0 --repo ../lab5_check --model-config dryrun2/manifest.json \\
      --tokenizer ../lab5_check/teams/03-tokenizer/release/tokenizer.json \\
      --checkpoint <checkpoint.pt> --weights-sha256 8d1600b278a3d8e15c3d7af408a86e7c47acd987a899bf5eeee6b2c72192eb47 \\
      --device cuda --max-batch-tokens 4096 --out out_dryrun2

  # 3. reference check: heldout_v1 against TSAI's 2.0561 (add the same --checkpoint/--weights-sha256/--device)
  python val_bpb.py --jsonl ../lab5_check/teams/05-architecture/heldout_v1/data/heldout_v1.jsonl \\
      --sources ../lab5_check/teams/05-architecture/heldout_v1/data/heldout_v1_sources.jsonl \\
      --reference-metrics dryrun2/metrics.jsonl --reference-step 1221 --max-batch-tokens 4096 ... --out out_reference

  # 4. validation shards (Team 1's B4 format): same table as --packs, from the shards' tokens
  python val_bpb.py --shards b4-validation-test-pack-2 ... --out out_shards

  # 5. the final dictionary (#1510): a folder with its plain byte table, read by Team 5's Artifacts (#1528); both
  #    flags are required with a folder and refused with an .npz; --pos-dim must equal the model config's ke_max_pos
  python val_bpb.py --shards <shards> --byte-table <dictionary>/byte_table --duplicate-rows <dictionary>/docs/duplicate_rows.tsv \\
      --pos-dim <ke_max_pos> --tokenizer <dictionary tokenizer.json> --tokenizer-sha256 <its sha256> ... --out out_dictionary

Writes <out>/val_bpb.json (every number, with the hashes and settings) and <out>/val_bpb.md (the tables).
On CUDA it scores under bf16 autocast, as train_week2.py does; on CPU in float32.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import math
import os
import platform
import sys
import tempfile
import time
import unicodedata
from contextlib import nullcontext
from pathlib import Path

LN2 = math.log(2)
P1536_SHA256 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
BYTE_TABLE = "teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz"
PACK_TABLE = "teams/01-data-a/shards/pack_table.json"
P1536_EOS = 130822  # <|endoftext|>: ends every corpus-v1 document
P1536_VOCAB = 131072  # p1536's ids; the production vocabulary adds dictionary ids above them (Lab 6)
RULES = {"production": "one leading EOS, final EOS scored (0 bytes)", "lab": "BOS start, final EOS not scored"}
LIMIT_ALL, LIMIT_GROUP = 0.001, 0.002  # reference check: pooled and per group (agreed with Team 5, G5 00:26)
GROUPS = (("three-group mean", "val/three_group_bpb"), ("english", "val/groups/english_bpb"),
          ("code", "val/groups/code_bpb"), ("indic mean", "val/groups/indic_mean_bpb"))
HARNESS05 = "teams/05-architecture/harness"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def shown(path, repo: Path) -> str | None:
    """A path as the outputs record it: repo-relative inside the lab checkout, otherwise the file or folder name only
    (its sha256 is recorded beside it where it matters), so committed results hold no local folder names."""
    if path is None:
        return None
    p = Path(path)
    try:
        return p.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return p.name


def shown_command(args: list[str], repo: Path) -> str:
    """The command line with every path in it shown as above."""
    out = []
    for tok in args:
        is_path = ("/" in tok or os.sep in tok) and not tok.startswith("-")
        out.append(shown(tok, repo) if is_path and (Path(tok).exists() or Path(tok).is_absolute()) else tok)
    return " ".join(out)


def find_repo(given: Path | None) -> Path:
    candidates = [given] if given else [Path(__file__).resolve().parents[i] for i in range(1, 5)]
    for c in candidates:
        if c and (c / HARNESS05 / "week2" / "evaluation.py").is_file():
            return c.resolve()
    sys.exit("lab repo not found: pass --repo <path to your era-v5-lab checkout>")


class Team5:
    """Team 5's week2 modules, imported from the lab checkout."""

    def __init__(self, repo: Path):
        harness = str(repo / HARNESS05)
        if harness not in sys.path:
            sys.path.insert(0, harness)
        from week2.artifacts import Artifacts
        from week2.data import DocumentWindows
        from week2.evaluation import evaluate
        from week2.model import LanguageModel

        self.Artifacts, self.DocumentWindows, self.evaluate = Artifacts, DocumentWindows, evaluate
        self.LanguageModel = LanguageModel

    @staticmethod
    def model_hash(model) -> str:
        from train_week2 import model_hash  # Team 5's definition, the one summary.json's final_model_sha256 uses

        return model_hash(model)


def load_model_config(path: Path) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    return doc["config"]["model"] if "config" in doc else doc.get("model", doc)


def table_kwargs(a) -> dict:
    """--duplicate-rows and --pos-dim for Team 5's Artifacts (#1528), only those given: a .npz call stays the same call,
    and Artifacts itself checks the pairing (a plain byte table folder needs both, a .npz takes neither)."""
    given = {"duplicate_rows": getattr(a, "duplicate_rows", None), "pos_dim": getattr(a, "pos_dim", None)}
    return {key: value for key, value in given.items() if value is not None}


def load_artifacts(t5: Team5, a, m: dict):
    return t5.Artifacts(a.tokenizer, a.byte_table, expected_tokenizer_sha=a.tokenizer_sha256,
                        expected_vocab=m["vocab_size"], **table_kwargs(a))


def build_model(t5: Team5, m: dict, art, a):
    import torch

    head = m.get("head_mode", "dense")
    if isinstance(head, str) and head.isidentifier():
        try:
            importlib.import_module(f"week2.{head}")  # a head's own module registers it, as lm_eval_lab.py does
        except ModuleNotFoundError:
            pass
    torch.manual_seed(0)
    model = t5.LanguageModel(m, art.bytes, art.lengths)
    weights = {"random_init": bool(a.random_init)}
    if a.checkpoint:
        state = torch.load(a.checkpoint, map_location="cpu", weights_only=False, mmap=True)
        model.load_state_dict(state["model"], strict=True)
        del state
        got = t5.model_hash(model)
        weights.update(checkpoint=shown(a.checkpoint, a.repo), weights_sha256=got)
        if a.weights_sha256 and got != a.weights_sha256:
            sys.exit(f"{a.checkpoint}: weights hash {got[:16]} differs from --weights-sha256 {a.weights_sha256[:16]}; "
                     "not scored")
        weights["weights_sha256_checked"] = bool(a.weights_sha256)
    model.to(a.device)
    model.eval()
    return model, weights


def autocast_for(device: str):
    import torch

    if device.startswith("cuda"):
        return (lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)), "bf16 autocast (as train_week2.py)"
    return nullcontext, "float32"


class StartToken:
    """The artifacts with another start token: Team 5's DocumentWindows puts artifacts.bos_id before each document's
    first window; under the production rule that context is the EOS. Everything else is the artifacts' own."""

    def __init__(self, artifacts, start: int):
        self._artifacts, self.bos_id = artifacts, int(start)

    def __getattr__(self, name):
        if name == "_artifacts":  # not set yet (copy, pickle): no recursion
            raise AttributeError(name)
        return getattr(self._artifacts, name)


def text_windows(t5: Team5, art, path: Path, seq_len: int, sources: Path | None, rule: str, eos: int = P1536_EOS):
    """Team 5's DocumentWindows for text. production: EOS as the start token, and eos_id appends the final EOS as a
    scored target with byte length 0 (Team 5's packed-rows option, #890). lab: Team 5's held-out layout unchanged."""
    if rule == "lab":
        return t5.DocumentWindows(path, art, seq_len, sources_path=sources)
    tokenizer = getattr(art, "tokenizer", None)
    if tokenizer is not None and tokenizer.token_to_id("<|endoftext|>") != eos:
        sys.exit(f"the loaded tokenizer's <|endoftext|> is not {eos}: the production rule needs this tokenizer's EOS id")
    if "eos_id" not in inspect.signature(t5.DocumentWindows.__init__).parameters:
        sys.exit("this Team 5 DocumentWindows has no eos_id option: use --rule lab, or a lab checkout with #890")
    return t5.DocumentWindows(path, StartToken(art, eos), seq_len, sources_path=sources, eos_id=eos)


def ids_above_p1536(ds) -> int:
    """Scored ids above p1536's 131,072: the production dictionary's (Lab 6). Shown in the outputs as the evidence that
    dictionary ids were scored at all."""
    return sum(t >= P1536_VOCAB for _, target, _ in ds.windows for t in target)


def score_jsonl(t5: Team5, model, art, path: Path, seq_len: int, device: str, amp, sources: Path | None = None,
                rule: str = "production", *, max_batch_tokens: int):
    if max_batch_tokens is None or max_batch_tokens < 1:
        raise ValueError("max_batch_tokens is required and must be at least 1; there is no default")
    if len(art.lengths) > P1536_VOCAB:
        # Both text modes encode with the tokenizer.json. Above p1536 that file does not give the production encoder's
        # ids: it splits a forced placeholder into p1536 pieces, and where a placeholder string is a learned vocab piece
        # it gives the learned id instead of the forced row. "Some id above p1536" is not evidence of production ids
        # (p1536's file sets ignore_merges, so a whole pre-token comes out), so the ids are refused outright.
        # Rule of verify_bpb_scorer.py, #1563; this is its follow-up for the text modes.
        sys.exit(f"{path.name}: the vocabulary has {len(art.lengths):,} ids, above p1536's {P1536_VOCAB:,}. This mode "
                 "encodes text with the tokenizer.json, which does not give the production encoder's ids, so scoring "
                 "would use a segmentation the model was not trained on. Score production-encoded shards with "
                 "--shards")
    ds = text_windows(t5, art, path, seq_len, sources, rule)
    above = ids_above_p1536(ds)
    t0 = time.perf_counter()
    result = t5.evaluate(model, ds, 1, device, amp, max_batch_tokens=max_batch_tokens)
    return result, time.perf_counter() - t0, ds.document_count, above


def find_parts(folder: Path) -> dict[str, list[Path]]:
    parts: dict[str, list[Path]] = {}
    for p in sorted(folder.rglob("*.parquet")):
        if "__MACOSX" in p.parts or p.name.startswith("._"):
            continue
        parent, grand = p.parent.name, p.parent.parent.name
        pack = grand if parent.lower() == "heldout" else parent if grand.lower() == "heldout" else None
        if pack:
            parts.setdefault(pack, []).append(p)
    return parts


def read_docs(paths: list[Path], limit: int | None) -> list[dict]:
    import pyarrow.parquet as pq

    docs = []
    for p in paths:
        t = pq.read_table(p, columns=["doc_id", "text"]).to_pydict()
        for doc_id, text in zip(t["doc_id"], t["text"]):
            docs.append({"id": str(doc_id), "text": text})
            if limit and len(docs) >= limit:
                return docs
    return docs


def non_nfc(texts) -> tuple[int, int]:
    """Docs whose stored text is not NFC, and their UTF-8 bytes. metric_v1 divides by the bytes as stored, which
    the lab's NFC-only cleaning rule should make NFC already; this checks it instead of assuming it."""
    docs = size = 0
    for text in texts:
        if not unicodedata.is_normalized("NFC", text):
            docs += 1
            size += len(text.encode("utf-8"))
    return docs, size


SHARD_MAGIC, SHARD_VERSION, SHARD_HEADER = 20261025, 2, 1024


def find_shards(folder: Path, split: str | None = "validation", manifest_list=None, allow_flat: bool = False):
    """(shards, catalog): the manifests of one split, grouped by pack_id, chosen by shard_contract.discover (a synced
    store's done markers, or a pinned manifest list; a flat folder only with allow_flat), and the catalog that names
    how they were chosen and its digest (V6-PA-002)."""
    import shard_contract
    cat = shard_contract.discover(folder, split, manifest_list, allow_flat)
    shards: dict[str, list[Path]] = {}
    for p, j in cat.items:
        shards.setdefault(j["pack_id"], []).append(p)
    return shards, cat


class ShardWindows:
    """The shard's own tokens in Team 5's DocumentWindows layout, so Team 5's evaluate() scores them unchanged.

    Per doc: the tokens between its index offsets. production rule: all of them, the final EOS a scored target with
    byte length 0, and the EOS as the start token; lab rule: without the final EOS, BOS as the start token. Later
    windows take the previous token as context (DocumentWindows' rule). Bytes: n_raw_bytes (metric_v1's
    denominator, the text as stored); the byte table must give n_bytes (the normalized text the tokens decode to).
    """

    def __init__(self, manifests: list[Path], artifacts, seq_len: int, limit: int | None = None,
                 rule: str = "production", profile=None):
        import numpy as np
        import pyarrow.parquet as pq
        import shard_contract
        profile = profile or shard_contract.Profile(artifacts.tokenizer_sha, eos_id=getattr(artifacts, "eos_id", None), vocab=len(artifacts.lengths),
                                                    fixture=True)   # a direct caller that builds no profile is a fixture, and says so

        self.windows, self.window_slices = [], []
        self.raw_bytes = self.encoded_bytes = self.tokens = self.document_count = 0
        self.pad_id, self.seq_len = artifacts.pad_id, seq_len
        self.shards = []
        for mpath in manifests:
            if limit and self.document_count >= limit:
                break
            j = json.loads(mpath.read_text(encoding="utf-8"))
            root = mpath.parent
            for key in ("payload", "index", "sample_metadata"):
                if sha256_file(root / j[f"{key}_uri"]) != j[f"{key}_sha256"]:
                    raise ValueError(f"{mpath.name}: {key} file sha256 differs from its manifest")
            raw = (root / j["payload_uri"]).read_bytes()
            head = np.frombuffer(raw[:SHARD_HEADER], dtype="<i4")
            shard_contract.check_binding(mpath.name, j, head, profile)
            toks = np.frombuffer(raw[SHARD_HEADER:], dtype="<u4")
            idx = np.load(root / j["index_uri"], allow_pickle=False)
            docs = pq.read_table(root / j["sample_metadata_uri"],
                                 columns=["doc_id", "n_tokens", "n_bytes", "n_raw_bytes"]).to_pydict()
            shard_contract.check_structure(mpath.name, j, len(raw), idx, docs, vocab=profile.vocab, tokens=toks)   # before any window
            if len(toks) != j["token_count"] or len(idx) != j["doc_count"] + 1 or len(docs["doc_id"]) != j["doc_count"]:
                raise ValueError(f"{mpath.name}: token, index or doc counts differ from the manifest")
            eos = j["eos_token_id"]
            used = 0
            for i in range(j["doc_count"]):
                if limit and self.document_count >= limit:
                    break
                doc = toks[idx[i]:idx[i + 1]]
                if len(doc) != docs["n_tokens"][i] or len(doc) < 2 or int(doc[-1]) != eos:
                    raise ValueError(f"{mpath.name}: doc {docs['doc_id'][i]} does not end with EOS {eos}")
                top = int(doc.max())
                if top >= len(artifacts.lengths):  # before any byte lookup, so the id is named
                    raise ValueError(f"{mpath.name}: doc {docs['doc_id'][i]}: token id {top} is not below the table's "
                                     f"{len(artifacts.lengths):,} rows")
                text_ids = [int(t) for t in doc[:-1]]
                ids = text_ids + [int(eos)] if rule == "production" else text_ids  # lab: the EOS is not scored
                size = sum(int(artifacts.lengths[t]) for t in text_ids)
                if size != docs["n_bytes"][i]:
                    raise ValueError(f"{mpath.name}: doc {docs['doc_id'][i]}: tokens are {size} bytes, n_bytes says "
                                     f"{docs['n_bytes'][i]}")
                first = int(eos) if rule == "production" else artifacts.bos_id
                for start in range(0, len(ids), seq_len):
                    target = ids[start:start + seq_len]
                    previous = first if start == 0 else ids[start - 1]
                    lengths = [int(artifacts.lengths[t]) for t in target]
                    if rule == "production" and start + len(target) == len(ids):
                        lengths[-1] = 0  # the final EOS is scored and stands for no text
                    self.windows.append(([previous] + target[:-1], target, lengths))
                    self.window_slices.append(None)
                self.raw_bytes += int(docs["n_raw_bytes"][i])
                self.encoded_bytes += size
                self.tokens += len(ids)
                self.document_count += 1
                used += 1
            self.shards.append({"manifest": mpath.name, "manifest_sha256": sha256_file(mpath), "docs_used": used,
                                "doc_count": j["doc_count"], "lane": j.get("capability_lane"),
                                "cleaning_pipeline_sha256": j.get("cleaning_pipeline_sha256")})
        if not self.windows or not self.raw_bytes:
            raise ValueError("Empty/zero-byte shard set")


def row_from(result: dict, docs: int, seconds: float) -> dict:
    nats = result["val/nll_nats"]
    return {
        "docs": docs,
        "utf8_bytes": result["val/utf8_bytes"],
        "normalized_bytes": result.get("val/encoded_utf8_bytes", result["val/utf8_bytes"]),
        "scored_tokens": result["val/scored_tokens"],
        "nll_nats": nats,
        "bits": nats / LN2,
        "bpb": result["val/bpb"],
        "seconds": round(seconds, 2),
    }


def pooled(rows: list[dict]) -> dict:
    nats = math.fsum(r["nll_nats"] for r in rows)
    size = sum(r["utf8_bytes"] for r in rows)
    return {
        "packs": len(rows),
        "docs": sum(r["docs"] for r in rows),
        "utf8_bytes": size,
        "scored_tokens": sum(r["scored_tokens"] for r in rows),
        "nll_nats": nats,
        "bits": nats / LN2,
        "bpb_pooled": nats / LN2 / size,
        "bpb_pack_mean": math.fsum(r["bpb"] for r in rows) / len(rows),
        "ids_above_p1536": sum(r.get("ids_above_p1536", 0) for r in rows),
        **({"non_nfc_docs": sum(r["non_nfc_docs"] for r in rows), "non_nfc_bytes": sum(r["non_nfc_bytes"] for r in rows)}
           if all("non_nfc_docs" in r for r in rows) else {}),
    }


def run_packs(t5, model, art, a, seq_len, amp) -> dict:
    parts = find_parts(a.packs)
    if not parts:
        sys.exit(f"no held-out parquet parts under {a.packs}")
    lane_of = lane_table(a)
    unknown = sorted(set(parts) - set(lane_of))
    if unknown:
        sys.exit(f"packs not in {a.pack_table}: {', '.join(unknown)}")

    packs = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, pack in enumerate(sorted(parts), 1):
            docs = read_docs(parts[pack], a.max_docs_per_pack)
            path = Path(tmp) / f"{pack}.jsonl"
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                for d in docs:
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")
            result, seconds, n, above = score_jsonl(t5, model, art, path, seq_len, a.device, amp, rule=a.rule,
                                             max_batch_tokens=a.max_batch_tokens)
            bad_docs, bad_bytes = non_nfc(d["text"] for d in docs)
            row = {"pack": pack, "lane": lane_of[pack], **row_from(result, n, seconds), "ids_above_p1536": above,
                   "non_nfc_docs": bad_docs, "non_nfc_bytes": bad_bytes,
                   "files": [{"path": p.relative_to(a.packs).as_posix(), "sha256": sha256_file(p)} for p in parts[pack]]}
            packs.append(row)
            print(f"[{i:2d}/{len(parts)}] {pack:24s} {row['docs']:5d} docs {row['scored_tokens']:9,d} tokens "
                  f"{row['utf8_bytes']:11,d} bytes  bpb {row['bpb']:.4f}  non-NFC {bad_docs}  ({seconds:.1f} s)",
                  flush=True)

    lanes = {}
    for lane in sorted({r["lane"] for r in packs}):
        lanes[lane] = pooled([r for r in packs if r["lane"] == lane])
    return {"packs": packs, "lanes": lanes, "all": pooled(packs)}


def lane_table(a) -> dict:
    table = json.loads(a.pack_table.read_text(encoding="utf-8"))
    rows_t = table if isinstance(table, list) else table.get("packs", table)
    if isinstance(rows_t, dict):
        rows_t = [dict(pack_id=k, **v) for k, v in rows_t.items()]
    return {r["pack_id"]: r["lane"] for r in rows_t}


def check_lanes(pack: str, manifests: list[Path], expected: str | None) -> str:
    """Every shard of a pack must carry a capability_lane, and it must be the pack table's lane (or, for a pack outside
    the table, the same lane on every shard). A shard without one stops the run, named."""
    lanes = {m.name: json.loads(m.read_text(encoding="utf-8")).get("capability_lane") for m in manifests}
    missing = sorted(name for name, lane in lanes.items() if not lane)
    if missing:
        sys.exit(f"{pack}: no capability_lane in {', '.join(missing)}")
    if expected is not None:
        bad = sorted(name for name, lane in lanes.items() if lane != expected)
        if bad:
            sys.exit(f"{pack}: lane differs from the pack table's {expected!r} in {', '.join(bad)}")
        return expected
    known = set(lanes.values())
    if len(known) != 1:
        sys.exit(f"{pack}: not in the pack table, and its shards give lanes {sorted(known)}")
    return known.pop()


def run_shards(t5, model, art, a, seq_len, amp) -> dict:
    import shard_contract
    try:
        shards, catalog = find_shards(a.shards, a.split, a.manifest_list, a.allow_flat_shards)
    except shard_contract.ShardContractError as e:
        sys.exit(f"shard set refused: {e}")
    if not shards:
        sys.exit(f"no {a.split} shard manifests under {a.shards}")
    try:
        profile, profile_source = shard_contract.resolve_profile(art, a.dictionary_sha256, a.encoder_sha256, eval_profile=a.eval_profile, checkpoint=a.checkpoint,
                                                                 fixture=a.allow_flat_shards, legacy=a.legacy_eval_profile,
                                                                 shard_tokenizer_sha=a.shard_tokenizer_sha256)
    except shard_contract.ShardContractError as e:
        sys.exit(f"shard set refused: {e}")
    a.shard_catalog = {**catalog.identity(), "profile": profile.identity(), "profile_source": profile_source}
    lane_of = lane_table(a)
    packs = []
    for i, pack in enumerate(sorted(shards), 1):
        lane = check_lanes(pack, shards[pack], lane_of.get(pack))
        ds = ShardWindows(shards[pack], art, seq_len, a.max_docs_per_pack, rule=a.rule, profile=profile)
        t0 = time.perf_counter()
        result = t5.evaluate(model, ds, 1, a.device, amp, max_batch_tokens=a.max_batch_tokens)
        seconds = time.perf_counter() - t0
        row = {"pack": pack, "lane": lane, **row_from(result, ds.document_count, seconds),
               "ids_above_p1536": ids_above_p1536(ds), "lane_checked_shards": len(shards[pack]), "shards": ds.shards}
        packs.append(row)
        print(f"[{i:2d}/{len(shards)}] {pack:24s} {row['docs']:5d} docs {row['scored_tokens']:9,d} tokens "
              f"{row['utf8_bytes']:11,d} bytes  bpb {row['bpb']:.4f}  ({seconds:.1f} s)", flush=True)
    lanes = {lane: pooled([r for r in packs if r["lane"] == lane]) for lane in sorted({r["lane"] for r in packs})}
    return {"packs": packs, "lanes": lanes, "all": pooled(packs)}


def run_reference(t5, model, art, a, seq_len, amp) -> dict:
    result, seconds, n, above = score_jsonl(t5, model, art, a.jsonl, seq_len, a.device, amp, sources=a.sources, rule=a.rule,
                                     max_batch_tokens=a.max_batch_tokens)
    slices = {}
    for key, value in result.items():
        if key.startswith("val/slices/"):
            _, _, name, field = key.split("/", 3)
            slices.setdefault(name, {})[field] = value
    slice_of = {}
    for line in a.sources.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            slice_of[str(r["id"])] = r["slice"]
    texts: dict[str, list[str]] = {}
    for line in a.jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            texts.setdefault(slice_of.get(str(r["id"]), "?"), []).append(r["text"])
    nfc = {name: dict(zip(("non_nfc_docs", "non_nfc_bytes"), non_nfc(t)), docs=len(t)) for name, t in texts.items()}
    nfc_all = {k: sum(v[k] for v in nfc.values()) for k in ("docs", "non_nfc_docs", "non_nfc_bytes")}
    out = {"all": {**row_from(result, n, seconds), "ids_above_p1536": above,
                   **{k: nfc_all[k] for k in ("non_nfc_docs", "non_nfc_bytes")}},
           "slices": slices, "nfc_by_slice": nfc,
           "groups": {k: v for k, v in result.items() if k.startswith("val/groups/") or k == "val/three_group_bpb"}}
    if a.reference_metrics:
        ref = None
        for line in a.reference_metrics.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("step") == a.reference_step and "val/bpb" in r:
                    ref = r
        if ref is None:
            sys.exit(f"{a.reference_metrics}: no held-out row at step {a.reference_step}")
        cmp = [{"row": "ALL (pooled)", "kind": "all", "limit": a.limit_all, "bpb": result["val/bpb"],
                "ref_bpb": ref["val/bpb"], "tokens": result["val/scored_tokens"], "ref_tokens": ref["val/scored_tokens"],
                "bytes": result["val/utf8_bytes"], "ref_bytes": ref["val/utf8_bytes"]}]
        for label, key in GROUPS:
            cmp.append({"row": label, "kind": "group", "limit": a.limit_group, "bpb": result.get(key),
                        "ref_bpb": ref.get(key)})
        for name, s in sorted(slices.items()):
            p = f"val/slices/{name}/"
            cmp.append({"row": f"slice: {name}", "kind": "slice", "limit": None, "bpb": s["bpb"], "ref_bpb": ref.get(p + "bpb"),
                        "tokens": s["scored_tokens"], "ref_tokens": ref.get(p + "scored_tokens"),
                        "bytes": s["utf8_bytes"], "ref_bytes": ref.get(p + "utf8_bytes")})
        judged = not a.random_init
        for c in cmp:
            c["bpb_diff"] = None if c["ref_bpb"] is None or c["bpb"] is None else c["bpb"] - c["ref_bpb"]
            c["bpb_pass"] = (None if not judged or c["limit"] is None
                             else c["bpb_diff"] is not None and abs(c["bpb_diff"]) <= c["limit"])
            c["counts_pass"] = (None if "tokens" not in c
                                else (c["tokens"], c["bytes"]) == (c["ref_tokens"], c["ref_bytes"]))
        counts_ok = all(c["counts_pass"] for c in cmp if c["counts_pass"] is not None)
        bpb_ok = all(c["bpb_pass"] for c in cmp if c["bpb_pass"] is not None)
        slice_diffs = [abs(c["bpb_diff"]) for c in cmp if c["kind"] == "slice" and c["bpb_diff"] is not None]
        if judged:
            verdict = "PASS" if counts_ok and bpb_ok else "FAIL"
        else:
            verdict = ("COUNTS PASS" if counts_ok else "COUNTS FAIL") + " (random weights: bits per byte not judged)"
        out["reference"] = {"metrics": shown(a.reference_metrics, a.repo),
                            "metrics_sha256": sha256_file(a.reference_metrics),
                            "step": a.reference_step, "limits": {"all": a.limit_all, "group": a.limit_group},
                            "compare": cmp, "max_slice_bpb_diff": max(slice_diffs) if slice_diffs else None,
                            "verdict": verdict}
        print(f"reference check against {a.reference_metrics} step {a.reference_step}: {verdict}", flush=True)
    return out


def num(x) -> str:
    return "" if x is None else f"{x:,}"


def markdown(doc: dict) -> str:
    h = doc["header"]
    lines = [f"# val_bpb: {doc['mode']}", ""]
    if h["weights"]["random_init"]:
        lines += ["**RANDOM WEIGHTS: a plumbing test. These numbers mean nothing.**", ""]
    lines += [f"- tokenizer sha256 `{h['tokenizer_sha256']}`, byte table sha256 `{h['byte_table_sha256']}`",
              *([f"- plain byte table (its byte_table.sha256 text is hashed above), {h['pos_dim']} bytes per row; "
                 f"duplicate rows `{h['duplicate_rows']}` sha256 `{h['duplicate_rows_sha256']}`"]
                if h.get("byte_table_format") == "plain" else []),
              f"- model config `{h['model_config']}` (sha256 `{h['model_config_sha256'][:16]}…`), "
              f"weights: `{h['weights'].get('weights_sha256', 'random init')}`",
              f"- rule: {h.get('rule', 'lab')} ({h.get('metric', '')})",
              *([f"- vocabulary {h['vocab_size']:,} ids; scored ids above p1536's {P1536_VOCAB:,}: "
                 f"{h['ids_above_p1536']:,} of {doc['result']['all']['scored_tokens']:,}"] if "vocab_size" in h else []),
              f"- device {h['device']}, {h['precision']}, segmentation `{h['segmentation']}`, "
              f"max docs per pack: {h['max_docs_per_pack'] or 'all'}, "
              f"batch of at most {h['max_batch_tokens']} tokens",
              *([f"- bytes: docs.parquet n_raw_bytes (the text as stored); tokens: the shards' own; "
                 f"lane checked on every shard; NFC: not checked here (shards hold tokens, not text)"]
                if doc["mode"] == "shards" else []),
              *([f"- text not in NFC: {doc['result']['all']['non_nfc_docs']:,} of {doc['result']['all']['docs']:,} docs "
                 f"({doc['result']['all']['non_nfc_bytes']:,} bytes)"] if "non_nfc_docs" in doc["result"]["all"] else []),
              f"- wall time {h['seconds']:.1f} s, {h['tokens_per_second']:,.0f} scored tokens/s", ""]
    if doc["mode"] in ("packs", "shards"):
        nfc = "non_nfc_docs" in doc["result"]["all"]
        extra, extra_rule = (" non-NFC docs |", "---:|") if nfc else ("", "")
        lines += [f"| pack | lane | docs | UTF-8 bytes | scored tokens | bits | bpb |{extra}",
                  f"|---|---|---:|---:|---:|---:|---:|{extra_rule}"]
        for r in doc["result"]["packs"]:
            lines.append(f"| {r['pack']} | {r['lane']} | {r['docs']:,} | {r['utf8_bytes']:,} | {r['scored_tokens']:,} "
                         f"| {r['bits']:,.1f} | {r['bpb']:.4f} |" + (f" {r['non_nfc_docs']:,} |" if nfc else ""))
        lines += ["", f"| lane | packs | docs | UTF-8 bytes | scored tokens | bits | bpb pooled (main) | pack mean |{extra}",
                  f"|---|---:|---:|---:|---:|---:|---:|---:|{extra_rule}"]
        lanes = dict(doc["result"]["lanes"], ALL=doc["result"]["all"])
        for name, r in lanes.items():
            lines.append(f"| {name} | {r['packs']} | {r['docs']:,} | {r['utf8_bytes']:,} | {r['scored_tokens']:,} "
                         f"| {r['bits']:,.1f} | {r['bpb_pooled']:.4f} | {r['bpb_pack_mean']:.4f} |"
                         + (f" {r['non_nfc_docs']:,} |" if nfc else ""))
    else:
        ref = doc["result"].get("reference")
        if ref:
            def mark(v):
                return "" if v is None else ("PASS" if v else "**FAIL**")

            def f6(v, spec=".6f"):
                return "" if v is None else format(v, spec)

            lines += [f"Compared with `{ref['metrics']}` (sha256 `{ref['metrics_sha256'][:16]}…`) at step {ref['step']}. "
                      f"Limits: ALL ±{ref['limits']['all']}, each group ±{ref['limits']['group']}; "
                      "scored tokens and bytes must be equal.", "",
                      "| row | bpb | reference | difference | limit | bpb result | tokens | ref tokens | bytes "
                      "| ref bytes | counts |",
                      "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|"]
            for c in ref["compare"]:
                limit = "" if c["limit"] is None else f"±{c['limit']}"
                lines.append(f"| {c['row']} | {f6(c['bpb'])} | {f6(c['ref_bpb'])} | {f6(c['bpb_diff'], '+.6f')} "
                             f"| {limit} | {mark(c['bpb_pass'])} | {num(c.get('tokens'))} | {num(c.get('ref_tokens'))} "
                             f"| {num(c.get('bytes'))} | {num(c.get('ref_bytes'))} | {mark(c['counts_pass'])} |")
            largest = ref["max_slice_bpb_diff"]
            lines += ["", f"Largest slice difference: {f6(largest)}. **Verdict: {ref['verdict']}**"]
        else:
            lines += ["| slice | bpb | scored tokens | UTF-8 bytes |", "|---|---:|---:|---:|"]
            for name, s in sorted(doc["result"]["slices"].items()):
                lines.append(f"| {name} | {s['bpb']:.4f} | {s['scored_tokens']:,} | {s['utf8_bytes']:,} |")
            a = doc["result"]["all"]
            lines.append(f"| ALL | {a['bpb']:.4f} | {a['scored_tokens']:,} | {a['utf8_bytes']:,} |")
    return "\n".join(lines) + "\n"


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--packs", type=Path, help="folder with the held-out parquet parts of the sample packs")
    mode.add_argument("--shards", type=Path, help="folder with validation shards (shard-v1 manifests and files)")
    mode.add_argument("--jsonl", type=Path, help="heldout_v1.jsonl (reference mode; needs --sources)")
    ap.add_argument("--sources", type=Path, help="heldout_v1_sources.jsonl (reference mode)")
    ap.add_argument("--reference-metrics", type=Path, help="a run's metrics.jsonl to compare with (reference mode)")
    ap.add_argument("--reference-step", type=int, help="the step of the trainer's held-out row to compare with (needed with "
                    "--reference-metrics; no default)")
    ap.add_argument("--rule", choices=sorted(RULES), help="document start and end: production (default; one leading EOS, "
                    "final EOS scored) or lab (BOS start, final EOS not scored; the default with --reference-metrics)")
    ap.add_argument("--limit-all", type=float, default=LIMIT_ALL, help="reference check: |bpb difference| for ALL")
    ap.add_argument("--limit-group", type=float, default=LIMIT_GROUP, help="reference check: per group")
    ap.add_argument("--manifest-list", type=Path, help="--shards: a JSON list of {path, sha256}; exactly these manifests are "
                    "scored (a synced store with done/ is read through its done markers instead)")
    ap.add_argument("--allow-flat-shards", action="store_true", help="--shards: accept a flat folder of manifests (test packs); "
                    "the result records selection=flat")
    ap.add_argument("--eval-profile", type=Path, help="--shards: the eval profile pinned for this checkpoint (shard_contract.py make-profile); native or base mode, the valid vocabulary, "
                    "the EOS id and the pins come from it and are compared with the loaded artifacts")
    ap.add_argument("--legacy-eval-profile", action="store_true", help="--shards: a historical checkpoint with no eval profile: score without the checkpoint link (recorded as legacy-unbound)")
    ap.add_argument("--dictionary-sha256", help="--shards: the run's dictionary sha256 (required when the shards carry one)")
    ap.add_argument("--encoder-sha256", help="--shards: the run's encoder binary sha256")
    ap.add_argument("--shard-tokenizer-sha256", help="--shards, dictionary shards only: the tokenizer_sha256 their manifests record, "
                    "when it is not --tokenizer's. Team 1's writer records the dictionary's tokenizer_p1536.json there, and "
                    "--tokenizer is the dictionary's tokenizer.json, so real indic3 shards need it; no default. With --eval-profile "
                    "the profile's shard_tokenizer_sha256 is used: leave it out or give the same value")
    ap.add_argument("--split", default="validation", help="--shards: the manifests' split to score (default validation)")
    ap.add_argument("--repo", type=Path, help="your era-v5-lab checkout (Team 5's harness, byte table, pack table)")
    ap.add_argument("--model-config", type=Path, required=True, help="the run's manifest.json (its config.model)")
    ap.add_argument("--tokenizer", type=Path, required=True, help="frozen p1536 tokenizer.json")
    ap.add_argument("--tokenizer-sha256", default=P1536_SHA256)
    ap.add_argument("--byte-table", type=Path, help=f"Team 4's raw table (.npz), or a folder with a dictionary's plain "
                    f"byte table (the final dictionary, #1510; read by Team 5's Artifacts, #1528) with --duplicate-rows and "
                    f"--pos-dim; default: <repo>/{BYTE_TABLE}")
    ap.add_argument("--duplicate-rows", type=Path, help="with a plain byte table folder: its duplicate_rows.tsv (#1510's "
                    "docs/duplicate_rows.tsv); no default")
    ap.add_argument("--pos-dim", type=int, help="with a plain byte table folder: the head's bytes per row, the model "
                    "config's ke_max_pos; no default")
    ap.add_argument("--pack-table", type=Path, help=f"default: <repo>/{PACK_TABLE}")
    w = ap.add_mutually_exclusive_group(required=True)
    w.add_argument("--checkpoint", type=Path, help="train_week2.py checkpoint.pt (state['model'] is loaded strictly)")
    w.add_argument("--random-init", action="store_true", help="random weights: a plumbing test only")
    ap.add_argument("--weights-sha256", help="expected weights hash (summary.json final_model_sha256)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-docs-per-pack", type=int, help="test only: score the first N docs of each pack")
    ap.add_argument("--max-batch-tokens", type=int, required=True,
                    help="tokens per scoring batch (no default: a stage value, TSAI's rule of 6 Dec). It must hold one "
                    "full window, the model config's block_size: Team 5's evaluate() stops on a wider window. Team 5 "
                    "scores the exact head 512 tokens at a time; at the 1,287,967-id production vocabulary (indic3) "
                    "that is about 8 GB more (CPU, float32: 9.9 GiB peak at 512, 2.7 GiB at 64), so on a small device "
                    "use the smallest value that holds a window. The bits do not change")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.jsonl and not a.sources:
        ap.error("--jsonl needs --sources")
    if a.reference_metrics and a.reference_step is None:
        ap.error("--reference-metrics needs --reference-step: the step of the trainer's held-out row (no default)")
    if a.max_batch_tokens < 1:
        ap.error("--max-batch-tokens must be at least 1; there is no default")
    if a.rule is None:
        a.rule = "lab" if a.reference_metrics else "production"
    if a.reference_metrics and a.rule != "lab":
        ap.error("--reference-metrics compares with a trainer's held-out log, which uses the lab rule: drop --rule or use --rule lab")
    a.repo = find_repo(a.repo)
    a.byte_table = a.byte_table or a.repo / BYTE_TABLE
    a.pack_table = a.pack_table or a.repo / PACK_TABLE
    return a


def main(argv=None) -> int:
    a = parse(argv)
    import torch

    t5 = Team5(a.repo)
    m = load_model_config(a.model_config)
    vocab = m.get("vocab_size")
    if m.get("head_mode") == "kas_v2" and vocab != P1536_VOCAB and not m.get("kas_prior"):
        # Team 5's KAS model reads p1536's 131,072-id counts unless the config names others; it would stop deep inside
        # with "Unigram counts vocabulary mismatch".
        sys.exit(f"{a.model_config.name}: a kas_v2 model of {vocab:,} ids needs the run's unigram counts for that "
                 "vocabulary: set model.kas_prior (path, sha256, tokenizer_sha256)")
    art = load_artifacts(t5, a, m)
    if len(art.lengths) != vocab:
        sys.exit(f"the byte table has {len(art.lengths):,} rows, the model config's vocab_size is {vocab}")
    plain = Path(a.byte_table).is_dir()  # a plain byte table folder (#1528), not Team 4's .npz
    if plain and art.pos_dim != m.get("ke_max_pos"):
        sys.exit(f"--pos-dim {art.pos_dim} differs from the model config's ke_max_pos {m.get('ke_max_pos')}")
    model, weights = build_model(t5, m, art, a)
    amp, precision = autocast_for(a.device)
    seq_len = int(m["block_size"])
    print(f"stage values: {seq_len}-token windows (the model config's block_size), at most {a.max_batch_tokens:,} tokens per "
          "scoring batch", flush=True)
    t0 = time.perf_counter()
    run = run_packs if a.packs else run_shards if a.shards else run_reference
    result = run(t5, model, art, a, seq_len, amp)
    seconds = time.perf_counter() - t0
    tokens = result["all"]["scored_tokens"]
    doc = {
        "mode": "packs" if a.packs else "shards" if a.shards else "reference",
        "header": {
            "command": shown_command(sys.argv if argv is None else ["val_bpb.py", *argv], a.repo),
            "metric": f"metric_v1 (#971): summed -log2 p / UTF-8 bytes as stored, no cross-doc context; {a.rule} rule: "
                      f"{RULES[a.rule]}",
            "rule": a.rule,
            "segmentation": f"bpb@tokwin ({seq_len}-token windows)",
            "tokenizer": shown(a.tokenizer, a.repo), "tokenizer_sha256": art.tokenizer_sha,
            "byte_table": shown(a.byte_table, a.repo),
            # .npz: the file's sha256; plain folder: Team 5's table_file_sha256, the sha256 of its byte_table.sha256 text
            "byte_table_sha256": art.table_file_sha if plain else sha256_file(a.byte_table),
            **({"byte_table_format": "plain", "duplicate_rows": shown(a.duplicate_rows, a.repo),
                "duplicate_rows_sha256": art.duplicate_rows_sha, "pos_dim": art.pos_dim} if plain else {}),
            "model_config": shown(a.model_config, a.repo), "model_config_sha256": sha256_file(a.model_config),
            "pack_table_sha256": sha256_file(a.pack_table) if (a.packs or a.shards) else None,
            **({"shard_catalog": a.shard_catalog} if a.shards else {}),
            "input": shown(a.packs or a.shards or a.jsonl, a.repo), "sources": shown(a.sources, a.repo),
            "weights": weights, "device": a.device, "precision": precision,
            "max_docs_per_pack": a.max_docs_per_pack, "max_batch_tokens": a.max_batch_tokens,
            "vocab_size": len(art.lengths), "ids_above_p1536": result["all"].get("ids_above_p1536"),
            "torch": torch.__version__, "python": platform.python_version(), "platform": platform.platform(),
            "seconds": seconds, "tokens_per_second": tokens / seconds if seconds else 0.0,
        },
        "result": result,
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "val_bpb.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    md = markdown(doc)
    (a.out / "val_bpb.md").write_text(md, encoding="utf-8")
    print()
    print(md)
    print(f"wrote {a.out / 'val_bpb.json'} and {a.out / 'val_bpb.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
