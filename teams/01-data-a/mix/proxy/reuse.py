"""Is a finished D6 run on the Modal Volume the run that was asked for? Pure functions, no Modal, no torch: `modal_app.py` calls them
before it launches anything, and the tests call them on real and synthetic manifests.

A run under `/runs/<arm>/s<seed>` used to count as finished when its `run_manifest.json` and eval summaries were there, whatever
code, settings, mix or shards had produced it. Now it is reused only when `reuse_differences(...)` returns nothing: every part of the
identity below, recorded in the old manifest (and the eval summaries), equals what the new request would record.

Identity (flat keys; the first part of each key is the category):

    code.<file>             sha256 of the files that decide the training and eval results: CODE_FILES (proxy/*.py: train_proxy, model, mixture,
                            eval_proxy, common) and OTHER_TEAM_CODE (Team 5's optimizer, Team 6's shard reader and tokenizer helpers) under
                            their `teams/...` paths. modal_app.py and analyze.py only orchestrate and analyse: recorded in every manifest
                            (`code_files_sha256`), not required to match. reuse.py itself is not either: it only decides, it changes no result.
    config.*                every train_proxy setting that can change the result (seed, token budget and the steps it gives, seq_len, rows,
                            micro_rows, device, autocast, head_chunk, model size, tokenizer), the optimizer config, the gradient clip, torch version
    mix.*                   sha256 of the mix yaml, the resolved lane weights, exclude_packs, sha256 of the Indic split csv (or none)
    doc_weights.sha256      sha256 of the per-document weight file, or none
    shards.*                the train shards in use: per-shard sha256 of the shard-v1 manifest (it holds the payload's own hash), their count,
                            and one hash for the set
    eval.*                  H1: sha256 of heldout_v1.jsonl and the window length; H2: the validation shard set (count, and one hash of the
                            manifests); and the eval summary's checkpoint hash against the manifest's model hash

`MISSING` (a key the old manifest does not record) is a difference, except for the keys in NONE_IF_ABSENT: they were first recorded after the
16 original runs, and when the new request has no value for them (no doc-weights file, no Indic split) an old manifest that does not
mention them is the same: the old code could not take that option, or (Indic split) the yaml, whose sha256 is compared too, has none.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from common import HERE, TEAMS, sha256_file

MISSING = "<not recorded in the old manifest>"
ABSENT = "<not part of the requested run>"

CODE_FILES = ("train_proxy.py", "model.py", "mixture.py", "eval_proxy.py", "common.py")
OTHER_TEAM_CODE = ("teams/05-architecture/harness/week2/__init__.py", "teams/05-architecture/harness/week2/optim.py",
                   "teams/06-performance/dataio/__init__.py", "teams/06-performance/dataio/loader.py", "teams/06-performance/dataio/tokenizer.py")

# train_proxy.py arguments that can change the result. Not in the list: paths (weights, shards, out, tokenizer, heldout), eval_every
# (only adds an eval curve), log_every, no_prefetch (batch order is the sampler's either way), allow_unmatched_doc_ids (a refusal switch).
CONFIG_ARGS = ("seed", "tokens", "seq_len", "rows", "micro_rows", "device", "autocast", "head_chunk",
               "n_layer", "d_model", "n_head", "ffn_hidden", "allow_other_tokenizer")
# the defaults of train_proxy.py (tests/test_reuse.py checks them against parse_args, OPTIM, GRAD_CLIP, so they cannot drift)
TRAIN_DEFAULTS = {"seq_len": 1024, "rows": 16, "micro_rows": 0, "autocast": "auto", "head_chunk": 4096, "n_layer": 8, "d_model": 512,
                  "n_head": 8, "ffn_hidden": 1344, "allow_other_tokenizer": False}
OPTIM_CONFIG = {"name": "muon", "lr": 0.001, "muon_lr": 0.006, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0,
                "schedule": "wsd", "warmup_frac": 0.05, "decay_frac": 0.1, "final_lr_frac": 0.0, "head_sgd": False}
GRAD_CLIP = 1.0

NONE_IF_ABSENT = frozenset({"doc_weights.sha256", "mix.indic_split_sha256"})


# ------------------------------------------------------------------------------------------------ helpers
def set_sha256(manifest_sha256s) -> str:
    """The hash of a set of shards, identical to common.shard_set_sha256: sha256 of the sorted '<shard_id> <manifest sha256>' lines."""
    return hashlib.sha256("".join(f"{k} {v}\n" for k, v in sorted(manifest_sha256s.items())).encode()).hexdigest()


def torch_base(version) -> str:
    """'2.15.0+cu132' -> '2.15.0' (the CUDA build is the image's, the release is what is pinned)."""
    return str(version).split("+")[0]


def _norm(v):
    """JSON round trip: tuples are lists, ints stay ints (what a manifest holds)."""
    return json.loads(json.dumps(v))


def flatten(d, prefix="") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten(v, key))
        else:
            out[key] = _norm(v)
    return out


def local_code_sha256(proxy_dir=None, teams_dir=None) -> dict:
    """sha256 of the identity files of the code on this disk, keyed as in `code_files_sha256` of a manifest ('missing' for an absent file)."""
    proxy_dir, teams_dir = Path(proxy_dir or HERE), Path(teams_dir or TEAMS)
    out = {f: sha256_file(proxy_dir / f) if (proxy_dir / f).is_file() else "missing" for f in CODE_FILES}
    for rel in OTHER_TEAM_CODE:
        p = teams_dir.parent / rel
        out[rel] = sha256_file(p) if p.is_file() else "missing"
    return out


def indic_split_sha256(weights_yaml):
    """sha256 of the Indic split csv a mix yaml names (`indic_split:`, relative to the yaml), or None if it names none."""
    import yaml  # noqa: PLC0415
    path = Path(weights_yaml)
    split = (yaml.safe_load(path.read_text(encoding="utf8")) or {}).get("indic_split")
    if not split:
        return None
    p = Path(split)
    return sha256_file(p if p.is_absolute() else path.parent / p)


def mix_identity(weights_yaml) -> dict:
    """The mix part of the identity from a mix yaml on disk: its sha256, resolved lane weights, excluded packs, Indic split sha256."""
    import yaml  # noqa: PLC0415
    path = Path(weights_yaml)
    d = yaml.safe_load(path.read_text(encoding="utf8")) or {}
    return {"weights_sha256": sha256_file(path), "lane_weights": {k: float(v) for k, v in d["lanes"].items()},
            "exclude_packs": sorted(d.get("exclude_packs") or ()), "indic_split_sha256": indic_split_sha256(path)}


# ------------------------------------------------------------------------------------------------ the identities
def expected_identity(*, code, args, mix, doc_weights_sha256, train_shards, tokenizer_sha256, torch_version,
                      h1_file_sha256=None, h2_val_shards=None) -> dict:
    """The identity a run asked for would record.

    code: {file: sha256} (local_code_sha256); args: {seed, tokens, ...} of train_proxy, the rest from TRAIN_DEFAULTS; mix: mix_identity();
    doc_weights_sha256: str or None; train_shards: {shard_id: manifest sha256} of the shards the run would train on (excluded packs left out);
    h1_file_sha256, h2_val_shards ({shard_id: manifest sha256} of the validation shards): None when that eval is not requested.
    """
    a = {**TRAIN_DEFAULTS, **args}
    missing = [k for k in ("seed", "tokens", "device") if a.get(k) is None]
    if missing:
        raise ValueError(f"expected_identity needs {missing} in args (train_proxy has no default for them)")
    step_tokens = a["seq_len"] * a["rows"]
    steps = a["tokens"] // step_tokens
    ident = {f"code.{k}": v for k, v in code.items()}
    ident.update({f"config.{k}": _norm(a[k]) for k in CONFIG_ARGS})
    ident.update({"config.steps": steps, "config.step_tokens": step_tokens, "config.total_tokens": steps * step_tokens,
                  "config.tokenizer_sha256": tokenizer_sha256, "config.torch": torch_base(torch_version),
                  "config.grad_clip": GRAD_CLIP})
    ident.update(flatten(OPTIM_CONFIG, "config.optim"))
    ident.update({f"mix.{k}": _norm(v) for k, v in mix.items() if k != "lane_weights"})
    ident.update(flatten(mix["lane_weights"], "mix.lane_weights"))
    ident["doc_weights.sha256"] = doc_weights_sha256
    ident.update({"shards.train_shards": len(train_shards), "shards.train_shard_set_sha256": set_sha256(train_shards)})
    ident.update({f"shards.train_shard_manifests_sha256.{k}": v for k, v in train_shards.items()})
    if h1_file_sha256 is not None:
        ident.update({"eval.h1_file_sha256": h1_file_sha256, "eval.seq_len": a["seq_len"]})
    if h2_val_shards is not None:
        ident.update({"eval.h2_val_shards": len(h2_val_shards), "eval.h2_val_shard_set_sha256": set_sha256(h2_val_shards)})
    return ident


def recorded_identity(manifest, h1=None, h2=None) -> dict:
    """The same keys, read from a run_manifest.json (and the eval summaries h1_summary.json / h2_summary.json if given). Only fields the
    manifests record; whatever is not there is simply absent from the result (and so MISSING when compared)."""
    a = manifest.get("args", {})
    ident = {}
    for k, v in (manifest.get("code_files_sha256") or {}).items():
        if k in CODE_FILES or k in OTHER_TEAM_CODE:
            ident[f"code.{k}"] = v
    for k in CONFIG_ARGS:
        if k in a:
            ident[f"config.{k}"] = _norm(a[k])
    for k in ("steps", "step_tokens", "total_tokens", "grad_clip", "tokenizer_sha256"):
        if k in manifest:
            ident[f"config.{k}"] = manifest[k]
    if "torch" in manifest:
        ident["config.torch"] = torch_base(manifest["torch"])
    ident.update(flatten(manifest.get("optim_config") or {}, "config.optim"))
    if "weights_sha256" in manifest:
        ident["mix.weights_sha256"] = manifest["weights_sha256"]
    ident.update(flatten(manifest.get("lane_weights") or {}, "mix.lane_weights"))
    if "exclude_packs" in manifest:
        ident["mix.exclude_packs"] = sorted(manifest["exclude_packs"])
    if "indic_split_sha256" in manifest:
        ident["mix.indic_split_sha256"] = manifest["indic_split_sha256"]
    if "doc_weights" in manifest:
        ident["doc_weights.sha256"] = (manifest["doc_weights"] or {}).get("sha256")
    if "train_shards" in manifest:
        ident["shards.train_shards"] = manifest["train_shards"]
    if "train_shard_set_sha256" in manifest:
        ident["shards.train_shard_set_sha256"] = manifest["train_shard_set_sha256"]
    ident.update({f"shards.train_shard_manifests_sha256.{k}": v for k, v in (manifest.get("train_shard_manifests_sha256") or {}).items()})
    if h1:
        for src, dst in (("eval_file_sha256", "eval.h1_file_sha256"), ("seq_len", "eval.seq_len")):
            if src in h1:
                ident[dst] = h1[src]
    if h2:
        for src, dst in (("val_shards", "eval.h2_val_shards"), ("val_shard_set_sha256", "eval.h2_val_shard_set_sha256")):
            if src in h2:
                ident[dst] = h2[src]
    return ident


def reuse_differences(manifest, expected, h1=None, h2=None, eval_parts=("h1", "h2")) -> list:
    """Keys on which a finished run differs from the requested one: a list of (key, old value, new value), empty = the run may be reused.

    `eval_parts`: which eval summaries are required to match ("h1", "h2"); an `eval.*` key of a part not listed is not compared (a run whose
    eval is still to be done, or a run without H2). The keys compared are those of `expected`, plus every identity key the old manifest has
    that `expected` lacks (a shard that is no longer in the set). Also: the eval summaries must be of this manifest's model
    (`eval.<part>.checkpoint_sha256` against `model_sha256`).
    """
    old, new = recorded_identity(manifest, h1, h2), dict(expected)
    skip = tuple(f"eval.{p}_" for p in ("h1", "h2") if p not in eval_parts) + (() if "h1" in eval_parts else ("eval.seq_len",))
    out = []
    for k in sorted(set(old) | set(new)):
        if k.startswith(skip):
            continue
        o, n = old.get(k, MISSING), new.get(k, ABSENT)
        if o == n:
            continue
        if o == MISSING and n is None and k in NONE_IF_ABSENT:
            continue
        out.append((k, o, n))
    for part, summary in (("h1", h1), ("h2", h2)):
        if part in eval_parts and summary is not None and manifest.get("model_sha256") is not None \
                and summary.get("checkpoint_sha256") != manifest["model_sha256"]:
            out.append((f"eval.{part}_checkpoint_sha256", summary.get("checkpoint_sha256", MISSING), manifest["model_sha256"]))
    return out


def _short(v):
    if isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v):
        return v[:12]
    return v


def format_differences(diffs, max_lines=12) -> list:
    """Lines for the console: `key: old -> new` with 64-hex hashes cut to 12. Per-shard differences are listed up to a few, then counted."""
    shard_prefix = "shards.train_shard_manifests_sha256."
    lines, shard_lines = [], []
    for k, o, n in diffs:
        line = f"{k}: {_short(o)} -> {_short(n)}"
        (shard_lines if k.startswith(shard_prefix) else lines).append(line)
    if len(shard_lines) > 4:
        shard_lines = shard_lines[:4] + [f"... and {len(shard_lines) - 4} more shards"]
    lines += shard_lines
    return lines[:max_lines] + ([f"... and {len(lines) - max_lines} more differences"] if len(lines) > max_lines else [])
