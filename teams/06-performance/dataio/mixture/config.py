"""Mixture loader config: weights (lanes and always-on entries) to a share tree, sources, byte table, key checks.

Everything here only reads and checks config files; the loader (dataio/mixture/loader.py) does the packing.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

SELECT = {"lane": "lane", "language": "language", "packs": "pack_id"}   # always_on select key -> DocTable field
MISSING = ("error", "renormalise")
CONFIG_REQUIRED = {"seed", "shards", "stages", "weights", "byte_table", "packing", "runtime"}
CONFIG_KEYS = CONFIG_REQUIRED | {"total_batches", "sources_file", "caps", "bounds", "drop_list"}
PACKING_KEYS = {"pool", "always_on"}                                   # all required: they set the batches
ALWAYS_KEYS = {"min_windows", "max_windows", "span_batches", "max_wait_batches"}
RUNTIME_KEYS = {"snapshot_every", "max_open_shards", "resume_check_batches", "index_cache_dir"}   # no effect on batches
SHARD_KEYS = {"roots", "split", "tokenizer_sha256", "eos_id", "bos_id", "pad_id", "verify", "missing"}
CAP_KEYS = {"max_source_passes", "max_dataset_epochs", "prior_epochs", "allow_change_on_resume"}
BOUND_KEYS = {"on_violation", "lanes", "always_on"}     # per-batch share bounds; no effect on batches
ON_VIOLATION = ("warn", "error")
WEIGHT_KEYS = {"lanes", "always_on"}


# ---- weights to shares ------------------------------------------------------------------------------------------

def read_split_csv(path: Path) -> list:
    """[(language, percent, [packs])] from a split CSV (columns lang, packs, share_of_batch_pct); rows with 0% are
    left out. Only the relative percents matter: the entry's share sets the total."""
    rows = []
    with Path(path).open(newline="") as f:
        for r in csv.DictReader(f):
            pct = float(r["share_of_batch_pct"])
            if pct > 0:
                rows.append((r["lang"], pct, r["packs"].split()))
    if not rows:
        raise ValueError(f"{path}: no language with a positive share")
    seen = {}
    for lang, _, packs in rows:
        for pk in packs:
            if pk in seen:
                raise ValueError(f"{path}: pack {pk} is listed under {seen[pk]} and {lang}")
            seen[pk] = lang
    return rows


def _selected(t, select: dict) -> bool:
    key, value = next(iter(select.items()))
    got = getattr(t, SELECT[key])
    return got in value if key == "packs" else got == value


def mix_tree(weights: dict, tables: dict, base_dir: Path, missing: str = "error"):
    """The weight tree {name: {"w": weight, "children": {...}}} with packs as leaves, plus notes on what was left out.
    Root children: one node per always-on entry (flag "always_on"; languages then packs, or packs) and one per lane."""
    if missing not in MISSING:
        raise ValueError(f"missing={missing!r}: one of {MISSING}")
    notes, root, taken = [], {}, {}

    def have(pack, where):
        if pack in tables:
            return True
        if missing == "renormalise":
            notes.append(f"{where}: pack {pack} is not in the shard set; dropped and renormalised")
            return False
        raise ValueError(f"{where}: pack {pack} is not in the shard set (set shards.missing: renormalise to allow)")

    entries = weights.get("always_on") or []
    if not isinstance(entries, list):
        raise ValueError("always_on: a list of {name, select, share, split_csv}")
    for e in entries:
        if not isinstance(e, dict) or not {"name", "select", "share"} <= set(e) <= {"name", "select", "share",
                                                                                     "split_csv"}:
            raise ValueError(f"always_on entry {e!r}: needs name, select, share (split_csv optional)")
        name, sel, share = str(e["name"]), e["select"], float(e["share"])
        where = f"always_on {name}"
        if name in root or f"always_on/{name}" in root:
            raise ValueError(f"{where}: name used twice")
        if not isinstance(sel, dict) or len(sel) != 1 or next(iter(sel)) not in SELECT:
            raise ValueError(f"{where}: select is one of {{lane: x}}, {{language: x}}, {{packs: [..]}}, got {sel!r}")
        if "packs" in sel:
            sel = {"packs": [str(x) for x in sel["packs"]]}
            for pk in sel["packs"]:
                have(pk, where)
        if not 0 < share < 1:
            raise ValueError(f"{where}: share={share}: need 0 < share < 1")
        match = sorted(pk for pk, t in tables.items() if _selected(t, sel))
        for pk in match:
            if pk in taken:
                raise ValueError(f"{where}: pack {pk} is also selected by always_on {taken[pk]}")
        if e.get("split_csv"):
            csv_path = resolve_path(e["split_csv"], base_dir, f"{where} split_csv")
            kids = {}
            for lang, pct, packs in read_split_csv(csv_path):
                kept = {pk: {"w": tables[pk].tokens} for pk in packs if have(pk, f"{where} {lang}")}
                for pk in kept:
                    if pk not in match:
                        raise ValueError(f"{where} {lang}: pack {pk} of the split does not match select {sel}")
                    if tables[pk].language != lang:              # the manifest is the source of a pack's language
                        raise ValueError(f"{where}: {csv_path.name} lists pack {pk} under {lang}, but its manifests "
                                         f"say language {tables[pk].language}")
                if kept:
                    kids[lang] = {"w": pct, "children": kept}
                else:
                    notes.append(f"{where} {lang}: no pack in the shard set; language dropped and renormalised")
            listed = {pk for v in kids.values() for pk in v["children"]}
            unlisted = [pk for pk in match if pk not in listed]
            if unlisted and missing == "error":           # a pack the entry selects would silently not be read
                raise ValueError(f"{where}: packs {unlisted} match select {sel} but are not in {csv_path.name}; "
                                 "list them in the split (or shards.missing: renormalise to leave them out)")
            for pk in unlisted:
                notes.append(f"{where}: pack {pk} matches but is not in the split; not read")
        else:
            kids = {pk: {"w": tables[pk].tokens} for pk in match}
        if not kids:
            if missing == "renormalise":
                notes.append(f"{where}: selects no pack in the shard set; dropped and renormalised")
                continue
            raise ValueError(f"{where}: selects no pack in the shard set (set shards.missing: renormalise to allow)")
        for pk in match:
            taken[pk] = name
        root[f"always_on/{name}"] = {"w": share, "children": kids, "always_on": name, "select": sel}
    fixed = sum(v["w"] for v in root.values())
    if fixed >= 1:
        raise ValueError(f"always_on shares add up to {fixed:g}: need less than 1")

    by_lane: dict = {}
    for pk, t in tables.items():
        if pk not in taken:
            by_lane.setdefault(t.lane, {})[pk] = {"w": t.tokens}
    lanes = weights.get("lanes")
    if not isinstance(lanes, dict):
        raise ValueError(f"weights.lanes={lanes!r}: a dict of lane weights")
    lane_w = {}
    for lane, w in lanes.items():
        if float(w) <= 0:
            continue
        if lane not in by_lane:
            if any(tables[pk].lane == lane for pk in taken):
                notes.append(f"lane {lane}: all its packs are always on; dropped from lanes")
                continue
            if missing == "renormalise":
                notes.append(f"lane {lane}: no pack in the shard set; dropped and renormalised")
                continue
            raise ValueError(f"lane {lane}: no pack in the shard set (set shards.missing: renormalise to allow)")
        lane_w[lane] = float(w)
    if not lane_w:
        raise ValueError("no lane outside always_on has a weight")
    total = sum(lane_w.values())
    for lane, w in sorted(lane_w.items()):
        root[lane] = {"w": (1 - fixed) * w / total, "children": by_lane[lane]}

    used = set(_leaves(root))
    for pk in sorted(set(tables) - used):
        if pk not in taken:
            notes.append(f"pack {pk} (lane {tables[pk].lane}) has no weight; not read")
    return root, notes


def _leaves(tree: dict) -> list:
    out = []
    for name, node in sorted(tree.items()):
        out += _leaves(node["children"]) if "children" in node else [name]
    return out


def pack_weights(tree: dict, scale: float = 1.0) -> dict:
    """pack -> share of the batch before rounding."""
    out = {}
    s = sum(v["w"] for v in tree.values())
    for k, v in tree.items():
        w = scale * v["w"] / s
        if "children" in v:
            out.update(pack_weights(v["children"], w))
        else:
            out[k] = w
    return dict(sorted(out.items()))


def read_weights(weights: dict, base: Path):
    """Read weights from the config or a YAML/JSON file; returns (weights, base dir, file info)."""
    if "file" not in weights:
        unknown = sorted(set(weights) - WEIGHT_KEYS)
        if unknown:
            raise ValueError(f"weights: unknown keys {unknown} (keys: {sorted(WEIGHT_KEYS)}, or file)")
        return weights, base, None
    if set(weights) != {"file"}:
        raise ValueError(f"weights: give `file` alone or the weights inline, not both: {sorted(weights)}")
    path = resolve_path(weights["file"], base, "weights.file")
    raw = path.read_bytes()
    if path.suffix == ".json":
        data = json.loads(raw)
    else:
        import yaml
        data = yaml.safe_load(raw)
    if not isinstance(data, dict) or not set(data) <= WEIGHT_KEYS:
        raise ValueError(f"{path}: a weights file holds {sorted(WEIGHT_KEYS)} only, got {sorted(data or {})}")
    return data, path.parent, {"name": path.name, "sha256": hashlib.sha256(raw).hexdigest()}


def read_sources_file(path, base: Path):
    """({pack: source}, {name, sha256} or None) from Team 1's approved_inputs.json (`packs`: [{pack_id, source}])."""
    if not path:
        return {}, None
    path = resolve_path(path, base, "sources_file")
    raw = path.read_bytes()
    rows = json.loads(raw).get("packs")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: no `packs` list")
    out = {}
    for r in rows:
        pack, src = r.get("pack_id"), r.get("source")
        if not pack or not src:
            raise ValueError(f"{path}: a pack row without pack_id or source: {r.get('pack_id')}")
        if out.get(pack, src) != src:
            raise ValueError(f"{path}: pack {pack} has two sources: {out[pack]!r}, {src!r}")
        out[pack] = str(src)
    return out, {"name": path.name, "sha256": hashlib.sha256(raw).hexdigest()}


def pack_sources(tables: dict, packs: list, file_map: dict):
    """Source id per pack: manifest, then the sources file, else the pack id; returns (map, notes)."""
    out, fallback = {}, []
    for p in packs:
        man, fil = tables[p].source_id, file_map.get(p)
        if man and fil and man != fil:
            raise ValueError(f"sources: pack {p} is {fil!r} in the sources file but {man!r} in its manifest")
        out[p] = man or fil or p
        if not (man or fil):
            fallback.append(p)
    notes = [f"source id = pack id for {len(fallback)} pack(s) with no source_id in the manifest and no "
             f"sources_file row (assumption): {', '.join(fallback)}"] if fallback else []
    return out, notes


def resolve_path(value, base, what: str) -> Path:
    """A config path: environment variables expanded (an unset one is an error), ~ expanded, relative to `base`
    (the config file's folder; None for a config given as a dict, where relative paths are refused)."""
    raw = str(value)
    expanded = os.path.expandvars(raw)
    if "$" in expanded:
        raise ValueError(f"{what}: {raw!r} uses an environment variable that is not set")
    p = Path(expanded).expanduser()
    if p.is_absolute():
        return p
    if base is None:
        raise ValueError(f"{what}: relative path {raw!r} in a config given as a dict; use an absolute path or a "
                         "YAML file (its relative paths are relative to the file)")
    return Path(base) / p


def load_config(src):
    """(config dict, base dir for its relative paths) from a YAML path or a dict (base None: absolute paths only)."""
    if isinstance(src, dict):
        return src, None
    import yaml
    path = Path(src).expanduser()
    return yaml.safe_load(path.read_text()), path.parent


def check_keys(d, required: set, where: str, optional: set = frozenset()) -> dict:
    """d as a mapping with every required key and no unknown one (no defaults in code: values come from config)."""
    if not isinstance(d, dict):
        raise ValueError(f"{where}: a mapping with {sorted(required)}, got {d!r}")
    missing, unknown = sorted(required - set(d)), sorted(set(d) - required - optional)
    if missing or unknown:
        raise ValueError(f"{where}: missing {missing}, unknown {unknown} (keys: {sorted(required | optional)})")
    return d


def read_packing(cfg: dict):
    """(packing, runtime) from the config, checked: packing changes the batches, runtime only speed and memory."""
    pk = check_keys(cfg["packing"], PACKING_KEYS, "packing")
    ao = check_keys(pk["always_on"], ALWAYS_KEYS, "packing.always_on")
    rt = dict(check_keys(cfg["runtime"], RUNTIME_KEYS, "runtime", {"prefetch"}))
    prefetch = rt.pop("prefetch", 0)                # optional (older configs have none): 0 off, 1 one batch ahead
    if type(prefetch) is not int or prefetch not in (0, 1):
        raise ValueError(f"runtime.prefetch: {prefetch!r}, 0 (off) or 1 (build the next batch in a thread)")
    span = ao["span_batches"]
    packing = {"pool": int(pk["pool"]), "always_on": {
        "min_windows": int(ao["min_windows"]), "max_windows": int(ao["max_windows"]),
        "span_batches": [float(x) for x in span] if isinstance(span, (list, tuple)) else [],
        "max_wait_batches": int(ao["max_wait_batches"])}}
    runtime = {k: int(v) for k, v in rt.items() if k != "index_cache_dir"}
    a = packing["always_on"]
    if (packing["pool"] < 1 or not 2 <= a["min_windows"] <= a["max_windows"] or len(a["span_batches"]) != 2
            or not 0 < a["span_batches"][0] <= a["span_batches"][1] or a["max_wait_batches"] < 0
            or min(runtime.values()) < 1):
        raise ValueError(f"packing {pk} / runtime {rt}: need pool >= 1, 2 <= min_windows <= max_windows, "
                         "span_batches [lo, hi] with 0 < lo <= hi, max_wait_batches >= 0, runtime values >= 1")
    runtime["index_cache_dir"] = rt["index_cache_dir"]             # a path, or null for no cache
    runtime["prefetch"] = prefetch
    return packing, runtime


def read_byte_table(path, base: Path, tokenizer_sha256: str):
    """(UTF-8 bytes per token id, {name, sha256}) from Team 4's raw byte table (`lengths`, `tokenizer_sha256`)."""
    if not path:
        raise ValueError("config needs byte_table: Team 4's raw byte table for the tokenizer (byte_lengths field)")
    path = resolve_path(path, base, "byte_table")
    raw = path.read_bytes()
    with np.load(path, allow_pickle=False) as z:
        sha, lengths = str(z["tokenizer_sha256"]), z["lengths"].astype(np.int64)
    if sha != tokenizer_sha256:
        raise ValueError(f"{path}: byte table is for tokenizer {sha}, the shards use {tokenizer_sha256}")
    return lengths, {"name": path.name, "sha256": hashlib.sha256(raw).hexdigest()}
