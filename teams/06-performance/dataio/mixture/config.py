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
CONFIG_KEYS = CONFIG_REQUIRED | {"total_batches", "sources_file", "caps", "bounds", "drop_list", "fim"}
FIM_KEYS = {"rate", "spm_rate", "prefix_id", "suffix_id", "middle_id", "packs", "lanes", "seed"}   # fim: fill-in-the-middle at load time
PACKING_KEYS = {"pool", "always_on"}                                   # all required: they set the batches
ALWAYS_KEYS = {"min_windows", "max_windows", "span_batches", "max_wait_batches"}
RUNTIME_KEYS = {"snapshot_every", "max_open_shards", "resume_check_batches", "index_cache_dir"}   # no effect on batches
SHARD_KEYS = {"roots", "split", "tokenizer_sha256", "dictionary_sha256", "eos_id", "bos_id", "pad_id", "verify",
              "missing"}
CAP_KEYS = {"max_source_passes", "max_dataset_epochs", "prior_epochs", "allow_change_on_resume", "on_exhausted"}
ON_EXHAUSTED = ("stop", "redistribute")                # V2-LD-003: stop is the default; redistribute changes the mix and is part of the run identity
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


SFT_RECORD_SCHEMA = "sft-record-v1"


def refuse_sft_records(cfg, base) -> None:
    """The MixtureLoader emits every real token of a document as a target; it has no field for a loss mask. Persisted SFT records
    (sft/native_codec.py, schema sft-record-v1) carry a loss mask, boundaries and provenance, so a config that points at them is refused
    here, before any shard is read, with the route to use instead. Checked: an `sft_records` key, `shards.format`, and a `*.jsonl` file
    in a shard root whose first line is an sft-record-v1 record."""
    why = None
    if isinstance(cfg, dict):
        shards = cfg.get("shards") if isinstance(cfg.get("shards"), dict) else {}
        if "sft_records" in cfg:
            why = "the config has an sft_records key"
        elif shards.get("format") == SFT_RECORD_SCHEMA:
            why = f"shards.format is {SFT_RECORD_SCHEMA}"
        else:
            for root in shards.get("roots") or []:
                folder = Path(root).expanduser()
                if not folder.is_absolute() and base is not None:
                    folder = Path(base) / folder
                try:
                    candidates = sorted(folder.glob("*.jsonl"))[:8] if folder.is_dir() else []
                except OSError:
                    continue
                for f in candidates:
                    try:
                        with f.open(encoding="utf-8") as fh:
                            first = json.loads(fh.readline() or "null")
                    except (OSError, ValueError):
                        continue
                    if isinstance(first, dict) and first.get("schema") == SFT_RECORD_SCHEMA:
                        why = f"{f} holds {SFT_RECORD_SCHEMA} records"
                        break
                if why:
                    break
    if why:
        raise ValueError(f"MixtureLoader refuses persisted SFT records ({why}): it makes every real token a target and has no loss mask. "
                         "Train SFT through the persisted-record collator (sft/native_codec.py read_records, then the SFT trainer's "
                         "collate; see sft/README.md, section 'Training from persisted records').")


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


BYTE_TABLE_KEYS = {"folder", "sha256", "dictionary_manifest"}   # the plain byte table of a dictionary (all required)
TABLE_LISTING = "byte_table.sha256"                              # "rows V", then "<sha256>  <name>" per table file
MANIFEST_UNHASHED = ("dictionary_sha256", "built_with_encoder_sha256")   # outside the dictionary's hashed body (#1510)
TEAM5 = Path(__file__).resolve().parents[3] / "05-architecture"         # Team 5's Artifacts reader (#1528)
BYTE_TABLE_PINS = Path(__file__).resolve().parents[2] / "configs" / "mixture" / "byte_table_pins.json"   # dictionary -> table pin


def _team5_plain_table():
    """Team 5's plain byte table reader (harness/week2/artifacts.py, #1528): the file names, read_plain_byte_table,
    which checks the offsets against the lengths and the bytes, and format_table_listing, the text of a byte_table.sha256. Imported only for a byte table folder, after the dictionary checks."""
    import sys
    if str(TEAM5) not in sys.path:
        sys.path.insert(0, str(TEAM5))
    try:
        from harness.week2.artifacts import PLAIN_TABLE_FILES, format_table_listing, read_plain_byte_table
    except ModuleNotFoundError as e:   # artifacts.py imports tokenizers at the top (in Team 7's run images)
        raise RuntimeError(f"byte_table folder: Team 5's reader (harness/week2/artifacts.py) needs {e.name!r}, "
                           "which is not installed; the .npz byte table does not need it") from e
    return PLAIN_TABLE_FILES, read_plain_byte_table, format_table_listing


def manifest_digest(manifest: dict) -> str:
    """A dictionary's sha256: its MANIFEST.json without dictionary_sha256 and built_with_encoder_sha256, as canonical
    JSON (#1510's rule, the same digest as #1536's and #1540's manifest_digest)."""
    body = {k: v for k, v in manifest.items() if k not in MANIFEST_UNHASHED}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def read_listing(text: str, files, where: str) -> tuple[int, dict]:
    """(rows, {name: sha256}) from a byte_table.sha256: a "rows N" line, then one "<sha256>  <name>" line per table
    file, each file once and nothing else."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines or len(lines[0].split()) != 2 or lines[0].split()[0] != "rows" or not lines[0].split()[1].isdigit():
        raise ValueError(f"{where}: the first line must be 'rows <V>'")
    shas = {}
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) != 2 or len(parts[0]) != 64 or parts[1] not in files or parts[1] in shas:
            raise ValueError(f"{where}: {ln.strip()!r} is not '<sha256>  <file>' for one of {list(files)}, once each")
        shas[parts[1]] = parts[0]
    if set(shas) != set(files):
        raise ValueError(f"{where}: no sha256 for {sorted(set(files) - set(shas))}")
    return int(lines[0].split()[1]), shas


def read_plain_byte_table(spec: dict, base: Path, dictionary_sha256: str, eos_id: int):
    """(bytes per row id, identity) from a dictionary's plain byte table folder, tied to the shards' dictionary:
    - `sha256` pins the folder's byte_table.sha256 (the one value that names the table, as Team 1's shard writer pins
      it in #1536), and the three files must match the sha256 lines in it;
    - `dictionary_manifest` is the dictionary's MANIFEST.json: its recomputed digest must be its dictionary_sha256 and
      the shards' `dictionary_sha256`, its vocab_size the table's row count, and its eos_token_id the shards' EOS;
    - `sha256` must be the pin listed for that dictionary in BYTE_TABLE_PINS (configs/mixture/byte_table_pins.json).
      MANIFEST.json does not list the table files, so rows and EOS alone would accept another table of the same size
      (for example a rebuild with other forced rows); the committed pair ties the table to the dictionary.
    The files are read with Team 5's reader (offsets against lengths and bytes)."""
    spec = check_keys(spec, BYTE_TABLE_KEYS, "byte_table")
    folder = resolve_path(spec["folder"], base, "byte_table.folder")
    man_path = resolve_path(spec["dictionary_manifest"], base, "byte_table.dictionary_manifest")
    pin = str(spec["sha256"])
    manifest = json.loads(man_path.read_text())
    digest = manifest_digest(manifest)
    if manifest.get("dictionary_sha256") != digest:
        raise ValueError(f"{man_path}: its dictionary_sha256 {manifest.get('dictionary_sha256')!r} is not the sha256 "
                         f"of its body, {digest}")
    if digest != dictionary_sha256:
        raise ValueError(f"{man_path}: dictionary {digest}, the shards use {dictionary_sha256} "
                         "(shards.dictionary_sha256)")
    files, read_table, format_listing = _team5_plain_table()                       # after the dictionary checks, which need no import
    listing = folder / TABLE_LISTING
    if not listing.is_file():
        raise ValueError(f"byte_table.folder {folder}: no {TABLE_LISTING}")
    raw = listing.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError(f"{listing}: sha256 {hashlib.sha256(raw).hexdigest()}, byte_table.sha256 pins {pin}")
    rows, shas = read_listing(raw.decode("ascii"), files, str(listing))
    check_pin_pair(digest, pin, rows, manifest)                     # before any table file is hashed or read
    for name in files:
        if not (folder / name).is_file():
            raise ValueError(f"byte_table.folder {folder}: no {name}")
        got = _sha256_file(folder / name)
        if got != shas[name]:
            raise ValueError(f"{folder / name}: sha256 {got}, {TABLE_LISTING} says {shas[name]}")
    if raw.decode("ascii") != format_listing(rows, shas):           # Team 5's writer of the same text (#1528)
        raise ValueError(f"{listing}: not the text Team 5's format_table_listing writes for these files (#1510's form: "
                         "'rows V', then the three files in that order, nothing else)")
    lengths, _, _ = read_table(folder)
    if not rows == len(lengths) == manifest.get("vocab_size"):
        raise ValueError(f"byte table {folder}: {TABLE_LISTING} says {rows} rows, the files have {len(lengths)}, the "
                         f"dictionary's vocab_size is {manifest.get('vocab_size')!r}")
    if manifest.get("eos_token_id") != eos_id:
        raise ValueError(f"{man_path}: eos_token_id {manifest.get('eos_token_id')!r}, the shards use {eos_id}")
    return lengths.astype(np.int64), {"name": folder.name, "sha256": pin, "dictionary_sha256": digest,
                                      "rows": rows, "files": shas}


PIN_FIELDS = {"byte_table_sha256", "rows", "dictionary_version", "source"}   # byte_table_sha256 required; source is a note


def read_byte_table_pins(path=None) -> dict:
    """{dictionary_sha256: entry} from the committed pins file (keys starting with '_' are notes). Each entry needs
    byte_table_sha256; `rows` and `dictionary_version`, when present, are checked against the table and the manifest."""
    pins = json.loads(Path(path or BYTE_TABLE_PINS).read_text())
    out = {}
    for key, entry in pins.items():
        if key.startswith("_"):
            continue
        unknown = sorted(set(entry) - PIN_FIELDS)
        if "byte_table_sha256" not in entry or unknown:
            raise ValueError(f"{Path(path or BYTE_TABLE_PINS).name}: entry {key} needs byte_table_sha256"
                             + (f" and has unknown keys {unknown}" if unknown else ""))
        out[key] = entry
    return out


def check_pin_pair(digest: str, pin: str, rows: int, manifest: dict) -> None:
    """The committed pair for this dictionary: its table pin, and the rows and dictionary_version written beside it."""
    entry = read_byte_table_pins().get(digest)
    if entry is None:
        raise ValueError(f"dictionary {digest} has no byte table pin in {BYTE_TABLE_PINS.name}: add the pair from the "
                         "dictionary package's docs/byte_table.sha256")
    if str(entry["byte_table_sha256"]) != pin:
        raise ValueError(f"byte_table.sha256 {pin} is not the byte table of dictionary {digest}: "
                         f"{BYTE_TABLE_PINS.name} lists {entry['byte_table_sha256']}")
    if "rows" in entry and entry["rows"] != rows:
        raise ValueError(f"{BYTE_TABLE_PINS.name}: dictionary {digest} lists rows {entry['rows']}, its {TABLE_LISTING} "
                         f"says {rows}")
    if "dictionary_version" in entry and entry["dictionary_version"] != manifest.get("dictionary_version"):
        raise ValueError(f"{BYTE_TABLE_PINS.name}: dictionary {digest} lists dictionary_version "
                         f"{entry['dictionary_version']!r}, its MANIFEST.json says {manifest.get('dictionary_version')!r}")


def read_byte_table(path, base: Path, tokenizer_sha256: str, dictionary_sha256: str, eos_id: int):
    """(UTF-8 bytes per token id, identity). `byte_table` is either a dictionary's plain byte table folder
    ({folder, sha256, dictionary_manifest}, see read_plain_byte_table; the final dictionary's form) or the path of
    Team 4's raw .npz (`lengths`, `tokenizer_sha256`; the p1536 form), whose tokenizer must be the shards'."""
    if not path:
        raise ValueError("config needs byte_table: the dictionary's plain byte table {folder, sha256, "
                         "dictionary_manifest}, or Team 4's raw .npz for p1536")
    if isinstance(path, dict):
        return read_plain_byte_table(path, base, dictionary_sha256, eos_id)
    path = resolve_path(path, base, "byte_table")
    raw = path.read_bytes()
    with np.load(path, allow_pickle=False) as z:
        sha, lengths = str(z["tokenizer_sha256"]), z["lengths"].astype(np.int64)
    if sha != tokenizer_sha256:
        raise ValueError(f"{path}: byte table is for tokenizer {sha}, the shards use {tokenizer_sha256}")
    return lengths, {"name": path.name, "sha256": hashlib.sha256(raw).hexdigest()}
