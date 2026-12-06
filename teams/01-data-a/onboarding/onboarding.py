"""B2 WIP: register reviewed sources and stage bounded, uncleaned parquet parts."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shutil
import tempfile
import time
import unicodedata
from itertools import islice
from pathlib import Path
from output_safety import check_output, protect_raw_directory

ROOT = Path(__file__).resolve().parent
FIELDS = ("language", "script", "domain", "lane", "license", "license_source")
LANES = {"code", "code-adjacent", "english", "indic", "math", "science"}
PACK = re.compile(r"[a-z0-9][a-z0-9-]{0,79}\Z")
SHA = re.compile(r"[0-9a-f]{64}\Z")
REV = re.compile(r"[0-9a-f]{40}\Z|[0-9a-f]{64}\Z")
SPLITS = {"train", "heldout"}
PILOT_MAX_ROWS = 10_000
PILOT_MAX_PART_ROWS = 1_000


class OnboardingError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise OnboardingError(message)


def nonblank(x):
    return isinstance(x, str) and bool(x.strip()) and x == x.strip()


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    check_output(path)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def validate_registry(registry):
    require(isinstance(registry, dict) and registry.get("schema_version") == 1, "expected registry schema_version 1")
    sources = registry.get("sources")
    require(isinstance(sources, list), "sources must be a list")
    ids = set()
    for source in sources:
        require(isinstance(source, dict), "source must be an object")
        pack = source.get("pack_id")
        require(isinstance(pack, str) and PACK.fullmatch(pack), "invalid pack_id")
        require(pack not in ids, f"duplicate pack_id: {pack}")
        ids.add(pack)
        for key in ("source_id", "revision", "upstream_split", "access", "review_reference"):
            require(nonblank(source.get(key)), f"{pack}: missing {key}")
        require(REV.fullmatch(source["revision"]), f"{pack}: revision must be an immutable 40/64-hex pin")
        require(source.get("status") in {"candidate", "accepted", "fixture"}, f"{pack}: invalid status")
        require(source.get("stage") == "pretraining", f"{pack}: v1 supports pretraining only; use G10 structured builders")
        metadata = source.get("metadata")
        require(isinstance(metadata, dict) and set(metadata) == set(FIELDS), f"{pack}: expected exactly {FIELDS}")
        for key in FIELDS:
            require(nonblank(metadata[key]), f"{pack}: missing {key}")
            require(metadata[key].lower() not in {"unknown", "tbd", "pending", "null", "n/a"}, f"{pack}: unresolved {key}")
        require(metadata["lane"] in LANES, f"{pack}: invalid lane")
        mapping = source.get("text_mapping")
        require(isinstance(mapping, dict), f"{pack}: missing text_mapping")
        fields = mapping.get("fields")
        require(isinstance(fields, list) and fields and all(nonblank(f) for f in fields), f"{pack}: invalid text fields")
        require(len(set(fields)) == len(fields), f"{pack}: duplicate text fields")
        allow_blank = mapping.get("allow_blank", False)
        require(type(allow_blank) is bool, f"{pack}: allow_blank must be boolean")
        require(not allow_blank or (source["status"] == "candidate" and len(fields) == 1),
                f"{pack}: blank staging requires an explicit single-field candidate mapping")
        ordinal_field = mapping.get("row_ordinal_field")
        upstream_asset = source.get("upstream_asset_path")
        if ordinal_field is not None or upstream_asset is not None:
            require(source["status"] == "candidate" and nonblank(ordinal_field)
                    and ordinal_field not in fields and nonblank(upstream_asset)
                    and not Path(upstream_asset).is_absolute() and ".." not in Path(upstream_asset).parts
                    and "\\" not in upstream_asset,
                    f"{pack}: routed identity requires a candidate, ordinal field and safe upstream asset path")
        require(isinstance(mapping.get("separator", "\n\n"), str), f"{pack}: invalid separator")
        profile = source.get("cleaning")
        require(isinstance(profile, dict) and profile.get("status") in {"proposed", "approved"}, f"{pack}: missing cleaning review")
        require(nonblank(profile.get("reference_pack")) and nonblank(profile.get("notes")), f"{pack}: missing cleaning reference/notes")
        if profile["status"] == "approved":
            require(nonblank(profile.get("approval_reference")), f"{pack}: missing cleaning approval reference")
        if source['status'] == 'accepted':
            from inventory_intake import pretraining_blocker
            require(pretraining_blocker(source) is None, f'{pack}: accepted source is not eligible')
            terms = source.get('generator_review')
            require(isinstance(terms, dict) and terms.get('status') == 'approved'
                    and nonblank(terms.get('approval_reference'))
                    and nonblank(terms.get('generator')) and nonblank(terms.get('license'))
                    and nonblank(terms.get('license_source')),
                    f'{pack}: accepted source requires recorded generator/licence review (use none/not applicable for human text)')
    return {s["pack_id"]: s for s in sources}


def pack_overlay(registry, base, include_fixtures=False):
    sources = validate_registry(registry)
    require(isinstance(base, dict) and isinstance(base.get("packs"), dict), "base must contain packs object")
    packs = dict(base["packs"])
    for pack, source in sources.items():
        require(pack not in packs, f"{pack}: collides with existing pack; B2 does not overwrite rows")
        if source["status"] == "accepted" or (include_fixtures and source["status"] == "fixture"):
            ref = source["cleaning"]["reference_pack"]
            require(ref in base["packs"], f"{pack}: unknown reference pack {ref}")
            packs[pack] = dict(source["metadata"])
    return {**base, "packs": packs}


def inspect_scope(path, expected_sha):
    """Read the pinned cleaner without executing it; inspect literal SCOPE entries only."""
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected_sha, "cleaner pin mismatch")
    tree = ast.parse(raw)
    assignments = [n.value for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "SCOPE" for t in n.targets)]
    require(len(assignments) == 1 and isinstance(assignments[0], ast.Dict), "unsupported cleaner SCOPE representation")
    scope = {}
    for key, value in zip(assignments[0].keys, assignments[0].values):
        require(isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                and value.func.id == "frozenset" and len(value.args) == 1, "unsupported cleaner scope entry")
        scope[ast.literal_eval(key)] = set(ast.literal_eval(value.args[0]))
    return scope


def preflight(registry, base, dedup, scope=None):
    """Read-only audit. A proposed reference pack is not an enabled cleaner scope."""
    pack_overlay(registry, base)
    result = []
    for pack, s in validate_registry(registry).items():
        ref = s["cleaning"]["reference_pack"]
        result.append({"pack_id": pack, "status": s["status"],
                       "reference_pack": ref,
                       "reference_pack_exists": ref in base["packs"],
                       "cleaning_review": s["cleaning"]["status"],
                       "reference_scope_rule_ids": None if scope is None else sorted(k for k,v in scope.items() if ref in v),
                       "new_pack_scope_rule_ids": None if scope is None else sorted(k for k,v in scope.items() if pack in v),
                       "dedup_order_present": pack in dedup.get("pack_order", []),
                       "dedup_licence_present": pack in dedup.get("licence_usable", {}),
                       "dedup_licence_usable": dedup.get("licence_usable", {}).get(pack) is True,
                       "production_ready": False,
                       "pending": ["verify actual cleaner dispatch/shared F1 and pin", "review dedup priority and licence", "F2/shard/provenance integration"]})
    return {"production_ready": False, "sources": result}


def extract_text(row, mapping):
    values = []
    for name in mapping["fields"]:
        value = row.get(name)
        require(isinstance(value, str) and (mapping.get("allow_blank", False) or bool(value.strip())),
                f"missing, non-string or blank mapped field: {name}")
        values.append(value)
    # NFC only: preserve compatibility characters, whitespace, indentation and joiners.
    # This is canonical normalization, not the downstream cleaner or F2.
    return unicodedata.normalize("NFC", mapping.get("separator", "\n\n").join(values))


def doc_id(source, asset_sha, ordinal):
    # WIP convention; reconcile with repo's canonical ID contract before production.
    if source.get("upstream_asset_path"):
        return hashlib.sha256(canonical([source["source_id"], source["revision"], source["upstream_split"],
                                        source["pack_id"], ["upstream-path", source["upstream_asset_path"]], ordinal])).hexdigest()
    return hashlib.sha256(canonical([source["source_id"], source["revision"], source["upstream_split"], source["pack_id"], asset_sha, ordinal])).hexdigest()


def input_rows(path, fmt, fields, batch_size):
    if fmt == "jsonl":
        with Path(path).open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    raise OnboardingError("invalid JSONL row (text suppressed)") from None
                require(isinstance(row, dict), "JSONL row must be an object")
                yield row
    else:
        import pyarrow.parquet as pq
        with pq.ParquetFile(path) as reader:
            require(set(fields).issubset(reader.schema_arrow.names), "parquet missing mapped columns")
            for batch in reader.iter_batches(batch_size=batch_size, columns=fields):
                yield from batch.to_pylist()


def check_candidate_pilot(source, expected_sha, fmt, split, limit, part_rows):
    """A pilot is inspection-only, against one declared, hash-pinned upstream asset."""
    require(source["status"] == "candidate", "candidate pilot requires candidate status")
    asset = source.get("pilot_asset")
    require(isinstance(asset, dict), "candidate has no pinned pilot asset")
    path = asset.get("path")
    require(nonblank(path) and not Path(path).is_absolute() and ".." not in Path(path).parts
            and "\\" not in path and path.endswith(".parquet"), "invalid pilot asset path")
    pin = asset.get("sha256")
    require(isinstance(pin, str) and SHA.fullmatch(pin) and expected_sha == pin,
            "pilot asset SHA-256 must match registry pin")
    require(nonblank(asset.get("evidence_url")), "missing pilot asset evidence URL")
    require(fmt == "parquet" and split == "train" and source["upstream_split"] == "train",
            "candidate pilot supports only upstream train Parquet; no heldout allocation")
    require(type(limit) is int and 0 < limit <= PILOT_MAX_ROWS and
            type(part_rows) is int and 0 < part_rows <= PILOT_MAX_PART_ROWS,
            "candidate pilot row limit exceeds bounds")


def convert(source, input_path, expected_sha, output, *, fmt, split, limit, part_rows, pipeline_schema=False, allow_fixture=False, allow_candidate_sample=False, provenance_records=None):
    from inventory_intake import pretraining_blocker
    reason = pretraining_blocker(source, allow_fixture=allow_fixture)
    require(reason is None, reason or 'source stage check failed')
    validate_registry({"schema_version": 1, "sources": [source]})
    started = time.perf_counter()
    if allow_candidate_sample:
        require(not allow_fixture, "fixture and candidate pilot modes are mutually exclusive")
        check_candidate_pilot(source, expected_sha, fmt, split, limit, part_rows)
    else:
        require(source["status"] == "accepted" or (allow_fixture and source["status"] == "fixture"),
                "source is not accepted; fixture requires --allow-fixture; candidate requires --allow-candidate-sample")
    require(split in SPLITS and fmt in {"jsonl", "parquet"}, "invalid split/format")
    require(isinstance(expected_sha, str) and SHA.fullmatch(expected_sha), "input SHA-256 required")
    require(type(limit) is int and limit > 0 and type(part_rows) is int and part_rows > 0, "positive limit and part-rows required")
    input_path, output = Path(input_path).resolve(), Path(output).absolute()
    require(not output.resolve().is_relative_to((ROOT / 'results').resolve()),
            'raw document outputs must not be written into published results')
    require(not output.exists() and not output.is_symlink(), "output exists; use a new directory")
    require(input_path.is_file() and sha256(input_path) == expected_sha, "input missing or SHA-256 mismatch")
    import pyarrow as pa
    import pyarrow.parquet as pq
    schema = pa.schema([("doc_id", pa.string()), ("pack_id", pa.string()), ("text", pa.string())] +
                       ([("lang_label", pa.string())] if pipeline_schema else []))
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    protect_raw_directory(staging)
    pack = source["pack_id"]
    parts = []
    count = 0
    previous_ordinal = -1
    text_bytes = 0
    try:
        directory = staging / split / pack
        directory.mkdir(parents=True)
        ordinal_field = source["text_mapping"].get("row_ordinal_field")
        fields = source["text_mapping"]["fields"] + ([ordinal_field] if ordinal_field else [])
        provenance_path = staging / 'document_provenance.local.jsonl'
        require(provenance_records is None or (isinstance(provenance_records, list)
                and all(isinstance(r, dict) for r in provenance_records)), 'invalid attribution records')
        provenance_stream = provenance_path.open('x', encoding='utf-8') if provenance_records is not None else None
        rows = input_rows(input_path, fmt, fields, min(part_rows, 4096))
        with_rows = islice(rows, limit)
        try:
            while True:
                batch = []
                for row in islice(with_rows, part_rows):
                    text = extract_text(row, source["text_mapping"])
                    ordinal = row.get(ordinal_field) if ordinal_field else count
                    require(type(ordinal) is int and ordinal >= 0 and ordinal > previous_ordinal,
                            "upstream ordinals must be nonnegative, unique and increasing")
                    previous_ordinal = ordinal
                    record = {"doc_id": doc_id(source, expected_sha, ordinal), "pack_id": pack, "text": text}
                    if provenance_stream:
                        require(count < len(provenance_records), 'missing attribution record')
                        attribution = provenance_records[count]
                        provenance_stream.write(json.dumps({'doc_id': record['doc_id'], 'pack_id': pack,
                            'upstream_row_ordinal': ordinal, 'metadata': attribution},
                            ensure_ascii=False, sort_keys=True) + '\n')
                    if pipeline_schema:
                        record["lang_label"] = source["metadata"]["language"]
                    batch.append(record)
                    count += 1
                    text_bytes += len(text.encode("utf-8"))
                if not batch:
                    break
                relative = f"{split}/{pack}/part-{len(parts):06d}.parquet"
                path = staging / relative
                pq.write_table(pa.Table.from_pylist(batch, schema=schema), path, compression="zstd")
                parts.append({"path": relative, "split": split, "pack_id": pack, "rows": len(batch),
                              "bytes": path.stat().st_size, "sha256": sha256(path)})
        finally:
            rows.close()
            if provenance_stream:
                provenance_stream.close()
        require(count > 0, "no rows converted")
        require(provenance_records is None or len(provenance_records) == count, 'attribution row count mismatch')
        require(sha256(input_path) == expected_sha, "input changed during conversion")
        manifest = {"shards": parts, "total_docs": count}
        if provenance_records is not None:
            manifest['document_provenance'] = {'path': provenance_path.name, 'rows': count,
                                                'sha256': sha256(provenance_path)}
        write_json(staging / "manifest.json", manifest)
        elapsed = max(time.perf_counter() - started, 1e-9)
        write_json(staging / "onboarding_evidence.json", {
            "source": source, "input_sha256": expected_sha, "input_format": fmt, "target_split": split,
            "row_limit": limit, "part_rows": part_rows, "rows": count, "columns": schema.names,
            "manifest_sha256": sha256(staging / "manifest.json"), "pyarrow_version": pa.__version__,
            "doc_id_scheme": ("sha256-source-revision-split-pack-upstream-path-row-v2-provisional"
                              if source.get("upstream_asset_path") else
                              "sha256-source-revision-split-pack-asset-row-v1-provisional"),
            "sample_only": True, "candidate_pilot": allow_candidate_sample,
            "cleaned": False, "production_ready": False,
            "document_provenance_sha256": sha256(provenance_path) if provenance_records is not None else None,
            "document_provenance_rows": count if provenance_records is not None else 0,
            "performance": {"elapsed_seconds": elapsed, "rows_per_second": count / elapsed,
                            "output_text_utf8_bytes": text_bytes,
                            "output_text_mib_per_second": text_bytes / elapsed / (1024 ** 2),
                            "input_asset_bytes": input_path.stat().st_size,
                            "output_parquet_bytes": sum(p["bytes"] for p in parts),
                            "timing_scope": "local conversion including two input hashes and output part hashes; excludes download"},
            "unicode_normalization": "NFC", "unicode_database_version": unicodedata.unidata_version,
            "split_note": ("candidate upstream train prefix only; no training authorization or leakage guarantee"
                           if allow_candidate_sample else
                           "caller supplies an independently approved split; no split/leakage guarantee in v1")})
        require(not output.exists() and not output.is_symlink(), "output appeared during conversion")
        staging.rename(output)
        return {"rows": count, "parts": len(parts), "manifest_sha256": sha256(output / "manifest.json")}
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=ROOT / "sources.json")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate")
    p = sub.add_parser("pack-overlay")
    p.add_argument("--base", type=Path, default=ROOT.parent / "shards/pack_table.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--include-fixtures", action="store_true")
    p = sub.add_parser("preflight")
    p.add_argument("--base", type=Path, default=ROOT.parent / "shards/pack_table.json")
    p.add_argument("--dedup", type=Path, default=ROOT.parent / "dedup/dedup.json")
    p.add_argument("--cleaner", type=Path)
    p.add_argument("--cleaner-sha256")
    p = sub.add_parser("convert")
    p.add_argument("--pack", required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--input-sha256", required=True)
    p.add_argument("--format", choices=["jsonl", "parquet"], required=True)
    p.add_argument("--split", choices=sorted(SPLITS), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, required=True)
    p.add_argument("--part-rows", type=int, default=4096)
    p.add_argument("--pipeline-schema", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--allow-fixture", action="store_true")
    mode.add_argument("--allow-candidate-sample", action="store_true", help="inspection-only pinned candidate Parquet; never training-ready")
    args = parser.parse_args(argv)
    try:
        registry = read_json(args.registry)
        sources = validate_registry(registry)
        if args.command == "validate":
            result = {"registry_valid": True, "sources": len(sources)}
        elif args.command == "pack-overlay":
            check_output(args.out)
            require(args.out.resolve() != args.base.resolve() and not args.out.exists(), "refusing to overwrite table/output")
            result = pack_overlay(registry, read_json(args.base), args.include_fixtures)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False, sort_keys=True)
                f.write("\n")
            result = {"packs": len(result["packs"]), "output": str(args.out), "production_ready": False}
        elif args.command == "preflight":
            require(bool(args.cleaner) == bool(args.cleaner_sha256), "provide both cleaner path and SHA-256, or neither")
            scope = inspect_scope(args.cleaner, args.cleaner_sha256) if args.cleaner else None
            result = preflight(registry, read_json(args.base), read_json(args.dedup), scope)
        else:
            require(args.pack in sources, "pack not in registry")
            result = convert(sources[args.pack], args.input, args.input_sha256, args.out, fmt=args.format,
                             split=args.split, limit=args.limit, part_rows=args.part_rows,
                             pipeline_schema=args.pipeline_schema, allow_fixture=args.allow_fixture,
                             allow_candidate_sample=args.allow_candidate_sample)
        print(json.dumps(result, indent=2))
    except (OnboardingError, OSError, ImportError, json.JSONDecodeError) as exc:
        parser.exit(2, f"B2: {exc}\n")


if __name__ == "__main__":
    main()
