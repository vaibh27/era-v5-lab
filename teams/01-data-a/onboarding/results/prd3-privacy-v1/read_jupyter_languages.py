"""PRD-3 item 3, part B: read B2's three jupyter-scripts packs (Julia, Python, R) by language, for the real-row counts.

  python3 -I -B teams/01-data-a/onboarding/results/prd3-privacy-v1/read_jupyter_languages.py \
      --scan out/prd3-jupyter-lang-scan/scan.json --out out/prd3-real-rows-jupyter

B2 routes the one pinned jupyter-scripts asset into three packs by each record's `lang`. The design, agreed on
patilvijay23/era-v5-lab#98 on 3 Dec, follows the scan's seeded group order (the six groups the real-data pass picks,
then every other group, shuffled with rng_for(974, identity + ':next-groups')):
  python   up to 500 rows of each of the six picked groups, chosen with rng_for(974, identity + ':python:' + group)
  julia, r every row of the language in the groups, in that order, until the language has at least 100 rows;
           with --all, every row of the language in the asset (every group is read)
The groups are read with B2's RangeFile, taking the columns sample_reader reads, under a cap for the one asset
(48 MiB; 448 MiB with --all, since the whole asset's read columns are 437 MB).
Each group's language counts must equal the scan's. The rows are written under --out (its own .gitignore) with a
read_evidence.json, in count_real_rows.py's format, so its --from-rows can count them. No text is committed.
"""
import sys
sys.dont_write_bytecode = True  # importing the onboarding modules must not leave a __pycache__

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import price_real_reads as price  # noqa: E402  (puts B2 on sys.path)
from adapters import RangeFile, TransferBudget, hub_token, hub_url  # noqa: E402
from output_safety import protect_raw_directory  # noqa: E402
from stratified_sampling import rng_for  # noqa: E402

SOURCE_PACK = "b2-starcoderdata-jupyter-jupyter-scripts-dedup-filtered"
LANGUAGES = {"python": "python", "julia": "julia", "r": "R"}  # B2 pack suffix -> the `lang` value, as the scan found it
MIN_ROWS, PYTHON_ROWS_PER_GROUP, ASSET_MIB = 100, price.ROWS_PER_GROUP, 48


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--all", action="store_true", help="every Julia and R row in the asset")
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit("use a fresh --out directory")
    min_rows, asset_mib = (float("inf"), 448) if args.all else (MIN_ROWS, ASSET_MIB)
    scan = json.loads(args.scan.read_text(encoding="utf-8"))
    source, pack, catalog_name = price.catalog_entries()[SOURCE_PACK]
    path, field = scan["asset"], scan["field"]
    if (path, scan["revision"]) != (pack["asset_paths"][0], source["revision"]):
        raise SystemExit("the scan is not of the pinned asset")
    identity = source["hub_id"] + source["revision"] + path
    order = [g["row_group"] for g in scan["groups"]]
    expected = {g["row_group"]: g["lang"] for g in scan["groups"]}
    plan = {"python": list(scan["picked_groups"])}
    for suffix in ("julia", "r"):
        total, groups = 0, []
        for g in order:
            if total >= min_rows:
                break
            groups.append(g)
            total += expected[g].get(LANGUAGES[suffix], 0)
        plan[suffix] = groups
    to_read = [g for g in order if any(g in groups for groups in plan.values())]
    fields = pack["text_mapping"]["fields"]

    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    protect_raw_directory(args.out)
    (args.out / "rows").mkdir()
    budget = TransferBudget(asset_mib * 1024 * 1024)
    rows = {suffix: [] for suffix in LANGUAGES}
    with RangeFile(hub_url(source["hub_id"], source["revision"], path), asset_mib * 1024 * 1024, budget,
                   token=hub_token()) as raw:
        with pq.ParquetFile(raw) as reader:
            names = set(reader.schema_arrow.names)
            columns = sorted(set(fields) | (price.PROVENANCE & names) | {field})
            sizes = [reader.metadata.row_group(i).num_rows for i in range(reader.metadata.num_row_groups)]
            for g in to_read:  # whole row groups; rows are filtered by language in Arrow
                table = reader.read_row_group(g, columns=columns)
                found = {str(v["values"]): v["counts"] for v in pc.value_counts(table.column(field)).to_pylist()}
                if found != expected[g]:
                    raise SystemExit(f"row group {g}: language counts differ from the scan")
                offset = sum(sizes[:g])
                for suffix, value in LANGUAGES.items():
                    if g not in plan[suffix]:
                        continue
                    index = pc.indices_nonzero(pc.equal(table.column(field), value)).to_pylist()
                    if suffix == "python":
                        rng = rng_for(price.SEED, f"{identity}:python:{g}")
                        index = sorted(rng.sample(index, min(PYTHON_ROWS_PER_GROUP, len(index))))
                    for i, record in zip(index, table.take(index).to_pylist()):
                        text = "\n\n".join(str(record[f]) for f in fields if record.get(f))
                        rows[suffix].append((hashlib.sha256(f"{identity}:{offset + i}".encode()).hexdigest()[:16], text))
            transferred = raw.transferred
    evidence = []
    for suffix, items in rows.items():
        pack_id = f"{SOURCE_PACK}-{suffix}"
        out = args.out / "rows" / f"{pack_id}.jsonl"
        with open(out, "w", encoding="utf-8") as stream:
            for key, text in items:
                stream.write(json.dumps({"key": key, "text": text}, ensure_ascii=False) + "\n")
        evidence.append({
            "pack_id": pack_id, "group": "issues-notebooks", "read": True, "hub_id": source["hub_id"],
            "revision": source["revision"], "catalog": catalog_name, "listing": "catalog list (one pinned asset)",
            "row_groups": {path: plan[suffix]}, "matches_b2_record": None, "rows": len(items),
            "lang_value": LANGUAGES[suffix], "design": "python: up to 500 seeded rows from each picked group; "
            + ("julia and r: every row in the asset" if args.all else
               f"julia and r: every row, groups in the scan's seeded order, until at least {MIN_ROWS} rows"),
            # one read of the asset serves all three packs; its bytes are recorded once, on the python pack
            "remote_bytes_read": transferred if suffix == "python" else 0, "shared_read_bytes": transferred,
            "rows_file_sha256": hashlib.sha256(out.read_bytes()).hexdigest()})
    (args.out / "read_evidence.json").write_text(json.dumps(evidence, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"asset": path, "groups_read": to_read, "bytes_transferred": transferred,
                      "rows": {e["pack_id"]: e["rows"] for e in evidence},
                      "groups_per_language": {s: len(plan[s]) for s in plan}}, indent=1))


if __name__ == "__main__":
    main()
