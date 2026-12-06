"""PRD-3 item 3, part B: where the Julia, Python and R rows of jupyter-scripts sit, read from its `lang` column only.

  python3 -I -B teams/01-data-a/onboarding/results/prd3-privacy-v1/scan_jupyter_languages.py --out out/prd3-jupyter-lang-scan

B2 routes the one pinned jupyter-scripts asset into three packs by each record's `lang`. TEJASKUMAR-REDDY-J asked
(patilvijay23/era-v5-lab#98, 3 Dec) for the same row groups filtered by language, taking the next seeded group when a
language is short. This scan prices that before any text is read:
  - the same six row groups the real-data pass picks (stratified_sampling.spread, seed 974), then every other non-empty
    group in a seeded order (random.Random from rng_for(974, identity + ":next-groups"));
  - for each group, the rows of each `lang` value, read from the `lang` column chunk alone;
  - for each language, how many groups in that order reach 100, 500 and 3,000 rows, and the compressed bytes of the
    columns a text read of those groups would take.
The `lang` chunks are priced from the footer first; the scan stops if they exceed --cap-mib. No text is read. The
output, under --out, holds counts and byte sizes only.
"""
import sys
sys.dont_write_bytecode = True  # importing the onboarding modules must not leave a __pycache__

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import price_real_reads as price  # noqa: E402  (puts B2 on sys.path)
from adapters import RangeFile, TransferBudget, hub_token, hub_url  # noqa: E402
from stratified_sampling import rng_for, spread  # noqa: E402

PACK = "b2-starcoderdata-jupyter-jupyter-scripts-dedup-filtered"
THRESHOLDS = (100, 500, 3000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cap-mib", type=int, default=16, help="the most the footer and lang chunks may transfer")
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit("use a fresh --out directory")
    source, pack, _ = price.catalog_entries()[PACK]
    paths, _ = price.asset_list(pack)
    if len(paths) != 1:
        raise SystemExit(f"expected the one pinned asset, found {len(paths)}")
    path = paths[0]
    field = pack["routing"]["programming_language_field"]
    identity = source["hub_id"] + source["revision"] + path
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    budget = TransferBudget(args.cap_mib * 1024 * 1024)
    with RangeFile(hub_url(source["hub_id"], source["revision"], path), args.cap_mib * 1024 * 1024, budget,
                   token=hub_token()) as raw:
        with pq.ParquetFile(raw) as reader:
            meta, names = reader.metadata, set(reader.schema_arrow.names)
            read_columns = set(pack["text_mapping"]["fields"]) | (price.PROVENANCE & names)
            sizes = [meta.row_group(i).num_rows for i in range(meta.num_row_groups)]
            nonempty = [i for i, n in enumerate(sizes) if n]
            picked = spread(nonempty, price.GROUPS_PER_PACK, rng_for(price.SEED, identity))
            rest = [g for g in nonempty if g not in picked]
            rng_for(price.SEED, identity + ":next-groups").shuffle(rest)
            order = picked + rest

            def chunk_bytes(g, wanted):
                rg = meta.row_group(g)
                return sum(rg.column(c).total_compressed_size for c in range(rg.num_columns)
                           if rg.column(c).path_in_schema.split(".")[0] in wanted)
            lang_bytes = sum(chunk_bytes(g, {field}) for g in order)
            footer_bytes = raw.transferred
            if footer_bytes + lang_bytes > args.cap_mib * 1024 * 1024:
                raise SystemExit(f"the {field} chunks need {lang_bytes} bytes after a {footer_bytes}-byte footer; "
                                 f"over --cap-mib {args.cap_mib}")
            groups = []
            for g in order:  # one column chunk per row group; values are counted in Arrow, not per row
                counts = pc.value_counts(reader.read_row_group(g, columns=[field]).column(0).combine_chunks())
                groups.append({"row_group": g, "rows": sizes[g], "picked": g in picked,
                               "text_read_bytes": chunk_bytes(g, read_columns),
                               "lang": {str(v["values"]): v["counts"] for v in counts.to_pylist()}})
            transferred = raw.transferred
    languages = sorted({k for grp in groups for k in grp["lang"]})
    reach = {}
    for lang in languages:
        cumulative, read_bytes, hits = 0, 0, {}
        for k, grp in enumerate(groups, 1):
            cumulative += grp["lang"].get(lang, 0)
            read_bytes += grp["text_read_bytes"]
            for t in THRESHOLDS:
                if cumulative >= t and str(t) not in hits:
                    hits[str(t)] = {"groups": k, "text_read_bytes": read_bytes}
        reach[lang] = {"rows_in_asset": cumulative, "rows_in_picked_groups": sum(g["lang"].get(lang, 0) for g in groups
                                                                                 if g["picked"]),
                       "reached": hits}
    summary = {"pack_id": PACK, "asset": path, "revision": source["revision"], "field": field, "seed": price.SEED,
               "row_groups": len(nonempty), "rows": sum(sizes), "picked_groups": picked,
               "order": "picked groups, then the rest shuffled by rng_for(seed, identity + ':next-groups')",
               "bytes_transferred": transferred, "footer_bytes": footer_bytes, "lang_chunk_bytes": lang_bytes,
               "text_read_bytes_whole_asset": sum(g["text_read_bytes"] for g in groups), "languages": reach}
    args.out.mkdir(parents=True)
    (args.out / "scan.json").write_text(json.dumps(dict(summary, groups=groups), indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
