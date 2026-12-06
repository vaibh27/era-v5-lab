"""PRD-3 item 3, part B, real-data pass, step 0: read Parquet footers only, to price the real reads.

  python3 -I -B teams/01-data-a/onboarding/results/prd3-privacy-v1/price_real_reads.py --out out/prd3-real-reads-price

For each pack the real pass will read, this picks the assets and row groups with B2's own seeded functions
(stratified_sampling.rng_for and spread, seed 974): up to three assets per pack, and enough groups for six per pack
(two per asset when there are three assets, which are the groups B2's seeded samples read). It then reads each chosen
asset's Parquet footer through B2's RangeFile, which counts every byte, and reports the compressed size of the columns
sample_reader would read in each chosen group. No row is read, and nothing is written outside --out.

Where validation.json records the assets and groups B2 chose for a pack, the picks are checked against it.
Gated sources use the saved Hub login (adapters.hub_token); no terms are accepted by this script. A pack that cannot
be read (for example, access not yet granted) is reported as an error, and the others go on.
"""
import sys
sys.dont_write_bytecode = True  # importing the onboarding modules must not leave a __pycache__

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
B2 = HERE.parents[1]
sys.path.insert(0, str(B2))
from adapters import AdapterError, RangeFile, TransferBudget, hub_token, hub_url  # noqa: E402
from integration_proposal import EXPERIMENT_PACKS, MARKUP_SYNTAXES  # noqa: E402
from stratified_sampling import rng_for, spread  # noqa: E402

SEED, ASSETS, GROUPS_PER_PACK, ROWS_PER_GROUP = 974, 3, 6, 500
FOOTER_MIB, TOTAL_MIB = 8, 256  # caps for footer reads only
RESULTS = B2 / "results"
CATALOGS = [RESULTS / p for p in ("bigcode-authorized-9fc30b57/source_catalog.json", "batch-43854e40/source_catalog.json",
                                  "opc-078e4bc1/source_catalog.json", "broader-local-v1/source_catalog.json")]
DECISIONS = RESULTS / "cleaning-decisions-v2/pack_cleaning_decisions.csv"
VALIDATION = RESULTS / "integration-proposal-v1/validation.json"
PROVENANCE = {'metadata', 'url', 'username', 'user_url', 'source', 'license', 'licenses', 'repo_name', 'path',
              'language', 'lang', 'ext', 'id', 'blob_id', 'hexsha', 'repo', 'issue_id',
              'issue_number', 'max_stars_repo_path', 'max_stars_repo_name', 'max_stars_repo_licenses'}  # sample_reader's
MARKUP = sorted(p for p, s in EXPERIMENT_PACKS.items() if s in MARKUP_SYNTAXES)
ISSUES_NOTEBOOKS = ["b2-starcoderdata-github-issues", "b2-starcoderdata-jupyter-jupyter-structured-clean-dedup",
                    "b2-starcoderdata-jupyter-jupyter-scripts-dedup-filtered",
                    "b2-starcoder2data-extras-issues-kaggle-issues", "b2-starcoder2data-extras-issues-kaggle-kaggle",
                    "b2-issues-kaggle-notebooks-issues", "b2-the-stack-github-issues"]
NUMBERED = re.compile(r"^(?P<head>.*-)(?P<i>\d{5})-of-(?P<n>\d{5})\.parquet$")


def catalog_entries():
    """pack_id -> (source, pack) from the first catalog that lists it."""
    found = {}
    for path in CATALOGS:
        for source in json.loads(path.read_text(encoding="utf-8"))["sources"]:
            for pack in source["packs"]:
                found.setdefault(pack["pack_id"], (source, pack, path.parent.name))
    return found


def asset_list(pack):
    """The pack's Parquet assets: the catalog's list, or every file of a numbered set named like its one asset."""
    if pack.get("asset_paths"):
        return sorted(set(pack["asset_paths"])), "catalog list"
    path = pack["asset_path"]
    m = NUMBERED.match(path)
    if not m:
        return [path], "single pinned asset"
    n = int(m["n"])
    return [f"{m['head']}{i:05d}-of-{m['n']}.parquet" for i in range(n)], f"numbered set of {n}"


def recorded_picks():
    """pack_id -> (selected assets, {asset: row groups}) wherever validation.json records them."""
    out = {}

    def walk(node):
        if isinstance(node, dict):
            if "pack_id" in node and "selected_assets" in node and "assets_read" in node:
                out[node["pack_id"]] = (node["selected_assets"],
                                        {a["asset"]: a["row_groups"] for a in node["assets_read"]})
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
    walk(json.loads(VALIDATION.read_text(encoding="utf-8")))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    if out.exists():
        raise SystemExit("use a fresh --out directory")
    with open(DECISIONS, encoding="utf-8", newline="") as stream:
        english = [r["pack_id"] for r in csv.DictReader(stream) if r["proposed_profile"] == "english-shared-v1"]
    targets = [("markup", p) for p in MARKUP] + [("issues-notebooks", p) for p in ISSUES_NOTEBOOKS] + \
        [("english", p) for p in english]
    catalog, recorded = catalog_entries(), recorded_picks()
    budget = TransferBudget(TOTAL_MIB * 1024 * 1024)
    import pyarrow.parquet as pq
    rows = []
    for group, pack_id in targets:
        if pack_id not in catalog:
            rows.append(dict(group=group, pack_id=pack_id, status="error: not in any catalog"))
            continue
        source, pack, catalog_name = catalog[pack_id]
        if not pack.get("asset_paths") and not pack.get("asset_path"):
            rows.append(dict(group=group, pack_id=pack_id, hub_id=source["hub_id"], catalog=catalog_name,
                             status="error: no Hub asset; " + "; ".join(pack.get("blockers", []))))
            continue
        paths, listing = asset_list(pack)
        chosen = spread(paths, min(ASSETS, len(paths)), rng_for(SEED, source["hub_id"] + source["revision"] + pack_id))
        per_asset = -(-GROUPS_PER_PACK // len(chosen))
        fields = pack["text_mapping"]["fields"]
        gated = bool(source.get("authenticated_read")) or source.get("hub_gated") not in (None, False, "false")
        base = dict(group=group, pack_id=pack_id, hub_id=source["hub_id"], revision=source["revision"],
                    catalog=catalog_name, listing=listing, gated=gated)
        picks = {}
        try:
            token = hub_token() if gated else None
            for path in chosen:
                with RangeFile(hub_url(source["hub_id"], source["revision"], path), FOOTER_MIB * 1024 * 1024, budget,
                               token=token) as raw:
                    with pq.ParquetFile(raw) as reader:
                        meta = reader.metadata
                        names = set(reader.schema_arrow.names)
                        columns = set(fields) | (PROVENANCE & names)
                        sizes = [meta.row_group(i).num_rows for i in range(meta.num_row_groups)]
                        groups = spread([i for i, n in enumerate(sizes) if n], per_asset,
                                        rng_for(SEED, source["hub_id"] + source["revision"] + path))
                        for g in groups:
                            rg = meta.row_group(g)
                            read = sum(rg.column(c).total_compressed_size for c in range(rg.num_columns)
                                       if rg.column(c).path_in_schema.split(".")[0] in columns)
                            rows.append(dict(base, status="ok", asset=path, row_group=g, group_rows=sizes[g],
                                             rows_taken=min(ROWS_PER_GROUP, sizes[g]),
                                             read_column_bytes=read, footer_bytes=raw.transferred,
                                             fields_present=set(fields) <= names))
                        picks[path] = groups
        except (AdapterError, OSError, ValueError) as exc:
            rows.append(dict(base, status=f"error: {type(exc).__name__}: {str(exc)[:160]}"))
            continue
        if pack_id in recorded:
            assets_b2, groups_b2 = recorded[pack_id]
            same = sorted(assets_b2) == sorted(chosen) and all(groups_b2.get(a) == g for a, g in picks.items())
            for r in rows:
                if r.get("pack_id") == pack_id and r.get("status") == "ok":
                    r["matches_b2_record"] = same

    out.mkdir(parents=True)
    fields = sorted({k for r in rows for k in r})
    with open(out / "price.csv", "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    totals = {}
    for r in rows:
        t = totals.setdefault(r["group"], {"packs": set(), "errors": [], "read_column_bytes": 0, "rows_taken": 0,
                                           "footer_bytes": 0})
        t["packs"].add(r["pack_id"])
        if r["status"] != "ok":
            t["errors"].append(f"{r['pack_id']}: {r['status']}")
        else:
            t["read_column_bytes"] += r["read_column_bytes"]
            t["rows_taken"] += r["rows_taken"]
    for r in {(x["pack_id"], x.get("asset")): x for x in rows if x["status"] == "ok"}.values():
        totals[r["group"]]["footer_bytes"] += r["footer_bytes"]
    mismatched = sorted({r["pack_id"] for r in rows if r.get("matches_b2_record") is False})
    print(json.dumps({"seed": SEED, "footer_bytes_transferred": budget.reserved,
                      "groups": {k: dict(v, packs=len(v["packs"])) for k, v in totals.items()},
                      "picks_differ_from_b2_record": mismatched}, indent=1))


if __name__ == "__main__":
    main()
