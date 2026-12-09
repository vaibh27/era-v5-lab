"""R3 (TSAI, 3 Dec): per-part invariants of a pipeline run, checked before raw data may be deleted.

  python -I teams/01-data-a/pipeline/part_invariants.py --run <run dir> --inventory <expected_inventory.json> --out <dir>
         [--clean <dir>] [--ledger <dir>] [--shards <dir>]
  python -I teams/01-data-a/pipeline/part_invariants.py --store <synced store> --queue <queue.jsonl> --out <dir>
         [--drop-list <drop_list.csv> [--stamped]] [--expect-pins <pins.json>] [--run-of-record <run>] [--no-hash-files]
                                                                                             # a streamed run (Capstone 6)

For every raw part, from what the stages wrote (nothing is recomputed from text):

ROWS   rows in = rows written to shards + rows dropped + rows excluded, with every reason named.
       Dropped (the pipeline removed the document):
         clean:<rule id>      the cleaner's drops, from the part's cleaning report (rule_counts[rule]["drop"])
         dedup:<rule>         dedup removed the copy (ledger dedup_role), by the ledger's dedup_match_rule (H1, H2,
                              H3; dedup:removed when the ledger has no rule)
         f2:dropped, f2:error F2 dropped it, or failed on it (ledger f2_action)
         shard:<why>          the shard writer left it out: secret, empty, special, roundtrip, oversize
       Excluded (held-out data kept out of the shards on purpose, not a cleaning drop):
         shard:not_sharded    a part in a folder the shard stage's --split leaves out (heldout with --split train)
         shard:not_in_slice   a held-out document outside the validation slice. Only with validation_fraction below 1,
                              only for heldout parts, and the count must equal the slice recomputed from the ledger's
                              doc ids (shards/validation_slice.py). An unexplained gap is a failure, never a slice.
       Two sources must agree at each step: the cleaning report and the ledger (rows in, cleaner drops), the ledger and
       the shard summary (rows that reached the final part), and the summary's docs, left-out counts and rows read.
       The cleaner charges a dropped document to exactly one rule (its _run stops at the first drop), so the drops per
       rule must add up to the report's drop count.
TOKENS tokens in the part's shards = the sum of per-document tokens: shards_summary.json's tokens for the part = the sum
       of its shard entries = the sum of n_tokens over the part's rows in the shards' docs.parquet, and the part's doc
       count = those rows. Per shard: the .bin header is checked by G6's own dataio.loader.open_shard (magic, version 2,
       count > 0, size = 1,024 + 4 x count), and the manifest's token_count = the sum of its docs' n_tokens = that count
       = the index's last offset, payload_bytes = the file size, and doc_count = the docs rows = index entries - 1.
DROP LIST (--drop-list, R2's global drop_list.csv; R3 follow-up): shards are not rewritten, the loader leaves the listed
       documents out when it reads them. So the list is a second balance on top of the written documents, per part:
       written = served + drop_list:H1 + drop_list:H2 + drop_list:licence (the list's own reason column). Every listed copy
       must be a written document of its part (the loader's "unmatched" error); rows of a part that has no shard (not
       sharded, emptied) are counted apart (drop_list_rows_without_shard), and a row naming no part of the run fails.
       The run block records the list's sha256 (the loader's identity of it; R7's reconcile names the same one).
COVERAGE every part named anywhere must be everywhere: the ledger, the cleaning reports on disk, the clean job's
       job_summary.json (no errors, every expected part completed), shards_summary.json, and, with --inventory, the
       expected inventory (inventory_check.py: the same parts and packs, raw sha256 and rows, input manifest, listed
       shard status). A part that failed, was skipped or is missing anywhere fails.

STREAMED RUN (--store, --queue): the same balances for a run made by stream_v1.py with Team 1's stages, read from what
       each part uploaded (its part manifest, shards_summary.json, shards and done marker); see check_store. There is
       no ledger: the part manifest's clean summary (rows, actions, drops by rule) and F2 record take its place.

INPUT (defaults under --run, as run_pipeline.py lays a run out)
  --clean      <run>/clean: reports/<split>/<pack>/<part>.json and job_summary.json (clean_job.py)
  --ledger     <run>/ledger: <split>/<pack>.parquet and ledger_summary.json (ledger.py, mode B: one row per raw document)
  --shards     <run>/shards: shards_summary.json, <shard_id>.json, .bin, .idx.npy, .docs.parquet (run_shards.py)
  --inventory  the run's expected inventory. With --run, its sha256 must be the one <run>/pipeline_manifest.json records.
               Without it the report can pass, but s3_readback.py --gate refuses it: deletion needs the inventory.

OUTPUT  <out>/part_invariants.json (per part: the counts by reason, tokens, PASS or the problems; totals; "run": the
        shard folder's identity as s3_readback.shard_identity gives it (summary sha256, manifest-list sha256, shard ids)
        and the sha256 of the clean job summary, ledger summary and inventory it was checked against; the sha256 of
        this file) and <out>/part_invariants.csv (one row per part). Counts and IDs only, never text.
EXIT    0 when every part and shard passes, 1 otherwise (after writing the outputs).

Columns are counted with pyarrow group_by; only held-out doc ids of a sliced run are looked at one by one. Only the
.bin header and the memory-mapped index of each shard are read, never its payload.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "shards", HERE.parents[1] / "06-performance"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import inventory_check  # noqa: E402
import s3_readback  # noqa: E402  (shard_identity: what binds this report and the S3 receipt to one shard folder)
import provenance  # noqa: E402  (F2_NOT_RUN, for a streamed run's part manifests)
from validation_slice import VALIDATION_SEED, in_slice  # noqa: E402

SHARD_DONE = ("written", "empty", "all_left_out", "not_sharded")
LEFT_OUT = ("secret", "empty", "special", "roundtrip", "oversize")  # shard_writer.LEFT_OUT (tested equal), plus not_in_slice
BATCH_ROWS = 1 << 16  # ledger rows read at a time
SPLITS = {"train": ("train",), "validation": ("heldout",), "all": ("train", "heldout")}  # as run_shards.py --split
EXCLUDED = ("shard:not_sharded", "shard:not_in_slice")  # held out on purpose, not dropped


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).is_file() else None


def ledger_counts(ledger_dir, sliced=None):
    """{raw part key "<split>/<pack>/<file>": Counter of outcomes}, {final part key: rows that reached it} and, with
    sliced = (seed, fraction), {heldout final part key: rows outside the validation slice}.

    The outcome is the ledger's own "final" column (kept, dropped_by_clean, removed_by_dedup, dropped_by_f2, f2_error),
    cross-checked with the stage columns and final_part: a kept row must be in a final part, any other row must not, and
    each drop must show in its stage's column."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    by_part, final_rows, outside = defaultdict(Counter), Counter(), Counter()
    files = sorted(Path(ledger_dir).glob("*/*.parquet"))
    if not files:
        raise SystemExit(f"part_invariants: no ledger parts under {ledger_dir}")
    columns = ["split", "part", "final", "clean_action", "dedup_role", "f2_action", "final_part"]
    for path in files:
        pf = pq.ParquetFile(path)
        rule = ["dedup_match_rule"] if "dedup_match_rule" in pf.schema_arrow.names else []
        for batch in pf.iter_batches(batch_size=BATCH_ROWS, columns=columns + rule + (["pack_id", "doc_id"] if sliced else [])):
            table = pa.Table.from_batches([batch])
            table = table.append_column("in_final", pc.is_valid(table["final_part"]))
            grouped = table.group_by(columns[:6] + rule + ["in_final"]).aggregate([("split", "count")])
            for row in grouped.to_pylist():
                by_part[f"{row['split']}/{row['part']}"][_outcome(row)] += row["split_count"]
            kept = table.filter(table["in_final"])
            for row in kept.group_by(["split", "final_part"]).aggregate([("part", "count")]).to_pylist():
                final_rows[f"{row['split']}/{row['final_part']}"] += row["part_count"]
            if sliced:
                held = kept.filter(pc.equal(kept["split"], "heldout")).select(["final_part", "pack_id", "doc_id"]).to_pylist()
                seed, fraction = sliced
                for r in held:  # ponytail: one hash per held-out doc; held-out is ~1% of a run
                    if not in_slice(seed, r["pack_id"], r["doc_id"], fraction):
                        outside[f"heldout/{r['final_part']}"] += 1
    return by_part, final_rows, outside


OUTCOMES = {  # ledger "final" -> (reason, the stage column that must show it)
    "dropped_by_clean": ("clean_drop", lambda r: r["clean_action"] == "drop"),
    "removed_by_dedup": ("dedup:removed", lambda r: r["dedup_role"] == "removed"),
    "dropped_by_f2": ("f2:dropped", lambda r: r["f2_action"] == "dropped"),
    "f2_error": ("f2:error", lambda r: r["f2_action"] == "error"),
}


def _outcome(row):
    final, in_final = row["final"], row["in_final"]
    if final == "kept":
        return "final" if in_final else "inconsistent: kept but in no final part"
    if final in OUTCOMES:
        reason, shown = OUTCOMES[final]
        if in_final:
            return f"inconsistent: {final} but in a final part"
        if final == "removed_by_dedup" and row.get("dedup_match_rule"):
            reason = f"dedup:{row['dedup_match_rule']}"
        return reason if shown(row) else f"inconsistent: {final} but its stage column does not say so"
    return f"inconsistent: unknown ledger outcome {final!r}"


def shard_checks(shards_dir, manifest_paths, wanted=None):
    """Per-shard token and doc identities; returns ({shard_id: tokens by input_part}, {shard_id: docs by part}, problems)."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from dataio.loader import open_shard  # G6's own header check: magic, version 2, count > 0, size
    tokens_by, docs_by, problems, seen, found = {}, {}, [], set(), Counter()
    for mpath in manifest_paths:
        m = _read_json(mpath)
        sid = m["shard_id"]
        seen.add(sid)
        base = mpath.with_suffix("")
        bin_path, idx_path, docs_path = (base.parent / (base.name + s) for s in (".bin", ".idx.npy", ".docs.parquet"))
        missing = [p.name for p in (bin_path, idx_path, docs_path) if not p.is_file()]
        if missing:
            problems.append(f"shard {sid}: missing {', '.join(missing)}")
            continue
        try:
            header_count = len(open_shard(bin_path))  # a memmap: the payload is not read
        except ValueError as e:
            problems.append(f"shard {sid}: {bin_path.name} rejected by dataio.loader.open_shard: {str(e).rsplit(': ', 1)[-1]}")
            header_count = None
        if m.get("payload_bytes") != bin_path.stat().st_size:
            problems.append(f"shard {sid}: payload_bytes {m.get('payload_bytes')} != {bin_path.name} size {bin_path.stat().st_size}")
        try:  # a truncated or unreadable file names its shard; the report is still written
            docs = pq.read_table(docs_path, columns=["input_part", "n_tokens"] + (["doc_id"] if wanted else []))
            index = np.load(idx_path, mmap_mode="r")
        except Exception as e:
            problems.append(f"shard {sid}: its .idx.npy or .docs.parquet cannot be read ({type(e).__name__})")
            continue
        doc_tokens = pc.sum(docs["n_tokens"]).as_py() or 0
        checks = {"manifest token_count": m.get("token_count"), "sum of docs n_tokens": doc_tokens,
                  ".bin header count": header_count, "index last offset": int(index[-1]) if len(index) else None}
        if len(set(checks.values())) != 1:
            problems.append(f"shard {sid}: token counts disagree: " + ", ".join(f"{k} = {v}" for k, v in checks.items()))
        if not (m.get("doc_count") == docs.num_rows == len(index) - 1):
            problems.append(f"shard {sid}: doc counts disagree: manifest {m.get('doc_count')}, docs.parquet {docs.num_rows}, "
                            f"index entries - 1 = {len(index) - 1}")
        grouped = docs.group_by("input_part").aggregate([("n_tokens", "sum"), ("n_tokens", "count")]).to_pylist()
        tokens_by[sid] = {g["input_part"]: g["n_tokens_sum"] for g in grouped}
        docs_by[sid] = {g["input_part"]: g["n_tokens_count"] for g in grouped}
        if wanted:  # the written copies of the doc_ids the drop list names, per part
            for g in grouped:
                ids = wanted.get(g["input_part"])
                if ids:
                    part = docs.filter(pc.equal(docs["input_part"], g["input_part"]))
                    hit = part.filter(pc.is_in(part["doc_id"], value_set=pa.array(sorted(ids))))
                    found.update((g["input_part"], d) for d in hit.column("doc_id").to_pylist())
    return tokens_by, docs_by, seen, problems, found


def shard_stage(key, entry, reached, settings, outside, tokens_by, docs_by):
    """The shard stage of one part, against its shards_summary.json entry: (reasons, written docs, written tokens, problems).
    reached: the rows of the final part; outside: the rows outside the validation slice recomputed from the doc ids (None
    when the run is not sliced); tokens_by, docs_by: shard_checks' per-shard counts by input part."""
    split = key.split("/", 1)[0]
    sharded = SPLITS.get(settings.get("split", "train")) or ()
    fraction = float(settings.get("validation_fraction", 1.0))
    reasons, part_problems = Counter(), []
    written_docs = written_tokens = 0
    if entry is None:
        part_problems.append(f"not in shards_summary.json ({reached} final row(s))")
        return reasons, written_docs, written_tokens, part_problems
    status = entry.get("status")
    if status not in SHARD_DONE:
        part_problems.append(f"shard status {status}: {entry.get('reason', '')}".strip())
    elif status == "not_sharded":
        if sharded and split in sharded:
            part_problems.append(f"not_sharded, but --split {settings.get('split', 'train')} shards the {split} parts")
        else:
            reasons["shard:not_sharded"] = reached
    else:
        raw_left = entry.get("left_out") or {}
        odd = {k: v for k, v in raw_left.items() if k not in LEFT_OUT + ("not_in_slice",)
               or not isinstance(v, int) or isinstance(v, bool) or v < 0}
        if odd:
            part_problems.append(f"shard summary left_out has an unknown reason or a count that is not a whole number "
                                 f">= 0: {odd}")
        left = {k: v for k, v in raw_left.items() if k not in odd and v}
        not_in_slice = left.pop("not_in_slice", 0)
        reasons.update({f"shard:{k}": v for k, v in left.items()})
        written_docs, written_tokens = entry.get("docs", 0), entry.get("tokens", 0)
        if entry.get("rows_in_part") not in (None, reached) or (status == "written" and entry.get("rows_read") != reached):
            part_problems.append(f"final rows: ledger {reached}, shard summary rows_in_part {entry.get('rows_in_part')}, "
                                 f"rows_read {entry.get('rows_read')}")
        if entry.get("truncated"):
            part_problems.append("shard summary marks the part truncated")
        if split == "heldout" and outside is not None:
            if not_in_slice != outside:
                part_problems.append(f"not_in_slice: shard summary {not_in_slice}, recomputed from the ledger's doc ids "
                                     f"{outside} (fraction {fraction})")
            reasons["shard:not_in_slice"] = not_in_slice
        elif not_in_slice:
            part_problems.append(f"not_in_slice {not_in_slice}, but the part was not sliced "
                                 f"({split}, validation_fraction {fraction})")
        gap = reached - written_docs - sum(left.values()) - not_in_slice
        if gap:
            part_problems.append(f"shard stage: {reached} final rows != {written_docs} written + {sum(left.values())} "
                                 f"left out + {not_in_slice} not in slice")
        shard_ids = [x["shard_id"] for x in entry.get("shards", [])]
        if sum(x.get("tokens", 0) for x in entry.get("shards", [])) != written_tokens \
                or sum(x.get("docs", 0) for x in entry.get("shards", [])) != written_docs:
            part_problems.append("shard summary: the part's tokens or docs are not the sum of its shard entries")
        disk_tokens = sum(tokens_by.get(s, {}).get(key, 0) for s in shard_ids)
        disk_docs = sum(docs_by.get(s, {}).get(key, 0) for s in shard_ids)
        if (disk_tokens, disk_docs) != (written_tokens, written_docs):
            part_problems.append(f"tokens in shards: summary {written_tokens} tokens / {written_docs} docs, "
                                 f"docs.parquet {disk_tokens} tokens / {disk_docs} docs")
        elsewhere = sorted(s for s, parts_ in tokens_by.items() if key in parts_ and s not in shard_ids)
        if elsewhere:
            part_problems.append(f"documents of the part in shards the summary does not list for it: {elsewhere}")
    return reasons, written_docs, written_tokens, part_problems


def drop_list_rows(path):
    """{part key: Counter(reason)} and {(part key, doc_id): copies} from global_dedup.py's drop_list.csv (pack_id, split, part,
    row_in_part, doc_id, reason, ...). Copies: distinct row_in_part values, as the loader counts them."""
    import csv
    reasons, copies = defaultdict(Counter), defaultdict(set)
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = f"{r['split']}/{r['part'].replace(chr(92), '/')}"
            if (r["row_in_part"]) not in copies[(key, r["doc_id"])]:
                reasons[key][r.get("reason") or "unknown"] += 1
            copies[(key, r["doc_id"])].add(r["row_in_part"])
    return reasons, {k: len(v) for k, v in copies.items()}


def clean_coverage(clean_dir):
    """({part: report path} of the reports on disk, problems with the clean job's job_summary.json)."""
    reports = {p.relative_to(clean_dir / "reports").as_posix()[:-len(".json")]: p
               for p in sorted((clean_dir / "reports").glob("*/*/*.json"))}
    problems, job = [], clean_dir / "job_summary.json"
    if not job.is_file():
        return reports, ["clean: no job_summary.json, so the parts the clean job expected are not known"]
    s = _read_json(job)
    if s.get("errors"):
        problems.append(f"clean: job_summary.json records {s.get('errors')} error(s)")
    if s.get("completed_parts") != s.get("expected_parts"):
        problems.append(f"clean: completed_parts {s.get('completed_parts')} != expected_parts {s.get('expected_parts')}")
    named = {p.get("part") for p in s.get("parts") or []}
    if named != set(reports) or len(named) != s.get("expected_parts"):
        problems.append(f"clean: job_summary.json names {len(named)} part(s), expects {s.get('expected_parts')}, "
                        f"{len(reports)} report(s) on disk; differ: {sorted(named ^ set(reports))[:5]}")
    return reports, problems


def inventory_problems(inventory, clean_dir, ledger_dir, shards_dir, run_manifest):
    """(the inventory or None, problems): inventory_check.py's checks of this run, and the run's recorded inventory."""
    recorded = (_read_json(run_manifest).get("inventory") or {}) if run_manifest and Path(run_manifest).is_file() else {}
    if inventory is None:
        return None, ([f"the run records an expected inventory ({recorded.get('file')}); give --inventory"]
                      if recorded.get("sha256") else [])
    try:
        inv = inventory_check.load(inventory)
        report = inventory_check.check(inv, ledger=ledger_dir, shards=shards_dir, cleaned=clean_dir)
    except inventory_check.Stop as e:
        return None, [f"inventory: {e}"]
    problems = [f"{c['check']}: {c['detail']}" for c in report["checks"] if not c["ok"]]
    if recorded.get("sha256") and recorded["sha256"] != inv["sha256"]:
        problems.append(f"inventory: sha256 {inv['sha256'][:12]}… is not the run's ({recorded['sha256'][:12]}…)")
    return inv, problems


def check(clean_dir, ledger_dir, shards_dir, inventory=None, run_manifest=None, drop_list=None):
    clean_dir, ledger_dir, shards_dir = Path(clean_dir), Path(ledger_dir), Path(shards_dir)
    summary = _read_json(shards_dir / "shards_summary.json")
    settings = summary.get("settings") or {}
    fraction = float(settings.get("validation_fraction", 1.0))
    sharded = SPLITS.get(settings.get("split", "train"))
    problems = [] if sharded else [f"shards_summary.json settings: unknown split {settings.get('split')!r}"]
    sliced = (settings.get("validation_seed", VALIDATION_SEED), fraction) if fraction < 1 else None
    by_part, final_rows, outside = ledger_counts(ledger_dir, sliced)
    inv, inv_problems = inventory_problems(inventory, clean_dir, ledger_dir, shards_dir, run_manifest)
    problems += inv_problems
    reports, clean_problems = clean_coverage(clean_dir)
    problems += clean_problems
    entries = summary["parts"]
    manifests = sorted(p for p in shards_dir.glob("*.json") if p.name != "shards_summary.json"
                       and not p.name.endswith(".quality_report.json") and p.name != "cleaning_pipeline.json")
    dl_reasons, dl_copies = drop_list_rows(drop_list) if drop_list else ({}, {})
    wanted, copies_by_part = defaultdict(set), defaultdict(list)
    for (key, doc), copies in dl_copies.items():
        wanted[key].add(doc)
        copies_by_part[key].append((doc, copies))
    tokens_by, docs_by, on_disk, shard_problems, found = shard_checks(shards_dir, manifests, wanted)
    tokenizers = sorted({(m.get("tokenizer_sha256"), m.get("eos_token_id")) for m in map(_read_json, manifests)}, key=str)
    if len(tokenizers) > 1:
        problems.append(f"the shards name more than one tokenizer or EOS id: {tokenizers}")
    problems += shard_problems
    listed = {x["shard_id"] for e in entries.values() if e.get("status") == "written" for x in e["shards"]}
    if on_disk - listed:
        problems.append(f"shards on disk not in shards_summary.json: {sorted(on_disk - listed)}")
    if listed - on_disk:
        problems.append(f"shards in shards_summary.json with no manifest on disk: {sorted(listed - on_disk)}")
    parts = {}
    for key in sorted(set(by_part) | set(entries) | set(reports) | set(inv["parts"] if inv else ())):
        outcomes, part_problems = by_part.get(key, Counter()), []
        rows_in = sum(outcomes.values())
        reasons = Counter()
        split = key.split("/", 1)[0]
        if inv and key not in inv["parts"]:
            part_problems.append("not in the expected inventory")
        # cleaner: report vs ledger, and drops per rule
        if key not in reports:
            part_problems.append("no cleaning report")
        else:
            report = _read_json(reports[key])
            actions = report.get("actions", {})
            per_rule = {r: c.get("drop", 0) for r, c in report.get("rule_counts", {}).items() if c.get("drop")}
            reasons.update({f"clean:{r}": n for r, n in per_rule.items()})
            if report.get("input_rows") != rows_in:
                part_problems.append(f"cleaning report input_rows {report.get('input_rows')} != ledger rows {rows_in}")
            if sum(actions.values()) != report.get("input_rows") or report.get("output_rows", -1) + actions.get("drop", 0) != report.get("input_rows"):
                part_problems.append("cleaning report does not add up: actions, output_rows, input_rows")
            if sum(per_rule.values()) != actions.get("drop", 0):
                part_problems.append(f"cleaner drops per rule sum to {sum(per_rule.values())}, report drops {actions.get('drop', 0)}")
            if actions.get("drop", 0) != outcomes.get("clean_drop", 0):
                part_problems.append(f"cleaner drops: report {actions.get('drop', 0)}, ledger {outcomes.get('clean_drop', 0)}")
            if report.get("errors") or any(c.get("error") for c in report.get("rule_counts", {}).values()):
                part_problems.append("cleaner errors recorded")
            if inv and key in inv["parts"] and report.get("input_sha256") != inv["parts"][key]["raw_sha256"]:
                part_problems.append("cleaning report input_sha256 is not the inventory's raw_sha256")
        for k, n in outcomes.items():
            if k.startswith(("dedup:", "f2:")) and n:
                reasons[k] = n
        part_problems += [f"{n} ledger row(s) {k}" for k, n in outcomes.items() if k.startswith("inconsistent")]
        # shard stage: the final part (same path as the raw part) against the summary entry
        reached = final_rows.get(key, 0)
        entry = entries.get(key)
        stage_reasons, written_docs, written_tokens, stage_problems = shard_stage(
            key, entry, reached, settings, outside.get(key, 0) if sliced else None, tokens_by, docs_by)
        reasons.update(stage_reasons)
        part_problems += stage_problems
        listed = dl_reasons.get(key)
        drop_layer = None
        if listed and written_docs:  # rows of a part with no shard are counted apart in the totals
            drop_layer = {f"drop_list:{r}": n for r, n in sorted(listed.items())}
            for doc, copies in copies_by_part[key]:
                if copies > found.get((key, doc), 0):
                    part_problems.append(f"the drop list names {copies} cop(ies) of doc_id {doc}; the part's shards hold "
                                         f"{found.get((key, doc), 0)} (the loader's unmatched)")
        dropped = {r: n for r, n in reasons.items() if r not in EXCLUDED}
        excluded = {r: n for r, n in reasons.items() if r in EXCLUDED}
        if rows_in != written_docs + sum(dropped.values()) + sum(excluded.values()):
            part_problems.append(f"rows in {rows_in} != written {written_docs} + dropped {sum(dropped.values())} "
                                 f"+ excluded {sum(excluded.values())}")
        parts[key] = {"rows_in": rows_in, "written_docs": written_docs, "written_tokens": written_tokens,
                      "dropped": dict(sorted(dropped.items())), "dropped_total": sum(dropped.values()),
                      "excluded": dict(sorted(excluded.items())), "excluded_total": sum(excluded.values()),
                      **({"drop_list": drop_layer, "served_docs": written_docs - sum(drop_layer.values())} if drop_layer else {}),
                      "status": "PASS" if not part_problems else "FAIL", "problems": part_problems}
        problems += [f"{key}: {p}" for p in part_problems]
    total = lambda field: dict(sorted(sum((Counter(p.get(field) or {}) for p in parts.values()), Counter()).items()))  # noqa: E731
    totals = {"parts": len(parts), "parts_failed": sum(p["status"] == "FAIL" for p in parts.values()),
              "shards": len(tokens_by), "rows_in": sum(p["rows_in"] for p in parts.values()),
              "written_docs": sum(p["written_docs"] for p in parts.values()),
              "written_tokens": sum(p["written_tokens"] for p in parts.values()),
              "dropped": total("dropped"), "excluded": total("excluded")}
    totals["rows_in_equals_written_plus_dropped_plus_excluded"] = \
        totals["rows_in"] == totals["written_docs"] + sum(totals["dropped"].values()) + sum(totals["excluded"].values())
    unknown = sorted(set(dl_reasons) - set(parts))
    if unknown:
        problems.append(f"the drop list names {len(unknown)} part(s) that are not in this run, e.g. {unknown[:3]}")
    if dl_reasons:
        totals["drop_list"] = total("drop_list")
        totals["drop_list_rows_without_shard"] = sum(sum(c.values()) for k, c in dl_reasons.items()
                                                     if k in parts and not parts[k]["written_docs"])
        totals["served_docs"] = totals["written_docs"] - sum(totals["drop_list"].values())
    run = {**s3_readback.shard_identity(shards_dir),
           "tokenizer_sha256": tokenizers[0][0] if len(tokenizers) == 1 else None,
           "eos_token_id": tokenizers[0][1] if len(tokenizers) == 1 else None,
           "drop_list_sha256": _sha256(drop_list) if drop_list else None,
           "clean_job_summary_sha256": _sha256(clean_dir / "job_summary.json"),
           "ledger_summary_sha256": _sha256(ledger_dir / "ledger_summary.json"),
           "inventory_sha256": inv["sha256"] if inv else None, "inventory_parts": len(inv["parts"]) if inv else None,
           "validation_fraction": fraction}
    return {"tool": "part_invariants.py", "code_sha256": _code_sha256(), "ok": not problems, "run": run, "totals": totals,
            "problems": problems, "parts": parts}


PINS = ("tokenizer_sha256", "cleaning_pipeline_sha256", "cleaner_sha256", "cleaner_config_sha256", "f2", "f2_set_sha256")


def _queue(queue):
    """({part id: queue entry}, problems) of the stream's queue.jsonl."""
    entries, problems = {}, []
    for n, line in enumerate(Path(queue).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            q = json.loads(line)
            pid = q["part"]
        except (ValueError, KeyError, TypeError):
            problems.append(f"queue line {n} is not a queue entry ({{\"part\": ...}})")
            continue
        if pid in entries:
            problems.append(f"queue: part {pid} is queued twice")
        entries[pid] = q
    if not entries:
        problems.append("queue: no parts")
    return entries, problems


def _store_files(up, shard_manifests, part_manifests):
    """Problems with the sha256 of every uploaded file a manifest names: each shard's manifest-hashed files
    (s3_readback.plan's local check) and each part's MinHash signature files (its part manifest)."""
    problems = []
    if shard_manifests:
        try:
            _, _, plan_problems = s3_readback.plan(up, "s3://store/out", check_local=True)
            problems += plan_problems
        except (OSError, ValueError, KeyError) as e:
            problems.append(f"the shard files cannot be planned for hashing: {type(e).__name__}: {e}")
    for m in part_manifests:
        mh = m.get("minhash") or {}
        stem = up / str(mh.get("path", ""))
        for suffix, want in sorted((mh.get("files") or {}).items()):
            path = stem.with_name(stem.name + suffix)
            if not path.is_file():
                problems.append(f"signature file {path.relative_to(up).as_posix()} is not in the upload")
            elif s3_readback.sha256_file(path) != want:
                problems.append(f"signature file {path.relative_to(up).as_posix()}: sha256 differs from the part manifest")
    return problems


HEX = {64: re.compile(r"[0-9a-f]{64}"), 40: re.compile(r"[0-9a-f]{40}")}


def expected_pins(expect_file=None, run_of_record=None):
    """The approved run's pins: a JSON file {pin: value} (--expect-pins) and/or what a run of record's cfg/clean.json gives
    (--run-of-record: cleaner_sha256 is its clean_sha256, cleaner_config_sha256 the file's sha256). Both: they must agree."""
    want = {}
    if run_of_record:
        cfg = Path(run_of_record) / "cfg" / "clean.json"
        want = {"cleaner_sha256": _read_json(cfg).get("clean_sha256"), "cleaner_config_sha256": _sha256(cfg)}
    if expect_file:
        given = _read_json(expect_file)
        unknown = sorted(set(given) - set(PINS) - {"script_commit"})
        clash = sorted(k for k in given if k in want and want[k] != given[k])
        if unknown or clash:
            raise SystemExit(f"part_invariants: {expect_file}: unknown pin(s) {unknown}, or not the run of record's {clash}")
        want.update(given)
    return want


def pin_problems(pins, part_manifests, shard_manifests, expect):
    """Problems with one done marker's pins: each is there and well formed, each is what the part's uploaded manifests
    record, and each is the approved run's (expect) where one is given."""
    problems = []
    not_run = pins.get("f2") == provenance.F2_NOT_RUN
    for k in PINS + ("script_commit",):
        v = pins.get(k)
        ok = (v in ("run", provenance.F2_NOT_RUN) if k == "f2" else
              (v == "" if not_run else isinstance(v, str) and HEX[64].fullmatch(v) is not None) if k == "f2_set_sha256" else
              isinstance(v, str) and HEX[40 if k == "script_commit" else 64].fullmatch(v) is not None)
        if not ok:
            problems.append(f"done marker pin {k} is missing or malformed: {v!r}")
    recorded = defaultdict(set)
    for m in part_manifests:
        clean, f2 = m.get("clean") or {}, m.get("f2") or {}
        recorded["tokenizer_sha256"].add(m.get("tokenizer_sha256"))
        recorded["cleaning_pipeline_sha256"].add(m.get("cleaning_pipeline_sha256"))
        recorded["cleaner_sha256"].add(clean.get("clean_py_sha256"))
        recorded["cleaner_config_sha256"].add(clean.get("config_sha256"))
        recorded["f2"].add(provenance.F2_NOT_RUN if f2.get("status") == provenance.F2_NOT_RUN else "run")
        recorded["f2_set_sha256"].add(f2.get("set_sha256"))
    for m in shard_manifests:
        recorded["tokenizer_sha256"].add(m.get("tokenizer_sha256"))
        recorded["cleaning_pipeline_sha256"].add(m.get("cleaning_pipeline_sha256"))
        recorded["f2_set_sha256"].add(m.get("decontam_set_sha256"))
    for k, vals in sorted(recorded.items()):
        if vals != {pins.get(k)}:
            problems.append(f"done marker pin {k} {pins.get(k)!r} is not what the uploaded manifests record: {sorted(map(str, vals))}")
    for k, v in sorted(expect.items()):
        if pins.get(k) != v:
            problems.append(f"pin {k} {pins.get(k)!r} is not the approved run's {v!r}")
    return problems


def check_store(store, queue, drop_list=None, hash_files=True, expect=None, stamped_list=False):
    """A streamed run (stream_v1.py with Team 1's stages, R7): the same balances from what each part uploaded, read from the
    run's store synced to a local folder (out/<part id>/, done/<part id>.json) and the stream's queue.jsonl. Per queued part:

    ROWS   clean input_rows = output_rows + the cleaner's drops (by rule, the part manifest's clean.summary.rule_drops);
           output_rows = final rows + F2's drops (none when F2 was not run by decision); final rows = written + left out
           (shard_stage, as for a full-chain run); so rows in = written + dropped + excluded, every reason named.
    TOKENS shard_checks on the upload: header, index, docs.parquet and manifest agree, and the summary's tokens are theirs.
    FILES  (hash_files) every file a shard manifest hashes, and every signature file the part manifest names, has its sha256.
    LINKS  the part manifest's raw sha256 is one of the queue entry's files; the done marker's counts are the upload's;
           no shard id is in two uploads; every pin of the done markers is the same in every part (one mode per run).
    COVERAGE every queued part is done and uploaded; nothing is uploaded that is not queued.
    PINS   every pin of the done marker is there and well formed, is what the part's uploaded part and shard manifests
           record, and, with `expect` (expected_pins), is the approved run's. One value per pin over the run.
    DROP LIST (drop_list) every listed copy is a written document of its part, also for a part with no written document
           (every row listed there is the loader's unmatched). Before the reconcile stamp (default) a part manifest may
           name no list yet, but never another list; after it (stamped_list) every part manifest must name this list's
           sha256 with status "applied".

    Raw parts are not deleted by this: in a streamed run the raw file is the Hub's, and stream_v1.py deletes the worker's
    copy after the part's upload is read back."""
    store = Path(store)
    entries, problems = _queue(queue)
    uploads = {p.name for p in (store / "out").iterdir() if p.is_dir()} if (store / "out").is_dir() else set()
    problems += [f"out/{pid}: uploaded but not queued" for pid in sorted(uploads - set(entries))]
    dl_reasons, dl_copies = drop_list_rows(drop_list) if drop_list else ({}, {})
    wanted, copies_by_part = defaultdict(set), defaultdict(list)
    for (key, doc), copies in dl_copies.items():
        wanted[key].add(doc)
        copies_by_part[key].append((doc, copies))
    parts, pins, owner, shards, stamped = {}, defaultdict(set), {}, 0, Counter()
    dl_sha, expect = _sha256(drop_list) if drop_list else None, expect or {}
    for pid, q in entries.items():
        done_path = store / "done" / f"{pid}.json"
        marker = _read_json(done_path) if done_path.is_file() else {}
        prefix, _, key_problems = s3_readback.committed_prefix(pid, marker.get("outputs"))  # the keys of the done marker, not a folder listing
        up = store / (prefix or f"out/{pid}")
        problems += key_problems
        if not done_path.is_file() or not up.is_dir():
            why = "not done" if not done_path.is_file() else "done, but has no upload"
            parts[pid] = {"status": "FAIL", "problems": [why], "rows_in": 0, "written_docs": 0, "written_tokens": 0,
                          "dropped": {}, "dropped_total": 0, "excluded": {}, "excluded_total": 0}
            problems.append(f"{pid}: {why}")
            continue
        done = _read_json(done_path)
        for k in PINS:
            pins[k].add((done.get("pins") or {}).get(k))
        pins["script_commit"].add((done.get("pins") or {}).get("script_commit"))
        summary = _read_json(up / "shards_summary.json") if (up / "shards_summary.json").is_file() else {}
        settings = summary.get("settings") or {}
        part_manifests = [m for m in map(_read_json, sorted((up / "parts").rglob("*.json"))) if m.get("schema") == "part-provenance-v1"]
        shard_manifests = sorted(p for p in up.glob("*.json") if p.name not in ("shards_summary.json", "cleaning_pipeline.json")
                                 and not p.name.endswith(".quality_report.json"))
        tokens_by, docs_by, on_disk, shard_problems, found = shard_checks(up, shard_manifests, wanted)
        up_problems = ["no shards_summary.json"] * (not summary) + ["no part manifest"] * (not part_manifests) + shard_problems
        up_problems += pin_problems(done.get("pins") or {}, part_manifests, [_read_json(x) for x in shard_manifests], expect)
        for sid in sorted(on_disk):
            if sid in owner:
                up_problems.append(f"shard {sid} is also in out/{owner[sid]}")
            owner.setdefault(sid, pid)
        shards += len(on_disk)
        if hash_files:
            up_problems += _store_files(up, shard_manifests, part_manifests)
        raw_shas = {f.get("sha256") for f in q.get("files") or []}
        sums = Counter()
        for m in part_manifests:
            key = f"{m['part']['split']}/{m['part']['part']}".replace("\\", "/")
            clean, f2, final = m.get("clean") or {}, m.get("f2") or {}, m.get("final") or {}
            cs = clean.get("summary") or {}
            actions, rule_drops = cs.get("actions") or {}, cs.get("rule_drops")
            rows_in, out_rows, drops = cs.get("input_rows"), cs.get("output_rows"), actions.get("drop", 0)
            p_problems, reasons = [], Counter()
            if (m.get("raw_input") or {}).get("sha256") not in raw_shas:
                p_problems.append("the part manifest's raw sha256 is not one of the queue entry's files")
            if not all(isinstance(x, int) for x in (rows_in, out_rows)) or sum(actions.values()) != rows_in \
                    or out_rows + drops != rows_in:
                p_problems.append(f"clean summary does not add up: input_rows {rows_in}, output_rows {out_rows}, actions {actions}")
                rows_in = rows_in if isinstance(rows_in, int) else 0
            if rule_drops is None:
                if drops:
                    p_problems.append(f"{drops} cleaner drop(s) not named by rule (the part manifest has no rule_drops)")
                reasons["clean:unnamed"] = drops
            else:
                reasons.update({f"clean:{r}": n for r, n in rule_drops.items()})
                if sum(rule_drops.values()) != drops:
                    p_problems.append(f"cleaner drops per rule sum to {sum(rule_drops.values())}, the summary says {drops}")
            not_run = f2.get("status") == provenance.F2_NOT_RUN
            f2_drops = 0 if not_run else f2.get("dropped_by_f2")
            if not isinstance(f2_drops, int):
                p_problems.append(f"F2 ran but its drop count is {f2_drops!r}")
                f2_drops = 0
            elif f2_drops:
                reasons["f2:dropped"] = f2_drops
            reached = final.get("rows") if isinstance(final.get("rows"), int) else 0
            if isinstance(out_rows, int) and reached != out_rows - f2_drops:
                p_problems.append(f"final rows {final.get('rows')} != clean output_rows {out_rows} - F2 drops {f2_drops}")
            stage_reasons, written_docs, written_tokens, stage_problems = shard_stage(
                key, (summary.get("parts") or {}).get(key), reached, settings, None, tokens_by, docs_by)
            reasons.update(stage_reasons)
            p_problems += stage_problems
            listed, drop_layer = dl_reasons.get(key), None
            if listed and not written_docs:
                p_problems.append(f"the drop list names {sum(listed.values())} row(s) of this part, which has no written "
                                  "document (the loader's unmatched)")
            if listed and written_docs:
                drop_layer = {f"drop_list:{r}": n for r, n in sorted(listed.items())}
                for doc, copies in copies_by_part[key]:
                    if copies > found.get((key, doc), 0):
                        p_problems.append(f"the drop list names {copies} cop(ies) of doc_id {doc}; the part's shards hold "
                                          f"{found.get((key, doc), 0)} (the loader's unmatched)")
            if drop_list:
                named = m.get("drop_list") or {}
                stamped[named.get("sha256") == dl_sha] += 1
                if stamped_list and (named.get("sha256"), named.get("status")) != (dl_sha, "applied"):
                    p_problems.append(f"after the reconcile stamp the part manifest must name this drop list ({dl_sha[:12]}…, "
                                      f"applied), it names {str(named.get('sha256'))[:12]}… ({named.get('status')})")
                elif named.get("sha256") not in ("", None, dl_sha):
                    p_problems.append(f"the part manifest names another drop list ({named['sha256'][:12]}…)")
            dropped = {r: n for r, n in reasons.items() if r not in EXCLUDED and n}
            excluded = {r: n for r, n in reasons.items() if r in EXCLUDED and n}
            if rows_in != written_docs + sum(dropped.values()) + sum(excluded.values()):
                p_problems.append(f"rows in {rows_in} != written {written_docs} + dropped {sum(dropped.values())} "
                                  f"+ excluded {sum(excluded.values())}")
            sums.update({"docs": written_docs, "tokens": written_tokens, "rows_raw": rows_in, "rows_clean": out_rows or 0})
            parts[key] = {"upload": pid, "rows_in": rows_in, "written_docs": written_docs, "written_tokens": written_tokens,
                          "dropped": dict(sorted(dropped.items())), "dropped_total": sum(dropped.values()),
                          "excluded": dict(sorted(excluded.items())), "excluded_total": sum(excluded.values()),
                          **({"drop_list": drop_layer, "served_docs": written_docs - sum(drop_layer.values())} if drop_layer else {}),
                          "status": "PASS" if not (p_problems or up_problems) else "FAIL", "problems": up_problems + p_problems}
            problems += [f"{key}: {x}" for x in up_problems + p_problems]
        if not part_manifests:
            problems += [f"{pid}: {x}" for x in up_problems]
        counts = done.get("counts") or {}
        got = {"shards": len(on_disk), **{k: sums[k] for k in ("docs", "tokens", "rows_raw", "rows_clean")}}
        wrong = {k: (counts.get(k), v) for k, v in got.items() if counts.get(k) != v}
        if wrong:
            problems.append(f"{pid}: the done marker's counts are not the upload's (marker, upload): {wrong}")
    for k in PINS:
        if len(pins[k]) > 1:
            problems.append(f"the done markers give more than one {k}: {sorted(map(str, pins[k]))}")
    unknown = sorted(set(dl_reasons) - set(parts))
    if unknown:
        problems.append(f"the drop list names {len(unknown)} part(s) that are not in this run, e.g. {unknown[:3]}")
    total = lambda field: dict(sorted(sum((Counter(p.get(field) or {}) for p in parts.values()), Counter()).items()))  # noqa: E731
    totals = {"parts": len(parts), "parts_failed": sum(p["status"] == "FAIL" for p in parts.values()), "shards": shards,
              "rows_in": sum(p["rows_in"] for p in parts.values()), "written_docs": sum(p["written_docs"] for p in parts.values()),
              "written_tokens": sum(p["written_tokens"] for p in parts.values()), "dropped": total("dropped"),
              "excluded": total("excluded")}
    totals["rows_in_equals_written_plus_dropped_plus_excluded"] = \
        totals["rows_in"] == totals["written_docs"] + sum(totals["dropped"].values()) + sum(totals["excluded"].values())
    if dl_reasons:
        totals["drop_list"] = total("drop_list")
        totals["served_docs"] = totals["written_docs"] - sum(totals["drop_list"].values())
    run = {"mode": "store", "queue_sha256": _sha256(queue), "queue_parts": len(entries), "uploads": len(uploads),
           "files_hashed": bool(hash_files), "drop_list_sha256": dl_sha,
           "drop_list_check": ("post-stamp" if stamped_list else "pre-reconcile") if drop_list else None,
           "expected_pins": dict(sorted(expect.items())),
           **({"part_manifests_stamped_with_this_list": stamped[True], "part_manifests_not_stamped": stamped[False]} if drop_list else {}),
           "pins": {k: sorted(map(str, v))[0] if len(v) == 1 else sorted(map(str, v)) for k, v in sorted(pins.items())}}
    return {"tool": "part_invariants.py", "code_sha256": _code_sha256(), "ok": not problems, "run": run, "totals": totals,
            "problems": problems, "parts": parts}



def _code_sha256():
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write(result, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "part_invariants.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=1, sort_keys=True)
        f.write("\n")
    reasons = sorted({r for p in result["parts"].values() for r in (*p["dropped"], *p["excluded"])})
    with open(out / "part_invariants.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["part", "status", "rows_in", "written_docs", "written_tokens", "dropped_total", "excluded_total"] + reasons)
        for key, p in result["parts"].items():
            w.writerow([key, p["status"], p["rows_in"], p["written_docs"], p["written_tokens"], p["dropped_total"],
                        p["excluded_total"]] + [p["dropped"].get(r, p["excluded"].get(r, 0)) for r in reasons])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, help="a run folder laid out by run_pipeline.py")
    ap.add_argument("--clean", type=Path)
    ap.add_argument("--ledger", type=Path)
    ap.add_argument("--shards", type=Path)
    ap.add_argument("--inventory", type=Path, help="the run's expected inventory (inventory_check.py); deletion needs it")
    ap.add_argument("--drop-list", type=Path, help="R2's global drop_list.csv, as the loader applies it")
    ap.add_argument("--store", type=Path, help="a streamed run: its store synced to a local folder (out/<part id>/, done/)")
    ap.add_argument("--queue", type=Path, help="with --store: the stream's queue.jsonl")
    ap.add_argument("--no-hash-files", action="store_true", help="with --store: skip hashing the uploaded files")
    ap.add_argument("--expect-pins", type=Path, help="with --store: the approved run's pins, a JSON {pin: value}")
    ap.add_argument("--run-of-record", type=Path, help="with --store: the run of record; its cfg/clean.json gives the cleaner pins")
    ap.add_argument("--stamped", action="store_true", help="with --store and --drop-list: the final check after the reconcile "
                                                           "stamp; every part manifest must name this list, applied")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.store or a.queue:
        if not (a.store and a.queue) or any((a.run, a.clean, a.ledger, a.shards, a.inventory)):
            ap.error("--store needs --queue, and goes with neither --run, --clean, --ledger, --shards nor --inventory")
        if a.stamped and not a.drop_list:
            ap.error("--stamped needs --drop-list")
        result = check_store(a.store, a.queue, a.drop_list, hash_files=not a.no_hash_files,
                             expect=expected_pins(a.expect_pins, a.run_of_record), stamped_list=a.stamped)
    else:
        dirs = {k: getattr(a, k) or (a.run / k if a.run else None) for k in ("clean", "ledger", "shards")}
        if None in dirs.values():
            ap.error("give --run, or all of --clean, --ledger and --shards (or --store and --queue for a streamed run)")
        result = check(dirs["clean"], dirs["ledger"], dirs["shards"], a.inventory,
                       a.run / "pipeline_manifest.json" if a.run else None, a.drop_list)
    write(result, a.out)
    t = result["totals"]
    print(json.dumps({"ok": result["ok"], "parts": t["parts"], "parts_failed": t["parts_failed"], "shards": t["shards"],
                      "rows_in": t["rows_in"], "written_docs": t["written_docs"], "written_tokens": t["written_tokens"],
                      "dropped": t["dropped"], "excluded": t["excluded"],
                      "inventory_sha256": result["run"].get("inventory_sha256")}, indent=1))
    for p in result["problems"][:50]:
        print("FAIL", p, file=sys.stderr)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
