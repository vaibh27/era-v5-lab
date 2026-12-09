"""Where one final part came from: check its chain through the pipeline and return what the shard has to record.

  python -I teams/01-data-a/shards/provenance.py --input <run>/final/train/code-go/part-00000.parquet \
      --manifest <run>/pipeline_manifest.json

--input is a part F2 wrote (<run>/final/<split>/<pack>/<part>.parquet); --manifest is run_pipeline.py's
pipeline_manifest.json, which sits in <run>, next to final/ and deduped/. The chain, each link a sha256 that must match:

  final part  --(<part>.f2.json: output_sha256)------------>  the part as it is now
  F2 report   --(input_sha256)------------------------------>  apply's output_sha256 (deduped/apply_dedup_summary.json)
  apply       --(remove_list.sha256)------------------------>  dedup's remove_list.csv as it is now
  apply       --(input_sha256)------------------------------>  the cleaned part = output_sha256 in clean's job_summary.json
  clean job   --(input_sha256)------------------------------>  the raw sample part

Stops (Stop, with the failed link named) when a link breaks, when the F2 report has errors or another fingerprint set than
the manifest's, when the manifest lacks a stage or holds a failed check, when a doc_id removed by dedup has no group in
dedup_groups.csv, when the part's pack_id column is not the pack it sits in, or when the clean output folder has no
job_summary.json (the raw part's sha256, shard field inputs_sha256, comes from it).

It trusts the recorded hashes of the cleaned part and of dedup_groups.csv; it rehashes only the final part and
remove_list.csv. It reads no document text: the part's pack_id column and its row count only.

Returns a dict of IDs, counts and hashes (never text):
  part        {split, part, pack_id, path}            split is train or heldout, as the pipeline names them
  final       {sha256, rows}
  raw_input   {sha256, part}                          the sample part clean read (shard field inputs_sha256)
  clean       {clean_py_sha256, status}               status: clean's own word for the part ("cleaned", a pass-through, ...)
  dedup       {remove_list_sha256, remove_list_rows, removed: [{doc_id, row_in_part, group_id, priority_rule}]}
                                                      removed: this part's docs, rows in the cleaned part
  f2          {set_sha256, run_f2_py_sha256, dropped: [{doc_id, items, offset}]}   items are benchmark item IDs
  counts      {cleaned, removed_by_dedup, dropped_by_f2, final}
  pipeline    {manifest_sha256, run_id, git_commit}
  record      {clean_py_sha256, f2_set_sha256, dedup: {...}}   = processing_record(): see there

STREAMING MODE (R7, TSAI's decision of 4 Dec). The same call, load(input_part, manifest), with a part that is NOT under
<run>/final: a streaming worker's F2 output (<F2 out>/<split>/<pack>/<part>.parquet), sharded with the run's manifest as
--manifest. Then load_streamed(input_part, manifest) runs, and needs no overlap, dedup or apply record. The streaming
pipeline (teams/02-data-b/pipeline/stream_v1.py) runs clean, F2 and shards on one raw part in a worker's own folder; the
cross-part stages (overlap, dedup) run once over all parts afterwards and write ONE drop list (dedup/global_dedup.py) that
the loader applies. Shards are not rewritten, and no pipeline_manifest.json records overlap, dedup or apply for the part.
So in this mode the chain is
  final part  --(<part>.f2.json: output_sha256)------------>  the part as it is now
  F2 report   --(input_sha256)------------------------------>  the cleaned part = output_sha256 in clean's job_summary.json
  F2 report   --(set_sha256)--------------------------------->  the pinned fingerprint set, f2_part.SET_SHA256 (6d579bdf…)
  clean job   --(clean_sha256, config_sha256)--------------->  the cleaner pin in cfg/clean.json, and that file's sha256
  clean job   --(input_sha256)------------------------------>  the raw part (kept in the part manifest: the raw file is
                                                                deleted after upload)
and overlap, dedup and apply are recorded as DEFERRED with an empty drop_list_sha256. The cleaner pin is <run>/cfg/clean.json
(next to the manifest, as clean_job.py --config <run>/cfg/clean.json reads it); the clean job's output is found from the F2
report's own "input" (the cleaned part F2 read, <clean out>/<split>/<pack>/<part>.parquet), and its job_summary.json is
next to it. The manifest is read for run_id, git_commit and failed checks only. The tokenizer's sha256 is the shard
stage's (shard_writer.py checks the tokenizer file against it). part_manifest() is what the shard stage writes for the
part; reconcile_drop_list.py names the applied drop list in it once global dedup has run. The full-chain mode above is
unchanged and stays the default.
A production part is not in the run of record's sample manifest, so its clean job runs with clean_job.py --claim (scope
"streaming (claim)"): the same cfg/clean.json, so the same config_sha256 for every part, and the part checked against its
claim instead of the manifest. The claim's part, sha256 and rows must be the clean job's part entry; the part manifest's
"clean" records the scope and the claim.

processing_record(manifest) is what <run>/cleaning_pipeline.json says: the processing behind every shard of the run (no
link to the manifest, which is rewritten after every stage). run_pipeline.py's shard stage writes that file with
write_record(manifest) (or: provenance.py --manifest <m> --write-record); shard_writer.py finds it next to the manifest,
checks it against processing_record() and copies it into the shard folder.
"""
import sys
sys.dont_write_bytecode = True

import argparse, csv, hashlib, json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]  # teams/01-data-a/shards/provenance.py -> the repository root
SPLITS = ("train", "heldout")
NEEDED_STAGES = ("clean", "overlap", "dedup", "apply", "f2")
DEFERRED = "deferred to the global drop list"
MINHASH_DISABLED = "minhash_disabled"  # cleaner config "minhash": false (decision of 7 Dec 2026): no signatures, no global dedup, no drop list
F2_NOT_RUN = "not run by decision"  # NO-F2 MODE: the production data run has no benchmark check (TSAI, 4 Dec)
PART_SCHEMA = "part-provenance-v1"
CLAIM_EXTRA = ("hub_id", "revision", "settings", "source_rows", "filtered_rows", "repeated_rows", "too_long_rows")  # optional claim keys the part manifest keeps (clean_job.CLAIM_EXTRA)
CLAIM_PIECE_KEYS = ("id", "hub_id", "revision", "file", "file_bytes", "file_sha256", "piece_bytes", "start", "end", "sha256", "stream_start",
                    "stream_end", "owned", "owned_sha256")  # the parts of a KE2 piece record the part manifest keeps (V3-PA-001)
CLAIM_SCOPE = "streaming (claim)"  # clean_job.py --claim: the part was checked against its claim, not the run's manifest


class Stop(Exception):
    """A link of the chain is broken: the message says which."""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path, what):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError:
        raise Stop(f"{what} not found: {path}")
    except ValueError:
        raise Stop(f"{what} is not valid JSON: {path}")


def one(entries, what):
    if len(entries) != 1:
        raise Stop(f"{what}: expected one entry, found {len(entries)}")
    return entries[0]


def where_in_run(input_part, run):
    """(split, pack_id, part) of a file under <run>/final/<split>/<pack>/..., else Stop."""
    return where_under(input_part, run / "final", "the final folder of the run the manifest belongs to")


def where_under(input_part, final, what="the final folder"):
    """(split, pack_id, part) of a file under <final>/<split>/<pack>/..., else Stop."""
    final = Path(final).resolve()
    try:
        rel = Path(input_part).resolve().relative_to(final)
    except ValueError:
        raise Stop(f"--input {input_part} is not under {final}, {what}")
    if len(rel.parts) < 3 or rel.parts[0] not in SPLITS:
        raise Stop(f"--input {input_part}: expected final/<train or heldout>/<pack>/<part>.parquet, found {rel.as_posix()}")
    return rel.parts[0], rel.parts[1], Path(*rel.parts[1:]).as_posix()


def pack_ids_and_rows(path):
    import pyarrow.parquet as pq
    try:
        pf = pq.ParquetFile(path)
        if "pack_id" not in pf.schema_arrow.names:
            raise Stop(f"{path}: no pack_id column")
        return set(pf.read(columns=["pack_id"]).column("pack_id").to_pylist()), pf.metadata.num_rows
    except Stop:
        raise
    except Exception as e:
        raise Stop(f"{path}: cannot be read as Parquet ({type(e).__name__})")


def csv_rows(path, split, part):
    """The rows of a dedup CSV that belong to this (split, part), as dicts."""
    with open(path, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split and r["part"].replace("\\", "/") == part]


def read_manifest(manifest):
    """(the manifest, {stage: its record}); Stop when it is not run_pipeline.py's, lacks a stage the shard needs, or holds a failed check."""
    m = read_json(manifest, "the pipeline manifest")
    if m.get("tool") != "run_pipeline.py":
        raise Stop(f"{manifest} is not a run_pipeline.py manifest")
    stages = {s["stage"]: s for s in m.get("stages", [])}
    absent = [s for s in NEEDED_STAGES if s not in stages]
    if absent:
        raise Stop(f"{manifest} has no record of stage(s) {', '.join(absent)}: run the pipeline through f2 first")
    failed = [c for c in m.get("checks", []) if not c.get("ok")]
    if failed:
        raise Stop(f"{manifest} holds a failed check: {failed[0].get('stage')}: {failed[0].get('check')}")
    return m, stages


def stage_output(m, stage, repo):
    """The stage's output folder: as its manifest record shows it (the config may leave it to the default)."""
    rec = next((s for s in m.get("stages", []) if s.get("stage") == stage), {})
    out = Path(rec.get("output") or m["config"]["stages"][stage]["output"])
    return out if out.is_absolute() else Path(repo) / out


def processing_record(manifest, repo=REPO):
    """What the run's processing was, for cleaning_pipeline.json:
      {clean_py_sha256, f2_set_sha256,
       dedup: {remove_list_sha256, remove_list_rows,
               overlap: {matches_sha256, docs_sha256, k, floor, code_sha256},         the overlap run dedup used
               settings: {cross_pack, pack_order, licence_usable, default_licence_usable},
               code_sha256}}                                                         null while a stage was adopted
    Read from the manifest, the clean job's job_summary.json, apply's summary, remove_list.csv as it is now, and the config
    blocks of overlap's and dedup's summaries (paths, timings and gold_dirs are left out: they do not change what is removed).

    A hash-only overlap (dedup/hash_overlap.py, "method": "exact_hash": exact copies from the clean job's text_hash column,
    no near copies) has no k or floor. Its overlap block is {method, matches_sha256, docs_sha256, normalize_id, key,
    code_sha256}, and the clean job's job_summary.json must record the text_hash it wrote, with the same normalize_id: the
    link from the hashes dedup used to the cleaned text. Other overlap runs give the block above, unchanged."""
    manifest = Path(manifest)
    m, stages = read_manifest(manifest)
    run = manifest.resolve().parent
    job_path = stage_output(m, "clean", repo) / "job_summary.json"
    if not job_path.is_file():
        raise Stop(f"{job_path.parent} has no job_summary.json: the clean job's summary records the clean.py sha256 and the raw parts")
    job = read_json(job_path, "the clean job's summary")
    clean_sha = job.get("clean_sha256")
    if not clean_sha:
        raise Stop(f"{job_path}: no clean_sha256")
    f2_set = stages["f2"].get("set_sha256")
    if not f2_set:
        raise Stop(f"{manifest}: the f2 stage records no set_sha256")
    summary = read_json(run / "deduped" / "apply_dedup_summary.json", "apply's summary")
    remove_list = stage_output(m, "dedup", repo) / "remove_list.csv"
    if not remove_list.is_file():
        raise Stop(f"{remove_list.parent} has no remove_list.csv")
    rl_sha = sha256(remove_list)
    if rl_sha != summary.get("remove_list", {}).get("sha256"):
        raise Stop(f"{remove_list} changed after apply used it (sha256 {rl_sha[:12]}…, apply recorded "
                   f"{str(summary.get('remove_list', {}).get('sha256'))[:12]}…)")
    overlap_sum = read_json(stage_output(m, "overlap", repo) / "overlap_summary.json", "overlap's summary")
    dedup_sum = read_json(stage_output(m, "dedup", repo) / "dedup_summary.json", "dedup's summary")
    o_cfg, d_cfg = overlap_sum.get("config"), dedup_sum.get("config")
    checked = (dedup_sum.get("overlap_run") or {}).get("checked_sha256") or {}
    exact = overlap_sum.get("method") == "exact_hash"   # hash_overlap.py: no k or floor, the H1 key instead
    for what, have, keys in ((("overlap_summary.json", overlap_sum, ("normalize_id", "key")) if exact
                              else ("overlap_summary.json config", o_cfg, ("k", "floor"))),
                             ("dedup_summary.json config", d_cfg, ("cross_pack", "pack_order", "licence_usable", "default_licence_usable")),
                             ("dedup_summary.json overlap_run.checked_sha256", checked, ("overlap_matches.csv", "overlap_docs.parquet"))):
        lacking = [k for k in keys if not isinstance(have, dict) or k not in have]
        if lacking:
            raise Stop(f"{what} has no {', '.join(lacking)}: the shard records the settings dedup ran with")
    files = {"matches_sha256": checked["overlap_matches.csv"], "docs_sha256": checked["overlap_docs.parquet"]}
    if exact:
        wrote = job.get("text_hash")
        if not isinstance(wrote, dict) or wrote.get("normalize_id") != overlap_sum["normalize_id"]:
            raise Stop(f"{job_path}: the clean job records no text_hash of normalize {overlap_sum['normalize_id']!r}, the "
                       "keys the hash-only overlap grouped: the hashes dedup used do not come from these cleaned parts")
        overlap = {"method": "exact_hash", **files, "normalize_id": overlap_sum["normalize_id"], "key": overlap_sum["key"],
                   "code_sha256": stages["overlap"].get("code_sha256")}
    else:
        overlap = {**files, "k": o_cfg["k"], "floor": o_cfg["floor"], "code_sha256": stages["overlap"].get("code_sha256")}
    return {"clean_py_sha256": clean_sha, "f2_set_sha256": f2_set,
            "dedup": {"remove_list_sha256": rl_sha, "remove_list_rows": summary["remove_list"]["rows"], "overlap": overlap,
                      "settings": {k: d_cfg[k] for k in ("cross_pack", "pack_order", "licence_usable", "default_licence_usable")},
                      "code_sha256": stages["dedup"].get("code_sha256")}}


def write_record(manifest, repo=REPO):
    """Write <run>/cleaning_pipeline.json (next to the manifest) from processing_record. Returns (path, record)."""
    record = processing_record(manifest, repo)
    path = Path(manifest).resolve().parent / "cleaning_pipeline.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    return path, record


def mode_of(input_path, manifest):
    """'full' for a part (or a folder) under <run>/final, the run the manifest belongs to; 'streaming' otherwise."""
    final = (Path(manifest).resolve().parent / "final").resolve()
    where = Path(input_path).resolve()
    return "full" if where == final or final in where.parents else "streaming"


def load(input_part, manifest, repo=REPO, no_f2=False):
    input_part, manifest, repo = Path(input_part), Path(manifest), Path(repo)
    if mode_of(input_part, manifest) == "streaming":
        return load_streamed(input_part, manifest, no_f2)
    if no_f2:
        raise Stop(f"--no-f2 works only in streaming mode: {input_part} is under <run>/final, where the full chain (with F2) "
                   "is required")
    m, stages = read_manifest(manifest)
    run = manifest.resolve().parent
    split, pack_id, part = where_in_run(input_part, run)
    if not input_part.is_file():
        raise Stop(f"--input {input_part} is not a file")

    def out_of(stage):
        return stage_output(m, stage, repo)

    # the final part and its F2 report
    packs, rows = pack_ids_and_rows(input_part)
    if packs != {pack_id} and (packs or rows):  # an empty part (dedup or F2 removed every row) has no pack_id to hold
        raise Stop(f"{split}/{part}: its pack_id column holds {sorted(packs)}, the part sits in pack {pack_id}")
    final_sha = sha256(input_part)
    f2 = read_json(input_part.with_name(input_part.name + ".f2.json"), f"the F2 report of {split}/{part}")
    if f2.get("output_sha256") != final_sha:
        raise Stop(f"{split}/{part}: the part is not what F2 wrote (sha256 {final_sha[:12]}…, its F2 report says "
                   f"{str(f2.get('output_sha256'))[:12]}…): it changed after F2")
    if f2.get("errors"):
        raise Stop(f"{split}/{part}: F2 reported {len(f2['errors'])} error(s) on this part")
    if f2.get("set_sha256") != stages["f2"].get("set_sha256"):
        raise Stop(f"{split}/{part}: F2 used fingerprint set {str(f2.get('set_sha256'))[:12]}…, the manifest records "
                   f"{str(stages['f2'].get('set_sha256'))[:12]}…")
    if f2.get("kept") != rows or f2.get("rows") != rows + f2.get("dropped_by_f2", 0):
        raise Stop(f"{split}/{part}: F2 reports rows {f2.get('rows')}, kept {f2.get('kept')}, dropped "
                   f"{f2.get('dropped_by_f2')}; the part has {rows} rows")

    # apply: F2 read what apply wrote
    summary_path = run / "deduped" / "apply_dedup_summary.json"
    summary = read_json(summary_path, "apply's summary")
    entry = one([p for p in summary.get("parts", []) if p["split"] == split and p["part"] == part],
                f"{summary_path} for {split}/{part}")
    if entry["output_sha256"] != f2.get("input_sha256"):
        raise Stop(f"{split}/{part}: F2 read a part with sha256 {str(f2.get('input_sha256'))[:12]}…, apply wrote "
                   f"{entry['output_sha256'][:12]}…")
    if entry["kept"] != f2["rows"]:
        raise Stop(f"{split}/{part}: apply kept {entry['kept']} rows, F2 read {f2['rows']}")

    # dedup: the remove list apply used is the one on disk, and every removed doc has its group
    dedup_out = out_of("dedup")
    remove_list = dedup_out / "remove_list.csv"
    if not remove_list.is_file():
        raise Stop(f"{dedup_out} has no remove_list.csv")
    rl_sha = sha256(remove_list)
    if rl_sha != summary.get("remove_list", {}).get("sha256"):
        raise Stop(f"{remove_list} changed after apply used it (sha256 {rl_sha[:12]}…, apply recorded "
                   f"{str(summary.get('remove_list', {}).get('sha256'))[:12]}…)")
    listed = csv_rows(remove_list, split, part)
    if len(listed) != entry["removed"]:
        raise Stop(f"{split}/{part}: the remove list names {len(listed)} rows, apply removed {entry['removed']}")
    groups = {int(r["row_in_part"]): r for r in csv_rows(out_of("dedup") / "dedup_groups.csv", split, part)
              if r["role"] == "removed"}
    removed = []
    for r in sorted(listed, key=lambda r: int(r["row_in_part"])):
        g = groups.get(int(r["row_in_part"]))
        if g is None or g["doc_id"] != r["doc_id"]:
            raise Stop(f"{split}/{part} row {r['row_in_part']} (doc_id {r['doc_id']}): removed by the list, but "
                       "dedup_groups.csv has no removed member there")
        removed.append({"doc_id": r["doc_id"], "row_in_part": int(r["row_in_part"]), "group_id": g["group_id"],
                        "priority_rule": int(g["priority_rule"])})

    # clean: the cleaned part apply read is the one clean wrote, and clean's job_summary names the raw part
    clean_out = out_of("clean")
    job_path = clean_out / "job_summary.json"
    if not job_path.is_file():
        raise Stop(f"{clean_out} has no job_summary.json: the shard needs the sha256 of the raw sample part, "
                   "which only the clean job's summary records")
    job = read_json(job_path, "the clean job's summary")
    cleaned = one([p for p in job.get("parts", []) if p.get("part") == f"{split}/{part}"],
                  f"{job_path} for {split}/{part}")
    if cleaned.get("output_sha256") != entry["input_sha256"]:
        raise Stop(f"{split}/{part}: apply read a cleaned part with sha256 {entry['input_sha256'][:12]}…, the clean job "
                   f"wrote {str(cleaned.get('output_sha256'))[:12]}…")
    if not job.get("clean_sha256") or not cleaned.get("input_sha256"):
        raise Stop(f"{job_path}: no clean_sha256 or no input_sha256 for {split}/{part}")

    return {
        "part": {"split": split, "part": part, "pack_id": pack_id, "path": input_part.as_posix()},
        "final": {"sha256": final_sha, "rows": rows},
        "raw_input": {"sha256": cleaned["input_sha256"], "part": f"{split}/{part}"},
        "clean": {"clean_py_sha256": job["clean_sha256"], "status": cleaned.get("status")},
        "dedup": {"remove_list_sha256": rl_sha, "remove_list_rows": summary["remove_list"]["rows"], "removed": removed},
        "f2": {"set_sha256": f2["set_sha256"], "run_f2_py_sha256": f2.get("run_f2_py_sha256"),
               "dropped": f2.get("dropped", [])},
        "counts": {"cleaned": entry["rows"], "removed_by_dedup": entry["removed"],
                   "dropped_by_f2": f2["dropped_by_f2"], "final": rows},
        "pipeline": {"manifest_sha256": sha256(manifest), "run_id": m.get("run_id"), "git_commit": m.get("git_commit")},
        "record": processing_record(manifest, repo),
    }


def f2_pin():
    """The fingerprint set F2 must have used: f2_part.py's pinned SET_SHA256 (G9's v3.2, also Team 9's production pin)."""
    pipeline = str(Path(__file__).resolve().parents[1] / "pipeline")
    if pipeline not in sys.path:
        sys.path.insert(0, pipeline)
    import f2_part
    return f2_part.SET_SHA256


def where_streamed(input_part):
    """(split, pack_id, part) of <F2 out>/<split>/<pack>/<part>.parquet, else Stop."""
    bits = Path(input_part).resolve().parts[-3:]
    if len(bits) < 3 or bits[0] not in SPLITS or not bits[2].endswith(".parquet"):
        raise Stop(f"--input {input_part}: expected <F2 out>/<train or heldout>/<pack>/<part>.parquet")
    return bits[0], bits[1], f"{bits[1]}/{bits[2]}"


def streaming_record(clean_config, no_f2=False):
    """cleaning_pipeline.json in streaming mode: the same for every part made with one cleaner config and F2 set, so every
    shard of a streamed run names one processing record. Dedup is deferred: the drop list is named later, per part.
    With "minhash": false in the config nothing is deferred: overlap, dedup and apply are recorded as MINHASH_DISABLED."""
    cfg = read_json(clean_config, "the clean job's config (cfg/clean.json)")
    if not cfg.get("clean_sha256"):
        raise Stop(f"{clean_config}: no clean_sha256 (the cleaner pin)")
    if "minhash" not in cfg:
        raise Stop(f"{clean_config}: no \"minhash\" key (R2). Set it true (the part keeps its MinHash signature files, the global "
                   "dedup's only input) or false (MinHash off by decision of 7 Dec 2026: no global dedup drop list)")
    state = MINHASH_DISABLED if cfg["minhash"] is False else DEFERRED
    return {"mode": "streaming", "clean_py_sha256": cfg["clean_sha256"], "clean_config_sha256": sha256(clean_config),
            "f2_set_sha256": "" if no_f2 else f2_pin(), **({"f2": F2_NOT_RUN} if no_f2 else {}),
            "dedup": {"overlap": state, "dedup": state, "apply": state, "drop_list_sha256": ""}}


def dedup_state(record):
    """DEFERRED, or MINHASH_DISABLED when the run's cleaner config has "minhash": false. Read from the streaming record."""
    return MINHASH_DISABLED if record["dedup"]["dedup"] == MINHASH_DISABLED else DEFERRED


def load_streamed(input_part, manifest, no_f2=False):
    """load() for a streamed part: see STREAMING MODE. Returns the same keys as load(), with dedup deferred.

    NO-F2 MODE (no_f2, run_shards.py / shard_writer.py --no-f2; TSAI's decision of 4 Dec: the production data run is clean,
    tokenize, shard, upload, with no benchmark check): --input is the clean job's output, <clean out>/<split>/<pack>/<part>,
    with job_summary.json in <clean out>. The part must be the clean job's output (its sha256 and rows), and no F2 report
    may sit next to it. F2 is recorded as "not run by decision", with an empty set sha256 and no report, in the part
    manifest, in cleaning_pipeline.json and (decontam_set_sha256 "") in every shard manifest. Streaming only."""
    input_part, manifest = Path(input_part), Path(manifest)
    m = read_json(manifest, "the pipeline manifest")
    if m.get("tool") != "run_pipeline.py":
        raise Stop(f"{manifest} is not a run_pipeline.py manifest")
    failed = [c for c in m.get("checks", []) if not c.get("ok")]
    if failed:
        raise Stop(f"{manifest} holds a failed check: {failed[0].get('stage')}: {failed[0].get('check')}")
    ran = sorted({s.get("stage") for s in m.get("stages", [])} & {"overlap", "dedup", "apply"})
    if ran:  # a run that deduplicates its parts is not a streaming run: its parts are under <run>/final
        raise Stop(f"--input {input_part} is outside <run>/final, but {manifest} records stage(s) {', '.join(ran)}: a "
                   "streamed part's run records no overlap, dedup or apply")
    split, pack_id, part = where_streamed(input_part)
    if not input_part.is_file():
        raise Stop(f"--input {input_part} is not a file")
    clean_config = manifest.resolve().parent / "cfg" / "clean.json"
    record = streaming_record(clean_config, no_f2)

    # the final part and its F2 report: F2 read the cleaned part directly (no dedup or apply between them)
    packs, rows = pack_ids_and_rows(input_part)
    if packs != {pack_id} and (packs or rows):
        raise Stop(f"{split}/{part}: its pack_id column holds {sorted(packs)}, the part sits in pack {pack_id}")
    final_sha = sha256(input_part)
    report_path = input_part.with_name(input_part.name + ".f2.json")
    if no_f2:
        return _no_f2(input_part, manifest, m, split, pack_id, part, rows, final_sha, report_path, clean_config, record)
    f2 = read_json(report_path, f"the F2 report of {split}/{part}")
    if f2.get("output_sha256") != final_sha:
        raise Stop(f"{split}/{part}: the part is not what F2 wrote (sha256 {final_sha[:12]}…, its F2 report says "
                   f"{str(f2.get('output_sha256'))[:12]}…): it changed after F2")
    if f2.get("errors"):
        raise Stop(f"{split}/{part}: F2 reported {len(f2['errors'])} error(s) on this part")
    if f2.get("set_sha256") != record["f2_set_sha256"]:
        raise Stop(f"{split}/{part}: F2 used fingerprint set {str(f2.get('set_sha256'))[:12]}…, the pinned set is "
                   f"{record['f2_set_sha256'][:12]}…")
    if not all(isinstance(f2.get(k), int) for k in ("rows", "kept", "dropped_by_f2"))             or f2["kept"] != rows or f2["rows"] != rows + f2["dropped_by_f2"]:
        raise Stop(f"{split}/{part}: F2 reports rows {f2.get('rows')}, kept {f2.get('kept')}, dropped "
                   f"{f2.get('dropped_by_f2')}; the part has {rows} rows")

    # clean: the cleaned part F2 read (the report's "input") is in the clean job's output, next to its job_summary.json
    read = Path(f2.get("input") or "")
    if not read.is_absolute() and not read.is_file():  # stream_v1 with a relative --work: try where the F2 stage ran
        read = next((c for c in (report_path.parents[k] / read for k in range(len(report_path.parents))) if c.is_file()), read)
    if read.parts[-3:] != (split, *part.split("/")):
        raise Stop(f"{split}/{part}: its F2 report read {f2.get('input')!r}, not the cleaned part {split}/{part}")
    clean_dir = read.parents[2]
    job_path, job, cleaned = _clean_job(clean_dir, clean_config, record, split, part)
    if cleaned.get("output_sha256") != f2.get("input_sha256"):
        raise Stop(f"{split}/{part}: F2 read a part with sha256 {str(f2.get('input_sha256'))[:12]}…, the clean job wrote "
                   f"{str(cleaned.get('output_sha256'))[:12]}…")
    if cleaned.get("output_rows") != f2["rows"]:
        raise Stop(f"{split}/{part}: the clean job wrote {cleaned.get('output_rows')} rows, F2 read {f2['rows']}")
    clean_record = _clean_record(job, job_path, cleaned, clean_config, split, part)
    return {
        "part": {"split": split, "part": part, "pack_id": pack_id, "path": input_part.as_posix()},
        "final": {"sha256": final_sha, "rows": rows},
        "raw_input": {"sha256": cleaned["input_sha256"], "part": f"{split}/{part}"},
        "clean": clean_record,
        "dedup": {"status": dedup_state(record), "drop_list_sha256": "", "removed_by_dedup": None, "removed": None},  # not known yet
        "deferred": {s: dedup_state(record) for s in ("overlap", "dedup", "apply")},
        "local": {"clean_dir": clean_dir.as_posix()},  # for the shard stage only; never written to a manifest
        "f2": {"set_sha256": f2["set_sha256"], "run_f2_py_sha256": f2.get("run_f2_py_sha256"), "dropped": f2.get("dropped", []),
               "report_sha256": sha256(report_path), "input_sha256": f2["input_sha256"], "output_sha256": f2["output_sha256"],
               "rows": f2["rows"], "kept": f2["kept"], "dropped_by_f2": f2["dropped_by_f2"]},
        "counts": {"cleaned": f2["rows"], "removed_by_dedup": None, "dropped_by_f2": f2["dropped_by_f2"], "final": rows},
        "pipeline": {"mode": "streaming", "manifest_sha256": sha256(manifest), "run_id": m.get("run_id"),
                     "git_commit": m.get("git_commit")},
        "record": record,
    }


def _no_f2(input_part, manifest, m, split, pack_id, part, rows, final_sha, report_path, clean_config, record):
    """load_streamed's NO-F2 MODE: the part is the clean job's output itself."""
    if report_path.exists():
        raise Stop(f"{split}/{part}: an F2 report sits next to the part, but --no-f2 shards the clean job's output: run with "
                   "F2, or shard the clean output")
    clean_dir = input_part.resolve().parents[len(part.split("/"))]
    job_path, job, cleaned = _clean_job(clean_dir, clean_config, record, split, part)
    if cleaned.get("output_sha256") != final_sha:
        raise Stop(f"{split}/{part}: the part is not the clean job's output (sha256 {final_sha[:12]}…, the clean job wrote "
                   f"{str(cleaned.get('output_sha256'))[:12]}…)")
    if cleaned.get("output_rows") != rows:
        raise Stop(f"{split}/{part}: the clean job wrote {cleaned.get('output_rows')} rows, the part has {rows}")
    return {
        "part": {"split": split, "part": part, "pack_id": pack_id, "path": input_part.as_posix()},
        "final": {"sha256": final_sha, "rows": rows},
        "raw_input": {"sha256": cleaned["input_sha256"], "part": f"{split}/{part}"},
        "clean": _clean_record(job, job_path, cleaned, clean_config, split, part),
        "dedup": {"status": dedup_state(record), "drop_list_sha256": "", "removed_by_dedup": None, "removed": None},
        "deferred": {s: dedup_state(record) for s in ("overlap", "dedup", "apply")},
        "local": {"clean_dir": clean_dir.as_posix()},
        "f2": {"status": F2_NOT_RUN, "set_sha256": "", "report_sha256": None, "dropped": None, "dropped_by_f2": None},
        "counts": {"cleaned": rows, "removed_by_dedup": None, "dropped_by_f2": None, "final": rows},
        "pipeline": {"mode": "streaming", "f2": F2_NOT_RUN, "manifest_sha256": sha256(manifest), "run_id": m.get("run_id"),
                     "git_commit": m.get("git_commit")},
        "record": record,
    }


def _clean_job(clean_dir, clean_config, record, split, part):
    """(job_summary path, the job summary, the part's entry), checked against the cleaner pin and config."""
    job_path = clean_dir / "job_summary.json"
    if not job_path.is_file():
        raise Stop(f"{clean_dir} has no job_summary.json: the part needs the clean job's summary (the raw part's sha256 "
                   "and the cleaner that ran)")
    job = read_json(job_path, "the clean job's summary")
    if job.get("clean_sha256") != record["clean_py_sha256"]:
        raise Stop(f"{job_path}: the clean job ran clean.py {str(job.get('clean_sha256'))[:12]}…, {clean_config} pins "
                   f"{record['clean_py_sha256'][:12]}…")
    if job.get("config_sha256") != record["clean_config_sha256"]:
        raise Stop(f"{job_path}: the clean job ran with config {str(job.get('config_sha256'))[:12]}…, not {clean_config} "
                   f"({record['clean_config_sha256'][:12]}…)")
    if job.get("errors"):
        raise Stop(f"{job_path}: the clean job recorded {job['errors']} error(s)")
    cleaned = one([p for p in job.get("parts", []) if p.get("part") == f"{split}/{part}"], f"{job_path} for {split}/{part}")
    if not cleaned.get("input_sha256"):
        raise Stop(f"{job_path}: no input_sha256 (the raw part's) for {split}/{part}")
    if read_json(clean_config, "the clean job's config").get("minhash") and not (cleaned.get("minhash") or {}).get("files"):
        raise Stop(f"{job_path}: the clean job recorded no MinHash signature files for {split}/{part}, though "
                   f"{clean_config.name} has minhash on")
    report = clean_dir / "reports" / split / f"{part}.json"
    if report.is_file():  # the cleaner's drops by rule, for part_invariants.py --store (every reason named, Capstone 6)
        rules = read_json(report, "the part's cleaning report").get("rule_counts") or {}
        cleaned = {**cleaned, "rule_drops": {r: c["drop"] for r, c in sorted(rules.items()) if isinstance(c, dict) and c.get("drop")}}
    return job_path, job, cleaned


def _clean_record(job, job_path, cleaned, clean_config, split, part):
    """The part manifest's "clean" block, with the --claim check (#1385)."""
    scope = job.get("scope")
    claim = job.get("claim") if scope == CLAIM_SCOPE else None
    if scope == CLAIM_SCOPE:  # clean_job.py --claim: the part was checked against its claim, not the run's manifest
        if not isinstance(claim, dict):
            raise Stop(f"{job_path}: scope {CLAIM_SCOPE!r} without the claim it was checked against")
        want = {"part": f"{split}/{part}", "sha256": cleaned["input_sha256"], "rows": cleaned.get("input_rows")}
        wrong = [k for k, v in want.items() if claim.get(k) != v]
        if wrong:
            raise Stop(f"{split}/{part}: the clean job's claim gives {', '.join(f'{k} {claim.get(k)!r}' for k in wrong)}, "
                       f"its part entry {', '.join(f'{k} {want[k]!r}' for k in wrong)}")
    summary = {k: cleaned[k] for k in ("status", "input_rows", "output_rows", "actions", "rule_drops", "drop_reasons", "quarantined", "minhash")
               if k in cleaned}
    clean_record = {"clean_py_sha256": job["clean_sha256"], "status": cleaned.get("status"),
                    "config_sha256": job["config_sha256"], "cleaned_part_sha256": cleaned["output_sha256"], "summary": summary,
                    "scope": scope}
    if claim is not None:  # the part manifest records the clean mode and the claim the raw part was checked against
        clean_record["claim"] = {k: claim.get(k) for k in ("schema", "part", "sha256", "bytes", "rows")}
        if "piece_sha256" in claim:  # a .txt piece's own bytes as downloaded (teams/04-ke2/txt_pieces, TSAI on #1511)
            piece = claim["piece_sha256"]  # optional; when the key is there it must be 64 lowercase hex (null and lists too)
            if not (isinstance(piece, str) and len(piece) == 64 and all(c in "0123456789abcdef" for c in piece)):
                raise Stop(f"{split}/{part}: the clean job's claim has a piece_sha256 that is not a lowercase hex sha256")
            clean_record["claim"]["piece_sha256"] = piece  # stream_v1's done_record() reads it from here
        for k in CLAIM_EXTRA:  # where the part came from and how it was extracted (PA-005); absent for older claims
            if k in claim:
                clean_record["claim"][k] = claim[k]
        if isinstance(claim.get("piece"), dict):  # a .txt piece's own record (KE2 txt_to_part): revision, source file hash and byte ranges (V3-PA-001)
            clean_record["claim"]["piece"] = {k: claim["piece"][k] for k in CLAIM_PIECE_KEYS if k in claim["piece"]}
    return clean_record


def part_manifest(info, tokenizer_sha256, cleaning_pipeline_sha256, minhash=None, dictionary_sha256=None, encoder_sha256=None):
    """The part manifest the shard stage writes for a streamed part (with or without a shard): what traces the part to its
    raw file once that file is deleted, and the slot reconcile_drop_list.py fills with the drop list applied to it."""
    out = {"schema": PART_SCHEMA, "mode": "streaming", "part": {k: info["part"][k] for k in ("split", "part", "pack_id")},
            "raw_input": info["raw_input"], "clean": info["clean"],
            "f2": {k: v for k, v in info["f2"].items() if k != "dropped"}, "final": info["final"],
            "tokenizer_sha256": tokenizer_sha256, "cleaning_pipeline_sha256": cleaning_pipeline_sha256,
            "deferred": dict(info["deferred"]), "minhash": minhash or {"files": {}},
            "drop_list": {"sha256": "", "status": info["dedup"]["status"]}}
    claim = (info["clean"] or {}).get("claim") or {}
    if "settings" in claim or "revision" in claim:  # PA-005: the source revision, the extraction settings and the filter counters
        out["source"] = {"hub_id": claim.get("hub_id"), "revision": claim.get("revision")}
        out["extraction_settings"] = claim.get("settings")
        out["extraction_settings_sha256"] = hashlib.sha256(json.dumps(claim.get("settings"), sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        out["filter_counters"] = {k: claim[k] for k in ("source_rows", "rows", "filtered_rows", "repeated_rows", "too_long_rows") if k in claim}
    if info["dedup"]["status"] == MINHASH_DISABLED:  # said plainly: nothing is pending, MinHash dedup was switched off by decision
        out["dedup"] = MINHASH_DISABLED
    if dictionary_sha256 is not None:  # dictionary mode: the dictionary and the encoder binary that made the ids (tokenizer_sha256 is then the dictionary's too)
        out["dictionary_sha256"], out["encoder_sha256"] = dictionary_sha256, encoder_sha256
    return out


def part_manifest_path(out, split, part):
    """<out>/parts/<split>/<pack>/<part file>.json: next to the part's shards, so it is uploaded with them."""
    return Path(out) / "parts" / split / f"{part}.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, help="a part: <run>/final/<split>/<pack>/<part>.parquet (full chain), a streamed part (F2 output), "
                                                "or with --no-f2 the clean job's output")
    ap.add_argument("--no-f2", action="store_true", help="streaming only: the part is the clean job's output (F2 not run by decision)")
    ap.add_argument("--manifest", type=Path, required=True, help="the run's pipeline_manifest.json")
    ap.add_argument("--write-record", action="store_true", help="write <run>/cleaning_pipeline.json instead of checking a part")
    args = ap.parse_args()
    if not args.write_record and not args.input:
        ap.error("--input is required unless --write-record is given")
    try:
        if args.write_record:
            path, record = write_record(args.manifest)
            print(f"wrote {path}\n{json.dumps(record, indent=2)}")
            return
        info = load(args.input, args.manifest, no_f2=args.no_f2)
    except Stop as e:
        sys.exit(f"provenance: {e}")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
