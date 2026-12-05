"""R3 tests: part_invariants.py and s3_readback.py on a made-up run in the formats the stages write (ledger.py's columns,
clean_job.py's reports, shard_writer.py's shard files and run_shards.py's summary). No real data, no network.

  python -m pytest teams/01-data-a/pipeline/tests/test_part_invariants.py -q

The run: train/code-go/part-00000 has 6 raw rows (cleaner drop by RULE-A, a dedup copy, an F2 drop, 3 final: 2 written,
1 left out as secret); train/en-dclm/part-00000 has 3 (a drop by RULE-B, 2 written); heldout/code-go/part-00000 has 2,
both final and not sharded (--split train). The run has the clean job's job_summary.json, the ledger's
ledger_summary.json and an expected inventory next to it, in the shapes inventory_check.py reads.
"""
import hashlib
import json
import shutil
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import PIPELINE
import part_invariants as pi
import s3_readback as s3r
from validation_slice import in_slice

EOS = 130822
# raw part -> [(doc_id, ledger final outcome, n_tokens if written, left-out reason)]
RUN = {
    ("train", "code-go/part-00000.parquet"): [("g0", "dropped_by_clean", None, None), ("g1", "removed_by_dedup", None, None),
                                               ("g2", "dropped_by_f2", None, None), ("g3", "kept", 3, None),
                                               ("g4", "kept", None, "secret"), ("g5", "kept", 5, None)],
    ("train", "en-dclm/part-00000.parquet"): [("e0", "kept", 4, None), ("e1", "dropped_by_clean", None, None),
                                               ("e2", "kept", 2, None)],
    ("heldout", "code-go/part-00000.parquet"): [("h0", "kept", None, None), ("h1", "kept", None, None)],
}
RULES = {("train", "code-go/part-00000.parquet"): "RULE-A", ("train", "en-dclm/part-00000.parquet"): "RULE-B"}
RAW_SHA = {f"{split}/{part}": hashlib.sha256(f"{split}/{part}".encode()).hexdigest() for split, part in RUN}
MANIFEST_SHA = "ab" * 32
HELD = "heldout/code-go/part-00000.parquet"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_ledger(run):
    by_pack = {}
    for (split, part), docs in RUN.items():
        pack = part.split("/")[0]
        kept = [d for d in docs if d[1] != "dropped_by_clean"]
        for i, (doc_id, final, _, _) in enumerate(docs):
            row = {"split": split, "part": part, "pack_id": pack, "doc_id": doc_id, "final": final,
                   "clean_action": "drop" if final == "dropped_by_clean" else "keep",
                   "dedup_role": "removed" if final == "removed_by_dedup" else ("none" if final != "dropped_by_clean" else None),
                   "f2_action": {"dropped_by_f2": "dropped", "kept": "kept"}.get(final),
                   "final_part": part if final == "kept" else None}
            by_pack.setdefault((split, pack), []).append(row)
    kept = {}
    for (split, pack), rows in by_pack.items():
        (run / "ledger" / split).mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), run / "ledger" / split / f"{pack}.parquet")
        kept.setdefault(pack, {})[split] = {"kept": sum(r["final"] == "kept" for r in rows)}
    summary = {"clean_mode": "B", "inputs": {"raw": {"files": [{"part": k, "sha256": v} for k, v in RAW_SHA.items()]}},
               "by_pack": kept}
    (run / "ledger" / "ledger_summary.json").write_text(json.dumps(summary), encoding="utf-8")


def write_reports(run):
    for (split, part), docs in RUN.items():
        drops = sum(d[1] == "dropped_by_clean" for d in docs)
        rule = RULES.get((split, part), "RULE-A")
        report = {"part": f"{split}/{part}", "input_rows": len(docs), "output_rows": len(docs) - drops, "errors": 0,
                  "input_sha256": RAW_SHA[f"{split}/{part}"],
                  "actions": {"keep": len(docs) - drops, "fix": 0, "drop": drops},
                  "rule_counts": {rule: {"keep": len(docs) - drops, "fix": 0, "drop": drops, "error": 0},
                                  "RULE-C": {"keep": len(docs) - drops, "fix": 0, "drop": 0, "error": 0}}}
        path = run / "clean" / "reports" / split / (part + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report), encoding="utf-8")
    job = {"errors": 0, "expected_parts": len(RUN), "completed_parts": len(RUN), "manifest_sha256": MANIFEST_SHA,
           "parts": [{"part": f"{split}/{part}"} for split, part in RUN]}
    (run / "clean" / "job_summary.json").write_text(json.dumps(job), encoding="utf-8")


def write_inventory(path, held_expected="not_sharded"):
    parts = [{"part": f"{split}/{part}", "raw_sha256": RAW_SHA[f"{split}/{part}"], "raw_rows": len(docs),
              "expected": "written" if split == "train" else held_expected} for (split, part), docs in RUN.items()]
    path.write_text(json.dumps({"input_manifest_sha256": MANIFEST_SHA, "packs": ["code-go", "en-dclm"], "parts": parts}),
                    encoding="utf-8")


def write_shard(out, sid, key, docs):
    tokens = sum(n for _, n in docs)
    header = np.zeros(256, dtype="<i4")
    header[:3] = [20261025, 2, tokens]
    with open(out / f"{sid}.bin", "wb") as f:
        header.tofile(f)
        for _, n in docs:
            np.array([7] * (n - 1) + [EOS], dtype="<u4").tofile(f)
    np.save(out / f"{sid}.idx.npy", np.concatenate([[0], np.cumsum([n for _, n in docs])]).astype(np.int64))
    pq.write_table(pa.Table.from_pylist([{"doc_id": d, "input_part": key, "input_row": i, "n_tokens": n}
                                         for i, (d, n) in enumerate(docs)]), out / f"{sid}.docs.parquet")
    (out / f"{sid}.quality_report.json").write_text(json.dumps({"shard_id": sid}), encoding="utf-8")
    names = {"payload": ".bin", "index": ".idx.npy", "sample_metadata": ".docs.parquet", "quality_report": ".quality_report.json"}
    m = {"shard_id": sid, "pack_id": key.split("/")[1], "split": key.split("/")[0], "doc_count": len(docs),
         "token_count": tokens, "payload_bytes": (out / f"{sid}.bin").stat().st_size}
    m |= {f"{k}_uri": sid + s for k, s in names.items()} | {f"{k}_sha256": sha(out / (sid + s)) for k, s in names.items()}
    (out / f"{sid}.json").write_text(json.dumps(m), encoding="utf-8")
    return tokens


def write_shards(run):
    out = run / "shards"
    out.mkdir(parents=True)
    (out / "cleaning_pipeline.json").write_text("{}", encoding="utf-8")
    parts = {}
    for (split, part), docs in RUN.items():
        key, final = f"{split}/{part}", [d for d in docs if d[1] == "kept"]
        if split == "heldout":
            parts[key] = {"pack_id": part.split("/")[0], "status": "not_sharded", "reason": "held-out"}
            continue
        sid = f"{part.split('/')[0]}-train-000000"
        written = [(d, n) for d, _, n, why in final if why is None]
        tokens = write_shard(out, sid, key, written)
        left = {r: sum(1 for d in final if d[3] == r) for r in ("secret", "empty", "special", "roundtrip", "oversize")}
        parts[key] = {"pack_id": part.split("/")[0], "status": "written", "rows_in_part": len(final), "rows_read": len(final),
                      "truncated": False, "docs": len(written), "tokens": tokens, "left_out": left,
                      "shards": [{"shard_id": sid, "docs": len(written), "tokens": tokens, "first_row": 0, "rows_read": len(final)}]}
    (out / "shards_summary.json").write_text(json.dumps({"run_id": "made-up", "settings": {}, "parts": parts}), encoding="utf-8")


@pytest.fixture
def run(tmp_path):
    run = tmp_path / "run"
    write_ledger(run)
    write_reports(run)
    write_shards(run)
    write_inventory(tmp_path / "inventory.json")
    return run


def inventory(run):
    return run.parent / "inventory.json"


def check(run, with_inventory=True):
    return pi.check(run / "clean", run / "ledger", run / "shards", inventory(run) if with_inventory else None)


def edit_json(path, change):
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


# --- part_invariants ---------------------------------------------------------------------------------------------------

def test_valid_run_passes_with_every_drop_named(run):
    r = check(run)
    assert r["ok"], r["problems"]
    go = r["parts"]["train/code-go/part-00000.parquet"]
    assert (go["rows_in"], go["written_docs"], go["written_tokens"]) == (6, 2, 8)
    assert go["dropped"] == {"clean:RULE-A": 1, "dedup:removed": 1, "f2:dropped": 1, "shard:secret": 1}
    held = r["parts"][HELD]
    assert held["dropped"] == {} and held["excluded"] == {"shard:not_sharded": 2}  # held out on purpose, not a drop
    t = r["totals"]
    assert (t["rows_in"], t["written_docs"], t["written_tokens"], t["shards"]) == (11, 4, 14, 2)
    assert sum(t["dropped"].values()) == 5 and t["excluded"] == {"shard:not_sharded": 2}
    assert t["rows_in_equals_written_plus_dropped_plus_excluded"]
    assert r["run"]["inventory_sha256"] == sha(inventory(run)) and r["run"]["shards_summary_sha256"]


def test_cleaner_drops_per_rule_must_add_up(run):
    edit_json(run / "clean/reports/train/code-go/part-00000.parquet.json",
              lambda d: d["rule_counts"]["RULE-C"].update(drop=1))
    assert any("drops per rule sum to 2" in p for p in check(run)["problems"])


def test_report_and_ledger_must_agree_on_rows_in(run):
    edit_json(run / "clean/reports/train/en-dclm/part-00000.parquet.json",
              lambda d: d.update(input_rows=4, output_rows=3, actions={"keep": 3, "fix": 0, "drop": 1}))
    assert any("input_rows 4 != ledger rows 3" in p for p in check(run)["problems"])


def test_shard_tokens_must_equal_per_document_tokens(run):
    docs = run / "shards/code-go-train-000000.docs.parquet"
    t = pq.read_table(docs)
    pq.write_table(t.set_column(t.schema.get_field_index("n_tokens"), "n_tokens", pa.array([3, 6], pa.int64())), docs)
    problems = check(run)["problems"]
    assert any("token counts disagree" in p and "sum of docs n_tokens = 9" in p for p in problems)
    assert any("tokens in shards: summary 8 tokens" in p for p in problems)


def test_summary_tokens_must_match_the_shards(run):
    edit_json(run / "shards/shards_summary.json",
              lambda d: d["parts"]["train/en-dclm/part-00000.parquet"].update(tokens=7))
    assert any("en-dclm" in p and "tokens or docs are not the sum" in p for p in check(run)["problems"])


def test_a_final_row_neither_written_nor_left_out_fails(run):
    edit_json(run / "shards/shards_summary.json",
              lambda d: d["parts"]["train/code-go/part-00000.parquet"]["left_out"].update(secret=0))
    problems = check(run)["problems"]
    assert any("3 final rows != 2 written + 0 left out + 0 not in slice" in p for p in problems)
    assert any("rows in 6 != written 2 + dropped 3 + excluded 0" in p for p in problems)


def test_inconsistent_ledger_row_fails(run):
    path = run / "ledger/train/en-dclm.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[0]["final_part"] = None  # kept, but in no final part
    pq.write_table(pa.Table.from_pylist(rows), path)
    assert any("kept but in no final part" in p for p in check(run)["problems"])


def test_missing_shard_file_and_unlisted_shard_fail(run):
    (run / "shards/en-dclm-train-000000.json").unlink()
    shutil.copy(run / "shards/code-go-train-000000.json", run / "shards/code-go-train-000009.json")
    edit_json(run / "shards/code-go-train-000009.json", lambda d: d.update(shard_id="code-go-train-000009"))
    problems = check(run)["problems"]
    assert any("no manifest on disk: ['en-dclm-train-000000']" in p for p in problems)
    assert any("not in shards_summary.json: ['code-go-train-000009']" in p for p in problems)


def test_cli_writes_outputs_and_exits_1_on_failure(run, tmp_path):
    cmd = [sys.executable, "-I", str(PIPELINE / "part_invariants.py"), "--run", str(run), "--inventory", str(inventory(run)),
           "--out", str(tmp_path / "ok")]
    assert subprocess.run(cmd, capture_output=True).returncode == 0
    report = json.loads((tmp_path / "ok/part_invariants.json").read_text(encoding="utf-8"))
    assert report["ok"] and (tmp_path / "ok/part_invariants.csv").read_text(encoding="utf-8").startswith("part,status")
    edit_json(run / "shards/shards_summary.json", lambda d: d["parts"].pop("train/en-dclm/part-00000.parquet"))
    cmd[-1] = str(tmp_path / "bad")
    assert subprocess.run(cmd, capture_output=True).returncode == 1
    assert not json.loads((tmp_path / "bad/part_invariants.json").read_text(encoding="utf-8"))["ok"]


# --- held-out accounting: the validation slice ---------------------------------------------------------------------------

def slice_heldout(run, fraction, seed, written, not_in_slice=None, split="all"):
    """Rewrite the held-out part as sharded with --split <split> --validation-fraction <fraction>: `written` of h0, h1
    go to a validation shard of 4 tokens each; the summary records not_in_slice (left out when None)."""
    out = run / "shards"
    sid = "code-go-validation-000000"
    tokens = write_shard(out, sid, HELD, [(d, 4) for d in written]) if written else 0  # no doc written: no shard
    left = {r: 0 for r in ("secret", "empty", "special", "roundtrip", "oversize")}
    if not_in_slice is not None:
        left["not_in_slice"] = not_in_slice

    def change(d):
        d["settings"] = {"split": split, "validation_fraction": fraction, "validation_seed": seed}
        d["parts"][HELD] = {"pack_id": "code-go", "status": "written" if written else "all_left_out", "rows_in_part": 2,
                            "rows_read": 2, "truncated": False, "docs": len(written), "tokens": tokens, "left_out": left,
                            "shards": [{"shard_id": sid, "docs": len(written), "tokens": tokens}] if written else []}
    edit_json(out / "shards_summary.json", change)
    write_inventory(inventory(run), held_expected=["written", "all_left_out"])


def a_seed_with_one_doc_in_the_half_slice():
    return next(s for s in range(1000) if [in_slice(s, "code-go", d, 0.5) for d in ("h0", "h1")] == [True, False])


def test_sliced_heldout_not_in_slice_is_an_exclusion_recomputed_from_doc_ids(run):
    seed = a_seed_with_one_doc_in_the_half_slice()
    slice_heldout(run, 0.5, seed, ["h0"], not_in_slice=1)
    r = check(run)
    assert r["ok"], r["problems"]
    assert r["parts"][HELD]["excluded"] == {"shard:not_in_slice": 1} and r["parts"][HELD]["dropped"] == {}


def test_sliced_heldout_gap_is_never_taken_as_the_slice(run):
    seed = a_seed_with_one_doc_in_the_half_slice()
    slice_heldout(run, 0.5, seed, ["h0"], not_in_slice=None)  # one final row unexplained
    problems = check(run)["problems"]
    assert any("not_in_slice: shard summary 0, recomputed from the ledger's doc ids 1" in p for p in problems)
    assert any("2 final rows != 1 written + 0 left out + 0 not in slice" in p for p in problems)


def test_sliced_heldout_wrong_not_in_slice_count_fails(run):
    seed = a_seed_with_one_doc_in_the_half_slice()
    slice_heldout(run, 0.5, seed, [], not_in_slice=2)  # h0 is in the slice: it cannot be outside it
    assert any("not_in_slice: shard summary 2, recomputed from the ledger's doc ids 1" in p for p in check(run)["problems"])


def test_unsliced_heldout_with_fraction_1_cannot_claim_not_in_slice(run):
    slice_heldout(run, 1.0, 7, ["h0"], not_in_slice=1)
    problems = check(run)["problems"]
    assert any("not_in_slice 1, but the part was not sliced (heldout, validation_fraction 1.0)" in p for p in problems)


def test_unsliced_heldout_with_fraction_1_and_a_gap_fails(run):
    slice_heldout(run, 1.0, 7, ["h0"], not_in_slice=None)
    assert any("2 final rows != 1 written + 0 left out + 0 not in slice" in p for p in check(run)["problems"])


def test_not_sharded_is_an_exclusion_only_when_split_leaves_the_folder_out(run):
    edit_json(run / "shards/shards_summary.json", lambda d: d.update(settings={"split": "all"}))
    assert any("not_sharded, but --split all shards the heldout parts" in p for p in check(run)["problems"])


# --- shard header: G6's own check -----------------------------------------------------------------------------------------

def test_shard_header_is_checked_by_the_loaders_open_shard(run):
    path = run / "shards/en-dclm-train-000000.bin"
    data = bytearray(path.read_bytes())
    data[4:8] = (3).to_bytes(4, "little")  # version 3
    path.write_bytes(bytes(data))
    problems = check(run)["problems"]
    assert any("en-dclm-train-000000.bin rejected by dataio.loader.open_shard" in p for p in problems)
    assert any("token counts disagree" in p and ".bin header count = None" in p for p in problems)


def test_shard_size_must_match_header_and_payload_bytes(run):
    path = run / "shards/en-dclm-train-000000.bin"
    path.write_bytes(path.read_bytes() + b"\0\0\0\0")
    problems = check(run)["problems"]
    assert any("open_shard" in p and "truncated or oversized" in p for p in problems)
    assert any("payload_bytes" in p for p in problems)


# --- coverage: cleaning reports, the clean job and the expected inventory ------------------------------------------------

def test_a_missing_cleaning_report_fails(run):
    (run / "clean/reports/train/en-dclm/part-00000.parquet.json").unlink()
    problems = check(run)["problems"]
    assert any("train/en-dclm/part-00000.parquet: no cleaning report" in p for p in problems)
    assert any("clean: job_summary.json names 3 part(s), expects 3, 2 report(s) on disk" in p for p in problems)


def test_the_clean_job_must_have_completed_every_expected_part(run):
    edit_json(run / "clean/job_summary.json", lambda d: d.update(expected_parts=4, errors=1))
    problems = check(run)["problems"]
    assert any("completed_parts 3 != expected_parts 4" in p for p in problems)
    assert any("records 1 error(s)" in p for p in problems)


def test_an_inventory_part_missing_from_the_run_fails(run):
    def add(d):
        d["parts"].append({"part": "train/en-dclm/part-00001.parquet", "raw_sha256": "cd" * 32, "raw_rows": 5,
                           "expected": "written"})
    edit_json(inventory(run), add)
    r = check(run)
    assert not r["ok"]
    assert any("train/en-dclm/part-00001.parquet: no cleaning report" in p for p in r["problems"])
    assert any("not in shards_summary.json" in p for p in r["problems"])
    assert any("the ledger holds exactly the listed parts" in p for p in r["problems"])


def test_a_run_part_missing_from_the_inventory_fails(run):
    edit_json(inventory(run), lambda d: d.update(parts=[p for p in d["parts"] if p["part"] != HELD]))
    problems = check(run)["problems"]
    assert any(f"{HELD}: not in the expected inventory" in p for p in problems)


def test_a_raw_part_that_is_not_the_inventorys_fails(run):
    edit_json(run / "clean/reports/train/en-dclm/part-00000.parquet.json", lambda d: d.update(input_sha256="ee" * 32))
    assert any("input_sha256 is not the inventory's raw_sha256" in p for p in check(run)["problems"])


def test_the_runs_recorded_inventory_is_required_and_must_match(run):
    (run / "pipeline_manifest.json").write_text(json.dumps({"inventory": {"file": "inv.json", "sha256": "12" * 32}}),
                                               encoding="utf-8")
    manifest = run / "pipeline_manifest.json"
    assert any("give --inventory" in p for p in pi.check(run / "clean", run / "ledger", run / "shards", None, manifest)["problems"])
    assert any("is not the run's" in p
               for p in pi.check(run / "clean", run / "ledger", run / "shards", inventory(run), manifest)["problems"])


# --- s3_readback --------------------------------------------------------------------------------------------------------

class Body:
    def __init__(self, data):
        self.data = data

    def iter_chunks(self, size):
        for i in range(0, len(self.data), size):
            yield self.data[i:i + size]


class FakeS3:
    """get_object over an in-memory bucket, as boto3's client returns it."""
    def __init__(self):
        self.objects = {}

    def upload_folder(self, folder, bucket, prefix):
        for p in folder.iterdir():
            self.objects[(bucket, f"{prefix}/{p.name}")] = p.read_bytes()

    def get_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise FileNotFoundError(f"NoSuchKey {Key}")
        return {"Body": Body(self.objects[(Bucket, Key)])}


S3 = "s3://made-up-bucket/corpus/shards"


def invariants(run, tmp_path, with_inventory=True):
    out = tmp_path / "invariants"
    pi.write(check(run, with_inventory), out)
    return out / "part_invariants.json"


def gate(run, receipt, report, s3=None):
    return s3r.gate(receipt, run / "shards", report, inventory(run), s3=s3 or S3)


@pytest.fixture
def uploaded(run):
    client = FakeS3()
    client.upload_folder(run / "shards", "made-up-bucket", "corpus/shards")
    return client


def test_read_back_of_every_shard_allows_deletion(run, uploaded, tmp_path):
    r = s3r.verify(run / "shards", S3, client=uploaded, check_local=True)
    assert r["verified"] and not r["problems"]
    assert r["raw_deletion_allowed"] is False  # a receipt alone never allows deletion: only the gate does
    assert r["counts"]["shards"] == 2 and r["counts"]["objects"] == 2 * 5 + 2 and r["counts"]["ok"] == 12
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps(r), encoding="utf-8")
    assert gate(run, receipt, invariants(run, tmp_path)) == []


def test_a_changed_byte_in_s3_blocks_deletion(run, uploaded):
    key = ("made-up-bucket", "corpus/shards/code-go-train-000000.bin")
    data = bytearray(uploaded.objects[key])
    data[-1] ^= 1
    uploaded.objects[key] = bytes(data)
    r = s3r.verify(run / "shards", S3, client=uploaded)
    assert not r["verified"] and not r["raw_deletion_allowed"]
    assert [o["status"] for o in r["objects"] if o["key"] == key[1]] == ["sha256 mismatch"]


def test_a_missing_or_short_object_blocks_deletion(run, uploaded):
    del uploaded.objects[("made-up-bucket", "corpus/shards/en-dclm-train-000000.idx.npy")]
    key = ("made-up-bucket", "corpus/shards/code-go-train-000000.bin")
    uploaded.objects[key] = uploaded.objects[key][:-4]
    r = s3r.verify(run / "shards", S3, client=uploaded)
    statuses = {o["key"].rsplit("/", 1)[1]: o["status"] for o in r["objects"]}
    assert statuses["en-dclm-train-000000.idx.npy"].startswith("error: FileNotFoundError")
    assert statuses["code-go-train-000000.bin"] in ("sha256 mismatch", "size mismatch")
    assert not r["verified"] and r["counts"]["failed"] == 2


def test_dry_run_plans_without_network_and_never_allows_deletion(run, tmp_path):
    out = tmp_path / "dry.json"
    code = s3r.main(["--shards", str(run / "shards"), "--s3", S3, "--out", str(out), "--dry-run", "--check-local"])
    r = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0 and r["dry_run"] and not r["raw_deletion_allowed"]
    assert {o["status"] for o in r["objects"]} == {"planned"} and r["counts"]["objects"] == 12
    assert "the receipt is from a dry run" in gate(run, out, invariants(run, tmp_path))


def test_gate_refuses_when_the_shards_changed_after_the_read_back(run, uploaded, tmp_path):
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps(s3r.verify(run / "shards", S3, client=uploaded)), encoding="utf-8")
    report = invariants(run, tmp_path)
    edit_json(run / "shards/shards_summary.json", lambda d: d.update(run_id="another"))
    problems = gate(run, receipt, report)
    assert any("shards changed after the read-back" in p for p in problems)
    assert any("invariants report was not made from this shard folder" in p for p in problems)


def test_pack_split_layout_and_local_check(run, uploaded):
    objects, _, problems = s3r.plan(run / "shards", S3, layout="pack-split", check_local=True)
    assert not problems
    assert "corpus/shards/code-go/train/code-go-train-000000.bin" in {o["key"] for o in objects}
    (run / "shards/en-dclm-train-000000.quality_report.json").write_text("{}", encoding="utf-8")
    _, _, problems = s3r.plan(run / "shards", S3, check_local=True)
    assert any("quality_report.json sha256 differs" in p for p in problems)


def test_bad_s3_uri_is_refused(run):
    with pytest.raises(ValueError):
        s3r.plan(run / "shards", "https://example.org/shards")


# --- the deletion gate: invariants PASS and S3 PASS, bound to the same run and inventory ----------------------------------

@pytest.fixture
def receipt(run, uploaded, tmp_path):
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(s3r.verify(run / "shards", S3, client=uploaded)), encoding="utf-8")
    return path


def test_gate_refuses_failed_invariants(run, receipt, tmp_path):
    edit_json(run / "clean/reports/train/en-dclm/part-00000.parquet.json", lambda d: d.update(errors=1))
    problems = gate(run, receipt, invariants(run, tmp_path))
    assert "the invariants report is not a PASS of part_invariants.py" in problems
    assert any("1 part(s) did not pass the invariants" in p for p in problems)


def test_gate_refuses_invariants_checked_without_or_against_another_inventory(run, receipt, tmp_path):
    assert "the invariants were checked without the expected inventory" in gate(run, receipt, invariants(run, tmp_path, False))
    report = invariants(run, tmp_path)
    edit_json(inventory(run), lambda d: d.update(_note="changed after the check"))
    assert any("checked against another inventory" in p for p in gate(run, receipt, report))


def test_gate_refuses_an_inventory_part_missing_from_the_report(run, receipt, tmp_path):
    report = invariants(run, tmp_path)
    edit_json(report, lambda d: d["parts"].pop(HELD))
    assert any("inventory part(s) missing from the invariants report" in p for p in gate(run, receipt, report))


def test_gate_refuses_a_missing_invariants_report(run, receipt, tmp_path):
    assert any("invariants report cannot be read" in p for p in gate(run, receipt, tmp_path / "none.json"))


def test_gate_checks_every_recorded_read_hash_and_size(run, receipt, tmp_path):
    report = invariants(run, tmp_path)
    edit_json(receipt, lambda d: d["objects"][0].update(read_sha256="00" * 32))
    assert any("not read back with the expected sha256 and size" in p for p in gate(run, receipt, report))
    edit_json(receipt, lambda d: d["objects"][0].update(read_sha256=d["objects"][0]["sha256"], read_bytes=1))
    assert any("not read back with the expected sha256 and size" in p for p in gate(run, receipt, report))


def test_gate_needs_complete_object_coverage(run, receipt, tmp_path):
    report = invariants(run, tmp_path)
    edit_json(receipt, lambda d: d.update(objects=d["objects"][1:]))
    assert any("1 object(s) not in the receipt" in p for p in gate(run, receipt, report))
    edit_json(receipt, lambda d: d.update(objects=d["objects"] + d["objects"][:1]))
    assert any("twice" in p for p in gate(run, receipt, report))


def test_gate_cli_needs_invariants_and_inventory(run, receipt, tmp_path):
    report = invariants(run, tmp_path)
    base = [sys.executable, "-I", str(PIPELINE / "s3_readback.py"), "--gate", str(receipt), "--shards", str(run / "shards")]
    assert subprocess.run(base, capture_output=True).returncode == 2
    full = base + ["--invariants", str(report), "--inventory", str(inventory(run))]
    assert subprocess.run(full, capture_output=True).returncode == 2  # --s3 is required too
    cleared = tmp_path / "cleared.json"
    done = subprocess.run(full + ["--s3", S3, "--cleared-out", str(cleared)], capture_output=True)
    assert done.returncode == 0, done.stderr
    lists = json.loads(cleared.read_text(encoding="utf-8"))
    assert lists["raw_parts_cleared"] == ["train/code-go/part-00000.parquet", "train/en-dclm/part-00000.parquet"]
    assert [x["part"] for x in lists["raw_parts_not_cleared"]] == [HELD]
    assert "shard:not_sharded" in lists["raw_parts_not_cleared"][0]["why"]


def test_gate_needs_the_report_and_the_receipt_on_the_same_manifest_list(run, uploaded, tmp_path):
    report = invariants(run, tmp_path)
    edit_json(run / "shards/en-dclm-train-000000.json", lambda d: d.update(_note="manifest changed after the check"))
    uploaded.upload_folder(run / "shards", "made-up-bucket", "corpus/shards")  # S3 holds the changed manifest too
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps(s3r.verify(run / "shards", S3, client=uploaded)), encoding="utf-8")
    assert json.loads(receipt.read_text(encoding="utf-8"))["verified"]
    assert gate(run, receipt, report) == ["the invariants report was not made from this shard folder (its manifest_list_sha256 differs)"]
    assert gate(run, receipt, invariants(run, tmp_path)) == []


# --- TSAI, 4 Dec: an atomic receipt, and the local check on by default -----------------------------------------------------

def test_receipt_is_written_through_a_temp_file_and_renamed(run, uploaded, tmp_path, monkeypatch):
    out = tmp_path / "receipt.json"
    receipt = s3r.verify(run / "shards", S3, client=uploaded)
    s3r.write_receipt(receipt, out)
    assert json.loads(out.read_text(encoding="utf-8"))["verified"] and not (tmp_path / "receipt.json.tmp").exists()

    def killed(obj, f, **kw):  # the write dies half way
        f.write('{"verified": true, "objects": [')
        raise KeyboardInterrupt
    monkeypatch.setattr(s3r.json, "dump", killed)
    out.write_text("old receipt", encoding="utf-8")
    with pytest.raises(KeyboardInterrupt):
        s3r.write_receipt(receipt, out)
    assert out.read_text(encoding="utf-8") == "old receipt" and not (tmp_path / "receipt.json.tmp").exists()
    (out).unlink()
    with pytest.raises(KeyboardInterrupt):
        s3r.write_receipt(receipt, out)
    assert not out.exists()  # no half-written receipt under its name


def test_local_check_is_on_by_default_and_catches_a_payload_bit_flip(run, uploaded, tmp_path):
    path = run / "shards/code-go-train-000000.bin"
    data = bytearray(path.read_bytes())
    data[-1] ^= 1  # a payload byte: size and header unchanged
    path.write_bytes(bytes(data))
    assert check(run)["ok"]  # the invariants read only the header and the index: they cannot see it
    r = s3r.verify(run / "shards", S3, client=uploaded)  # no check_local argument: the default
    assert r["check_local"] is True and not r["verified"]
    assert any("local code-go-train-000000.bin sha256 differs from the manifest" in p for p in r["problems"])
    out = tmp_path / "cli.json"
    assert s3r.main(["--shards", str(run / "shards"), "--s3", S3, "--out", str(out), "--dry-run"]) == 1
    assert json.loads(out.read_text(encoding="utf-8"))["check_local"] is True


def test_gate_refuses_a_receipt_made_without_the_local_check(run, uploaded, tmp_path):
    receipt = tmp_path / "receipt.json"
    s3r.write_receipt(s3r.verify(run / "shards", S3, client=uploaded, check_local=False), receipt)
    assert json.loads(receipt.read_text(encoding="utf-8"))["verified"]
    assert gate(run, receipt, invariants(run, tmp_path)) == [
        "the read-back did not hash the local shard files against their manifests (made with --no-check-local)"]


# --- R3 follow-up (review comments on #1337 by `sourav-dhar` and `kunal2016`) -------------------------------------------------

def test_left_out_keys_are_the_writers_and_counts_whole_numbers(run):
    sys.path.insert(0, str(PIPELINE.parent / "shards"))
    import shard_writer
    assert pi.LEFT_OUT == shard_writer.LEFT_OUT
    edit_json(run / "shards/shards_summary.json",
              lambda d: d["parts"]["train/code-go/part-00000.parquet"]["left_out"].update(dropped_by_r2=1, empty=-1))
    problems = check(run)["problems"]
    assert any("left_out has an unknown reason" in p and "dropped_by_r2" in p and "'empty': -1" in p for p in problems)


def test_dedup_removals_are_split_by_the_ledgers_match_rule(run):
    path = run / "ledger/train/code-go.parquet"
    rows = pq.read_table(path).to_pylist()
    for r in rows:
        r["dedup_match_rule"] = "H2" if r["final"] == "removed_by_dedup" else None
    pq.write_table(pa.Table.from_pylist(rows), path)
    r = check(run)
    assert r["ok"], r["problems"]
    assert r["parts"]["train/code-go/part-00000.parquet"]["dropped"]["dedup:H2"] == 1
    assert "dedup:removed" not in r["parts"]["train/code-go/part-00000.parquet"]["dropped"]


def test_a_truncated_index_names_its_shard_and_the_report_is_written(run, tmp_path):
    idx = run / "shards/en-dclm-train-000000.idx.npy"
    idx.write_bytes(idx.read_bytes()[:40])
    r = check(run)
    assert any("shard en-dclm-train-000000: its .idx.npy or .docs.parquet cannot be read" in p for p in r["problems"])
    pi.write(r, tmp_path / "rep")
    assert (tmp_path / "rep/part_invariants.json").is_file()


def test_the_run_block_names_the_tokenizer_and_eos(run, tmp_path):
    for m in (run / "shards").glob("*-train-000000.json"):
        edit_json(m, lambda d: d.update(tokenizer_sha256="ab" * 32, eos_token_id=EOS))
    r = check(run)
    assert (r["run"]["tokenizer_sha256"], r["run"]["eos_token_id"]) == ("ab" * 32, EOS)
    edit_json(run / "shards/en-dclm-train-000000.json", lambda d: d.update(eos_token_id=1))
    assert any("more than one tokenizer or EOS id" in p for p in check(run)["problems"])


def write_drop_list(path, rows):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pack_id", "split", "part", "row_in_part", "doc_id", "reason"])
        for split, part, row, doc, reason in rows:
            w.writerow([part.split("/")[0], split, part, row, doc, reason])
    return path


def test_the_drop_list_is_a_second_balance_on_the_written_documents(run, tmp_path):
    dl = write_drop_list(tmp_path / "drop_list.csv", [("train", "code-go/part-00000.parquet", 3, "g3", "H1"),
                                                       ("train", "en-dclm/part-00000.parquet", 0, "e0", "licence"),
                                                       ("heldout", "code-go/part-00000.parquet", 0, "h0", "H2")])
    r = pi.check(run / "clean", run / "ledger", run / "shards", inventory(run), drop_list=dl)
    assert r["ok"], r["problems"]
    go = r["parts"]["train/code-go/part-00000.parquet"]
    assert go["drop_list"] == {"drop_list:H1": 1} and go["served_docs"] == 1
    assert r["parts"]["train/en-dclm/part-00000.parquet"]["drop_list"] == {"drop_list:licence": 1}
    assert "drop_list" not in r["parts"][HELD]  # held-out, not sharded: counted apart
    t = r["totals"]
    assert t["drop_list"] == {"drop_list:H1": 1, "drop_list:licence": 1} and t["drop_list_rows_without_shard"] == 1
    assert t["served_docs"] == t["written_docs"] - 2 and r["run"]["drop_list_sha256"] == sha(dl)


def test_a_drop_list_row_the_shards_do_not_hold_fails(run, tmp_path):
    dl = write_drop_list(tmp_path / "drop_list.csv", [("train", "code-go/part-00000.parquet", 0, "g0", "H1"),
                                                       ("train", "pk-x/part-00000.parquet", 0, "x0", "H2")])
    problems = pi.check(run / "clean", run / "ledger", run / "shards", inventory(run), drop_list=dl)["problems"]
    assert any("doc_id g0; the part's shards hold 0" in p for p in problems)  # g0 was dropped by the cleaner
    assert any("drop list names 1 part(s) that are not in this run" in p for p in problems)


def test_gate_needs_the_s3_prefix_of_the_receipt(run, receipt, tmp_path):
    report = invariants(run, tmp_path)
    assert gate(run, receipt, report) == []
    problems = gate(run, receipt, report, s3="s3://rehearsal-bucket/corpus/shards")
    assert any("the receipt is a read-back of s3://made-up-bucket/corpus/shards" in p for p in problems)


def test_held_out_parts_that_are_not_sharded_are_not_cleared(run, tmp_path):
    cleared, not_cleared = s3r.raw_parts(invariants(run, tmp_path))
    assert HELD not in cleared and [x["part"] for x in not_cleared] == [HELD]
    seed = a_seed_with_one_doc_in_the_half_slice()
    slice_heldout(run, 0.5, seed, ["h0"], not_in_slice=1)
    cleared, not_cleared = s3r.raw_parts(invariants(run, tmp_path))
    assert [x["part"] for x in not_cleared] == [HELD] and "shard:not_in_slice" in not_cleared[0]["why"]


def test_a_real_read_back_uses_a_pool_as_large_as_the_workers(run, monkeypatch):
    import types
    seen = {}

    class Client(FakeS3):
        pass
    fake_boto3 = types.SimpleNamespace(client=lambda name, config=None: seen.update(config=config) or Client())
    fake_config = types.SimpleNamespace(Config=lambda **kw: kw)
    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)
    monkeypatch.setitem(sys.modules, "botocore", types.SimpleNamespace(config=fake_config))
    monkeypatch.setitem(sys.modules, "botocore.config", fake_config)
    s3r.verify(run / "shards", S3, workers=16)
    assert seen["config"] == {"max_pool_connections": 16, "retries": {"max_attempts": 5, "mode": "standard"}}
