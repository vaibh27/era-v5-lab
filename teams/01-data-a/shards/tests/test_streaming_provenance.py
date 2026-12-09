"""R7 tests: streaming provenance (provenance.load on a part outside <run>/final), the shards stage on a streamed part
(run_shards.py --input <F2 output dir> --manifest <run>/pipeline_manifest.json), the full-chain mode left as it is, and the
drop-list reconcile (reconcile_drop_list.py).

A streamed part is laid out as a stream_v1.py worker lays it out: <work>/00-clean (clean_job.py --config <run>/cfg/clean.json
--input-root <raw> --out <dir>: the cleaned part and job_summary.json) and <work>/01-f2 (f2_part.py --inputs <clean dir>
--out <dir>: the final part and <part>.f2.json, whose "input" is the cleaned part). The run folder holds cfg/clean.json (the
cleaner pin) and a pipeline_manifest.json with no overlap, dedup or apply record. The shards stage is run in the shape TSAI
gave: --input <F2 output dir> --manifest <run>/pipeline_manifest.json, the tokenizer values, --dataset-version corpus-v1.
The tokenizer is our own small dictionary: a byte-level BPE trained here on the test texts, with <|endoftext|> as its EOS.
The clean job and F2 are stand-ins in their real file formats; the shard writer and verify_shards.py are real. No real
data: every document is made up here.

  python -m pytest teams/01-data-a/shards/tests/test_streaming_provenance.py
"""
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synthetic_run  # noqa: E402,F401  (puts shards/ and pipeline/ on the path)
import provenance  # noqa: E402
import reconcile_drop_list as rdl  # noqa: E402
import run_shards as rs  # noqa: E402

CLEAN_SHA = "c" * 64
TEXTS = ["The water cycle moves water between the sea, the air and the land.\n",
         "package main\n\nfunc area(r float64) float64 {\n\treturn 3.14159 * r * r\n}\n",
         "The tide rises twice a day on most coasts of the world.\n"]
TABLE = {"packs": {"pk-a": {"language": "go", "script": "Latn", "domain": "code", "lane": "code"},
                   "pk-b": {"language": "en", "script": "Latn", "domain": "english", "lane": "english"}}}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def raw_sha(name):
    return hashlib.sha256(f"raw {name}".encode()).hexdigest()


def rows(pack, tag):
    return [{"doc_id": f"{tag}{k}", "text": t, "url": "", "lang_label": "en", "pack_id": pack} for k, t in enumerate(TEXTS)]


@pytest.fixture(scope="module")
def dictionary(tmp_path_factory):
    """Our own small dictionary: a byte-level BPE (exact round trip) trained on the test texts, EOS <|endoftext|>."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(TEXTS * 4, trainers.BpeTrainer(vocab_size=400, special_tokens=["<|endoftext|>"],
                                                           initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    path = tmp_path_factory.mktemp("dictionary") / "tokenizer.json"
    tok.save(str(path))
    return path


def spec_argv(dictionary):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(dictionary))
    return ["--vocab-size", str(tok.get_vocab_size(with_added_tokens=True)), "--eos-id", str(tok.token_to_id("<|endoftext|>")),
            "--tokenizer-sha256", sha(dictionary)]


def stream_part(work, cfg, split, part, docs, f2_drop=(), raw=None, minhash=True):
    """One streamed part: the clean job's output (00-clean) and F2's (01-f2), as a stream_v1 worker leaves them. raw: the
    source file's name for its sha256 (default: the part's); minhash: also the clean job's signature files (R2)."""
    clean, f2 = work / "00-clean", work / "01-f2"
    cleaned = clean / split / part
    cleaned.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(docs), cleaned)
    name = f"{split}/{part}"
    job = {"clean_sha256": json.loads(cfg.read_text(encoding="utf-8"))["clean_sha256"], "config_sha256": sha(cfg), "errors": 0, "expected_parts": 1, "completed_parts": 1,
           "parts": [{"part": name, "split": split, "pack_id": part.split("/")[0], "status": "cleaned",
                      "input_sha256": raw_sha(raw or name), "output_sha256": sha(cleaned), "input_rows": len(docs) + 1,
                      "output_rows": len(docs), "actions": {"keep": len(docs), "fix": 0, "drop": 1}}]}
    if minhash:  # part_signature.py's files: <clean out>/minhash/<split>/<pack>/<part stem>.{.sig.npy, ...} and .json
        stem = clean / "minhash" / split / part[: -len(".parquet")]
        stem.parent.mkdir(parents=True, exist_ok=True)
        files = {}
        for suffix in (".sig.npy", ".docs.npz"):
            stem.with_name(stem.name + suffix).write_bytes(f"signature {name} {suffix}".encode())
            files[suffix] = sha(stem.with_name(stem.name + suffix))
        stem.with_name(stem.name + ".json").write_text(json.dumps({"files": files}), encoding="utf-8")
        job["parts"][0]["minhash"] = {"documents": len(docs), "files": files}
    (clean / "job_summary.json").write_text(json.dumps(job), encoding="utf-8")
    final = f2 / split / part
    final.parent.mkdir(parents=True, exist_ok=True)
    kept = [d for d in docs if d["doc_id"] not in f2_drop]
    pq.write_table(pa.Table.from_pylist(kept, schema=pq.read_schema(cleaned)), final)
    report = {"input": cleaned.as_posix(), "input_sha256": sha(cleaned), "output_sha256": sha(final),
              "set_sha256": provenance.f2_pin(), "run_f2_py_sha256": "f" * 64, "rows": len(docs), "kept": len(kept),
              "dropped_by_f2": len(docs) - len(kept), "errors": [], "seconds": 0.0,
              "dropped": [{"doc_id": d, "items": ["item-1"], "offset": 0} for d in f2_drop]}
    final.with_name(final.name + ".f2.json").write_text(json.dumps(report), encoding="utf-8")
    return final


@pytest.fixture
def run(tmp_path):
    """The run folder: cfg/clean.json and a pipeline_manifest.json that records the clean stage only."""
    run = tmp_path / "run"
    (run / "cfg").mkdir(parents=True)
    (run / "cfg/clean.json").write_text(json.dumps({"clean": "teams/01-data-a/spec_v1_3/clean.py", "clean_sha256": CLEAN_SHA,
                                                    "minhash": True}), encoding="utf-8")
    (run / "pipeline_manifest.json").write_text(json.dumps({"tool": "run_pipeline.py", "run_id": "stream-run",
                                                            "git_commit": None, "stages": [{"stage": "clean"}], "checks": []}),
                                                encoding="utf-8")
    return run


@pytest.fixture
def cfg(run):
    return run / "cfg/clean.json"


@pytest.fixture
def table(tmp_path):
    path = tmp_path / "pack_table.json"
    path.write_text(json.dumps(TABLE), encoding="utf-8")
    return path


@pytest.fixture
def work(tmp_path, cfg):
    """A worker's folder for train/pk-a/part-00000, F2 dropping a1."""
    work = tmp_path / "work" / "pk-a-00000"
    stream_part(work, cfg, "train", "pk-a/part-00000.parquet", rows("pk-a", "a"), f2_drop=("a1",))
    return work


def load(work, cfg, part="train/pk-a/part-00000.parquet"):
    return provenance.load(work / "01-f2" / part, cfg.parent.parent / "pipeline_manifest.json")


def edit_json(path, **changes):
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(changes)
    path.write_text(json.dumps(data), encoding="utf-8")


def shards(work, cfg, table, out, dictionary, *extra):
    """The shards stage in TSAI's shape: --input <F2 output dir> --manifest <run>/pipeline_manifest.json."""
    return rs.main(["--input", str(work / "01-f2"), "--manifest", str(cfg.parent.parent / "pipeline_manifest.json"),
                    "--tokenizer", str(dictionary), *spec_argv(dictionary), "--dataset-version", "corpus-v1",
                    "--pack-table", str(table), "--out", str(out), "--in-process", *extra])


# --- provenance.load_streamed ----------------------------------------------------------------------------------------------

def test_a_streamed_part_passes_with_dedup_deferred(work, cfg):
    p = load(work, cfg)
    assert p["part"]["split"] == "train" and p["part"]["part"] == "pk-a/part-00000.parquet" and p["part"]["pack_id"] == "pk-a"
    # Q1: the raw part's sha256 comes from the clean job's summary and goes into the part manifest
    assert p["raw_input"] == {"sha256": raw_sha("train/pk-a/part-00000.parquet"), "part": "train/pk-a/part-00000.parquet"}
    assert p["clean"]["clean_py_sha256"] == CLEAN_SHA and p["clean"]["config_sha256"] == sha(cfg)
    # Q2: the F2 report is read: the pinned set, input = the cleaned part, output = the final part, the counts
    assert p["f2"]["set_sha256"] == provenance.f2_pin() == "6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c"
    assert p["f2"]["input_sha256"] == p["clean"]["cleaned_part_sha256"] and p["f2"]["output_sha256"] == p["final"]["sha256"]
    assert (p["f2"]["rows"], p["f2"]["kept"], p["f2"]["dropped_by_f2"]) == (3, 2, 1) and p["final"]["rows"] == 2
    assert p["f2"]["dropped"] == [{"doc_id": "a1", "items": ["item-1"], "offset": 0}]
    # Q3: no drop list is needed at part time: dedup is deferred and the drop-list slot is empty
    assert p["dedup"]["status"] == provenance.DEFERRED and p["dedup"]["drop_list_sha256"] == ""
    assert p["pipeline"]["mode"] == "streaming" and p["pipeline"]["run_id"] == "stream-run"
    assert p["record"] == {"mode": "streaming", "clean_py_sha256": CLEAN_SHA, "clean_config_sha256": sha(cfg),
                           "f2_set_sha256": provenance.f2_pin(),
                           "dedup": {"overlap": provenance.DEFERRED, "dedup": provenance.DEFERRED,
                                     "apply": provenance.DEFERRED, "drop_list_sha256": ""}}


@pytest.fixture
def work_off(tmp_path, cfg):
    """Like work, with the run's cleaner config set to "minhash": false first (the clean job's summary pins the config's sha256)."""
    edit_json(cfg, minhash=False)
    work = tmp_path / "work" / "pk-a-00000"
    stream_part(work, cfg, "train", "pk-a/part-00000.parquet", rows("pk-a", "a"), f2_drop=("a1",), minhash=False)
    return work


def test_minhash_off_says_disabled_by_decision_and_never_deferred(work_off, cfg):
    """PA-006: with "minhash": false nothing is pending. The record and the part say so, in a field value of its own."""
    p = load(work_off, cfg)
    off = provenance.MINHASH_DISABLED
    assert off == "minhash_disabled"
    assert p["record"]["dedup"] == {"overlap": off, "dedup": off, "apply": off, "drop_list_sha256": ""}
    assert p["dedup"]["status"] == off and p["dedup"]["drop_list_sha256"] == ""
    assert p["deferred"] == {"overlap": off, "dedup": off, "apply": off}
    assert "deferred" not in json.dumps(p["record"]) and provenance.DEFERRED not in json.dumps(p["record"])


def test_minhash_on_still_says_deferred(work, cfg):
    p = load(work, cfg)
    assert p["dedup"]["status"] == provenance.DEFERRED
    assert set(p["record"]["dedup"].values()) == {provenance.DEFERRED, ""}


def test_minhash_off_part_manifest_and_shard_say_disabled(work_off, cfg, table, tmp_path, dictionary):
    out = tmp_path / "02-shards"
    assert shards(work_off, cfg, table, out, dictionary) == 0
    record = json.loads((out / "cleaning_pipeline.json").read_text(encoding="utf-8"))
    assert record["dedup"]["dedup"] == provenance.MINHASH_DISABLED
    part = json.loads((out / "parts/train/pk-a/part-00000.parquet.json").read_text(encoding="utf-8"))
    assert part["dedup"] == provenance.MINHASH_DISABLED
    assert part["drop_list"] == {"sha256": "", "status": provenance.MINHASH_DISABLED}
    assert part["deferred"] == {s: provenance.MINHASH_DISABLED for s in ("overlap", "dedup", "apply")}
    for f in out.glob("*.md"):
        assert "deferred to the global drop list" not in f.read_text(encoding="utf-8")


def test_a_streamed_part_needs_its_f2_report(work, cfg):
    (work / "01-f2/train/pk-a/part-00000.parquet.f2.json").unlink()
    with pytest.raises(provenance.Stop, match="the F2 report of train/pk-a/part-00000.parquet not found"):
        load(work, cfg)


@pytest.mark.parametrize("change,message", [
    ({"set_sha256": "0" * 64}, "F2 used fingerprint set 000000000000…, the pinned set is 6d579bdf67a5"),
    ({"errors": [{"doc_id": "a0"}]}, "F2 reported 1 error"),
    ({"input_sha256": "1" * 64}, "F2 read a part with sha256 111111111111…, the clean job wrote"),
    ({"kept": 3}, "F2 reports rows 3, kept 3"),
])
def test_a_broken_f2_link_stops_the_part(work, cfg, change, message):
    edit_json(work / "01-f2/train/pk-a/part-00000.parquet.f2.json", **change)
    with pytest.raises(provenance.Stop, match=message):
        load(work, cfg)


def test_a_part_that_changed_after_f2_stops(work, cfg):
    final = work / "01-f2/train/pk-a/part-00000.parquet"
    pq.write_table(pq.read_table(final).slice(0, 1), final)
    with pytest.raises(provenance.Stop, match="it changed after F2"):
        load(work, cfg)


@pytest.mark.parametrize("change,message", [
    ({"clean_sha256": "d" * 64}, "the clean job ran clean.py dddddddddddd…"),
    ({"config_sha256": "e" * 64}, "the clean job ran with config eeeeeeeeeeee…"),
    ({"errors": 2}, "the clean job recorded 2 error"),
])
def test_the_clean_job_must_be_the_pinned_one(work, cfg, change, message):
    edit_json(work / "00-clean/job_summary.json", **change)
    with pytest.raises(provenance.Stop, match=message):
        load(work, cfg)


def test_a_cleaner_pin_change_in_the_config_stops_the_part(work, cfg):
    edit_json(cfg, clean_sha256="9" * 64)
    with pytest.raises(provenance.Stop, match="the clean job ran clean.py"):
        load(work, cfg)


def test_the_clean_summary_is_required(work, cfg):
    (work / "00-clean/job_summary.json").unlink()
    with pytest.raises(provenance.Stop, match="has no job_summary.json"):
        load(work, cfg)


def test_the_full_chain_mode_still_refuses_a_part_without_overlap_dedup_and_apply(work, tmp_path):
    """The problem TSAI and KE2 found: a streamed run records clean and F2 only, so the full-chain mode refuses its parts."""
    run = tmp_path / "run"
    (run / "final").mkdir(parents=True, exist_ok=True)
    shutil.copytree(work / "01-f2/train", run / "final/train")
    manifest = run / "pipeline_manifest.json"
    manifest.write_text(json.dumps({"tool": "run_pipeline.py", "stages": [{"stage": "clean"}, {"stage": "f2"}]}), encoding="utf-8")
    with pytest.raises(provenance.Stop, match="has no record of stage\\(s\\) overlap, dedup, apply"):
        provenance.load(run / "final/train/pk-a/part-00000.parquet", manifest)


# --- run_shards.py on a streamed part, in TSAI's shape ----------------------------------------------------------------------

def test_the_shards_stage_writes_a_streamed_part_with_its_part_manifest(work, cfg, table, tmp_path, dictionary):
    out = tmp_path / "02-shards"
    assert shards(work, cfg, table, out, dictionary) == 0
    summary = json.loads((out / "shards_summary.json").read_text(encoding="utf-8"))
    entry = summary["parts"]["train/pk-a/part-00000.parquet"]
    assert entry["status"] == "written" and entry["docs"] == 2 and summary["verified"] is True
    assert summary["settings"]["provenance"] == "streaming" and summary["run_id"] == "stream-run"
    record = json.loads((out / "cleaning_pipeline.json").read_text(encoding="utf-8"))
    assert record == load(work, cfg)["record"]
    manifest = json.loads((out / "pk-a-train-000000.json").read_text(encoding="utf-8"))
    assert manifest["decontam_set_sha256"] == provenance.f2_pin() and manifest["dataset_version"] == "corpus-v1"
    assert manifest["cleaning_pipeline_sha256"] == sha(out / "cleaning_pipeline.json")
    assert manifest["tokenizer_sha256"] == sha(dictionary)
    assert manifest["inputs_sha256"] == hashlib.sha256(
        f"{raw_sha('train/pk-a/part-00000.parquet')} train/pk-a/part-00000.parquet\n".encode()).hexdigest()
    part = json.loads((out / "parts/train/pk-a/part-00000.parquet.json").read_text(encoding="utf-8"))
    assert part["schema"] == provenance.PART_SCHEMA and part["mode"] == "streaming"
    assert part["raw_input"]["sha256"] == raw_sha("train/pk-a/part-00000.parquet")  # Q1: kept after the raw file is gone
    assert part["f2"]["report_sha256"] == sha(work / "01-f2/train/pk-a/part-00000.parquet.f2.json")  # Q2
    assert part["tokenizer_sha256"] == sha(dictionary) and part["cleaning_pipeline_sha256"] == manifest["cleaning_pipeline_sha256"]
    assert part["drop_list"] == {"sha256": "", "status": provenance.DEFERRED}  # Q3: named only by the reconcile step
    assert part["deferred"] == {"overlap": provenance.DEFERRED, "dedup": provenance.DEFERRED, "apply": provenance.DEFERRED}
    assert "water" not in json.dumps(part)  # ids, counts and hashes only, never text


def test_a_part_that_f2_emptied_still_gets_its_part_manifest(tmp_path, cfg, table, dictionary):
    work = tmp_path / "work" / "pk-b-00000"
    stream_part(work, cfg, "train", "pk-b/part-00000.parquet", rows("pk-b", "b"), f2_drop=("b0", "b1", "b2"))
    out = tmp_path / "02-shards"
    assert shards(work, cfg, table, out, dictionary) == 0
    summary = json.loads((out / "shards_summary.json").read_text(encoding="utf-8"))
    assert summary["parts"]["train/pk-b/part-00000.parquet"]["status"] == "empty"
    part = json.loads((out / "parts/train/pk-b/part-00000.parquet.json").read_text(encoding="utf-8"))
    assert part["final"]["rows"] == 0 and part["raw_input"]["sha256"] == raw_sha("train/pk-b/part-00000.parquet")


def test_no_local_final_part_is_an_error_and_writes_nothing(work, cfg, table, tmp_path, dictionary):
    """Q4: the worker deletes raw data and local outputs after the upload. run_shards needs the part on local disk (it
    reads it to write and to verify); a folder without it is an error, never an empty success."""
    for f in (work / "01-f2").rglob("*.parquet*"):
        f.unlink()
    out = tmp_path / "02-shards"
    with pytest.raises(SystemExit, match="no <split>/<pack>/<part>.parquet in"):
        shards(work, cfg, table, out, dictionary)
    assert not out.exists()


def test_a_broken_streamed_part_fails_and_the_stage_exits_1(work, cfg, table, tmp_path, dictionary):
    edit_json(work / "01-f2/train/pk-a/part-00000.parquet.f2.json", set_sha256="0" * 64)
    out = tmp_path / "02-shards"
    assert shards(work, cfg, table, out, dictionary) == 1
    entry = json.loads((out / "shards_summary.json").read_text(encoding="utf-8"))["parts"]["train/pk-a/part-00000.parquet"]
    assert entry["status"] == "failed" and "fingerprint set" in entry["reason"]
    assert not (out / "parts").exists()


def test_the_mode_follows_where_the_input_is(work, run):
    manifest = run / "pipeline_manifest.json"
    assert provenance.mode_of(run / "final", manifest) == "full"
    assert provenance.mode_of(run / "final/train/pk-a/part-00000.parquet", manifest) == "full"
    assert provenance.mode_of(work / "01-f2", manifest) == "streaming"


def test_a_streamed_part_needs_the_runs_cleaner_config(work, cfg):
    cfg.unlink()
    with pytest.raises(provenance.Stop, match=r"the clean job's config \(cfg/clean.json\) not found"):
        load(work, cfg)


def test_a_failed_check_in_the_runs_manifest_stops_a_streamed_part(work, run, cfg):
    edit_json(run / "pipeline_manifest.json", checks=[{"stage": "clean", "check": "made up", "ok": False}])
    with pytest.raises(provenance.Stop, match="holds a failed check: clean: made up"):
        load(work, cfg)


def test_a_streaming_folder_refuses_a_rerun_in_the_other_mode(work, run, cfg, table, tmp_path, dictionary):
    out = tmp_path / "02-shards"
    assert shards(work, cfg, table, out, dictionary) == 0
    shutil.copytree(work / "01-f2", run / "final")  # the same part, now under the run's final folder: full mode
    with pytest.raises(SystemExit, match="'provenance': 'streaming'.*'provenance': 'full'"):
        rs.main(["--input", str(run / "final"), "--manifest", str(run / "pipeline_manifest.json"), "--tokenizer", str(dictionary),
                 *spec_argv(dictionary), "--dataset-version", "corpus-v1", "--pack-table", str(table), "--out", str(out),
                 "--in-process"])


# --- reconcile_drop_list.py ------------------------------------------------------------------------------------------------

DROP_HEADER = ["pack_id", "split", "part", "row_in_part", "doc_id", "reason", "priority_rule", "similarity", "stage",
               "kept_pack_id", "kept_split", "kept_part", "kept_row_in_part", "kept_doc_id"]


@pytest.fixture
def streamed(tmp_path, cfg, table, dictionary):
    """Two streamed parts sharded into their own folders, as two workers upload them; returns (store, {part: cleaned sha})."""
    store, cleaned = tmp_path / "store", {}
    for pack, tag in (("pk-a", "a"), ("pk-b", "b")):
        work = tmp_path / "work" / pack
        stream_part(work, cfg, "train", f"{pack}/part-00000.parquet", rows(pack, tag))
        assert shards(work, cfg, table, store / pack, dictionary) == 0
        cleaned[f"train/{pack}/part-00000.parquet"] = sha(work / f"00-clean/train/{pack}/part-00000.parquet")
    return store, cleaned


def global_dedup(folder, cleaned, drops):
    """A drop_list.csv and global_dedup_summary.json in global_dedup.py's formats."""
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "drop_list.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(DROP_HEADER)
        for split, part, row, doc in drops:
            w.writerow([part.split("/")[0], split, part, row, doc, "H1", 4, 1.0, "global", "", "", "", "", ""])
    summary = {"status": "complete", "outputs": {"drop_list.csv": {"rows": len(drops), "sha256": sha(folder / "drop_list.csv")}},
               "signature_parts": [{"part": k, "documents": 3, "cleaned_part_sha256": v, "files": {}} for k, v in cleaned.items()]}
    (folder / "global_dedup_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return folder / "drop_list.csv", folder / "global_dedup_summary.json"


def part_json(store, pack):
    return json.loads((store / pack / f"parts/train/{pack}/part-00000.parquet.json").read_text(encoding="utf-8"))


def test_reconcile_names_the_applied_drop_list_in_every_part_manifest(streamed, tmp_path):
    store, cleaned = streamed
    dl, gs = global_dedup(tmp_path / "gd", cleaned, [("train", "pk-a/part-00000.parquet", 2, "a2")])
    r = rdl.reconcile(store, dl, gs)  # without --stamp: nothing is written
    assert r["ok"] and not r["stamped"] and r["counts"]["by_status"] == {"to name": 2}
    assert part_json(store, "pk-a")["drop_list"]["sha256"] == ""
    r = rdl.reconcile(store, dl, gs, stamp=True)
    assert r["ok"] and r["stamped"] and r["counts"]["by_status"] == {"named now": 2}
    for pack, dropped in (("pk-a", 1), ("pk-b", 0)):
        assert part_json(store, pack)["drop_list"] == {"sha256": sha(dl), "status": "applied",
                                                       "global_dedup_summary_sha256": sha(gs), "rows_dropped_in_part": dropped}
    before = {p: p.read_bytes() for p in store.rglob("parts/**/*.json")}
    r = rdl.reconcile(store, dl, gs, stamp=True)  # a second run changes nothing
    assert r["ok"] and r["counts"]["by_status"] == {"named": 2}
    assert {p: p.read_bytes() for p in store.rglob("parts/**/*.json")} == before


def test_reconcile_reports_what_the_global_dedup_is_not_sure_of_and_unreadable_files(streamed, tmp_path):
    store, cleaned = streamed
    dl, gs = global_dedup(tmp_path / "gd", cleaned, [])
    limits = {"same_as_single_machine_path": "not guaranteed: no inputs, so rule 2 (url) decides nothing",
              "mixed_code_text_pairs_unresolved": 2, "text_reread": {"documents": 0, "parts": 0}}
    summary = json.loads(gs.read_text(encoding="utf-8"))
    gs.write_text(json.dumps({**summary, **limits}), encoding="utf-8")
    r = rdl.reconcile(store, dl, gs)
    assert r["ok"] and r["global_dedup_limits"] == limits and r["counts"]["unreadable_json"] == 0
    (store / "pk-a" / "notes.json").write_text("{not json", encoding="utf-8")       # not a part manifest: counted
    r = rdl.reconcile(store, dl, gs)
    assert r["ok"] and r["counts"]["unreadable_json"] == 1
    (store / "pk-a" / "parts" / "train" / "cut.parquet.json").write_text('{"schema": "part-prov', encoding="utf-8")
    r = rdl.reconcile(store, dl, gs, stamp=True)                                       # a part manifest cut short: refused
    assert not r["ok"] and not r["stamped"] and any("not valid JSON, in a parts/ folder" in p for p in r["problems"])


def test_reconcile_refuses_a_part_manifest_that_names_another_drop_list(streamed, tmp_path):
    store, cleaned = streamed
    dl, gs = global_dedup(tmp_path / "gd1", cleaned, [])
    assert rdl.reconcile(store, dl, gs, stamp=True)["ok"]
    dl2, gs2 = global_dedup(tmp_path / "gd2", cleaned, [("train", "pk-b/part-00000.parquet", 0, "b0")])
    r = rdl.reconcile(store, dl2, gs2, stamp=True)
    assert not r["ok"] and not r["stamped"]
    assert any("names drop list" in p and "(a mismatch)" in p for p in r["problems"])
    assert part_json(store, "pk-b")["drop_list"]["sha256"] == sha(dl)  # nothing rewritten


def test_reconcile_refuses_parts_that_do_not_match_the_global_job(streamed, tmp_path):
    store, cleaned = streamed
    # a part the global job read but whose shards are missing, and a drop list row of that part
    extra = dict(cleaned, **{"train/pk-c/part-00000.parquet": "7" * 64})
    dl, gs = global_dedup(tmp_path / "gd", extra, [("train", "pk-c/part-00000.parquet", 0, "c0")])
    r = rdl.reconcile(store, dl, gs, stamp=True)
    assert not r["ok"] and not r["stamped"]
    assert any("pk-c" in p and "no part manifest is there" in p for p in r["problems"])
    assert any("in the drop list have no part manifest" in p for p in r["problems"])
    assert part_json(store, "pk-a")["drop_list"]["sha256"] == ""  # all or nothing
    # a part the global job did not read, and a part made from other cleaned data
    dl, gs = global_dedup(tmp_path / "gd2", {"train/pk-a/part-00000.parquet": "8" * 64}, [])
    problems = rdl.reconcile(store, dl, gs)["problems"]
    assert any("pk-b" in p and "did not read the part" in p for p in problems)
    assert any("pk-a" in p and "signed cleaned part 888888888888" in p for p in problems)


def test_reconcile_refuses_a_drop_list_its_summary_does_not_name(streamed, tmp_path):
    store, cleaned = streamed
    dl, gs = global_dedup(tmp_path / "gd", cleaned, [])
    with open(dl, "a", newline="", encoding="utf-8") as f:
        f.write("pk-a,train,pk-a/part-00000.parquet,1,a1,H1,4,1.0,global,,,,,\n")
    r = rdl.reconcile(store, dl, gs)
    assert not r["ok"] and any("names drop_list.csv" in p for p in r["problems"])


def test_reconcile_cli_exits_1_on_a_mismatch_and_writes_its_report(streamed, tmp_path):
    store, cleaned = streamed
    dl, gs = global_dedup(tmp_path / "gd", cleaned, [])
    out = tmp_path / "reconcile.json"
    assert rdl.main(["--parts", str(store), "--drop-list", str(dl), "--global-summary", str(gs), "--out", str(out), "--stamp"]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["ok"]
    dl2, gs2 = global_dedup(tmp_path / "gd2", cleaned, [("train", "pk-a/part-00000.parquet", 0, "a0")])
    assert rdl.main(["--parts", str(store), "--drop-list", str(dl2), "--global-summary", str(gs2), "--out", str(out)]) == 1
    assert not json.loads(out.read_text(encoding="utf-8"))["ok"] and not (out.with_name(out.name + ".tmp")).exists()


# --- TSAI review of 3635fce3 ------------------------------------------------------------------------------------------------

def test_a_wrong_tokenizer_sha256_stops_the_stage_cleanly(work, cfg, table, tmp_path, dictionary):
    out = tmp_path / "02-shards"
    argv = spec_argv(dictionary)
    argv[argv.index("--tokenizer-sha256") + 1] = "0" * 64
    with pytest.raises(SystemExit, match="has sha256 .*not the --tokenizer-sha256 000000000000… given. Nothing was written"):
        rs.main(["--input", str(work / "01-f2"), "--manifest", str(cfg.parent.parent / "pipeline_manifest.json"),
                 "--tokenizer", str(dictionary), *argv, "--dataset-version", "corpus-v1", "--pack-table", str(table),
                 "--out", str(out), "--in-process"])
    assert not out.exists()


def test_a_missing_tokenizer_file_stops_cleanly_not_with_a_raw_error(work, cfg, table, tmp_path, dictionary):
    out, gone = tmp_path / "02-shards", tmp_path / "no-dictionary" / "tokenizer.json"
    for main, message in ((rs.main, "run_shards: --tokenizer .* is not a file. Nothing was written"),
                          (__import__("shard_writer").main, "shard_writer: --tokenizer .* is not a file")):
        argv = ["--input", str(work / "01-f2" if main is rs.main else work / "01-f2/train/pk-a/part-00000.parquet"),
                "--manifest", str(cfg.parent.parent / "pipeline_manifest.json"), "--tokenizer", str(gone),
                *spec_argv(dictionary), "--dataset-version", "corpus-v1", "--out", str(out)]
        argv += ["--pack-table", str(table), "--in-process"] if main is rs.main else ["--language", "go", "--script", "Latn",
                                                                                       "--lane", "code", "--domain", "code"]
        with pytest.raises(SystemExit, match=message) as stopped:  # a SystemExit with a message, not FileNotFoundError
            main(argv)
        assert stopped.value.code != 0
    assert not out.exists()


def test_the_part_manifest_and_the_reconcile_say_overlap_is_deferred(streamed, tmp_path):
    store, cleaned = streamed
    dl, gs = global_dedup(tmp_path / "gd", cleaned, [])
    r = rdl.reconcile(store, dl, gs)
    assert r["ok"] and all(e["deferred"] == ["apply", "dedup", "overlap"] for e in r["parts"])
    path = store / "pk-a/parts/train/pk-a/part-00000.parquet.json"
    m = json.loads(path.read_text(encoding="utf-8"))
    assert m["deferred"]["overlap"] == provenance.DEFERRED
    m["deferred"]["overlap"] = "done"
    path.write_text(json.dumps(m), encoding="utf-8")
    r = rdl.reconcile(store, dl, gs, stamp=True)
    assert not r["ok"] and not r["stamped"]
    assert any("does not record overlap, dedup and apply as deferred" in p for p in r["problems"])


def test_the_minhash_signatures_are_kept_in_the_shards_output(tmp_path, cfg, table, dictionary):
    work = tmp_path / "work" / "pk-a-00000"
    stream_part(work, cfg, "train", "pk-a/part-00000.parquet", rows("pk-a", "a"), minhash=True)
    out = tmp_path / "02-shards"
    assert shards(work, cfg, table, out, dictionary) == 0
    for suffix in (".sig.npy", ".docs.npz", ".json"):  # uploaded with the shards: the worker then deletes its folder
        kept = out / f"minhash/train/pk-a/part-00000{suffix}"
        assert kept.read_bytes() == (work / f"00-clean/minhash/train/pk-a/part-00000{suffix}").read_bytes()
    part = json.loads((out / "parts/train/pk-a/part-00000.parquet.json").read_text(encoding="utf-8"))
    assert part["minhash"]["path"] == "minhash/train/pk-a/part-00000"
    assert part["minhash"]["files"][".sig.npy"] == sha(out / "minhash/train/pk-a/part-00000.sig.npy")


def test_a_changed_signature_file_fails_the_part(tmp_path, cfg, table, dictionary):
    work = tmp_path / "work" / "pk-a-00000"
    stream_part(work, cfg, "train", "pk-a/part-00000.parquet", rows("pk-a", "a"), minhash=True)
    (work / "00-clean/minhash/train/pk-a/part-00000.sig.npy").write_bytes(b"changed")
    out = tmp_path / "02-shards"
    assert shards(work, cfg, table, out, dictionary) == 1
    entry = json.loads((out / "shards_summary.json").read_text(encoding="utf-8"))["parts"]["train/pk-a/part-00000.parquet"]
    assert entry["status"] == "failed" and "not the file the clean job recorded" in entry["reason"]


def test_two_parts_of_one_pack_from_two_workers(tmp_path, cfg, table, dictionary):
    """TSAI's question 2 and smitasasindran's review: two workers, two parts of one pack. Each worker numbers its pack's
    shards from 000000 in its own --out, so even with distinct part names both write pk-a-train-000000, which Team 6's
    loader refuses (shard_id found more than once). The reconcile refuses it first, all or nothing. With one part name per
    source file and unique shard numbers (not yet given by the stream) the parts would reconcile; under one part name, the
    reconcile also names the two raw sha256 values."""
    store, cleaned = tmp_path / "store", {}
    for worker, part, raw in (("w1", "pk-a/part-00000.parquet", "src-1.parquet"), ("w2", "pk-a/part-00001.parquet", "src-2.parquet")):
        work = tmp_path / worker
        stream_part(work, cfg, "train", part, rows("pk-a", worker), raw=raw)
        assert shards(work, cfg, table, store / worker, dictionary) == 0
        cleaned[f"train/{part}"] = sha(work / f"00-clean/train/{part}")
    assert {p.name for p in store.rglob("pk-a-train-*.json") if not p.name.endswith(".quality_report.json")} == {"pk-a-train-000000.json"}
    dl, gs = global_dedup(tmp_path / "gd", cleaned, [("train", "pk-a/part-00001.parquet", 0, "w20")])
    r = rdl.reconcile(store, dl, gs, stamp=True)
    assert not r["ok"] and not r["stamped"]
    assert any("shard_id(s) found more than once" in p and "pk-a-train-000000" in p for p in r["problems"])
    # the second worker's shards renumbered (as a unique allocation would): now the two parts reconcile
    for f in sorted((store / "w2").glob("pk-a-train-000000*")):
        f.rename(f.with_name(f.name.replace("000000", "000001")))
    m = store / "w2/pk-a-train-000001.json"
    edit_json(m, shard_id="pk-a-train-000001")
    r = rdl.reconcile(store, dl, gs, stamp=True)
    assert r["ok"], r["problems"]
    assert {e["part"]: e["drop_list_rows"] for e in r["parts"]} == {"train/pk-a/part-00000.parquet": 0,
                                                                    "train/pk-a/part-00001.parquet": 1}
    # the same part name for two source files
    store2 = tmp_path / "store2"
    for worker, raw in (("v1", "src-1.parquet"), ("v2", "src-2.parquet")):
        work = tmp_path / worker
        stream_part(work, cfg, "train", "pk-a/part-00000.parquet", rows("pk-a", worker), raw=raw)
        assert shards(work, cfg, table, store2 / worker, dictionary) == 0
    r = rdl.reconcile(store2, dl, gs, stamp=True)
    assert not r["ok"] and not r["stamped"]
    assert any("two source files streamed under one part name" in p for p in r["problems"])


def test_the_reconcile_refuses_a_part_manifest_without_signatures(streamed, tmp_path):
    store, cleaned = streamed
    dl, gs = global_dedup(tmp_path / "gd", cleaned, [])
    path = store / "pk-a/parts/train/pk-a/part-00000.parquet.json"
    edit_json(path, minhash={"files": {}})
    r = rdl.reconcile(store, dl, gs, stamp=True)
    assert not r["ok"] and any("names no MinHash signature files" in p for p in r["problems"])


def test_dedup_counts_are_null_not_zero_in_streaming(work, cfg, table, tmp_path, dictionary):
    p = load(work, cfg)
    assert p["counts"]["removed_by_dedup"] is None and p["dedup"]["removed"] is None
    out = tmp_path / "02-shards"
    assert shards(work, cfg, table, out, dictionary) == 0
    report = json.loads((out / "pk-a-train-000000.quality_report.json").read_text(encoding="utf-8"))
    assert report["upstream"]["removed_by_dedup"] is None and report["upstream"]["counts"]["removed_by_dedup"] is None


def test_the_stage_template_runs_f2_part_not_run_f2_v3():
    template = json.loads((HERE.parents[2] / "02-data-b/pipeline/stages_team1_template.json").read_text(encoding="utf-8"))
    f2 = next(s for s in template["stages"] if s["name"] == "f2")
    assert "teams/01-data-a/pipeline/f2_part.py" in f2["cmd"] and not any("run_f2_v3" in a for a in f2["cmd"])


def test_the_stage_template_passes_every_shard_spec_value_as_a_variable(monkeypatch):
    """TSAI's priority list (6 Dec), item 3: the stage files pass --forced-rows, --forced-start and --forced-placeholders
    (#1522), and stage values stay variables. The template's shards command must use only run_shards.py's own options, give
    every required one, and pass every ShardSpec value (verify_shards.add_spec_arguments) as a <...> placeholder that TSAI
    fills at run time, never a literal."""
    import argparse
    import verify_shards
    template = json.loads((HERE.parents[2] / "02-data-b/pipeline/stages_team1_template.json").read_text(encoding="utf-8"))
    cmd = next(s for s in template["stages"] if s["name"] == "shards")["cmd"]

    class Parser(Exception):
        pass

    def capture(self, *args, **kwargs):
        raise Parser(self)
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    with pytest.raises(Parser) as got:
        rs.main([])
    actions = got.value.args[0]._actions
    known = {s for act in actions for s in act.option_strings}
    required = {act.option_strings[0] for act in actions if act.required}
    flags = [x for x in cmd if x.startswith("--")]
    assert set(flags) <= known, sorted(set(flags) - known)
    assert required <= set(flags), sorted(required - set(flags))
    spec = argparse.ArgumentParser(add_help=False)
    verify_shards.add_spec_arguments(spec)
    spec_flags = {s for act in spec._actions for s in act.option_strings}
    assert {"--forced-rows", "--forced-start", "--forced-placeholders"} <= spec_flags <= set(flags)
    for flag in sorted(spec_flags):
        value = cmd[cmd.index(flag) + 1]
        assert value.startswith("<") and value.endswith(">"), (flag, value)


# --- TSAI, second note on #1373: the config of record, and dictionary mode --------------------------------------------------

def test_a_streamed_part_made_with_the_config_of_record_keeps_its_signatures(tmp_path, run, table, dictionary):
    """The run of record's cfg/clean.json comes from pipeline/clean.json (run_clean.json's stages.clean.settings), which now
    sets "minhash": true (R2): a part cleaned with it keeps its signature files next to its shard."""
    record = json.loads((HERE.parents[1] / "pipeline/clean.json").read_text(encoding="utf-8"))
    assert record["minhash"] is True
    cfg = run / "cfg/clean.json"
    cfg.write_text(json.dumps(record), encoding="utf-8")
    work = tmp_path / "work" / "pk-a-00000"
    stream_part(work, cfg, "train", "pk-a/part-00000.parquet", rows("pk-a", "a"))
    out = tmp_path / "02-shards"
    assert shards(work, cfg, table, out, dictionary) == 0
    assert (out / "pk-a-train-000000.json").is_file()
    for suffix in (".sig.npy", ".docs.npz", ".json"):
        assert (out / f"minhash/train/pk-a/part-00000{suffix}").is_file()
    assert json.loads((out / "cleaning_pipeline.json").read_text(encoding="utf-8"))["clean_py_sha256"] == record["clean_sha256"]


def test_a_config_without_minhash_is_refused_for_streaming(work, cfg):
    data = json.loads(cfg.read_text(encoding="utf-8"))
    data.pop("minhash")
    cfg.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(provenance.Stop, match=r'no "minhash" key \(R2\)'):
        load(work, cfg)


def test_minhash_off_by_decision_needs_no_signature_files(tmp_path, cfg):
    data = json.loads(cfg.read_text(encoding="utf-8"))
    data["minhash"] = False
    cfg.write_text(json.dumps(data), encoding="utf-8")
    work = tmp_path / "work" / "pk-a-00000"
    stream_part(work, cfg, "train", "pk-a/part-00000.parquet", rows("pk-a", "a"), minhash=False)
    load(work, cfg)  # no Stop: the config says minhash is off


def test_a_part_whose_clean_job_signed_nothing_is_refused(tmp_path, cfg):
    work = tmp_path / "work" / "pk-a-00000"
    stream_part(work, cfg, "train", "pk-a/part-00000.parquet", rows("pk-a", "a"), minhash=False)
    with pytest.raises(provenance.Stop, match="recorded no MinHash signature files"):
        load(work, cfg)


def test_the_tokenizer_file_check_does_not_crash_without_a_tokenizer(dictionary, tmp_path):
    import shard_writer
    assert shard_writer.tokenizer_file_problem(None, "0" * 64, False) is None  # dictionary mode: only --dictionary given
    assert shard_writer.tokenizer_file_problem(dictionary, sha(dictionary), False) is None
    assert "is not a file" in shard_writer.tokenizer_file_problem(tmp_path / "gone.json", sha(dictionary), False)
    assert "not the --tokenizer-sha256" in shard_writer.tokenizer_file_problem(dictionary, "0" * 64, False)
    assert shard_writer.tokenizer_file_problem(dictionary, "0" * 64, True) is None  # --any-tokenizer


# --- review by aneeshads of 86cd6f28 ----------------------------------------------------------------------------------------

def test_a_run_that_records_dedup_is_not_a_streaming_run(work, run, cfg):
    edit_json(run / "pipeline_manifest.json", stages=[{"stage": "clean"}, {"stage": "dedup"}])
    with pytest.raises(provenance.Stop, match=r"records stage\(s\) dedup: a streamed part's run records no overlap"):
        load(work, cfg)


def test_verify_shards_cli_checks_a_streamed_folder_with_final(work, cfg, table, tmp_path, dictionary):
    import verify_shards
    out = tmp_path / "02-shards"
    assert shards(work, cfg, table, out, dictionary) == 0
    base = ["--out", str(out), "--manifest", str(cfg.parent.parent / "pipeline_manifest.json"), "--tokenizer", str(dictionary),
            *spec_argv(dictionary), "--pack-table", str(table)]
    with pytest.raises(SystemExit, match="is a streamed folder: give --final"):
        verify_shards.main(base)
    assert verify_shards.main(base + ["--final", str(work / "01-f2")]) in (0, None)


def test_the_reconcile_needs_the_parts_summary_status(streamed, tmp_path):
    store, cleaned = streamed
    dl, gs = global_dedup(tmp_path / "gd", cleaned, [])
    path = store / "pk-b/shards_summary.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["parts"]["train/pk-b/part-00000.parquet"]["status"] = "failed"
    path.write_text(json.dumps(data), encoding="utf-8")
    r = rdl.reconcile(store, dl, gs, stamp=True)
    assert not r["ok"] and any("its shards_summary.json says 'failed'" in p for p in r["problems"])


def test_a_parts_copy_without_its_summary_is_a_named_problem(streamed, tmp_path):
    store, cleaned = streamed
    dl, gs = global_dedup(tmp_path / "gd", cleaned, [])
    (store / "pk-a/shards_summary.json").unlink()
    (store / "pk-b/shards_summary.json").write_text("not json", encoding="utf-8")
    r = rdl.reconcile(store, dl, gs, stamp=True)
    assert not r["ok"] and sum("its shards_summary.json says None" in p for p in r["problems"]) == 2


# --- clean_job.py --claim: a production part outside the run of record's sample manifest -----------------------------------

def claim_of(work, part="train/pk-a/part-00000.parquet"):
    entry = json.loads((work / "00-clean/job_summary.json").read_text(encoding="utf-8"))["parts"][0]
    return {"schema": "part-claim-v1", "part": part, "sha256": entry["input_sha256"], "bytes": 1234, "rows": entry["input_rows"]}


def test_a_part_cleaned_by_claim_records_the_mode_and_the_claim(work, cfg, table, tmp_path, dictionary):
    edit_json(work / "00-clean/job_summary.json", scope="streaming (claim)", claim=claim_of(work))
    p = load(work, cfg)
    assert p["clean"]["scope"] == "streaming (claim)" and p["clean"]["claim"] == claim_of(work)
    out = tmp_path / "02-shards"
    assert shards(work, cfg, table, out, dictionary) == 0
    m = json.loads((out / "parts/train/pk-a/part-00000.parquet.json").read_text(encoding="utf-8"))
    assert m["clean"]["scope"] == "streaming (claim)" and m["clean"]["claim"]["sha256"] == m["raw_input"]["sha256"]
    assert m["clean"]["config_sha256"] == sha(cfg)  # the config of record, unchanged by the claim


def test_a_txt_pieces_claim_keeps_its_piece_sha256_in_the_part_manifest(work, cfg, table, tmp_path, dictionary):
    """TSAI on #1511: the sha256 of a .txt piece's own bytes, which the clean job keeps in its claim, is in the part
    manifest's clean.claim (stream_v1's done_record() reads it from there); a malformed one stops the part."""
    edit_json(work / "00-clean/job_summary.json", scope="streaming (claim)", claim={**claim_of(work), "piece_sha256": "a" * 64})
    assert load(work, cfg)["clean"]["claim"]["piece_sha256"] == "a" * 64
    out = tmp_path / "02-shards"
    assert shards(work, cfg, table, out, dictionary) == 0
    m = json.loads((out / "parts/train/pk-a/part-00000.parquet.json").read_text(encoding="utf-8"))
    assert m["clean"]["claim"]["piece_sha256"] == "a" * 64
    for value in ("A" * 64, None, ["a" * 64], {"sha256": "a" * 64}, 7):  # given means validated (Data A on #1511)
        edit_json(work / "00-clean/job_summary.json", scope="streaming (claim)", claim={**claim_of(work), "piece_sha256": value})
        with pytest.raises(provenance.Stop, match="piece_sha256 that is not a lowercase hex"):
            load(work, cfg)


def test_a_part_cleaned_from_the_manifest_records_its_scope_and_no_claim(work, cfg):
    edit_json(work / "00-clean/job_summary.json", scope="partial (--only)")
    p = load(work, cfg)
    assert p["clean"]["scope"] == "partial (--only)" and "claim" not in p["clean"]


@pytest.mark.parametrize("key,value", [("part", "train/pk-a/part-00009.parquet"), ("sha256", "9" * 64), ("rows", 99)])
def test_a_claim_that_is_not_the_clean_jobs_part_stops_it(work, cfg, key, value):
    edit_json(work / "00-clean/job_summary.json", scope="streaming (claim)", claim={**claim_of(work), key: value})
    with pytest.raises(provenance.Stop, match=f"the clean job's claim gives {key}"):
        load(work, cfg)


def test_a_claim_scope_without_its_claim_stops_the_part(work, cfg):
    edit_json(work / "00-clean/job_summary.json", scope="streaming (claim)")
    with pytest.raises(provenance.Stop, match="without the claim"):
        load(work, cfg)


# --- NO-F2 MODE (TSAI's decision of 4 Dec: the production data run is clean, tokenize, shard, upload) ----------------------

def shards_no_f2(work, cfg, table, out, dictionary, *extra, input_dir=None):
    return rs.main(["--input", str(input_dir or work / "00-clean"), "--manifest", str(cfg.parent.parent / "pipeline_manifest.json"),
                    "--no-f2", "--tokenizer", str(dictionary), *spec_argv(dictionary), "--dataset-version", "corpus-v1",
                    "--pack-table", str(table), "--out", str(out), "--in-process", *extra])


def test_no_f2_shards_the_clean_output_and_records_f2_as_not_run(work, cfg, table, tmp_path, dictionary):
    out = tmp_path / "02-shards"
    assert shards_no_f2(work, cfg, table, out, dictionary) == 0
    summary = json.loads((out / "shards_summary.json").read_text(encoding="utf-8"))
    assert summary["settings"]["f2"] == provenance.F2_NOT_RUN and summary["verified"] is True
    assert summary["parts"]["train/pk-a/part-00000.parquet"]["docs"] == 3  # the clean output: F2 dropped nothing
    part = json.loads((out / "parts/train/pk-a/part-00000.parquet.json").read_text(encoding="utf-8"))
    assert part["f2"] == {"status": provenance.F2_NOT_RUN, "set_sha256": "", "report_sha256": None, "dropped_by_f2": None}
    assert part["final"]["sha256"] == part["clean"]["cleaned_part_sha256"]  # the part is the clean job's output
    assert json.loads((out / "pk-a-train-000000.json").read_text(encoding="utf-8"))["decontam_set_sha256"] == ""
    record = json.loads((out / "cleaning_pipeline.json").read_text(encoding="utf-8"))
    assert record["f2_set_sha256"] == "" and record["f2"] == provenance.F2_NOT_RUN
    assert (out / "minhash/train/pk-a/part-00000.sig.npy").is_file()


def test_the_old_path_with_f2_still_passes_and_records_f2_run(work, cfg, table, tmp_path, dictionary):
    out = tmp_path / "02-shards"
    assert shards(work, cfg, table, out, dictionary) == 0
    summary = json.loads((out / "shards_summary.json").read_text(encoding="utf-8"))
    assert summary["settings"]["f2"] == "run" and summary["verified"] is True
    assert json.loads((out / "pk-a-train-000000.json").read_text(encoding="utf-8"))["decontam_set_sha256"] == provenance.f2_pin()


def test_no_f2_needs_the_part_to_be_the_clean_jobs_output(work, cfg):
    edit_json(work / "00-clean/job_summary.json",
              parts=[dict(json.loads((work / "00-clean/job_summary.json").read_text(encoding="utf-8"))["parts"][0],
                          output_sha256="9" * 64)])
    with pytest.raises(provenance.Stop, match="the part is not the clean job's output"):
        provenance.load(work / "00-clean/train/pk-a/part-00000.parquet", cfg.parent.parent / "pipeline_manifest.json", no_f2=True)


def test_no_f2_refuses_an_f2_report_next_to_the_part(work, cfg):
    shutil.copy(work / "01-f2/train/pk-a/part-00000.parquet.f2.json", work / "00-clean/train/pk-a/part-00000.parquet.f2.json")
    with pytest.raises(provenance.Stop, match="an F2 report sits next to the part"):
        provenance.load(work / "00-clean/train/pk-a/part-00000.parquet", cfg.parent.parent / "pipeline_manifest.json", no_f2=True)


def test_no_f2_outside_streaming_is_refused(work, run, cfg, table, tmp_path, dictionary):
    shutil.copytree(work / "00-clean/train", run / "final/train")
    with pytest.raises(provenance.Stop, match="--no-f2 works only in streaming mode"):
        provenance.load(run / "final/train/pk-a/part-00000.parquet", run / "pipeline_manifest.json", no_f2=True)
    out = tmp_path / "02-shards"
    with pytest.raises(SystemExit, match="--no-f2 works only in streaming mode"):
        shards_no_f2(work, cfg, table, out, dictionary, input_dir=run / "final")
    assert not out.exists()


def test_a_folder_never_mixes_the_two_modes(tmp_path, cfg, table, dictionary):
    for first, second in ((shards, shards_no_f2), (shards_no_f2, shards)):
        work = tmp_path / first.__name__ / "w"
        stream_part(work, cfg, "train", "pk-a/part-00000.parquet", rows("pk-a", "a"))
        out = tmp_path / first.__name__ / "02-shards"
        assert first(work, cfg, table, out, dictionary) == 0
        with pytest.raises(SystemExit, match="'f2'"):
            second(work, cfg, table, out, dictionary)


def test_verify_needs_an_empty_decontam_set_and_reads_the_mode_from_the_settings(work, cfg, table, tmp_path, dictionary):
    import verify_shards
    out = tmp_path / "02-shards"
    assert shards_no_f2(work, cfg, table, out, dictionary) == 0
    argv = ["--out", str(out), "--final", str(work / "00-clean"), "--tokenizer", str(dictionary), *spec_argv(dictionary),
            "--pack-table", str(table)]
    assert verify_shards.main(argv) in (0, None)  # no flag: the mode comes from the settings
    edit_json(out / "pk-a-train-000000.json", decontam_set_sha256=provenance.f2_pin())
    problems, _ = verify_shards.verify(out, None, dictionary, table, json.loads((out / "shards_summary.json").read_text(encoding="utf-8")),
                                       spec=verify_shards.make_spec(int(spec_argv(dictionary)[1]), int(spec_argv(dictionary)[3]),
                                                                    sha(dictionary)),
                                       final=work / "00-clean", f2_set="")
    assert any("but the folder's run has no F2 (not run by decision): it must be empty" in p for p in problems)


def test_an_f2_folder_refuses_a_shard_with_an_empty_decontam_set(work, cfg, table, tmp_path, dictionary):
    import verify_shards
    out = tmp_path / "02-shards"
    assert shards(work, cfg, table, out, dictionary) == 0
    edit_json(out / "pk-a-train-000000.json", decontam_set_sha256="")
    problems, _ = verify_shards.verify(out, None, dictionary, table, None,
                                       spec=verify_shards.make_spec(int(spec_argv(dictionary)[1]), int(spec_argv(dictionary)[3]),
                                                                    sha(dictionary)),
                                       final=work / "01-f2", f2_set=provenance.f2_pin())
    assert any("decontam_set_sha256 empty" in p for p in problems)


def test_a_claimed_part_sharded_with_no_f2_records_its_claim(work, cfg, table, tmp_path, dictionary):
    """The production path: a part cleaned with clean_job.py --claim (#1385) and sharded with --no-f2."""
    job_path = work / "00-clean/job_summary.json"
    job = json.loads(job_path.read_text(encoding="utf-8"))
    entry = job["parts"][0]
    job["scope"] = provenance.CLAIM_SCOPE
    job["claim"] = {"schema": "claim-v1", "part": entry["part"], "sha256": entry["input_sha256"], "bytes": 1234,
                    "rows": entry["input_rows"]}
    job_path.write_text(json.dumps(job), encoding="utf-8")
    out = tmp_path / "02-shards"
    assert shards_no_f2(work, cfg, table, out, dictionary) == 0
    part = json.loads((out / "parts/train/pk-a/part-00000.parquet.json").read_text(encoding="utf-8"))
    assert part["clean"]["scope"] == provenance.CLAIM_SCOPE and part["clean"]["claim"]["sha256"] == entry["input_sha256"]
    assert part["f2"]["status"] == provenance.F2_NOT_RUN
    job["claim"]["rows"] = 1
    job_path.write_text(json.dumps(job), encoding="utf-8")
    with pytest.raises(provenance.Stop, match="the clean job's claim gives rows 1"):
        provenance.load(work / "00-clean/train/pk-a/part-00000.parquet", cfg.parent.parent / "pipeline_manifest.json", no_f2=True)


# --- dictionary mode: tokenizer, dictionary and encoder are three pins in separate fields; the runner's own summary verifies ---------

def _fake_dictionary(root, tok_json, vocab, eos):
    """A real Dictionary directory (MANIFEST.json with its dictionary_sha256, tokenizer_p1536.json, tables/) around the small test BPE.
    Only the encoder process is replaced, by StandInEncoder below."""
    import tokenize_stage as ts
    root.mkdir()
    shutil.copy(tok_json, root / "tokenizer_p1536.json")
    (root / "tables").mkdir()
    (root / "tables" / "inv.u32").write_bytes(b"\0" * 8)
    files = {rel: {"bytes": (root / rel).stat().st_size, "sha256": sha(root / rel)} for rel in ("tokenizer_p1536.json", "tables/inv.u32")}
    m = {"dictionary_version": "test-dictionary", "vocab_size": vocab, "eos_token_id": eos, "files": files}
    m["dictionary_sha256"] = ts.manifest_digest(m)
    (root / "MANIFEST.json").write_text(json.dumps(m), encoding="utf-8")
    return m["dictionary_sha256"]


class StandInEncoder:
    """tokenize_stage.UnitTokenizer without the Rust process: the ids of the test BPE and the EOS, the same call surface the writer and the verifier use."""
    def __init__(self, dictionary, threads=8, binary=None, eos=True, log_path=None, max_batch_bytes=64 << 20, selfcheck=True, rt_check=False, max_doc_bytes=None):
        from tokenizers import Tokenizer
        self.d, self.binary, self.eos = dictionary, str(binary), eos
        self.tok = Tokenizer.from_file(str(dictionary.tokenizer_path))

    def encode_batch(self, texts):
        import numpy as np
        from tokenize_stage import Doc
        out = []
        for t in texts:
            normed = self.tok.normalizer.normalize_str(t) if self.tok.normalizer is not None else t
            ids = self.tok.encode(normed).ids + ([self.d.eos_id] if self.eos else [])
            out.append(Doc(ids=np.array(ids, dtype=np.uint32), n_bytes_nfc=len(normed.encode("utf-8")), n_bytes_raw=len(t.encode("utf-8")), rt_ok=True))
        return out

    def roundtrip_ok(self, ids, text, doc=None):
        return True

    def close(self):
        pass


def _byte_table_of(tok_json, folder):
    """The plain byte table of the test BPE (the files and pin of #1510's export_byte_table.py): row i = the bytes of token i under GPT-2's byte-to-character map; the EOS gets its text."""
    from tokenizers import Tokenizer
    import dictionary_stand_in as si
    to_char = {}   # byte -> the character the byte-level pre-tokenizer shows it as: ByteLevel.alphabet() is those 256 characters in byte order of GPT-2's map
    printable = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    n = 0
    for b in range(256):
        to_char[b] = chr(b) if b in printable else chr(256 + n)
        n += 0 if b in printable else 1
    from_char = {c: b for b, c in to_char.items()}
    tok = Tokenizer.from_file(str(tok_json))
    vocab = tok.get_vocab(with_added_tokens=True)
    rows = [b""] * len(vocab)
    for token, i in vocab.items():
        rows[i] = token.encode("utf-8") if token == "<|endoftext|>" else bytes(from_char[c] for c in token)
    return folder, si.write_byte_table(folder, rows)


def _dictionary_run(monkeypatch, work, cfg, table, tmp_path, tok_json, *extra):
    import shard_writer
    import tokenize_stage
    from tokenizers import Tokenizer
    monkeypatch.setattr(tokenize_stage, "UnitTokenizer", StandInEncoder)
    monkeypatch.setattr(shard_writer, "UnitTokenizer", StandInEncoder)
    tok = Tokenizer.from_file(str(tok_json))
    vocab, eos = tok.get_vocab_size(with_added_tokens=True), tok.token_to_id("<|endoftext|>")
    droot = tmp_path / "dictionary_dir"
    dsha = _fake_dictionary(droot, tok_json, vocab, eos)
    encoder = tmp_path / "supertok_enc"
    encoder.write_bytes(b"stand-in for the encoder binary")
    out = tmp_path / "02-shards-dictionary"
    btable, bpin = _byte_table_of(tok_json, tmp_path / "byte_table")   # #1536: the ids are decoded through the pinned plain byte table, never the encoder's word
    code = rs.main(["--input", str(work / "01-f2"), "--manifest", str(cfg.parent.parent / "pipeline_manifest.json"), "--dictionary", str(droot), "--encoder", str(encoder),
                    "--byte-table", str(btable), "--byte-table-sha256", bpin, "--threads", "1", "--vocab-size", str(vocab), "--eos-id", str(eos), "--tokenizer-sha256", dsha, "--dataset-version", "corpus-v1",
                    "--pack-table", str(table), "--out", str(out), "--in-process", *extra])
    return code, out, droot, dsha, sha(encoder), encoder, btable, bpin


def test_a_dictionary_mode_summary_verifies_and_keeps_the_three_pins_apart(work, cfg, table, tmp_path, dictionary, monkeypatch):
    import verify_shards
    code, out, droot, dsha, esha, encoder, btable, bpin = _dictionary_run(monkeypatch, work, cfg, table, tmp_path, dictionary)
    assert code == 0
    summary = json.loads((out / "shards_summary.json").read_text(encoding="utf-8"))
    assert summary["verified"] is True and summary["problems"] == []          # the runner verified its own summary
    settings = summary["settings"]
    assert settings["tokenizer_sha256"] == sha(dictionary)                      # the p1536 file inside the dictionary
    assert settings["dictionary_sha256"] == dsha and settings["encoder_sha256"] == esha
    assert len({settings["tokenizer_sha256"], settings["dictionary_sha256"], settings["encoder_sha256"]}) == 3
    manifest = json.loads((out / "pk-a-train-000000.json").read_text(encoding="utf-8"))
    part = json.loads((out / "parts/train/pk-a/part-00000.parquet.json").read_text(encoding="utf-8"))
    assert manifest["tokenizer_sha256"] == sha(dictionary) and manifest["dictionary_sha256"] == dsha
    assert part["tokenizer_sha256"] == sha(dictionary) and part["dictionary_sha256"] == dsha and part["encoder_sha256"] == esha
    import numpy as np
    header = np.fromfile(out / "pk-a-train-000000.bin", dtype="<i4", count=256)
    assert header[3:11].astype("<i4").tobytes().hex() == dsha and not header[11:].any()   # header slots 3-10: the dictionary
    # the verifier on the finished folder, from the summary file, as verify_shards.py's command line does
    spec = rs.verify_shards.make_spec(summary["settings"]["vocab_size"], summary["settings"]["eos_id"], dsha, summary["settings"]["special_start"])
    problems, _ = verify_shards.verify(out, None, None, table, summary, spec=spec, final=work / "01-f2", f2_set=provenance.f2_pin(), dictionary=droot, encoder=encoder, threads=1, byte_table_folder=btable, byte_table_sha256=bpin)
    assert problems == []
    # one pin changed in the summary: named, with its field
    for key, other in (("tokenizer_sha256", "1" * 64), ("dictionary_sha256", "2" * 64), ("encoder_sha256", "3" * 64)):
        bad = json.loads(json.dumps(summary))
        bad["settings"][key] = other
        problems, _ = verify_shards.verify(out, None, None, table, bad, spec=spec, final=work / "01-f2", f2_set=provenance.f2_pin(), dictionary=droot, encoder=encoder, threads=1, byte_table_folder=btable, byte_table_sha256=bpin)
        assert any(f"summary's {key} is {other!r}" in p for p in problems), (key, problems)


# --- PA-005: a kept document traces back to its source file and row after the scratch folder is gone -------------------------
def traced_rows():
    metas = [{"_id": "x7", "_row": 7, "_part": "data/en/train/000.parquet"}, {"_id": "x11", "_row": 11, "_part": "data/en/train/000.parquet"},
             {"_id": "x13", "_row": 13, "_part": "data/en/train/000.parquet"}]
    return [dict(d, source="hub/set | en", meta=json.dumps(m)) for d, m in zip(rows("pk-a", "a"), metas)]


def test_a_kept_doc_traces_to_its_source_row_and_the_part_manifest_keeps_the_extraction(cfg, table, tmp_path, dictionary):
    work = tmp_path / "work" / "pk-a-00000"
    stream_part(work, cfg, "train", "pk-a/part-00000.parquet", traced_rows(), f2_drop=("a1",))
    settings = {"format": ".jsonl", "split": "train", "filters": ["lang=en"], "max_text_bytes": 0}
    claim = {**claim_of(work), "hub_id": "hub/set", "revision": "r" * 40, "settings": settings,
             "source_rows": 20, "filtered_rows": 5, "repeated_rows": 1, "too_long_rows": 0}
    edit_json(work / "00-clean/job_summary.json", scope="streaming (claim)", claim=claim)
    out = tmp_path / "02-shards"
    assert shards(work, cfg, table, out, dictionary) == 0
    shutil.rmtree(tmp_path / "work")  # the scratch folder is gone
    manifest = json.loads((out / "pk-a-train-000000.json").read_text(encoding="utf-8"))
    docs = pq.read_table(out / manifest["sample_metadata_uri"]).to_pylist()
    assert [(d["doc_id"], d["source_file"], d["source_row"]) for d in docs] == [
        ("a0", "data/en/train/000.parquet", 7), ("a2", "data/en/train/000.parquet", 13)]  # a1 was dropped by F2, so input_row is not the source row
    assert set(pq.read_table(out / manifest["sample_metadata_uri"]).column_names) >= {"source_file", "source_row"}
    assert "water" not in json.dumps(docs)
    part = json.loads((out / "parts/train/pk-a/part-00000.parquet.json").read_text(encoding="utf-8"))
    assert part["source"] == {"hub_id": "hub/set", "revision": "r" * 40}
    assert part["extraction_settings"] == settings
    want = hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert part["extraction_settings_sha256"] == want
    assert part["filter_counters"] == {"source_rows": 20, "rows": claim["rows"], "filtered_rows": 5, "repeated_rows": 1, "too_long_rows": 0}
    assert manifest["programming_language"] == "go" and manifest["translation_provenance"] == "native"


def test_a_part_without_source_columns_has_a_null_source_row(work, cfg, table, tmp_path, dictionary):
    out = tmp_path / "02-shards"
    assert shards(work, cfg, table, out, dictionary) == 0
    docs = pq.read_table(out / "pk-a-train-000000.docs.parquet").to_pylist()
    assert [d["source_row"] for d in docs] == [None, None] and docs[0]["source_file"] == "train/pk-a/part-00000.parquet"


def test_programming_language_and_translation_provenance_come_from_the_pack():
    import pack_table
    assert pack_table.programming_language("code-go") == "go" and pack_table.programming_language("code-stack-v3") is None
    assert pack_table.programming_language("en-dclm") is None
    assert pack_table.translation_provenance("ind-hi-sangraha-s") == "translated"
    assert pack_table.translation_provenance("ind-hi-hplt") == "native" and pack_table.translation_provenance("x", "corpus v1 (translated)") == "translated"


# --- audit V2, PA-004: a peS2o validation file goes through the shards stage and gets a done record ---------------------------------
def stage_split(pack):
    """The --split the pack's generated shards stage passes to run_shards.py (None: the stage gives none, so the default train)."""
    stage = json.loads((HERE.parents[2] / "02-data-b/pipeline/stages_packs" / f"stages_top1m_{pack}.json").read_text(encoding="utf-8"))
    cmd = next(s["cmd"] for s in stage["stages"] if s["name"] == "shards")
    return cmd[cmd.index("--split") + 1] if "--split" in cmd else None


def done_record(out):
    sys.path.insert(0, str(HERE.parents[2] / "02-data-b/pipeline"))
    import stream_v1 as sv
    return sv.done_record(out, "a" * 40)


def one_part(tmp_path, cfg, folder):
    work = tmp_path / f"work-{folder}"
    stream_part(work, cfg, folder, "pk-b/part-00000.parquet", rows("pk-b", f"{folder}_"))
    return work


def test_pes2o_stage_shards_the_heldout_folder_its_converter_writes():
    from run_shards import SPLITS
    split = stage_split("sci-pes2o")
    assert split is not None and {"train", "heldout"} <= set(SPLITS[split])
    assert stage_split("cadj-notebooks") is None   # a pack with no heldout file keeps the train default


def test_pes2o_train_and_validation_parts_both_reach_a_done_record(tmp_path, cfg, table, dictionary):
    split = stage_split("sci-pes2o")
    for folder, kind in (("train", "train"), ("heldout", "validation")):
        work, out = one_part(tmp_path, cfg, folder), tmp_path / f"out-{folder}"
        assert shards(work, cfg, table, out, dictionary, "--split", split) == 0
        entry = json.loads((out / "shards_summary.json").read_text(encoding="utf-8"))["parts"][f"{folder}/pk-b/part-00000.parquet"]
        assert entry["status"] == "written" and entry["shards"][0]["shard_id"] == f"pk-b-{kind}-000000"
        assert (out / f"parts/{folder}/pk-b/part-00000.parquet.json").is_file()
        record = done_record(out)
        assert record["counts"]["shards"] == 1 and record["counts"]["docs"] == 3 and record["pins"]["tokenizer_sha256"] == sha(dictionary)


def test_a_validation_part_with_the_train_default_is_the_failure_the_audit_found(tmp_path, cfg, table, dictionary):
    work, out = one_part(tmp_path, cfg, "heldout"), tmp_path / "out"
    assert shards(work, cfg, table, out, dictionary) == 0   # exit 0, nothing written
    assert not list(out.glob("*.bin")) and not (out / "parts").exists()
    with pytest.raises(Exception, match="no shard manifest"):
        done_record(out)


# --- audit V2, PA-003: the sidecar names the source element of every doc, for sub-parts and list rows ------------------------------------
def convert_pieces(tmp_path):
    """The real general_to_part_v1 on two row-group sub-parts of one file; each source row holds a list of two files (two elements)."""
    sys.path.insert(0, str(HERE.parents[2] / "02-data-b/pipeline"))
    import general_to_part_v1 as gp
    raw, out = tmp_path / "raw", tmp_path / "conv"
    raw.mkdir()
    docs = []
    for piece, tag in (("rg0000-0000", "p0"), ("rg0001-0001", "p1")):
        src = [{"repo_id": 7, "files": [{"content_id": f"{tag}c{e}", "content": f"print('{tag} {e}')\n", "file_path": f"{e}.py", "language": "Python",
                                         "license": "mit"} for e in (0, 1)]}]
        pq.write_table(pa.Table.from_pylist(src), raw / f"s__{piece}.parquet")
        gp.convert(f"pk-b--data__s.parquet--{piece}", "o/stack", raw, out / piece, split="train", text_column="files[].content",
                   id_column="files[].content_id", lang_label="en", revision="r" * 40)
        docs += [d for f in sorted((out / piece / "train/pk-b").glob("*.parquet")) for d in pq.read_table(f).to_pylist()]
    return docs


def test_two_subparts_and_two_elements_are_all_recovered_from_the_sidecar_alone(cfg, table, tmp_path, dictionary):
    docs = convert_pieces(tmp_path)
    assert len(docs) == 4
    work = tmp_path / "work" / "pk-b-00000"
    stream_part(work, cfg, "train", "pk-b/part-00000.parquet", docs)
    out = tmp_path / "02-shards"
    assert shards(work, cfg, table, out, dictionary, "--require-lineage") == 0
    shutil.rmtree(tmp_path / "work"); shutil.rmtree(tmp_path / "conv"); shutil.rmtree(tmp_path / "raw")   # every temporary folder is gone
    side = pq.read_table(out / "pk-b-train-000000.docs.parquet").to_pylist()
    got = sorted((r["source_file"], r["source_row"], r["source_element"], r["source_id"]) for r in side)
    want = sorted((f"data/s.parquet#{p}", 0, e, f"{t}c{e}") for p, t in (("rg0000-0000", "p0"), ("rg0001-0001", "p1")) for e in (0, 1))
    assert got == want
    assert all(r["lineage_version"] == 1 and r["source_family"] == "o/stack" for r in side)
    assert {json.loads(r["source_attrs"])["file_path"] for r in side} == {"0.py", "1.py"}
    assert {json.loads(r["source_attrs"])["license"] for r in side} == {"mit"} and {json.loads(r["source_attrs"])["language"] for r in side} == {"Python"}


def sidecar_with(tmp_path, **change):
    import verify_shards as vs
    base = {"doc_id": ["a"], "input_part": ["p"], "input_row": [0], "n_tokens": [3], "n_chars": [2], "lang_label": ["en"], "source_file": ["f#rg0000-0000"],
            "source_row": [0], "source_element": [1], "source_id": ["x"], "source_attrs": ['{"license": "mit"}'], "source_family": ["o/d"], "lineage_version": [1]}
    base.update(change)
    return vs, pa.table({k: pa.array(v) for k, v in base.items()})


def test_verify_accepts_good_lineage_and_a_legacy_sidecar_unless_the_release_profile_asks(tmp_path):
    vs, good = sidecar_with(tmp_path)
    assert vs.lineage_problems(good, True) == []
    legacy = good.select(["doc_id", "input_part", "input_row", "n_tokens", "n_chars", "lang_label"])
    assert vs.lineage_problems(legacy) == []
    assert "legacy" in vs.lineage_problems(legacy, True)[0]


@pytest.mark.parametrize("change,text", [({"lineage_version": [2]}, "lineage_version 2"), ({"source_file": [""]}, "source_file"),
                                         ({"source_row": [-1]}, "source_row"), ({"source_element": [-3]}, "source_element"),
                                         ({"source_attrs": ["[1]"]}, "source_attrs"), ({"source_attrs": ["{nope"]}, "source_attrs"),
                                         ({"source_id": [5]}, "source_id")])
def test_verify_names_a_malformed_lineage_field(tmp_path, change, text):
    vs, bad = sidecar_with(tmp_path, **change)
    assert any(text in p for p in vs.lineage_problems(bad)), vs.lineage_problems(bad)


def test_the_release_profile_needs_row_and_family_and_every_column(tmp_path):
    vs, t = sidecar_with(tmp_path, source_row=pa.array([None], pa.int64()), source_family=pa.array([None], pa.string()))
    assert any("no source_row" in p and "no source_family" in p for p in vs.lineage_problems(t, True))
    assert vs.lineage_problems(t) == []
    vs, full = sidecar_with(tmp_path)
    assert any("no source_family column" in p for p in vs.lineage_problems(full.drop(["source_family"])))


# --- V3-PA-001: the sidecar keeps the real license, repository and parent fields of the source schema ---------------------------------------
STACK = "HuggingFaceCode/stack-v3-train"
SWALLOW = "tokyotech-llm/swallow-code-v2"


def convert_stack(tmp_path, drop=()):
    """The real general_to_part_v1 on rows shaped like stack-v3-train (pack_converters_v1.json evidence): repository fields on the row, the file's own
    fields (file_path, language, license_type, detected_licenses) on each element of `files`."""
    sys.path.insert(0, str(HERE.parents[2] / "02-data-b/pipeline"))
    import general_to_part_v1 as gp
    raw, out = tmp_path / "raw", tmp_path / "conv"
    raw.mkdir(exist_ok=True)
    src = [{"repo_path": "acme/tool", "repo_id": 4242, "commit_id": "c" * 40, "num_files": 2,
            "github_metadata": {"branch": "main", "stars": 3},
            "files": [{"content_id": f"id{e}", "content": f"print({e})\n", "size_bytes": 9, "file_path": f"src/f{e}.py", "language": "Python",
                       "is_vendor": False, "license_type": "permissive", "detected_licenses": ["mit", "apache-2.0"]} for e in (0, 1)]}]
    for e in src[0]["files"]:
        for k in drop:
            e.pop(k, None)
    pq.write_table(pa.Table.from_pylist(src), raw / "s.parquet")
    gp.convert("pk-b--data__s.parquet", STACK, raw, out, split="train", text_column="files[].content", id_column="files[].content_id", lang_label="python",
               revision="r" * 40)
    return [d for f in sorted((out / "train/pk-b").glob("*.parquet")) for d in pq.read_table(f).to_pylist()]


def convert_swallow(tmp_path):
    """Scalar rows (no list element) shaped like swallow-code-v2: every field is on the row."""
    sys.path.insert(0, str(HERE.parents[2] / "02-data-b/pipeline"))
    import general_to_part_v1 as gp
    raw, out = tmp_path / "rawj", tmp_path / "convj"
    raw.mkdir(exist_ok=True)
    rows_ = [{"blob_id": f"b{i}", "path": f"lib/m{i}.py", "content_id": f"cid{i}", "detected_licenses": ["bsd-3-clause"], "license_type": "permissive",
              "repo_name": "org/lib", "snapshot_id": "snap", "revision_id": "rev", "github_id": 99, "language": "Python", "extension": "py",
              "text": f"def f{i}():\n    return {i}\n", "improved_text": "x"} for i in range(2)]
    (raw / "t.jsonl").write_text("\n".join(json.dumps(r) for r in rows_) + "\n", encoding="utf-8")
    gp.convert("pk-b--data__t.jsonl", SWALLOW, raw, out, split="train", text_column="text", id_column="content_id", lang_label="python",
               meta_drop=("improved_text",), revision="r" * 40)
    return [d for f in sorted((out / "train/pk-b").glob("*.parquet")) for d in pq.read_table(f).to_pylist()]


def written_sidecar(tmp_path, cfg, table, dictionary, docs):
    work = tmp_path / "work" / "pk-b-00000"
    stream_part(work, cfg, "train", "pk-b/part-00000.parquet", docs)
    out = tmp_path / "02-shards"
    rc = shards(work, cfg, table, out, dictionary, "--require-lineage")
    return rc, out


def test_v3_pa001_stack_v3_license_repository_and_commit_survive_without_the_raw_files(cfg, table, tmp_path, dictionary):
    docs = convert_stack(tmp_path)
    rc, out = written_sidecar(tmp_path, cfg, table, dictionary, docs)
    assert rc == 0
    shutil.rmtree(tmp_path / "work"); shutil.rmtree(tmp_path / "conv"); shutil.rmtree(tmp_path / "raw")
    side = pq.read_table(out / "pk-b-train-000000.docs.parquet").to_pylist()
    assert len(side) == 2 and {r["source_family"] for r in side} == {STACK}
    attrs = [json.loads(r["source_attrs"]) for r in side]
    assert {a["file_path"] for a in attrs} == {"src/f0.py", "src/f1.py"}
    for a in attrs:
        assert a["license_type"] == "permissive" and a["detected_licenses"] == ["mit", "apache-2.0"] and a["language"] == "Python"
        assert (a["repo_id"], a["repo_path"], a["commit_id"]) == (4242, "acme/tool", "c" * 40)
        assert a["source_parent"] == "repo_id:4242"                      # the repository, which is not the dataset in source_family


def test_v3_pa001_scalar_swallow_rows_keep_their_attributes(cfg, table, tmp_path, dictionary):
    docs = convert_swallow(tmp_path)
    rc, out = written_sidecar(tmp_path, cfg, table, dictionary, docs)
    assert rc == 0
    side = pq.read_table(out / "pk-b-train-000000.docs.parquet").to_pylist()
    attrs = [json.loads(r["source_attrs"]) for r in side]
    assert len(attrs) == 2 and all(a["license_type"] == "permissive" and a["detected_licenses"] == ["bsd-3-clause"] and a["repo_name"] == "org/lib"
                                   and a["language"] == "Python" and a["path"].startswith("lib/") and a["source_parent"] == "repo_name:org/lib" for a in attrs)
    assert {r["source_family"] for r in side} == {SWALLOW} and {r["source_id"] for r in side} == {"cid0", "cid1"}


@pytest.mark.parametrize("drop", ["license_type", "detected_licenses", "file_path", "language"])
def test_v3_pa001_a_missing_required_source_attribute_fails_admission(cfg, table, tmp_path, dictionary, drop):
    docs = convert_stack(tmp_path, drop=(drop,))
    rc, out = written_sidecar(tmp_path, cfg, table, dictionary, docs)
    assert rc != 0


def test_v3_pa001_the_release_validator_needs_the_attributes_of_the_selected_source():
    import verify_shards as vs
    import pyarrow as pa_
    base = {"doc_id": ["a"], "input_part": ["p"], "input_row": [0], "n_tokens": [3], "n_chars": [2], "lang_label": ["en"], "source_file": ["f"],
            "source_row": [0], "source_element": [None], "source_id": ["x"], "source_family": [STACK], "lineage_version": [1]}
    full = {"file_path": "a.py", "language": "Python", "license_type": "p", "detected_licenses": [], "repo_id": 1, "repo_path": "o/r", "commit_id": "c",
            "source_parent": "repo_id:1"}

    def check(attrs, required=True):
        meta = pa_.table({k: pa_.array(v) for k, v in dict(base, source_attrs=[json.dumps(attrs) if attrs is not None else None]).items()})
        return vs.lineage_problems(meta, required)
    assert check(full) == [] and check(None) and check({k: v for k, v in full.items() if k != "commit_id"})
    assert check(None, required=False) == []                              # not the release profile: unchanged
    assert vs.lineage_problems(pa_.table({k: pa_.array(v) for k, v in dict(base, source_attrs=['{"x": 1}'], source_family=["other/ds"]).items()}), True) == []


def test_v3_pa001_required_attributes_are_columns_of_the_converter_evidence():
    import verify_shards as vs
    conv = json.loads((HERE.parents[2] / "02-data-b/pipeline/pack_converters_v1.json").read_text(encoding="utf-8"))["packs"]
    for pack, row in conv.items():
        need = vs.REQUIRED_ATTRS.get(row["args"].get("hub_id"))
        if not need:
            continue
        cols = " ".join(row["evidence"]["columns"])
        for attr in need:
            assert attr == "source_parent" or attr.replace("lang", "lang") in cols or f"{attr}:" in cols or attr in cols, (pack, attr)
        assert row["converter"] == "general_to_part_v1"                    # the converter that stamps --require-lineage


def test_v3_pa001_text_piece_locator_is_kept():
    import shard_writer as sw
    meta = json.dumps({"_part": "IndicCorpV2/hi.txt", "_piece": 3, "_line": 5, "_offset": 1234})
    lin = sw.source_lineage(meta, "ai4bharat/IndicCorpV2 | hi.txt", "p", 0)
    assert lin["source_file"] == "IndicCorpV2/hi.txt#pc000003" and lin["source_row"] == 4
    assert json.loads(lin["source_attrs"]) == {"line": 5, "byte_offset": 1234}


def test_v3_pa001_a_ke2_piece_record_is_kept_in_the_part_manifest():
    import provenance as pv
    piece = {"id": "p1", "hub_id": "h", "revision": "r" * 40, "file": "f.txt", "file_sha256": "a" * 64, "start": 0, "end": 9, "code_sha256": {"x": "y"}}
    job = {"clean_sha256": "c" * 64, "config_sha256": "d" * 64, "scope": pv.CLAIM_SCOPE}
    cleaned = {"status": "cleaned", "output_sha256": "e" * 64, "input_sha256": "f" * 64, "input_rows": 1}
    claim = {"schema": "part-claim-v1", "part": "train/pk/x.parquet", "sha256": "f" * 64, "bytes": 1, "rows": 1, "piece_sha256": "a" * 64, "piece": piece}
    rec = pv._clean_record(dict(job, claim=claim), "j.json", cleaned, {}, "train", "pk/x.parquet")
    assert rec["claim"]["piece"]["revision"] == "r" * 40 and "code_sha256" not in rec["claim"]["piece"]
