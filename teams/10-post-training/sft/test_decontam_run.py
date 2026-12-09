"""Tests for decontam_run.py and decontam_report.py (G10).

    pytest teams/10-post-training/sft/test_decontam_run.py -q

They need Team 9's decontam folder (teams/09-evaluation/decontam, or G10_DECONTAM_TOOLS) and no network.
A toy fingerprint set is built from made-up items, so no real benchmark text is used anywhere.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decontam_report as rep  # noqa: E402
import decontam_run as run  # noqa: E402

TOOLS = run.DEFAULT_TOOLS


def _tools_are_v2() -> bool:
    """Team 9's folder must be the fingerprints v2 version (fpset.DEFAULT_NORM); an older copy lacks it."""
    fpset = TOOLS / "fpset.py"
    return (TOOLS / "decontam_check.py").is_file() and fpset.is_file() and "DEFAULT_NORM" in fpset.read_text(encoding="utf-8")


pytestmark = pytest.mark.skipif(not _tools_are_v2(), reason="Team 9's decontam folder here is missing or older than "
                                "fingerprints v2 (no fpset.DEFAULT_NORM): set G10_DECONTAM_TOOLS to lab main c6b0ce0")

# Made-up items, as in Team 9's own tests.
TOY = [
    {"qid": "q0", "question": "A farmer has 23 lemon trees and each tree gives 41 lemons every week. "
                              "How many lemons does the farmer collect in 6 weeks?",
     "answer": "", "choices": [], "canary": "TOY DATA MUST NEVER BE TRAINED ON. canary GUID toy:ab12:0f8fad5b-d9cb-469f-a165-70867728950e"},
    {"qid": "q1", "question": "Which gas do the green leaves of most land plants take in from the "
                              "air to make sugar during the day?",
     "answer": "", "choices": [], "canary": ""},
]
CANARY = "toy:ab12:0f8fad5b-d9cb-469f-a165-70867728950e"
COPY = TOY[0]["question"]
CLEAN = ["The monsoon reached Kerala two days early this year, and farmers in the south began to plant rice.",
         "To install the package, open a terminal and run the install command. Then restart the editor.",
         "Count with me: 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20."]


# A named decorator: pr-guard takes a dotted decorator line of a diff for an email address.
module_fixture = pytest.fixture(scope="module")


@module_fixture
def toy_set(tmp_path_factory):
    sys.path.insert(0, str(TOOLS))
    try:
        import fpset
        import registry
    finally:
        sys.path.remove(str(TOOLS))
    tmp = tmp_path_factory.mktemp("toy")
    data = tmp / "toy.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in TOY), encoding="utf-8")
    reg_file = tmp / "benchmarks.toml"
    reg_file.write_text(f'''
[toy]
name = "Toy"
status = "active"
tags = ["english"]
licence = "test only"
source = "local"
files = [{{ path = "{data.as_posix()}" }}]
id = "{{qid}}"
dedupe = true
texts = ["{{question}}"]
canaries = ["{{canary|guid}}"]
''', encoding="utf-8")
    reg = registry.load(reg_file)
    out = tmp / "set"
    canaries = set()
    norm = fpset.DEFAULT_NORM
    fpset.write_benchmark(out, "toy", registry.items("toy", reg["toy"], tmp, canaries),
                          registry.run_lengths(reg["toy"]), {"name": "Toy", "tags": reg["toy"]["tags"]},
                          canaries=canaries, boilerplate=fpset.Boilerplate(norm=norm), norm=norm)
    fpset.write_index(out, {}, norm)
    return out


def write_rows(path, rows):
    path.write_text("".join(json.dumps({"id": i, "text": t}) + "\n" for i, t in rows), encoding="utf-8")
    return path


def go(tmp_path, toy_set, rows, name="toyset"):
    src = write_rows(tmp_path / f"{name}.jsonl", rows)
    return run.run_set(name, [src], tmp_path / "out", TOOLS, fingerprints=str(toy_set), expect_sha=None)


def test_flagged_row_is_removed_and_reconciled(tmp_path, toy_set):
    rows = [(f"s/{i}", t) for i, t in enumerate(CLEAN)] + [("s/9", "Solve this. " + COPY + " Show work.")]
    rec = go(tmp_path, toy_set, rows)
    assert rec["ok"]
    assert (rec["rows_in"], rec["rows_flagged"], rec["rows_removed"], rec["rows_kept"]) == (4, 1, 1, 3)
    assert list(rec["flagged"]) == ["s/9"]
    assert rec["flagged"]["s/9"]["benchmarks"] == ["toy"]
    assert all(rec["checks"].values()) and rec["recheck_on_clean"]["flagged"] == 0
    kept = [json.loads(line)["id"] for line in (tmp_path / "out" / "toyset.clean.jsonl").read_text().splitlines()]
    assert kept == ["s/0", "s/1", "s/2"]


def test_no_hit_keeps_everything(tmp_path, toy_set):
    rec = go(tmp_path, toy_set, [(f"s/{i}", t) for i, t in enumerate(CLEAN)])
    assert rec["ok"] and rec["rows_removed"] == 0 and rec["rows_kept"] == 3


def test_canary_is_a_leak_and_the_string_is_not_kept(tmp_path, toy_set):
    rows = [("s/0", CLEAN[0]), ("s/1", "notes " + CANARY + " end")]
    rec = go(tmp_path, toy_set, rows)
    assert not rec["ok"] and rec["rows_canary"] == 1 and rec["rows_kept"] == 1
    assert CANARY not in json.dumps(rec)  # only a short label of the canary is stored
    assert rec["canary"]["hits"][0]["doc_id"] == "s/1"


def test_duplicate_ids_fail_the_reconciliation(tmp_path, toy_set):
    rec = go(tmp_path, toy_set, [("s/0", CLEAN[0]), ("s/0", CLEAN[1])])
    assert not rec["ok"] and rec["checks"]["ids_unique"] is False and rec["duplicate_ids"] == 1


def test_record_holds_no_document_text(tmp_path, toy_set):
    rec = go(tmp_path, toy_set, [("s/0", "Solve this. " + COPY), ("s/1", CLEAN[0])])
    blob = json.dumps(rec)
    assert COPY[:40] not in blob and CLEAN[0][:30] not in blob


def test_wrong_set_sha256_is_refused(tmp_path, toy_set):
    src = write_rows(tmp_path / "x.jsonl", [("a", CLEAN[0])])
    with pytest.raises(run.RunError, match="not the expected"):
        run.run_set("x", [src], tmp_path / "out", TOOLS, fingerprints=str(toy_set), expect_sha="0" * 64)


def test_missing_id_field_is_an_error(tmp_path, toy_set):
    src = tmp_path / "bad.jsonl"
    src.write_text(json.dumps({"text": "a"}) + "\n", encoding="utf-8")
    with pytest.raises(run.RunError, match="no 'id' field"):
        run.run_set("bad", [src], tmp_path / "out", TOOLS, fingerprints=str(toy_set), expect_sha=None)


def test_parquet_input(tmp_path, toy_set):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    ids, texts = ["p/0", "p/1", "p/2"], [CLEAN[0], "Quick: " + COPY, CLEAN[1]]
    src = tmp_path / "p.parquet"
    pq.write_table(pa.table({"id": ids, "text": texts}), src)
    rec = run.run_set("p", [src], tmp_path / "out", TOOLS, fingerprints=str(toy_set), expect_sha=None)
    assert rec["ok"] and rec["rows_kept"] == 2 and list(rec["flagged"]) == ["p/1"]
    assert pq.read_table(tmp_path / "out" / "p.clean.parquet").column("id").to_pylist() == ["p/0", "p/2"]


def test_relative_paths_work(tmp_path, toy_set, monkeypatch):
    write_rows(tmp_path / "rel.jsonl", [("r/0", CLEAN[0]), ("r/1", COPY)])
    monkeypatch.chdir(tmp_path)  # the tools run in their own folder, so paths must be made absolute
    rec = run.run_set("rel", ["rel.jsonl"], "out", TOOLS, fingerprints=str(toy_set), expect_sha=None)
    assert rec["ok"] and rec["rows_kept"] == 1 and (tmp_path / "out" / "rel.clean.jsonl").is_file()


def test_clean_jsonl_keeps_the_bytes_of_kept_rows(tmp_path, toy_set):
    src = tmp_path / "b.jsonl"
    keep = '{"text":"' + CLEAN[0] + '","id":"b/0","extra":[1, 2]}\r\n'  # odd spacing, key order and CRLF
    drop = json.dumps({"id": "b/1", "text": COPY}) + "\n"
    src.write_bytes((keep + drop).encode("utf-8"))
    rec = run.run_set("b", [src], tmp_path / "out", TOOLS, fingerprints=str(toy_set), expect_sha=None)
    assert rec["ok"] and (tmp_path / "out" / "b.clean.jsonl").read_bytes() == keep.encode("utf-8")


def test_input_is_never_overwritten(tmp_path, toy_set):
    out = tmp_path / "out"
    out.mkdir()
    src = write_rows(out / "same.clean.jsonl", [("a", CLEAN[0])])
    with pytest.raises(run.RunError, match="overwritten"):
        run.run_set("same", [src], out, TOOLS, fingerprints=str(toy_set), expect_sha=None)


def test_two_input_files_are_one_set(tmp_path, toy_set):
    a = write_rows(tmp_path / "a.jsonl", [("m/0", CLEAN[0]), ("m/1", COPY)])
    b = write_rows(tmp_path / "b.jsonl", [("m/2", CLEAN[1])])
    rec = run.run_set("multi", [a, b], tmp_path / "out", TOOLS, fingerprints=str(toy_set), expect_sha=None)
    assert rec["ok"] and (rec["rows_in"], rec["rows_kept"]) == (3, 2) and len(rec["clean"]) == 2


def test_record_names_the_tools_and_the_benchmarks(tmp_path, toy_set):
    rec = go(tmp_path, toy_set, [("s/0", CLEAN[0])])
    assert rec["benchmarks"] == ["toy"]
    assert set(rec["tools"]["files"]) >= {"decontam_check.py", "canary_scan.py", "fpset.py"}
    assert all(len(h) == 64 for h in rec["tools"]["files"].values())


def test_main_exit_codes(tmp_path, toy_set, capsys):
    good = write_rows(tmp_path / "good.jsonl", [("g/0", CLEAN[0])])
    leak = write_rows(tmp_path / "leak.jsonl", [("l/0", "x " + CANARY)])
    args = ["--out-dir", str(tmp_path / "out"), "--tools", str(TOOLS), "--fingerprints", str(toy_set),
            "--expect-sha", ""]
    assert run.main(["--set", "good", "--input", str(good), *args]) == 0
    assert run.main(["--set", "leak", "--input", str(leak), *args]) == 1
    assert run.main(["--set", "none", "--input", str(tmp_path / "missing.jsonl"), *args]) == 2
    with pytest.raises(SystemExit):
        run.main(["--set", "../bad", "--input", str(good), *args])
    assert CANARY not in capsys.readouterr().out


def test_report_lists_sets_and_refuses_mixed_hashes(tmp_path, toy_set):
    go(tmp_path, toy_set, [("a/0", CLEAN[0]), ("a/1", COPY)], "seta")
    recs = rep.load_records(tmp_path / "out")
    md = rep.build_report(recs, pending={"setz": "no adapter yet"}, expect_sha=recs[0]["set_sha256"])
    assert "seta" in md and recs[0]["set_sha256"] in md and COPY[:30] not in md and "setz" in md
    assert "no entry for" in md and "`toy`" in md  # the coverage gap is derived from the manifest
    assert "Flagged documents by coverage" in md and "| `seta` | 1 | 1 | 0 | 0 |" in md
    assert "| `toy:" in md and "| 1 | 1.000 |" in md  # one item, one document, full coverage
    recs2 = json.loads(json.dumps(recs))
    recs2[0]["set"] = "setb"
    recs2[0]["set_sha256"] = "1" * 64
    with pytest.raises(rep.ReportError, match="set_sha256"):
        rep.build_report(recs + recs2, pending={}, expect_sha=recs[0]["set_sha256"])


def test_report_title_and_output_path_for_another_stage(tmp_path, toy_set):
    go(tmp_path, toy_set, [("a/0", CLEAN[0])], "seta")
    recs = rep.load_records(tmp_path / "out")
    sft = rep.build_report(recs, pending={}, expect_sha=recs[0]["set_sha256"])
    assert sft.startswith("# SFT decontamination report")
    assert "--out teams/10-post-training/sft/decontam_report.md --sets <set-id> ...\n" in sft  # default unchanged
    rl = rep.build_report(recs, pending={}, expect_sha=recs[0]["set_sha256"], title="RL decontamination report",
                          out_rel="teams/10-post-training/rl/decontam_report.md")
    assert rl.startswith("# RL decontamination report")
    assert '--out teams/10-post-training/rl/decontam_report.md --sets <set-id> ... --title "RL decontamination report"' in rl


def test_report_refuses_different_tools(tmp_path, toy_set):
    go(tmp_path, toy_set, [("a/0", CLEAN[0])], "seta")
    recs = rep.load_records(tmp_path / "out")
    other = json.loads(json.dumps(recs[0]))
    other["set"] = "setb"
    other["tools"]["files"]["fpset.py"] = "0" * 64
    with pytest.raises(rep.ReportError, match="Team 9 tool files"):
        rep.build_report(recs + [other], pending={}, expect_sha=recs[0]["set_sha256"])


def test_report_refuses_a_failed_record(tmp_path, toy_set):
    go(tmp_path, toy_set, [("a/0", CLEAN[0]), ("a/0", CLEAN[1])], "dup")
    recs = rep.load_records(tmp_path / "out")
    with pytest.raises(rep.ReportError, match="failed"):
        rep.build_report(recs, pending={}, expect_sha=recs[0]["set_sha256"])


def test_report_refuses_a_record_without_the_second_pass(tmp_path, toy_set):
    src = write_rows(tmp_path / "n.jsonl", [("n/0", CLEAN[0])])
    run.run_set("n", [src], tmp_path / "out", TOOLS, fingerprints=str(toy_set), expect_sha=None, recheck=False)
    with pytest.raises(rep.ReportError, match="second pass"):
        rep.build_report(rep.load_records(tmp_path / "out"), pending={}, expect_sha=None)


def test_report_sets_filter_skips_old_records(tmp_path, toy_set):
    go(tmp_path, toy_set, [("a/0", CLEAN[0])], "seta")
    go(tmp_path, toy_set, [("b/0", CLEAN[1])], "setb")
    assert [r["set"] for r in rep.load_records(tmp_path / "out", ["setb"])] == ["setb"]
    with pytest.raises(rep.ReportError, match="no record for"):
        rep.load_records(tmp_path / "out", ["setc"])


def _stopped_run(tmp_path, toy_set, rows):
    """A finished run whose record is then deleted, as if the process had been stopped before writing it."""
    src = write_rows(tmp_path / "rs.jsonl", rows)
    full = run.run_set("rs", [src], tmp_path / "out", TOOLS, fingerprints=str(toy_set), expect_sha=None)
    (tmp_path / "out" / "rs.record.json").unlink()
    return src, full


def test_reuse_clean_gives_the_same_record_as_a_full_run(tmp_path, toy_set):
    rows = [(f"s/{i}", t) for i, t in enumerate(CLEAN * 3)] + [("s/90", "Solve. " + COPY), ("s/91", "x " + COPY)]
    src, full = _stopped_run(tmp_path, toy_set, rows)
    rec = run.run_set_reuse("rs", src, tmp_path / "out", TOOLS, fingerprints=str(toy_set), expect_sha=None, workers=3)
    assert rec["ok"] and all(rec["checks"].values()) and rec["reused_clean"]
    for k in ("rows_in", "rows_flagged", "rows_canary", "rows_removed", "rows_kept", "by_benchmark", "set_sha256"):
        assert rec[k] == full[k]
    assert rec["flagged"] == full["flagged"] and rec["clean"] == full["clean"]
    assert rec["recheck_on_clean"]["shards"] == 3 and rec["recheck_on_clean"]["flagged"] == 0
    assert not (tmp_path / "out" / ".work-rs").exists()


def test_reuse_clean_rejects_a_clean_file_that_is_not_from_the_input(tmp_path, toy_set):
    src, _ = _stopped_run(tmp_path, toy_set, [("s/0", CLEAN[0]), ("s/1", COPY)])
    clean = tmp_path / "out" / "rs.clean.jsonl"
    clean.write_bytes(clean.read_bytes() + (json.dumps({"id": "z", "text": CLEAN[1]}) + "\n").encode())
    with pytest.raises(run.RunError, match="subsequence"):
        run.run_set_reuse("rs", src, tmp_path / "out", TOOLS, fingerprints=str(toy_set), expect_sha=None, workers=2)


def test_reuse_clean_fails_when_a_kept_row_is_flagged(tmp_path, toy_set):
    src = write_rows(tmp_path / "rs.jsonl", [("s/0", CLEAN[0]), ("s/1", "Solve. " + COPY)])
    out = tmp_path / "out"
    out.mkdir()
    shutil_copy = (tmp_path / "rs.jsonl").read_bytes()
    (out / "rs.clean.jsonl").write_bytes(shutil_copy)  # a "clean" file that still holds the flagged row
    rec = run.run_set_reuse("rs", src, out, TOOLS, fingerprints=str(toy_set), expect_sha=None, workers=2)
    assert not rec["ok"] and rec["checks"]["clean_file_flags_0"] is False


def test_reuse_clean_when_the_run_removed_a_canary_row(tmp_path, toy_set):
    src, full = _stopped_run(tmp_path, toy_set, [("s/0", CLEAN[0]), ("s/1", "notes " + CANARY + " end"), ("s/2", CLEAN[1])])
    rec = run.run_set_reuse("rs", src, tmp_path / "out", TOOLS, fingerprints=str(toy_set), expect_sha=None, workers=2)
    assert rec["rows_canary"] == 1 and rec["rows_kept"] == 2 and rec["checks"]["every_removed_row_is_hit"]
    assert CANARY not in json.dumps(rec)


def test_reuse_clean_with_live_thread_does_not_fork(tmp_path, toy_set):
    import threading
    import warnings

    rows = [(f"s/{i}", t) for i, t in enumerate(CLEAN * 2)] + [("s/90", "Solve. " + COPY)]
    src, _ = _stopped_run(tmp_path, toy_set, rows)
    stop = threading.Event()
    t = threading.Thread(target=stop.wait, daemon=True)
    t.start()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            rec = run.run_set_reuse("rs", src, tmp_path / "out", TOOLS, fingerprints=str(toy_set), expect_sha=None, workers=2)
    finally:
        stop.set()
        t.join(timeout=5)
    fork_warnings = [w for w in caught if "fork()" in str(w.message)]
    assert not fork_warnings
    assert rec["ok"] and rec["reused_clean"] and rec["rows_kept"] == 6


def test_reuse_clean_when_all_rows_were_removed(tmp_path, toy_set):
    src, full = _stopped_run(tmp_path, toy_set, [("s/0", "Solve. " + COPY), ("s/1", "x " + COPY)])
    rec = run.run_set_reuse("rs", src, tmp_path / "out", TOOLS, fingerprints=str(toy_set), expect_sha=None, workers=2)
    assert rec["ok"] and rec["rows_kept"] == 0 and rec["rows_removed"] == 2
    assert rec["recheck_on_clean"]["shards"] == 0 and rec["recheck_on_clean"]["docs"] == 0
    assert rec["clean"] == full["clean"]


def test_reuse_clean_when_no_rows_were_removed(tmp_path, toy_set):
    src, full = _stopped_run(tmp_path, toy_set, [(f"s/{i}", t) for i, t in enumerate(CLEAN)])
    rec = run.run_set_reuse("rs", src, tmp_path / "out", TOOLS, fingerprints=str(toy_set), expect_sha=None, workers=0)
    assert rec["ok"] and rec["rows_removed"] == 0 and rec["rows_kept"] == len(CLEAN)
    assert rec["recheck_on_clean"]["shards"] == 1 and rec["clean"] == full["clean"]


def test_report_marks_full_and_sampled_sets(tmp_path, toy_set):
    go(tmp_path, toy_set, [("s/0", CLEAN[0])], name="aaa")
    go(tmp_path, toy_set, [("s/0", CLEAN[1])], name="bbb")
    recs = rep.load_records(tmp_path / "out")
    md = rep.build_report(recs, {}, expect_sha=None, full={"aaa"})
    assert "| `aaa` | full set |" in md and "| `bbb` | sample |" in md and "not cleared as a whole" in md
    assert "Run on" not in rep.build_report(recs, {}, expect_sha=None)


def test_drop_clean_deletes_the_file_but_keeps_its_hash(tmp_path, toy_set):
    src = write_rows(tmp_path / "d.jsonl", [("s/0", CLEAN[0]), ("s/1", "x " + COPY)])
    rec = run.run_set("d", [src], tmp_path / "out", TOOLS, fingerprints=str(toy_set), expect_sha=None, drop_clean=True)
    assert rec["ok"] and rec["clean_files_deleted"] and rec["clean"][0]["sha256"]
    assert not (tmp_path / "out" / "d.clean.jsonl").exists()
    assert rec["recheck_on_clean"]["flagged"] == 0  # the second pass ran before the file was deleted


def test_merged_parts_equal_one_run(tmp_path, toy_set):
    rows = [(f"s/{i}", t) for i, t in enumerate(CLEAN * 2)] + [("s/90", "Solve. " + COPY), ("s/91", "x " + COPY)]
    whole = write_rows(tmp_path / "w.jsonl", rows)
    full = run.run_set("w", [whole], tmp_path / "out", TOOLS, fingerprints=str(toy_set), expect_sha=None)
    parts = []
    for n, chunk in enumerate((rows[:3], rows[3:7], rows[7:])):
        f = write_rows(tmp_path / f"p{n}.jsonl", chunk)
        parts.append(run.run_set(f"w.p{n}", [f], tmp_path / "parts", TOOLS, fingerprints=str(toy_set), expect_sha=None))
    merged = run.merge_records("w", parts, {"parts_cover_source": True}, tmp_path / "merged")
    for k in ("rows_in", "rows_flagged", "rows_canary", "rows_removed", "rows_kept", "by_benchmark", "flagged"):
        assert merged[k] == full[k]
    assert merged["ok"] and merged["parts"] == 3 and merged["checks"]["parts_cover_source"]
    assert merged["recheck_on_clean"]["docs"] == full["recheck_on_clean"]["docs"]
    assert (tmp_path / "merged" / "w.record.json").is_file()
    assert rep.build_report([merged], {}, expect_sha=None)  # the report accepts a merged record


def test_merge_refuses_parts_from_different_tools_or_with_a_failure(tmp_path, toy_set):
    a = write_rows(tmp_path / "a.jsonl", [("a/0", CLEAN[0])])
    b = write_rows(tmp_path / "b.jsonl", [("b/0", "notes " + CANARY + " end")])
    ra = run.run_set("a", [a], tmp_path / "o", TOOLS, fingerprints=str(toy_set), expect_sha=None)
    rb = run.run_set("b", [b], tmp_path / "o", TOOLS, fingerprints=str(toy_set), expect_sha=None)
    assert not run.merge_records("ab", [ra, rb])["ok"]  # a canary in one part makes the whole set fail
    rc = dict(ra, tools={"files": {}, "git_commit": "other"})
    with pytest.raises(run.RunError, match="different tools"):
        run.merge_records("ac", [ra, rc])


def test_pipeline_starts_only_files_the_downloader_marked_complete(tmp_path, monkeypatch):
    import decontam_pipeline as dp

    monkeypatch.setenv("G10_LOCAL_ROOT", str(tmp_path))
    f = tmp_path / "org" / "repo" / "data" / "a.jsonl"
    f.parent.mkdir(parents=True)
    f.write_text("{}\n")
    unit = {"dataset": "org/repo", "file": "data/a.jsonl"}
    assert not dp.local_ready(unit)  # still downloading: no marker
    Path(str(f) + ".ok").write_text("")
    assert dp.local_ready(unit)
    dp.delete_local_source(unit)
    assert not f.exists() and not Path(str(f) + ".ok").exists()


# --- fingerprint versions -------------------------------------------------------------------------

@pytest.mark.parametrize("version", ["v2", "v3"])
def test_pinned_hash_is_the_set_next_to_the_tools(version):
    folder = TOOLS.parent / "fingerprints" / version
    if not (folder / "MANIFEST.json").is_file():
        pytest.skip(f"no fingerprints {version} next to the tools (v3 needs a lab main checkout at or after b9419514)")
    manifest = json.loads((folder / "MANIFEST.json").read_text(encoding="utf-8"))
    sums = hashlib.sha256((folder / "SHA256SUMS").read_bytes()).hexdigest()
    assert manifest["version"] == version
    assert run.PINNED_SETS[version] == manifest["set_sha256"] == sums


def test_v2_pin_is_unchanged():
    assert run.PINNED_SETS["v2"] == run.PINNED_SET_SHA256
    assert run.PINNED_SET_SHA256.startswith("2826a3b8") and run.PINNED_SETS["v3"].startswith("db85c9a0")


def lab_with_toy_v3(tmp_path, toy_set):
    """A copy of the tools with the toy set as `fingerprints/v3` next to them, and one input file."""
    tools = tmp_path / "lab" / "decontam"
    shutil.copytree(TOOLS, tools, ignore=shutil.ignore_patterns("tests", "__pycache__"))
    shutil.copytree(toy_set, tmp_path / "lab" / "fingerprints" / "v3")
    src = write_rows(tmp_path / "s.jsonl", [("s/0", CLEAN[0]), ("s/1", "Solve this. " + COPY)])
    return ["--set", "s", "--input", str(src), "--out-dir", str(tmp_path / "out"), "--tools", str(tools),
            "--fingerprint-version", "v3"]


def toy_sha(toy_set):
    return json.loads((toy_set / "MANIFEST.json").read_text(encoding="utf-8"))["set_sha256"]


@pytest.mark.parametrize("extra", [[], ["--reuse-clean", "--workers", "2"]], ids=["run", "reuse-clean"])
def test_v3_option_checks_the_set_next_to_the_tools(tmp_path, toy_set, monkeypatch, extra):
    argv = lab_with_toy_v3(tmp_path, toy_set)
    monkeypatch.setitem(run.PINNED_SETS, "v3", toy_sha(toy_set))
    assert run.main(argv) == 0
    if extra:  # finish the same run again from its clean file
        (tmp_path / "out" / "s.record.json").unlink()
        assert run.main(argv + extra) == 0
    rec = json.loads((tmp_path / "out" / "s.record.json").read_text(encoding="utf-8"))
    assert rec["set_sha256"] == toy_sha(toy_set) and list(rec["flagged"]) == ["s/1"] and rec["rows_kept"] == 1


def test_v3_option_refuses_any_other_set(tmp_path, toy_set, capsys):
    argv = lab_with_toy_v3(tmp_path, toy_set)  # the pin is the real v3, the folder holds the toy set
    assert run.main(argv) == 2
    assert "not the expected db85c9a0" in capsys.readouterr().err
    assert not (tmp_path / "out" / "s.record.json").exists()


@pytest.mark.parametrize("sha", ["", "0" * 64, run.PINNED_SET_SHA256], ids=["empty", "other", "v2"])
def test_v3_option_refuses_another_expected_hash(tmp_path, toy_set, capsys, sha):
    argv = lab_with_toy_v3(tmp_path, toy_set)
    assert run.main(argv + ["--expect-sha", sha]) == 2
    assert "not the pinned set_sha256 of fingerprints v3" in capsys.readouterr().err


def test_v3_option_accepts_its_own_hash(tmp_path, toy_set, monkeypatch):
    argv = lab_with_toy_v3(tmp_path, toy_set)
    monkeypatch.setitem(run.PINNED_SETS, "v3", toy_sha(toy_set))
    assert run.main(argv + ["--expect-sha", toy_sha(toy_set)]) == 0


def test_v3_option_does_not_take_a_test_folder(tmp_path, toy_set, capsys):
    argv = lab_with_toy_v3(tmp_path, toy_set)
    with pytest.raises(SystemExit) as stop:
        run.main(argv + ["--fingerprints", str(toy_set)])
    assert stop.value.code == 2 and "for tests only" in capsys.readouterr().err


def test_v3_option_needs_the_set_next_to_the_tools(tmp_path, toy_set, capsys):
    argv = lab_with_toy_v3(tmp_path, toy_set)
    shutil.rmtree(tmp_path / "lab" / "fingerprints")
    assert run.main(argv) == 2
    assert "holds no fingerprint set" in capsys.readouterr().err


@pytest.mark.parametrize("extra, folder, sha", [([], None, run.PINNED_SET_SHA256),
                                                (["--expect-sha", ""], None, ""),
                                                (["--fingerprint-version", "v2"], "v2", run.PINNED_SET_SHA256)],
                         ids=["default", "empty-hash", "v2-by-name"])
def test_what_the_options_ask_for(tmp_path, monkeypatch, extra, folder, sha):
    (tmp_path / "decontam").mkdir()
    (tmp_path / "fingerprints" / "v2").mkdir(parents=True)
    (tmp_path / "fingerprints" / "v2" / "MANIFEST.json").write_text("{}", encoding="utf-8")
    seen = {}

    def fake(*args):
        seen.update(fingerprints=args[6], expect_sha=args[7])
        raise run.RunError("stop here")

    monkeypatch.setattr(run, "run_set", fake)
    assert run.main(["--set", "s", "--input", "s.jsonl", "--out-dir", str(tmp_path / "out"),
                     "--tools", str(tmp_path / "decontam"), *extra]) == 2
    want = (tmp_path / "fingerprints" / folder).resolve() if folder else None
    assert seen == {"fingerprints": want, "expect_sha": sha}


def report_main(tmp_path, *extra):
    out = tmp_path / "report.md"
    out.unlink(missing_ok=True)
    return rep.main(["--records", str(tmp_path / "out"), "--out", str(out), *extra]), out


def test_report_v3_option_takes_only_the_v3_set(tmp_path, toy_set, monkeypatch, capsys):
    rec = go(tmp_path, toy_set, [("s/0", CLEAN[0])])
    for extra in ([], ["--fingerprint-version", "v3"]):  # neither the default nor v3 is the toy set
        rc, out = report_main(tmp_path, *extra)
        assert rc == 1 and not out.exists() and "is not the expected" in capsys.readouterr().err
    monkeypatch.setitem(run.PINNED_SETS, "v3", rec["set_sha256"])
    rc, out = report_main(tmp_path, "--fingerprint-version", "v3")
    assert rc == 0 and rec["set_sha256"] in out.read_text(encoding="utf-8")
    rc, out = report_main(tmp_path, "--fingerprint-version", "v3", "--expect-sha", rec["set_sha256"])
    assert rc == 0
    rc, out = report_main(tmp_path, "--fingerprint-version", "v3", "--expect-sha", "")
    assert rc == 1 and not out.exists() and "not the pinned set_sha256" in capsys.readouterr().err


def test_report_of_a_v3_run_names_the_option_and_its_benchmarks(tmp_path, toy_set):
    rec = go(tmp_path, toy_set, [("s/0", CLEAN[0])])
    rec["fingerprints"], rec["set_sha256"] = "v3", run.PINNED_SETS["v3"]
    # benchmark ids of the v3 MANIFEST that Team 9's harnesses run (HellaSwag is left out of v3 on purpose)
    rec["benchmarks"] = ["arc_challenge", "arc_easy", "bbh", "belebele", "humaneval", "humanevalplus", "mbpp",
                         "mbppplus", "mmlu_pro", "musr", "truthfulqa"]
    md = rep.build_report([rec], {}, expect_sha=None)
    assert md.count("--fingerprint-version v3") == 2
    assert "It has no entry for HellaSwag, which" in md and "does not contain them" not in md
    rec["fingerprints"], rec["set_sha256"], rec["benchmarks"] = "v2", run.PINNED_SET_SHA256, ["gsm8k"]
    md = rep.build_report([rec], {}, expect_sha=None)
    assert "--fingerprint-version" not in md and "HumanEval+" in md and "does not contain them" in md


@pytest.mark.parametrize("ver", ["v31", "v32"])
def test_v31_and_v32_pins_match_repo_sha256sums_and_report_flag(tmp_path, toy_set, ver):
    sums = Path(__file__).resolve().parents[2] / "09-evaluation" / "fingerprints" / ver / "SHA256SUMS"
    assert run.PINNED_SETS[ver] == run.sha256_file(sums)
    rec = go(tmp_path, toy_set, [("s/0", CLEAN[0])])
    rec["fingerprints"], rec["set_sha256"] = ver, run.PINNED_SETS[ver]
    md = rep.build_report([rec], {}, expect_sha=None)
    assert md.count(f"--fingerprint-version {ver}") == 2


# --- coverage gate (TSAI ruling on TSAI-6, #1148, 3 Dec) ---------------------------------------------------------

def go_gate(tmp_path, toy_set, rows, name="toyset"):
    src = write_rows(tmp_path / f"{name}.jsonl", rows)
    return run.run_set(name, [src], tmp_path / "out", TOOLS, fingerprints=str(toy_set), expect_sha=None,
                       gate="coverage")


def test_coverage_gate_threshold_is_fixed_and_not_an_option():
    assert run.COVERAGE_GATE == 0.10 and run.GATES == ("min-hits", "coverage")
    removed, below = run.gate_split({"a": {"max_coverage": 0.10, "benchmarks": ["b"], "n_items": 1},
                                     "b": {"max_coverage": 0.0999, "benchmarks": ["b"], "n_items": 1},
                                     "c": {"max_coverage": None, "benchmarks": ["b"], "n_items": 1},
                                     "d": {"max_coverage": 0.01, "benchmarks": ["b"], "n_items": 1}}, {"d"})
    assert removed == {"a", "c"} and [x["doc_id"] for x in below] == ["b"]  # None fails closed; canary never "below"


def test_coverage_gate_removes_a_full_copy(tmp_path, toy_set):
    rows = [(f"s/{i}", t) for i, t in enumerate(CLEAN)] + [("s/9", "Solve this. " + COPY + " Show work.")]
    rec = go_gate(tmp_path, toy_set, rows)
    assert rec["ok"] and rec["gate"] == "coverage" and rec["gate_threshold"] == 0.10
    assert (rec["rows_flagged"], rec["rows_gate_flagged"], rec["rows_below_gate"], rec["rows_removed"]) == (1, 1, 0, 1)
    assert rec["checks"]["clean_file_flags_only_below_gate"] and "clean_file_flags_0" not in rec["checks"]
    assert rec["below_gate_file"]["rows"] == 0


def test_coverage_gate_keeps_and_logs_a_low_coverage_document(tmp_path, toy_set, monkeypatch):
    real = run.parse_check

    def low(stdout, stderr):  # the toy item is short, so every real hit is high coverage: force one below the gate
        c = real(stdout, stderr)
        for v in c["flagged"].values():
            v["max_coverage"] = 0.05
        return c
    monkeypatch.setattr(run, "parse_check", low)
    rows = [("s/0", CLEAN[0]), ("s/9", "Solve this. " + COPY + " Show work.")]
    rec = go_gate(tmp_path, toy_set, rows)
    assert rec["ok"] and (rec["rows_flagged"], rec["rows_gate_flagged"], rec["rows_removed"]) == (1, 0, 0)
    assert rec["rows_kept"] == 2 and rec["rows_below_gate"] == 1
    below = [json.loads(x) for x in (tmp_path / "out" / "toyset.below_gate.jsonl").read_text().splitlines()]
    assert below == [{"doc_id": "s/9", "max_coverage": 0.05, "benchmarks": ["toy"], "n_items": 1}]
    assert COPY[:40] not in (tmp_path / "out" / "toyset.below_gate.jsonl").read_text()
    assert rec["checks"]["clean_file_flags_only_below_gate"]


def test_coverage_gate_still_removes_every_canary_hit(tmp_path, toy_set):
    rec = go_gate(tmp_path, toy_set, [("s/0", CLEAN[0]), ("s/1", "notes " + CANARY + " end")])
    assert rec["rows_canary"] == 1 and rec["rows_kept"] == 1 and rec["rows_below_gate"] == 0
    assert not rec["ok"]  # a canary is a leak, as without the gate


def test_cli_v32_needs_the_coverage_gate_and_refuses_reuse_with_it(tmp_path):
    good = write_rows(tmp_path / "good.jsonl", [("g/0", CLEAN[0])])
    base = ["--set", "g", "--input", str(good), "--out-dir", str(tmp_path / "out"), "--tools", str(TOOLS)]
    with pytest.raises(SystemExit):
        run.main([*base, "--fingerprint-version", "v32"])
    with pytest.raises(SystemExit):
        run.main([*base, "--gate", "coverage", "--reuse-clean"])


def test_below_gate_sample_is_fixed_and_checks_the_files(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("bgs", Path(run.__file__).parent / "below_gate_sample.py")
    bgs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bgs)
    rec_dir = tmp_path / "recs"
    rec_dir.mkdir()
    for s in ("seta", "setb"):
        rows = [{"doc_id": f"{s}/{i}", "max_coverage": 0.01, "benchmarks": ["toy"], "n_items": 1} for i in range(80)]
        bf = rec_dir / f"{s}.below_gate.jsonl"
        bf.write_text("".join(json.dumps(r) + "\n" for r in rows))
        rec = {"set": s, "gate": "coverage", "flagged": {r["doc_id"]: {"hits": [{"offset": 3}]} for r in rows},
               "below_gate_file": {"name": bf.name, "sha256": hashlib.sha256(bf.read_bytes()).hexdigest()}}
        (rec_dir / f"{s}.record.json").write_text(json.dumps(rec))
    a = bgs.draw(bgs.below_gate_rows(rec_dir))
    b = bgs.draw(bgs.below_gate_rows(rec_dir))
    assert len(a) == 100 and a == b and {r["set"] for r in a} == {"seta", "setb"}
    (rec_dir / "seta.below_gate.jsonl").write_text("changed\n")
    with pytest.raises(SystemExit):
        bgs.below_gate_rows(rec_dir)


def test_report_accepts_coverage_gate_records_and_refuses_mixed_gates(tmp_path, toy_set):
    go_gate(tmp_path, toy_set, [("a/0", CLEAN[0]), ("a/1", COPY)], "seta")
    recs = rep.load_records(tmp_path / "out")
    md = rep.build_report(recs, [], expect_sha=None)
    assert "**Gate:** coverage" in md and "Removed by the gate:** 1" in md and "Below the gate" in md
    go(tmp_path, toy_set, [("b/0", CLEAN[1])], "setb")
    with pytest.raises(rep.ReportError, match="different gates"):
        rep.build_report(rep.load_records(tmp_path / "out"), [], expect_sha=None)


# --- below-gate documents kept for the guard reading (the pipeline deletes each part's input) --------------------

def test_keep_below_docs_copies_the_rows_before_the_input_goes(tmp_path, toy_set, monkeypatch):
    real = run.parse_check

    def low(stdout, stderr):
        c = real(stdout, stderr)
        for v in c["flagged"].values():
            v["max_coverage"] = 0.05
        return c
    monkeypatch.setattr(run, "parse_check", low)
    rows = [("s/0", CLEAN[0]), ("s/9", "Solve this. " + COPY + " Show work.")]
    src = write_rows(tmp_path / "toyset.jsonl", rows)
    rec = run.run_set("toyset", [src], tmp_path / "out", TOOLS, fingerprints=str(toy_set), expect_sha=None,
                      gate="coverage", keep_below_docs=True)
    docs = tmp_path / "out" / "toyset.below_gate_docs.jsonl"
    got = [json.loads(x) for x in docs.read_text().splitlines()]
    assert [g["id"] for g in got] == ["s/9"] and COPY in got[0]["text"]
    assert rec["checks"]["below_gate_docs_complete"] and rec["below_gate_docs_file"]["rows"] == 1
    assert rec["below_gate_docs_file"]["sha256"] == run.sha256_file(docs)
    assert COPY[:40] not in (tmp_path / "out" / "toyset.below_gate.jsonl").read_text()  # the committable file stays text-free


def test_keep_below_docs_needs_the_coverage_gate(tmp_path, toy_set):
    src = write_rows(tmp_path / "toyset.jsonl", [("s/0", CLEAN[0])])
    with pytest.raises(run.RunError):
        run.run_set("toyset", [src], tmp_path / "out", TOOLS, fingerprints=str(toy_set), expect_sha=None,
                    keep_below_docs=True)


def test_merged_coverage_parts_carry_the_gate_and_the_pipeline_joins_the_below_gate_files(tmp_path, toy_set, monkeypatch):
    import decontam_pipeline as dp
    real = run.parse_check

    def low(stdout, stderr):
        c = real(stdout, stderr)
        for v in c["flagged"].values():
            v["max_coverage"] = 0.05
        return c
    monkeypatch.setattr(run, "parse_check", low)
    parts, tasks = [], []
    for i in range(2):
        src = write_rows(tmp_path / f"p{i}.jsonl", [(f"s/{i}0", CLEAN[0]), (f"s/{i}9", "Solve this. " + COPY + " Show work.")])
        out = tmp_path / "shards"
        out.mkdir(exist_ok=True)
        parts.append(run.run_set(f"toy.p{i}", [src], out, TOOLS, fingerprints=str(toy_set), expect_sha=None,
                                 gate="coverage", keep_below_docs=True, drop_clean=True))
        tasks.append({"id": f"toy.p{i}"})
    merged = run.merge_records("toy", parts)
    assert merged["gate"] == "coverage" and merged["gate_threshold"] == 0.10 and merged["rows_below_gate"] == 2
    pl = dp.Pipeline.__new__(dp.Pipeline)
    pl.records = tmp_path / "records"
    pl.records.mkdir()
    pl.record_path = lambda t: tmp_path / "shards" / f"{t['id']}.record.json"
    pl.merge_below_gate("toy", tasks, parts, merged)
    ids = [json.loads(x)["doc_id"] for x in (pl.records / "toy.below_gate.jsonl").read_text().splitlines()]
    docs = [json.loads(x)["id"] for x in (pl.records / "toy.below_gate_docs.jsonl").read_text().splitlines()]
    assert ids == docs == ["s/09", "s/19"] and merged["below_gate_file"]["rows"] == merged["below_gate_docs_file"]["rows"] == 2
    (tmp_path / "shards" / "toy.p0.below_gate_docs.jsonl").write_text("tampered\n")  # a part file that changed is refused
    with pytest.raises(run.RunError):
        pl.merge_below_gate("toy", tasks, parts, merged)


def test_hub_file_listing_reads_the_pinned_commit_not_main(monkeypatch):
    import io
    import decontam_pipeline as dp
    seen = []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_open(url, timeout=0):
        seen.append(url)
        return Resp(b'[{"path": "data/a.jsonl", "size": 5}]')
    monkeypatch.setattr(dp.urllib.request, "urlopen", fake_open)
    monkeypatch.setitem(dp.convert.REVISIONS, "org/repo", "a" * 40)
    assert dp.hub_sizes("org/repo") == {"data/a.jsonl": 5}
    assert "/tree/" + "a" * 40 + "?recursive=1" in seen[0] and "/tree/main" not in seen[0]
    with pytest.raises(dp.convert.UnpinnedSourceError):   # PT-009: an unlisted id is an error, it does not read main
        dp.hub_sizes("org/other")
    assert len(seen) == 1


def test_aya_collection_plans_one_unit_per_subset_file(monkeypatch):
    import decontam_pipeline as dp
    monkeypatch.setattr(dp, "hub_sizes", lambda dataset: {n: 100 + i for i, n in enumerate(dp.convert.AYA_COLLECTION_SUBSETS)})
    units, n = dp.plan_units("sft-indic-aya-collection")
    assert n == 8 and [u["file"] for u in units] == list(dp.convert.AYA_COLLECTION_SUBSETS)
    assert [u["base"] for u in units] == [i * dp.STRIDE for i in range(8)] and units[3]["bytes"] == 103
    with pytest.raises(SystemExit, match="only sets read from Hub files"):
        dp.plan_units("sft-oasst2")


def test_hub_sizes_listing_file_replaces_the_hub_call(tmp_path, monkeypatch):
    import decontam_pipeline as dp
    f = tmp_path / "sizes.json"
    f.write_text(json.dumps({"org/ds": {"data/a.parquet": 5}}), encoding="utf-8")
    monkeypatch.setenv("G10_HUB_SIZES_JSON", str(f))
    monkeypatch.setattr(dp.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("no Hub")))
    assert dp.hub_sizes("org/ds") == {"data/a.parquet": 5}
    monkeypatch.setitem(dp.convert.REVISIONS, "other/ds", "1" * 40)   # PT-009: pinned explicitly
    monkeypatch.setattr(dp.time, "sleep", lambda s: None)
    with pytest.raises(OSError):
        dp.hub_sizes("other/ds")


def test_parts_with_different_gates_or_thresholds_are_not_merged(tmp_path, toy_set):
    def part(name, ident, **kw):
        src = write_rows(tmp_path / f"{name}.jsonl", [(f"s/{ident}0", CLEAN[0]), (f"s/{ident}9", "Solve this. " + COPY + " Show work.")])
        return run.run_set(f"toy.{name}", [src], tmp_path / name, TOOLS, fingerprints=str(toy_set), expect_sha=None, **kw)
    a, b = part("a", 1, gate="coverage"), part("b", 2, gate="coverage")
    with pytest.raises(run.RunError, match="different gate thresholds"):
        run.merge_records("toy", [a, dict(b, gate_threshold=0.2)])
    with pytest.raises(run.RunError, match="different gates"):
        run.merge_records("toy", [a, part("c", 3)])
