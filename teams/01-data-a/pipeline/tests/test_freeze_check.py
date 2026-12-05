"""Tests for pipeline/freeze_check.py (D3, freeze before tokenizing): a made-up repository with a tiny tokenizer, where
every pin agrees, then one change at a time that the check must catch. No real data and no network."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import freeze_check as fc  # noqa: E402

pytest.importorskip("tokenizers")

EOS = "<|endoftext|>"
SRC = "teams/10-post-training/licences/licence_table.md@ecb9a27d (Stage 0)"
PACK = {"pack_id": "code-go", "language": "go", "script": "Latn", "domain": "code", "lane": "code",
        "license": "mit", "license_source": SRC, "licence_usable": True}


def tokenizer(path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    tok = Tokenizer(WordLevel({"a": 0, "b": 1, EOS: 2, "<unk>": 3}, unk_token="<unk>"))
    tok.add_special_tokens([EOS])
    tok.save(str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repo(tmp_path, **change):
    """A repository root where every pin agrees; change={...} edits one value."""
    root = tmp_path / "repo"
    tmp_path.mkdir(parents=True, exist_ok=True)
    tok = tmp_path / "tokenizer.json"
    sha = tokenizer(tok)
    v = {"writer_sha": sha, "prepare_sha": sha, "g3_sha": sha, "ke2_sha": sha, "table_sha": sha, "vocab": 4,
         "eos_id": 2, "split": '{"train": "train", "heldout": "validation"}', "slots": [{"id": 2, "token": EOS}],
         "pack": dict(PACK), "table_row": {k: PACK[k] for k in ("language", "script", "domain", "lane", "license", "license_source")}}
    v.update(change)
    files = {
        fc.PATHS["shard_writer"]: f'SHARD_SPLIT = {v["split"]}\n',  # the writer holds no tokenizer value: those are in the run config
        fc.PATHS["prepare_run"]: f'TOKENIZER_SHA256 = "{v["prepare_sha"]}"\n',
        fc.PATHS["g3_sums"]: f"{v['g3_sha']}  release/tokenizer.json\n",
        fc.PATHS["g3_slots"]: json.dumps({"tokenizer_sha256": sha, "vocab_size": 4, "special_count": len(v["slots"]),
                                          "roles": {"eos": 2}, "tokens": v["slots"]}),
        fc.PATHS["g3_generation"]: json.dumps({"eos_token_id": [2]}),
        fc.PATHS["ke2_config"]: f'FROZEN_TOKENIZER_SHA256 = "{v["ke2_sha"]}"\n',
        fc.PATHS["ke2_tables"]: json.dumps({"tokenizer": {"sha256": sha, "vocab_size": 4, "special_ids": 1},
                                            "tables": {"raw_table_P32.npz": {"sha256": "t" * 64, "tokenizer_sha256": v["table_sha"]}}}),
        fc.PATHS["approved"]: json.dumps({"packs": [v["pack"]], "split_policy": {
            "heldout_output_split": "validation", "validation_fraction": 1.0, "validation_seed": 20261101}}),
        fc.PATHS["repo_pack_table"]: json.dumps({"packs": {"code-go": v["table_row"]}}),
    }
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    (root / "out").mkdir()
    write_run(root, tok, tokenizer_sha256=v["writer_sha"], vocab_size=v["vocab"], eos_id=v["eos_id"])
    return root, tok


RUN = {"dataset_version": "sample", "split": "all", "validation_fraction": 1.0, "validation_seed": 20261101}


def write_run(root, tok, **change):
    """The job's run.json: its shard stage names the tokenizer (absolute), the pack table (repo-relative) and the values the shard
    scripts are given: the tokenizer's sha256, vocabulary size and EOS id (the test tokenizer's: 4 ids, EOS 2)."""
    shards = {"tokenizer": str(tok), "pack_table": fc.PATHS["repo_pack_table"], "tokenizer_sha256": hashlib.sha256(tok.read_bytes()).hexdigest(),
              "vocab_size": 4, "eos_id": 2, **RUN}
    for k, v in change.items():
        if v is None:
            shards.pop(k, None)
        else:
            shards[k] = v
    (root / "out" / "run.json").write_text(json.dumps({"stages": {"shards": shards}}))


def run(root, tok, *extra):
    out = root / "out" / "freeze.json"
    code = fc.main(["--run-config", str(root / "out" / "run.json"), "--root", str(root),
                    "--approved", str(root / fc.PATHS["approved"]), "--out", str(out), *extra])
    return code, json.loads(out.read_text(encoding="utf-8"))


def failed(report):
    return {k for k, v in report["items"].items() if not v["passed"]}


def test_everything_agrees(tmp_path):
    code, r = run(*repo(tmp_path))
    assert code == 0 and r["passed"] and not failed(r)
    assert r["items"]["2_dictionary"]["frozen"]["units"] == 4
    assert r["items"]["2_dictionary"]["frozen"]["eos_token_id"] == 2
    assert r["items"]["5_mix"]["frozen"]["weights"].startswith("not frozen")


def test_same_inputs_same_freeze_sha(tmp_path):
    root, tok = repo(tmp_path)
    assert run(root, tok)[1]["freeze_sha256"] == run(root, tok)[1]["freeze_sha256"]


@pytest.mark.parametrize("change, item", [
    ({"writer_sha": "0" * 64}, "1_tokenizer_hash"),           # the run config's shard stage pinned to another tokenizer
    ({"ke2_sha": "0" * 64}, "1_tokenizer_hash"),              # KE2 built for another tokenizer
    ({"table_sha": "0" * 64}, "1_tokenizer_hash"),            # a KE2 byte table from another tokenizer
    ({"vocab": 5}, "2_dictionary"),                           # the run config expects another vocabulary size
    ({"eos_id": 1}, "2_dictionary"),                          # the run config gives another EOS id
    ({"slots": [{"id": 2, "token": EOS}, {"id": 3, "token": "<x>"}]}, "2_dictionary"),  # G3's specials differ
    ({"table_row": {**{k: PACK[k] for k in ("language", "script", "domain", "license", "license_source")},
                    "lane": "web"}}, "3_pack_table_rows"),     # a lane that is not one of LANES
    ({"table_row": {**{k: PACK[k] for k in ("language", "script", "domain", "lane", "license")},
                    "license_source": None}}, "4_licence_rows"),  # licence source not settled
    ({"pack": {**PACK, "licence_usable": False}}, "4_licence_rows"),
    ({"split": '{"train": "train", "heldout": "heldout"}'}, "5_mix"),   # held-out would not become validation
])
def test_each_change_is_caught(tmp_path, change, item):
    code, r = run(*repo(tmp_path, **change))
    assert code == 1 and item in failed(r)


def test_a_change_changes_the_freeze_sha(tmp_path):
    a = run(*repo(tmp_path / "a"))[1]["freeze_sha256"]
    b = run(*repo(tmp_path / "b", pack={**PACK, "license": "apache-2.0"},
                  table_row={**{k: PACK[k] for k in ("language", "script", "domain", "lane", "license_source")},
                             "license": "apache-2.0"}))[1]["freeze_sha256"]
    assert a != b


@pytest.mark.parametrize("change", [
    {"any_tokenizer": True},                  # not the real tokenizer
    {"dataset_version": "test"},              # not a named release
    {"split": "train"},                       # review point 1: production is split "all"
    {"split": None},                          #   ... written out
    {"validation_fraction": 0.1},             #   fraction 1.0
    {"validation_fraction": None},            #   ... written out, never defaulted
    {"validation_seed": 7},                   #   the approved seed
    {"validation_seed": None},
])
def test_run_config_must_use_the_production_policy(tmp_path, change):
    root, tok = repo(tmp_path)
    write_run(root, tok, **change)
    code, r = run(root, tok)
    assert code == 1 and "5_mix" in failed(r)


def test_inputs_come_from_the_run_config(tmp_path):            # review point 2
    root, tok = repo(tmp_path)
    code, r = run(root, tok)
    assert code == 0 and r["inputs"]["tokenizer"] == tok.name
    assert r["inputs"]["pack_table"] == Path(fc.PATHS["repo_pack_table"]).name


def test_a_given_tokenizer_must_be_the_run_configs(tmp_path):
    root, tok = repo(tmp_path)
    other = tmp_path / "other.json"
    other.write_text(tok.read_text(encoding="utf-8").replace('"a"', '"z"'))
    code, r = run(root, tok, "--tokenizer", str(other))
    assert code == 1 and "1_tokenizer_hash" in failed(r)
    assert run(root, tok, "--tokenizer", str(tok))[0] == 0      # the same file passes


def test_a_given_pack_table_must_be_the_run_configs(tmp_path):
    root, tok = repo(tmp_path)
    other = root / "out" / "other_table.json"
    other.write_text(json.dumps({"packs": {"code-go": {**{k: PACK[k] for k in ("language", "script", "domain", "lane",
                                                                                 "license_source")}, "license": "x"}}}))
    code, r = run(root, tok, "--pack-table", str(other))
    assert code == 1 and "3_pack_table_rows" in failed(r)


def test_run_config_without_a_pack_table_fails(tmp_path):
    root, tok = repo(tmp_path)
    write_run(root, tok, pack_table=None)
    code, r = run(root, tok)
    assert code == 1 and "3_pack_table_rows" in failed(r)


@pytest.mark.parametrize("key, item", [("tokenizer_sha256", "1_tokenizer_hash"), ("vocab_size", "2_dictionary"), ("eos_id", "2_dictionary")])
def test_run_config_without_the_tokenizer_values_fails(tmp_path, key, item):
    """The shard scripts hold no tokenizer value: the run config gives them, and the freeze fails when one is not there."""
    root, tok = repo(tmp_path)
    write_run(root, tok, **{key: None})
    code, r = run(root, tok)
    assert code == 1 and item in failed(r)


def test_run_config_without_a_tokenizer_stops(tmp_path):
    root, tok = repo(tmp_path)
    write_run(root, tok, tokenizer="missing/tokenizer.json")
    with pytest.raises(SystemExit, match="names no tokenizer"):
        run(root, tok)
    r = json.loads((root / "out" / "freeze.json").read_text())
    assert r["passed"] is False and "1_tokenizer_hash" in failed(r)


def manifest(folder, **change):
    m = {"schema_version": "shard-v1", "shard_id": "code-go-train-000000", "dataset_version": "sample",
         "pack_id": "code-go", "language": "go", "script": "Latn", "domain": "code", "capability_lane": "code",
         "license": "mit", "license_source": SRC, "split": "train", "eos_token_id": 2}
    m.update(change)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{m['shard_id']}.json").write_text(json.dumps(m))
    (folder / "cleaning_pipeline.json").write_text(json.dumps({"not": "a manifest"}))   # skipped
    (folder / f"{m['shard_id']}.quality_report.json").write_text(json.dumps({"also": "skipped"}))


def summary(folder, tok, shard_ids=("code-go-train-000000",), extra_parts=None, **settings):
    folder.mkdir(parents=True, exist_ok=True)
    s = {"tokenizer_sha256": hashlib.sha256(tok.read_bytes()).hexdigest(), **RUN, **settings}
    parts = {f"train/code-go/part-{i:05d}.parquet": {"pack_id": "code-go", "status": "written",
                                                     "shards": [{"shard_id": sid}]} for i, sid in enumerate(shard_ids)}
    parts["train/code-go/part-99999.parquet"] = {"pack_id": "code-go", "status": "empty", "shards": []}
    parts["heldout/code-go/part-00000.parquet"] = {"pack_id": "code-go", "status": "all_left_out", "shards": []}
    parts.update(extra_parts or {})
    (folder / "shards_summary.json").write_text(json.dumps({"settings": s, "parts": parts}))


def test_manifests_with_the_frozen_values_pass(tmp_path):
    root, tok = repo(tmp_path)
    shards = root / "out" / "shards"
    manifest(shards, tokenizer_sha256=hashlib.sha256(tok.read_bytes()).hexdigest())
    summary(shards, tok)
    code, r = run(root, tok, "--manifests", str(shards))
    assert code == 0 and r["inputs"]["manifests_checked"] == 1


@pytest.mark.parametrize("change", [{"tokenizer_sha256": "0" * 64}, {"license": None}, {"capability_lane": "math"},
                                    {"dataset_version": "test"}, {"split": "heldout"},
                                    {"dataset_version": "corpus-v1"}])      # review point 3: not the run's dataset_version
def test_a_manifest_off_the_freeze_fails(tmp_path, change):
    root, tok = repo(tmp_path)
    shards = root / "out" / "shards"
    manifest(shards, **{"tokenizer_sha256": hashlib.sha256(tok.read_bytes()).hexdigest(), **change})
    summary(shards, tok)
    code, r = run(root, tok, "--manifests", str(shards))
    assert code == 1 and "proof_manifests" in failed(r)


def sha(tok):
    return hashlib.sha256(tok.read_bytes()).hexdigest()


def test_a_listed_shard_without_its_manifest_fails(tmp_path):       # review point 4: missing
    root, tok = repo(tmp_path)
    shards = root / "out" / "shards"
    manifest(shards, tokenizer_sha256=sha(tok))
    summary(shards, tok, shard_ids=("code-go-train-000000", "code-go-train-000001"))
    code, r = run(root, tok, "--manifests", str(shards))
    bad = [c for c in r["items"]["proof_manifests"]["checks"] if not c["ok"]]
    assert code == 1 and bad[0]["detail"]["missing"] == ["code-go-train-000001"]


def test_a_manifest_the_summary_does_not_list_fails(tmp_path):      # unexpected
    root, tok = repo(tmp_path)
    shards = root / "out" / "shards"
    manifest(shards, tokenizer_sha256=sha(tok))
    manifest(shards, tokenizer_sha256=sha(tok), shard_id="code-go-train-000007")
    summary(shards, tok)
    code, r = run(root, tok, "--manifests", str(shards))
    bad = [c for c in r["items"]["proof_manifests"]["checks"] if not c["ok"]]
    assert code == 1 and bad[0]["detail"]["unexpected"] == ["code-go-train-000007"]


@pytest.mark.parametrize("text", ["{not json", json.dumps({"schema_version": "shard-v0", "shard_id": "x"}),
                                  json.dumps({"schema_version": "shard-v1", "shard_id": "another-shard"})])
def test_a_malformed_manifest_fails(tmp_path, text):                 # malformed
    root, tok = repo(tmp_path)
    shards = root / "out" / "shards"
    manifest(shards, tokenizer_sha256=sha(tok))
    summary(shards, tok)
    (shards / "code-go-train-000005.json").write_text(text)
    code, r = run(root, tok, "--manifests", str(shards))
    assert code == 1 and "proof_manifests" in failed(r)


def test_a_shard_folder_without_its_summary_fails(tmp_path):
    root, tok = repo(tmp_path)
    shards = root / "out" / "shards"
    manifest(shards, tokenizer_sha256=sha(tok))
    code, r = run(root, tok, "--manifests", str(shards))
    assert code == 1 and "proof_manifests" in failed(r)


@pytest.mark.parametrize("change", [{"dataset_version": "corpus-v1"}, {"split": "train"}, {"validation_seed": 1},
                                    {"tokenizer_sha256": "0" * 64}])
def test_a_summary_from_other_settings_fails(tmp_path, change):
    root, tok = repo(tmp_path)
    shards = root / "out" / "shards"
    manifest(shards, tokenizer_sha256=sha(tok))
    summary(shards, tok, **change)
    code, r = run(root, tok, "--manifests", str(shards))
    assert code == 1 and "proof_manifests" in failed(r)


def test_no_manifest_found_fails(tmp_path):
    root, tok = repo(tmp_path)
    (root / "out" / "empty").mkdir()
    code, r = run(root, tok, "--manifests", str(root / "out" / "empty"))
    assert code == 1 and "proof_manifests" in failed(r)


def test_out_must_be_inside_out(tmp_path):
    root, tok = repo(tmp_path)
    with pytest.raises(SystemExit, match="inside the repository's out/"):
        fc.main(["--run-config", str(root / "out" / "run.json"), "--root", str(root), "--out", str(tmp_path / "x.json")])


@pytest.mark.parametrize("status", ["failed", "skipped", "truncated", None])
def test_a_part_that_did_not_finish_fails(tmp_path, status):          # TSAI's second pass
    root, tok = repo(tmp_path)
    shards = root / "out" / "shards"
    manifest(shards, tokenizer_sha256=sha(tok))
    summary(shards, tok, extra_parts={"train/code-go/part-00007.parquet": {"pack_id": "code-go", "status": status,
                                                                          "shards": []}})
    code, r = run(root, tok, "--manifests", str(shards))
    bad = [c for c in r["items"]["proof_manifests"]["checks"] if not c["ok"]]
    assert code == 1 and bad[0]["detail"]["parts"] == [{"part": "train/code-go/part-00007.parquet", "status": status}]


def test_a_pack_without_a_written_or_empty_part_fails(tmp_path):
    root, tok = repo(tmp_path)
    shards = root / "out" / "shards"
    shards.mkdir(parents=True)
    s = {"tokenizer_sha256": sha(tok), **RUN}
    parts = {"heldout/code-go/part-00000.parquet": {"pack_id": "code-go", "status": "all_left_out", "shards": []}}
    (shards / "shards_summary.json").write_text(json.dumps({"settings": s, "parts": parts}))
    code, r = run(root, tok, "--manifests", str(shards))
    bad = [c for c in r["items"]["proof_manifests"]["checks"] if not c["ok"]]
    assert code == 1 and bad[0]["detail"]["packs"] == ["code-go"]


def test_a_pack_whose_parts_are_all_empty_passes_with_a_warning(tmp_path, capsys):   # TSAI's suggestion
    root, tok = repo(tmp_path)
    shards = root / "out" / "shards"
    shards.mkdir(parents=True)
    parts = {"train/code-go/part-00000.parquet": {"pack_id": "code-go", "status": "empty", "shards": []},
             "heldout/code-go/part-00000.parquet": {"pack_id": "code-go", "status": "empty", "shards": []}}
    (shards / "shards_summary.json").write_text(json.dumps({"settings": {"tokenizer_sha256": sha(tok), **RUN}, "parts": parts}))
    code, r = run(root, tok, "--manifests", str(shards))
    checks = {c["check"]: c["ok"] for c in r["items"]["proof_manifests"]["checks"]}
    assert checks["every pack of the frozen pack table has a written or empty part"]           # not a failure
    assert r["notes"]["warnings"][0]["packs"] == ["code-go"]
    assert "warning: packs whose parts are all empty" in capsys.readouterr().out


def test_no_warning_when_a_pack_has_a_written_part(tmp_path):
    root, tok = repo(tmp_path)
    shards = root / "out" / "shards"
    manifest(shards, tokenizer_sha256=sha(tok))
    summary(shards, tok)
    code, r = run(root, tok, "--manifests", str(shards))
    assert code == 0 and "warnings" not in r["notes"]


def test_the_repository_pack_table_must_pin_the_approved_licence_commit(tmp_path):     # TSAI ruling, 30 Nov
    root, tok = repo(tmp_path, table_row={**{k: PACK[k] for k in ("language", "script", "domain", "lane", "license")},
                                          "license_source": "teams/10-post-training/licences/licence_table.md@1ee65d5c (Stage 0)"})
    job_table = root / "out" / "job_table.json"                      # the job's own table agrees with approved_inputs
    job_table.write_text(json.dumps({"packs": {"code-go": {k: PACK[k] for k in ("language", "script", "domain", "lane",
                                                                                 "license", "license_source")}}}))
    write_run(root, tok, pack_table=str(job_table))
    code, r = run(root, tok)
    bad = [c for c in r["items"]["4_licence_rows"]["checks"] if not c["ok"]]
    assert code == 1 and bad[0]["detail"] == {"pack_table": ["1ee65d5c"], "approved_inputs": ["ecb9a27d"]}


def test_approved_inputs_moved_to_a_new_commit_while_the_repository_pack_table_stays_fails(tmp_path):
    """The corpus-v2 case: approved_inputs.json is bumped to the latest licence-table commit and shards/pack_table.json is
    forgotten. The job's own table agrees with approved_inputs, so only the two repository pins differ."""
    new = "teams/10-post-training/licences/licence_table.md@1ee65d5c (Stage 0)"
    root, tok = repo(tmp_path, pack={**PACK, "license_source": new})        # shards/pack_table.json keeps the ecb9a27d row
    job_table = root / "out" / "job_table.json"
    job_table.write_text(json.dumps({"packs": {"code-go": {k: PACK[k] for k in ("language", "script", "domain", "lane", "license")}
                                               | {"license_source": new}}}))
    write_run(root, tok, pack_table=str(job_table))
    code, r = run(root, tok)
    bad = [c for c in r["items"]["4_licence_rows"]["checks"] if not c["ok"]]
    assert code == 1 and failed(r) == {"4_licence_rows"} and len(bad) == 1
    assert bad[0]["check"] == "shards/pack_table.json pins the same licence-table commit as approved_inputs.json"
    assert bad[0]["detail"] == {"pack_table": ["ecb9a27d"], "approved_inputs": ["1ee65d5c"]}
    # the same two pins, moved together, pass
    (root / fc.PATHS["repo_pack_table"]).write_text(json.dumps({"packs": {"code-go": {
        **{k: PACK[k] for k in ("language", "script", "domain", "lane", "license")}, "license_source": new}}}))
    assert run(root, tok)[0] == 0


def test_licence_commits():
    assert fc.licence_commits("teams/x/licence_table.md@ecb9a27d367189a9 (Stage 0)") == {"ecb9a27d367189a9"}
    assert fc.licence_commits("licence_table.md at fb7d5e6") == set() and fc.licence_commits(None) == set()
