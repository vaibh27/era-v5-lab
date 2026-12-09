"""TOOL-04: SWE and terminal records carry an environment identity and an explicit flag that tells a recorded transcript from a runnable
backend. The three sets are RECORDED TRANSCRIPTS whose real columns (read from the parquet footers) hold no image and no commit, so a
transcript carries the source dataset id, the task id and the context it has (repo, or run_id/trial_name/episode) and the literal string
"unavailable" for the image digest and the repo commit. A runnable backend must have a pinned digest and a 40-hex commit.

Fixture rows below use exactly the column names of the real schemas.
"""
import importlib.util
import json
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("convert_env_test", HERE / "convert.py")
convert = importlib.util.module_from_spec(spec)
sys.modules["convert_env_test"] = convert
spec.loader.exec_module(convert)
convert.REVISIONS.update({convert.licence_row(s)["source"]: "1" * 40 for s in convert.ADAPTERS})  # PT-009: every source is pinned explicitly (no default to main)
import env_identity as ei  # noqa: E402

DIGEST = "sha256:" + "ab" * 32
COMMIT = "da2b658e6185b5ae69abcefe755077336024a5e6"
TRAJ = [{"role": "system", "content": "agent", "tool_calls": None}, {"role": "user", "content": "fix it", "tool_calls": None},
        {"role": "assistant", "content": "ok", "tool_calls": None}]
TOOLS = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
# nebius/SWE-rebench-openhands-trajectories, trajectories.parquet
REBENCH = {"trajectory_id": "t1", "instance_id": "pallets__click-1934", "repo": "pallets/click", "trajectory": TRAJ, "tools": TOOLS,
           "model_patch": "diff", "exit_status": "submitted", "resolved": 1, "gen_tests_correct": 1, "pred_passes_gen_tests": 1}
# nvidia/SWE-Zero-openhands-trajectories, data/train-*.parquet
ZERO = {"instance_id": "pallets__click-1934", "repo": "pallets/click", "license": "BSD-3-Clause", "trajectory_id": "z1",
        "model_patch": "diff", "dataset": "swe-zero", "trajectory": TRAJ}
# nvidia/Nemotron-Terminal-Corpus, dataset_adapters/code.parquet
TERMINAL = {"conversations": [{"role": "user", "content": "ls?"}, {"role": "assistant", "content": "<think>\nList.\n</think>\nls -la"}],
            "agent": "terminus", "model": "m", "model_provider": "p", "date": "2026-01-01", "task": "count-files", "episode": 3,
            "run_id": "run-77", "trial_name": "count-files__abc", "enable_thinking": True, "source": "synthetic"}
SETS = {"sft-code-swe-rebench-openhands": (REBENCH, "nebius/SWE-rebench-openhands-trajectories"),
        "sft-code-swe-zero-openhands": (ZERO, "nvidia/SWE-Zero-openhands-trajectories"),
        "sft-code-nemotron-terminal": (TERMINAL, "nvidia/Nemotron-Terminal-Corpus")}


def conv(set_id, rows, allow=None):
    return convert.convert(set_id, rows, None, None, allow_identity_skips=allow)


# ---------------------------------------------------------------- each set, from its real columns

@pytest.mark.parametrize("set_id", list(SETS))
def test_every_environment_bound_set_yields_a_transcript_identity_from_its_real_columns(set_id):
    row, source = SETS[set_id]
    lines, manifest = conv(set_id, [row])
    assert manifest["rows"] == 1, manifest["skipped"]
    env = json.loads(lines[0])["environment"]
    assert env["backend_kind"] == "recorded_transcript" and env["source_dataset"] == source
    assert env["image_digest"] == "unavailable" and env["repo_commit"] == "unavailable"          # honest, never empty or invented
    ei.validate(env)


def test_swe_identity_is_instance_id_with_repo_and_terminal_identity_is_task_with_run_context():
    swe = json.loads(conv("sft-code-swe-zero-openhands", [ZERO])[0][0])["environment"]
    assert swe["task_id"] == "pallets__click-1934" and swe["context"] == {"repo": "pallets/click"}
    term = json.loads(conv("sft-code-nemotron-terminal", [TERMINAL])[0][0])["environment"]
    assert term["task_id"] == "count-files" and term["context"] == {"run_id": "run-77", "trial_name": "count-files__abc", "episode": 3}


def test_a_transcript_row_that_does_carry_a_pinned_image_and_commit_records_them():
    row = dict(ZERO, image_name=f"reg/img@{DIGEST}", base_commit=COMMIT)
    env = json.loads(conv("sft-code-swe-zero-openhands", [row])[0][0])["environment"]
    assert env["image_digest"] == DIGEST and env["repo_commit"] == COMMIT and env["backend_kind"] == "recorded_transcript"


@pytest.mark.parametrize("extra", [{"image_name": "python:3.9-slim"}, {"image_name": "x@sha256:abc"}, {"base_commit": "main"}, {"base_commit": "da2b658"}])
def test_a_present_but_malformed_image_or_commit_fails_closed_not_replaced_by_unavailable(extra):
    lines, manifest = conv("sft-code-swe-zero-openhands", [dict(ZERO, **extra), ZERO] * 1, allow=1)
    assert len(lines) == 1 and next(iter(manifest["skipped"])).startswith("environment identity:")


@pytest.mark.parametrize("set_id,drop", [("sft-code-swe-rebench-openhands", "instance_id"), ("sft-code-swe-rebench-openhands", "repo"),
                                         ("sft-code-swe-zero-openhands", "instance_id"), ("sft-code-swe-zero-openhands", "repo"),
                                         ("sft-code-nemotron-terminal", "task"), ("sft-code-nemotron-terminal", "run_id"),
                                         ("sft-code-nemotron-terminal", "trial_name")])
def test_a_missing_task_or_context_field_is_skipped_with_a_counted_reason(set_id, drop):
    row, _ = SETS[set_id]
    lines, manifest = conv(set_id, [{k: v for k, v in row.items() if k != drop}, row], allow=1)
    assert len(lines) == 1
    (key,) = manifest["skipped"]
    assert key.startswith("environment identity:") and drop in key


@pytest.mark.parametrize("field,bad", [("instance_id", ""), ("instance_id", "a b"), ("instance_id", 5), ("repo", ""), ("repo", None)])
def test_malformed_task_ids_and_repos_fail_closed(field, bad):
    lines, manifest = conv("sft-code-swe-zero-openhands", [dict(ZERO, **{field: bad}), ZERO], allow=1)
    assert len(lines) == 1 and next(iter(manifest["skipped"])).startswith("environment identity:")


def test_sets_that_are_not_environment_data_get_no_environment_field():
    lines, _ = conv("sft-oasst2", [{"id": "t", "lang": "en", "messages": [{"role": "user", "text": "Hi"}, {"role": "assistant", "text": "Hello"}]}])
    assert "environment" not in json.loads(lines[0])


# ---------------------------------------------------------------- the module

def test_the_flag_has_no_default_and_only_two_values():
    assert set(ei.KINDS) == {"recorded_transcript", "runnable_backend"}
    with pytest.raises(TypeError):
        ei.make(source_dataset="d", task_id="t", image_digest=DIGEST, repo_commit=COMMIT)          # no backend_kind: refused
    for bad in ("", "recorded", "RUNNABLE_BACKEND", None, True):
        with pytest.raises(ei.EnvIdentityError):
            ei.make(bad, "d", "t", DIGEST, COMMIT)


def test_a_runnable_backend_needs_a_pinned_digest_and_a_40_hex_commit_and_refuses_unavailable():
    ok = ei.make("runnable_backend", "swe-envs", "t1", DIGEST, COMMIT, {"repo": "a/b"})
    assert ok["backend_kind"] == "runnable_backend"
    for digest, commit in (("unavailable", COMMIT), (DIGEST, "unavailable"), ("python:3.9", COMMIT), (DIGEST, "main"), ("", COMMIT), (DIGEST, "")):
        with pytest.raises(ei.EnvIdentityError):
            ei.make("runnable_backend", "swe-envs", "t1", digest, commit)


def test_a_transcript_takes_unavailable_or_real_values_and_nothing_else():
    ei.make("recorded_transcript", "d", "t", "unavailable", "unavailable")
    ei.make("recorded_transcript", "d", "t", DIGEST, COMMIT)
    ei.make("recorded_transcript", "d", "t", "unavailable", COMMIT)
    for digest, commit in (("", "unavailable"), (None, "unavailable"), ("unavailable", ""), ("n/a", "unavailable"), ("latest", COMMIT)):
        with pytest.raises(ei.EnvIdentityError):
            ei.make("recorded_transcript", "d", "t", digest, commit)


def test_validate_is_closed_over_keys_and_types():
    good = ei.make("recorded_transcript", "d", "t1", "unavailable", "unavailable", {"repo": "a/b"})
    assert ei.validate(dict(good)) == good
    for mutate in ({"extra": 1}, {"task_id": None}, {"source_dataset": ""}, {"image_digest": "sha256:xyz"}, {"backend_kind": "x"},
                   {"context": {"nope": 1}}, {"context": {"repo": 5}}, {"context": "x"}):
        with pytest.raises(ei.EnvIdentityError):
            ei.validate({**good, **mutate})
    for key in good:
        with pytest.raises(ei.EnvIdentityError):
            ei.validate({k: v for k, v in good.items() if k != key})
    with pytest.raises(ei.EnvIdentityError):
        ei.validate("not a dict")


def test_a_runnable_backend_identity_comes_from_a_real_swe_env_folder():
    folder = HERE.parent / "swe-envs" / "pallets__click-1934"
    env = ei.from_swe_env_dir(folder)
    assert env["backend_kind"] == "runnable_backend" and env["task_id"] == "pallets__click-1934" and env["context"] == {"repo": "pallets/click"}
    assert env["repo_commit"] == json.loads((folder / "env.json").read_text())["base_commit"]
    assert env["image_digest"] == "sha256:2d97f6910b16bd338d3060f261f53f144965f755599aab1acda1e13cf1731b1b"


def test_a_swe_env_folder_without_a_pinned_digest_is_refused(tmp_path):
    (tmp_path / "env.json").write_text(json.dumps({"instance_id": "a__b-1", "repo": "a/b", "base_commit": COMMIT}))
    (tmp_path / "Dockerfile").write_text("FROM python:3.9-slim\n")
    with pytest.raises(ei.EnvIdentityError, match="digest"):
        ei.from_swe_env_dir(tmp_path)


# ---------------------------------------------------------------- the identity gate: a real run cannot silently lose its rows

def rows_with_bad(n_total, n_bad):
    bad = {k: v for k, v in ZERO.items() if k != "instance_id"}
    return [bad] * n_bad + [ZERO] * (n_total - n_bad)


def test_zero_converted_rows_is_an_error_not_a_counted_skip():
    with pytest.raises(convert.IdentityGateError, match="no row"):
        convert.convert("sft-code-swe-zero-openhands", [dict(ZERO, model_patch="")] * 10, None, None)
    with pytest.raises(convert.IdentityGateError, match="5%"):
        convert.convert("sft-code-swe-zero-openhands", rows_with_bad(10, 10), None, None)


def test_six_percent_identity_skips_is_an_error():
    with pytest.raises(convert.IdentityGateError, match="5%"):
        convert.convert("sft-code-swe-zero-openhands", rows_with_bad(100, 6), None, None)


def test_four_percent_pass_and_stay_counted_and_only_the_identity_reason_counts():
    lines, manifest = convert.convert("sft-code-swe-zero-openhands", rows_with_bad(100, 4), None, None)
    assert manifest["rows"] == 96 and sum(v for k, v in manifest["skipped"].items() if k.startswith("environment identity:")) == 4
    rows = rows_with_bad(100, 5) + [dict(ZERO, model_patch="")] * 20           # exactly 5% identity skips, plus other skips: passes
    assert convert.convert("sft-code-swe-zero-openhands", rows, None, None)[1]["rows"] == 95


def test_an_explicit_allowance_lets_a_known_bad_source_through_and_is_exact():
    assert convert.convert("sft-code-swe-zero-openhands", rows_with_bad(100, 40), None, None, allow_identity_skips=40)[1]["rows"] == 60
    with pytest.raises(convert.IdentityGateError):
        convert.convert("sft-code-swe-zero-openhands", rows_with_bad(100, 41), None, None, allow_identity_skips=40)
    lines, manifest = convert.convert("sft-code-swe-zero-openhands", rows_with_bad(10, 10), None, None, allow_identity_skips=10)
    assert lines == [] and manifest["skipped"]


def test_sets_without_an_identity_requirement_are_not_gated():
    lines, manifest = convert.convert("sft-oasst2", [{"id": "t", "lang": "en", "messages": [{"role": "user", "text": "Hi"}]}], None, None)
    assert lines == [] and manifest["skipped"]


def test_the_cli_has_the_allowance_flag():
    import re
    assert re.search(r'add_argument\("--allow-identity-skips", type=int', (HERE / "convert.py").read_text())
