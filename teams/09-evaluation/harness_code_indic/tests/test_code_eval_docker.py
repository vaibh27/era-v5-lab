"""Tests for code_eval_docker.py. They build commands and move files; no test starts Docker."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import code_eval_docker as ced  # noqa: E402


def option_values(cmd, flag):
    return [cmd[i + 1] for i, part in enumerate(cmd) if part == flag]


def test_scoring_run_has_no_network():
    cmd = ced.run_command(Path("/s"), Path("/o"), "qwen2.5-1.5b", ["humaneval"], "6g", "501:20")

    assert option_values(cmd, "--network") == ["none"]


def test_samples_are_mounted_read_only_and_only_the_out_folder_is_writable():
    cmd = ced.run_command(Path("/s"), Path("/o"), "qwen2.5-1.5b", ["humaneval"], "6g", "501:20")

    assert option_values(cmd, "-v") == ["/s:/samples:ro", "/o:/out"]


def test_scoring_run_drops_every_capability():
    cmd = ced.run_command(Path("/s"), Path("/o"), "m", ["humaneval"], "6g", "501:20")

    assert option_values(cmd, "--cap-drop") == ["ALL"]
    assert "--cap-add" not in cmd and "--privileged" not in cmd


def test_scoring_run_limits_the_number_of_processes():
    cmd = ced.run_command(Path("/s"), Path("/o"), "m", ["humaneval"], "6g", "501:20")

    assert option_values(cmd, "--pids-limit") == [str(ced.PIDS_LIMIT)]
    assert 0 < ced.PIDS_LIMIT <= 4096


def test_scoring_run_cannot_gain_new_privileges():
    cmd = ced.run_command(Path("/s"), Path("/o"), "m", ["humaneval"], "6g", "501:20")

    assert option_values(cmd, "--security-opt") == ["no-new-privileges"]


def test_scoring_run_uses_the_user_it_is_given():
    cmd = ced.run_command(Path("/s"), Path("/o"), "m", ["humaneval"], "6g", "501:20")

    assert option_values(cmd, "--user") == ["501:20"]


def test_every_docker_option_comes_before_the_image_name():
    cmd = ced.run_command(Path("/s"), Path("/o"), "m", ["humaneval"], "6g", "501:20")
    image_at = cmd.index(ced.SCORER_IMAGE)

    for flag in ("--network", "--cap-drop", "--pids-limit", "--security-opt", "--user", "--memory"):
        assert cmd.index(flag) < image_at


@pytest.mark.parametrize("user", ["0", "0:0", "root", "root:root", "0:20", ""])
def test_scoring_run_refuses_root(user):
    with pytest.raises(SystemExit):
        ced.run_command(Path("/s"), Path("/o"), "m", ["humaneval"], "6g", user)


def test_container_user_is_the_caller_when_the_caller_is_not_root():
    assert ced.container_user(501, 20) == ("501:20", False)


@pytest.mark.parametrize("uid", [0, None])
def test_container_user_falls_back_to_the_image_user(uid):
    """Root on Linux, or a host without user ids (Windows): the image's own user, and the out folder must be opened."""
    assert ced.container_user(uid, 0) == (f"{ced.SCORER_UID}:{ced.SCORER_UID}", True)
    assert ced.SCORER_UID > 0


def test_dockerfile_ends_as_a_user_that_is_not_root():
    lines = ced.dockerfile().strip().splitlines()
    users = [line.split()[1] for line in lines if line.startswith("USER ")]

    assert users and users[-1] == str(ced.SCORER_UID)
    assert lines[-1].startswith("USER "), "nothing may run as root after the user is set"


def test_dockerfile_keeps_the_tests_outside_roots_home_and_read_only():
    text = ced.dockerfile()

    assert f"ENV XDG_CACHE_HOME={ced.CACHE_HOME}\n" in text
    assert not ced.CACHE_HOME.startswith("/root")
    assert text.index("XDG_CACHE_HOME") < text.index("get_human_eval_plus()")
    assert f"chmod -R a+rX,go-w {ced.CACHE_HOME}" in text


def test_dockerfile_computes_the_expected_outputs_at_build_time():
    """evalplus writes them into its cache on first use. The scoring user cannot write there, so the build does it."""
    text = ced.dockerfile()

    assert text.count("get_groundtruth(") == 2
    assert "MBPP_OUTPUT_NOT_NONE_TASKS" in text
    assert text.index("get_groundtruth(") < text.index("USER ")


def test_scoring_run_uses_the_built_image_and_installs_nothing():
    cmd = ced.run_command(Path("/s"), Path("/o"), "qwen2.5-1.5b", ["humaneval", "mbpp"], "6g", "501:20")
    script = cmd[-1]

    assert ced.SCORER_IMAGE in cmd
    assert "pip install" not in script
    assert "evalplus.evaluate --dataset humaneval --samples qwen2.5-1.5b__humaneval.jsonl" in script
    assert "evalplus.evaluate --dataset mbpp --samples qwen2.5-1.5b__mbpp.jsonl" in script


def test_pip_freeze_is_written_before_any_sample_is_executed():
    script = ced.run_command(Path("/s"), Path("/o"), "m", ["humaneval"], "6g", "501:20")[-1]

    assert script.index("pip freeze") < script.index("evalplus.evaluate")


def test_dockerfile_pins_the_package_and_downloads_the_tests_at_build_time():
    text = ced.dockerfile()

    assert text.startswith(f"FROM {ced.IMAGE}\n")
    assert f"pip install -q --root-user-action=ignore {ced.EVALPLUS}" in text
    assert "get_human_eval_plus()" in text and "get_mbpp_plus()" in text


@pytest.mark.parametrize("name", ["a b", "m;rm -rf /", "$(id)", "", "../x"])
def test_model_names_that_are_not_plain_are_refused(name):
    with pytest.raises(SystemExit):
        ced.check_model_name(name)


def test_plain_model_name_is_accepted():
    assert ced.check_model_name("qwen2.5-1.5b") == "qwen2.5-1.5b"


def test_unknown_dataset_is_refused():
    with pytest.raises(SystemExit):
        ced.check_datasets(["humaneval", "apps"])


def test_collect_moves_results_next_to_the_samples_and_returns_the_freeze(tmp_path):
    folder, out = tmp_path / "evalplus", tmp_path / "evalplus" / "docker_out"
    out.mkdir(parents=True)
    (out / "m__humaneval_eval_results.json").write_text(json.dumps({"eval": {}}), encoding="utf-8")
    (out / "m__humaneval.jsonl").write_text("{}\n", encoding="utf-8")
    (out / "pip_freeze.txt").write_text("evalplus==0.3.1\nnumpy==2.0.0\n\n", encoding="utf-8")

    freeze = ced.collect(out, folder, "m", ["humaneval"])

    assert freeze == ["evalplus==0.3.1", "numpy==2.0.0"]
    assert (folder / "m__humaneval_eval_results.json").exists()
    assert not out.exists()


def test_collect_stops_when_a_results_file_is_missing(tmp_path):
    folder, out = tmp_path / "evalplus", tmp_path / "evalplus" / "docker_out"
    out.mkdir(parents=True)
    (out / "pip_freeze.txt").write_text("evalplus==0.3.1\n", encoding="utf-8")

    with pytest.raises(SystemExit):
        ced.collect(out, folder, "m", ["humaneval"])


def test_summarise_counts_a_plus_pass_only_when_base_passes(tmp_path):
    rows = {"a": [{"base_status": "pass", "plus_status": "pass"}],
            "b": [{"base_status": "pass", "plus_status": "fail"}],
            "c": [{"base_status": "fail", "plus_status": "pass"}],
            "d": [{"base_status": "pass", "plus_status": "timeout"}]}
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"hash": "h", "eval": rows}), encoding="utf-8")

    got = ced.summarise(path)

    assert (got["n"], got["base_pass"], got["plus_pass"], got["timeouts"]) == (4, 3, 1, 1)
    assert (got["base"], got["plus"], got["dataset_hash"]) == (75.0, 25.0, "h")
