"""V8-PT-001 and V10-PT-003: the profile identity is sealed before dispatch from the run's own configuration, and the collector only verifies it.

A run folder here is built the way the job builds one: the adapter configuration comes from the real writer (make_adapter_config.build_config and
save_config, with only the table verification replaced), it names a selected run folder whose manifest holds the model dimensions, the training
configuration is the YAML the job writes, and the identity is sealed by native_profile.seal_run_identity before any metrics exist. The real collector
CLI (native_gpu/profile_report.py) then reads the folder; it reads nothing from a home folder.

Two runs that differ in the checkpoint, the selected model, the cohort and its prompt content, the verifier or stop protocol or any other semantic setting
cannot be compared as the same work; runs that differ only in the allowlisted controls, the decoder, output locations and launch deadlines can."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import make_adapter_config as maker  # noqa: E402
import native_profile as np_  # noqa: E402

POOL = [{"id": f"t{i}", "statement": f"task statement {i}"} for i in range(6)]
THRESHOLDS = {"min_reward": 0.5}
PINS = {"dictionary_sha256": "d" * 64, "encoder_sha256": "e" * 64}
LENGTHS = {"a": 27, "b": 25}     # the prompt lengths the job measures with the trainer's codec: a stated double, the encoder is not run here
MODEL = {"vocab_size": 1288064, "n_layer": 2, "n_embd": 128, "n_head": 4, "n_kv_head": 2, "block_size": 512, "ke_max_pos": 512, "moe": {"experts": 4}}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Home:
    """Where one host keeps its selected task file. Another Home is another host with the same content at other paths."""

    def __init__(self, root):
        self.root = Path(root)
        (self.root / "selected").mkdir(parents=True)
        self.pool = self.root / "selected" / "cc.jsonl"
        self.write_pool(POOL)

    def write_pool(self, rows):
        self.pool.write_text("".join(json.dumps(r) + "\n" for r in rows))


def build_adapter(out, model, ckpt):
    """The adapter configuration through the real writer: a selected run folder (manifest and checkpoint), a tokenizer and a table path, the native block."""
    run = out / "run_folder"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"config": {"model": model}}))
    (run / "checkpoint.pt").write_bytes(ckpt)
    tok = out / "tokenizer.json"
    tok.write_text("{}")
    with patch.object(maker, "_ke2_block", return_value={"table": "fixture", "vocab_size": 1287967, "pos_dim": 32}):
        cfg = maker.build_config(REPO, run, tok, out / "table", HERE.parent, require_git=False,
                                 native={"dictionary_dir": "fixture", "encoder": "fixture", "valid_vocab_size": 1287967, **PINS})
    return maker.save_config(out / "adapter.yaml", cfg)


def make_run(home, name, ckpt=b"checkpoint A", train_ids=("t0", "t1"), heldout_ids=("t2",), model_over=None, init_state=True, seal=True, **train_over):
    out = home.root / name
    (out / "rl").mkdir(parents=True)
    train = {"max_new": 32, "prompts_per_step": 2, "k": 2, "lr": 0.0001, "algo": "objective_v1", "ppo_epochs": 1, "steps": 1, "temperature": 1.0,
             "micro_rows": 1}
    train.update(train_over)
    adapter = build_adapter(out, {**MODEL, **(model_over or {})}, ckpt)
    model = {"kind": "team5_adapter", "adapter_config": str(adapter)}
    if init_state:
        ck = out / "init_state.bin"
        ck.write_bytes(ckpt)
        model.update(init_state=str(ck), init_state_sha256=sha(ck))
    cfg = {"seed": 1, "model": model,
           "task": {"kind": "stdio", "tasks": str(home.pool), "train_ids": str(out / "train_ids.txt"), "heldout_ids": str(out / "heldout_ids.txt"),
                    "timeout_s": 10},
           "train": train, "out_dir": str(out / "rl")}
    (out / "rl_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out / "train_ids.txt").write_text("\n".join(train_ids) + "\n")
    (out / "heldout_ids.txt").write_text("\n".join(heldout_ids) + "\n")
    if seal:
        launch(out)
        measure(out)
    return out


def launch(out):
    """What the job does before it dispatches the trainer."""
    return np_.seal_run_identity(out, yaml.safe_load((out / "rl_config.yaml").read_text()), PINS, LENGTHS)


def measure(out, bind=True):
    """The run itself: step metrics, the job's step records, and the completion record that names the sealed identity."""
    step = {"step": 1, "optimizer_stepped": True, "optimizer_steps": 1, "tokens": 100, "sampled_tokens": 128, "step_s": 4.0,
            "times_s": {"rollout": 1.0, "reward": 1.0, "old_logprobs": 1.0, "train": 1.0}, "peak_torch_gb": 1.0, "rollout_tokens_per_s": 128.0}
    (out / "rl/metrics.jsonl").write_text(json.dumps(step) + "\n")
    (out / "rl.json").write_text(json.dumps({"seconds": 4.0}))
    (out / "adapter_config.json").write_text(json.dumps({"seconds": 1.0}))
    (out / "summary.json").write_text(json.dumps({"outer_wall_seconds": 5.0, **(np_.completion_binding(out) if bind else {})}))


def produce(home, out, decoder="policy", declaration=None, thresholds=THRESHOLDS):
    """Run the real collector script as the command line does; returns its printed profile (or raises what it raises)."""
    argv = [str(HERE / "native_gpu/profile_report.py"), str(out), out.name, decoder, "cpu-fixture"]
    side = home.root / f"{out.name}_declaration.json"
    doc = dict(declaration or {})
    if thresholds is not None:
        doc.setdefault("thresholds", thresholds)
    side.write_text(json.dumps(doc))
    argv.append(str(side))
    buf = io.StringIO()
    with patch.object(sys, "argv", argv), patch.dict(sys.modules, {"native_profile": np_}), contextlib.redirect_stdout(buf):
        runpy.run_path(str(HERE / "native_gpu/profile_report.py"), run_name="__main__")
    return json.loads(buf.getvalue())["profile"]


@pytest.fixture
def home(tmp_path):
    return Home(tmp_path / "host1")


def matched(a, b):
    return np_.compare_profiles(a, b)


def rewrite(out, mutate):
    f = out / "rl_config.yaml"
    cfg = yaml.safe_load(f.read_text())
    mutate(cfg)
    f.write_text(yaml.safe_dump(cfg, sort_keys=False))


def test_two_runs_with_the_same_artifacts_compare_as_the_same_work(home):
    a, b = produce(home, make_run(home, "a")), produce(home, make_run(home, "b"))
    assert a["workload_sha256"] == b["workload_sha256"] and matched(a, b)["same_work"] is True
    assert a["run_identity"]["workload_sha256"] == a["workload_sha256"] and a["workload_source"].startswith("sealed before dispatch")


@pytest.mark.parametrize("over", [{"algo": "cispo"}, {"lr": 0.03}, {"ppo_epochs": 2}, {"steps": 3}, {"temperature": 0.7}, {"kl_coef": 0.1},
                                  {"max_new": 16}])
def test_a_changed_algorithm_learning_rate_schedule_or_stop_protocol_is_not_matched_work(home, over):
    a = produce(home, make_run(home, "a"))
    b = produce(home, make_run(home, "b", **over))
    with pytest.raises(np_.ProfileError, match="workload"):
        matched(a, b)
    assert np_.compare_profiles(a, b, exploratory=True)["same_work"] is False


def test_changed_checkpoint_content_is_not_matched_work(home):
    a, b = produce(home, make_run(home, "a")), produce(home, make_run(home, "b", ckpt=b"checkpoint B"))
    with pytest.raises(np_.ProfileError, match="checkpoint_sha256"):
        matched(a, b)


def test_a_changed_ordered_cohort_or_prompt_content_is_not_matched_work(home):
    a = produce(home, make_run(home, "a"))
    reordered = produce(home, make_run(home, "b", train_ids=("t1", "t0")))
    other_ids = produce(home, make_run(home, "c", train_ids=("t3", "t4")))
    for b in (reordered, other_ids):
        with pytest.raises(np_.ProfileError, match="task_split_sha256"):
            matched(a, b)
    home.write_pool([{**r, "statement": r["statement"] + " (edited)"} for r in POOL])
    edited = produce(home, make_run(home, "d"))
    with pytest.raises(np_.ProfileError, match="task_split_sha256"):
        matched(a, edited)


def test_the_optimizer_label_comes_from_the_actual_configuration(home):
    a, b = produce(home, make_run(home, "a")), produce(home, make_run(home, "b", algo="cispo", lr=0.03))
    assert "objective_v1" in a["optimizer"] and "0.0001" in a["optimizer"]
    assert "cispo" in b["optimizer"] and "0.03" in b["optimizer"]


def test_only_the_decoder_and_the_allowlisted_controls_may_differ_under_one_sealed_identity(home):
    a = produce(home, make_run(home, "a"))
    b = produce(home, make_run(home, "b", micro_rows=4, head_checkpoint=True, sampler_max_rows=32, sampler="g5_batch"), decoder="g5_batch")
    c = matched(a, b)
    assert c["same_work"] is True and b["controls"] == {"micro_rows": 4, "head_checkpoint": True, "sampler_max_rows": 32}


def test_an_operator_declaration_that_disagrees_with_the_run_artifacts_is_refused_before_a_profile(home):
    out = make_run(home, "a")
    with pytest.raises(np_.ProfileError, match="checkpoint_sha256"):
        produce(home, out, declaration={"checkpoint_sha256": "1" * 64})
    with pytest.raises(np_.ProfileError, match="task_split_sha256"):
        produce(home, make_run(home, "b"), declaration={"task_split_sha256": "2" * 64})
    with pytest.raises(np_.ProfileError, match="semantic_config_sha256"):
        produce(home, make_run(home, "c"), declaration={"semantic_config_sha256": "3" * 64})


def test_a_declaration_that_agrees_is_accepted_and_recorded(home):
    first = produce(home, make_run(home, "a"))
    declared = produce(home, make_run(home, "b"), declaration={"checkpoint_sha256": first["workload"]["checkpoint_sha256"],
                                                              "task_split_sha256": first["workload"]["task_split_sha256"]})
    assert declared["workload_source"].endswith("declaration checked")


def test_a_checkpoint_whose_recorded_hash_is_not_its_content_is_refused_before_dispatch(home):
    out = make_run(home, "a", seal=False)
    rewrite(out, lambda cfg: cfg["model"].update(init_state_sha256="0" * 64))
    with pytest.raises(np_.ProfileError, match="checkpoint"):
        launch(out)
    assert not (out / "run_identity.json").exists()


def test_missing_artifacts_are_refused_not_guessed(home):
    with pytest.raises(np_.ProfileError, match="absent"):
        make_run(home, "a", train_ids=("t0", "absent"))
    out2 = make_run(home, "b", seal=False)
    (out2 / "init_state.bin").unlink()
    with pytest.raises(np_.ProfileError, match="checkpoint"):
        launch(out2)
    with pytest.raises(np_.ProfileError, match="thresholds"):
        produce(home, make_run(home, "c"), thresholds=None)


def test_the_run_identity_receipt_is_sealed_once_and_never_rewritten_with_other_content(home):
    out = make_run(home, "a")
    receipt = json.loads((out / "run_identity.json").read_text())
    assert receipt["workload_core_sha256"] == np_.workload_digest(receipt["workload_core"]) and receipt["sealed_before_dispatch"] is True
    first = (out / "run_identity.json").read_bytes()
    assert launch(out)["receipt_sha256"] == hashlib.sha256(first).hexdigest()       # a resumed job: the same record, not a new one
    assert (out / "run_identity.json").read_bytes() == first
    rewrite(out, lambda cfg: cfg["train"].update(lr=0.5))
    with pytest.raises(np_.ProfileError, match="run_identity"):
        launch(out)


def test_a_workload_attached_by_hand_without_a_run_identity_cannot_be_promoted():
    from test_native_profile_workload import raw
    hand = np_.build_profile({k: v for k, v in raw().items() if k != "run_identity"})
    ok = np_.build_profile(raw())
    with pytest.raises(np_.ProfileError, match="run identity"):
        np_.compare_profiles(hand, ok)
    assert np_.compare_profiles(hand, ok, exploratory=True)["same_work"] is False
    with pytest.raises(np_.ProfileError, match="run_identity"):
        np_.build_profile(raw(run_identity={"workload_sha256": "0" * 64, "receipt_sha256": "f" * 64}))


# ---------------------------------------------------------------------------- V9-PT-002: the collector reads what the writers really emit

def test_v9_the_real_adapter_yaml_with_a_run_folder_gives_the_checkpoint_identity_without_an_init_state(home):
    """make_adapter_config writes YAML with a nested run_folder (path, checkpoint_sha256); with no model.init_state that is the only checkpoint identity."""
    prof = produce(home, make_run(home, "a", init_state=False))
    assert prof["workload_source"].startswith("sealed") and len(prof["workload"]["checkpoint_sha256"]) == 64
    wrong = make_run(home, "b", init_state=False, seal=False)
    adapter = yaml.safe_load((wrong / "adapter.yaml").read_text())
    adapter["run_folder"]["checkpoint_sha256"] = "0" * 64
    (wrong / "adapter.yaml").write_text(yaml.safe_dump(adapter))
    with pytest.raises(np_.ProfileError, match="records sha256"):
        launch(wrong)


def test_v9_two_identical_runs_with_different_launch_deadlines_and_output_folders_are_the_same_work(home):
    a = make_run(home, "a", deadline_unix=1000.0)
    b = make_run(home, "b", deadline_unix=2000.0)
    assert matched(produce(home, a), produce(home, b))["same_work"] is True


def test_v9_the_decoder_comes_from_train_sampler_and_a_wrong_label_is_refused(home):
    pol = produce(home, make_run(home, "a", sampler="policy"), decoder="policy")
    g5 = produce(home, make_run(home, "b", sampler="g5_batch"), decoder="g5_batch")
    assert matched(pol, g5)["same_work"] is True                       # the decoder is a permitted difference, not a semantic one
    with pytest.raises(SystemExit, match="train.sampler"):
        produce(home, make_run(home, "c", sampler="policy"), decoder="g5_batch")


def test_v9_a_task_file_with_the_same_ids_and_changed_statements_is_a_different_workload(home):
    a = make_run(home, "a")
    other = home.root / "other_pool.jsonl"
    other.write_text("".join(json.dumps({"id": f"t{i}", "statement": f"CHANGED statement {i}"}) + "\n" for i in range(6)))
    b = make_run(home, "b", seal=False)
    rewrite(b, lambda cfg: cfg["task"].update(tasks=str(other)))
    launch(b)
    measure(b)
    pa, pb = produce(home, a), produce(home, b)
    assert pa["workload"]["task_split_sha256"] != pb["workload"]["task_split_sha256"]
    with pytest.raises(np_.ProfileError, match="task_split_sha256"):
        matched(pa, pb)


# ---------------------------------------------------------------------------- V10-PT-003: sealed before dispatch, verified by the collector

def test_v10_the_profile_names_the_selected_model_not_a_lab_default(home):
    prof = produce(home, make_run(home, "a", model_over={"n_layer": 6, "n_embd": 256, "block_size": 1024, "ke_max_pos": 1024}))
    assert prof["model"]["n_layer"] == 6 and prof["model"]["n_embd"] == 256 and prof["context"] == 1024
    assert prof["valid_vocab_size"] == 1287967 and prof["head_vocab_size"] == 1288064
    default = produce(home, make_run(home, "b"))
    assert default["model"]["n_layer"] == 2 and default["context"] == 512
    with pytest.raises(np_.ProfileError, match="semantic_config_sha256"):
        matched(prof, default)


def test_v10_a_missing_selected_task_file_is_refused_not_replaced_by_a_fixture(home):
    out = make_run(home, "a", seal=False)
    rewrite(out, lambda cfg: cfg["task"].update(tasks=str(home.root / "missing-selected.jsonl")))
    with pytest.raises(np_.ProfileError, match="selected task file is missing"):
        launch(out)
    sealed = make_run(home, "b")
    home.pool.unlink()                                         # the selected pool vanishes after the seal: still no substitute
    with pytest.raises(np_.ProfileError, match="selected task file is missing"):
        produce(home, sealed)


def test_v10_an_input_changed_after_the_seal_but_before_the_first_collection_is_refused(home):
    out = make_run(home, "a")
    home.write_pool([{**r, "statement": r["statement"] + " AFTER METRICS EXIST"} for r in POOL])
    with pytest.raises(np_.ProfileError, match="changed after its identity was sealed.*task_split_sha256"):
        produce(home, out)


def test_v10_an_input_changed_after_a_collection_is_refused(home):
    out = make_run(home, "a")
    produce(home, out)
    (out / "init_state.bin").write_bytes(b"another checkpoint")
    rewrite(out, lambda cfg: cfg["model"].update(init_state_sha256=sha(out / "init_state.bin")))
    with pytest.raises(np_.ProfileError, match="changed after its identity was sealed"):
        produce(home, out)


def test_v10_the_collector_creates_no_identity_and_refuses_a_run_that_was_never_sealed(home):
    out = make_run(home, "a", seal=False)
    measure(out)
    with pytest.raises(np_.ProfileError, match="no sealed run identity"):
        produce(home, out)
    assert not (out / "run_identity.json").exists()


def test_v10_an_identity_cannot_be_created_after_the_measurements_exist(home):
    out = make_run(home, "a", seal=False)
    measure(out)
    with pytest.raises(np_.ProfileError, match="already holds step metrics"):
        launch(out)


def test_v10_a_completion_record_that_does_not_name_the_sealed_identity_is_refused(home):
    out = make_run(home, "a")
    measure(out, bind=False)
    with pytest.raises(np_.ProfileError, match="completion record"):
        produce(home, out)
    other = make_run(home, "b")
    summary = json.loads((other / "summary.json").read_text())
    (other / "summary.json").write_text(json.dumps({**summary, "run_identity_sha256": "0" * 64}))
    with pytest.raises(np_.ProfileError, match="completion record"):
        produce(home, other)


def test_v10_a_sealed_record_edited_by_hand_is_refused(home):
    out = make_run(home, "a")
    doc = json.loads((out / "run_identity.json").read_text())
    doc["workload_core"]["prompt_tokens"] += 1
    (out / "run_identity.json").write_text(json.dumps(doc))
    with pytest.raises(np_.ProfileError, match="digest|completion record"):
        produce(home, out)


def test_v10_identical_content_moved_to_another_host_is_the_same_work(tmp_path):
    one, two = Home(tmp_path / "host1"), Home(tmp_path / "somewhere" / "else" / "host2")
    a, b = produce(one, make_run(one, "run_a")), produce(two, make_run(two, "other_name"))
    assert a["workload_sha256"] == b["workload_sha256"] and matched(a, b)["same_work"] is True


def test_v10_a_key_that_only_looks_like_a_location_is_not_ignored(home):
    """The schema names the location fields it leaves out. A setting whose key ends in dir or path changes the work when it changes."""
    a = produce(home, make_run(home, "a", reward_dir="/data/one"))
    b = produce(home, make_run(home, "b", reward_dir="/data/two"))
    with pytest.raises(np_.ProfileError, match="semantic_config_sha256"):
        matched(a, b)


def test_v10_two_legitimate_decoder_and_control_variants_still_compare(home):
    cells = [produce(home, make_run(home, f"c{i}", sampler=dec, sampler_max_rows=rows, micro_rows=micro, head_checkpoint=ck), decoder=dec)
             for i, (dec, rows, micro, ck) in enumerate([("policy", 128, 1, False), ("g5_batch", 32, 4, True), ("g5_batch", 128, 1, False)])]
    for x in cells[1:]:
        assert matched(cells[0], x)["same_work"] is True


def test_v10_the_job_seals_the_identity_before_the_trainer_runs_and_the_completion_names_it(home, tmp_path, monkeypatch):
    """rl_step seals through rl_job_v1.seal_identity before train.train; run() then writes the sealed receipt's hash into summary.json."""
    import argparse
    import types
    import rl_job_v1 as job
    out = make_run(home, "job", seal=False)
    cfg_path = out / "rl_config.yaml"
    block = {"dictionary_dir": "fixture", "encoder": "fixture", "valid_vocab_size": 1287967, **PINS}
    seen = {}
    fake_np = types.SimpleNamespace(NativeProtocol=types.SimpleNamespace(from_config=lambda *_a: types.SimpleNamespace(pins=dict(PINS))))
    fake_train = types.ModuleType("train")
    fake_train.train = lambda cfg: seen.update(sealed_when_trained=(out / "run_identity.json").is_file()) or {"status": "NO_GO_MIXED_BAND"}
    monkeypatch.setitem(sys.modules, "native_protocol", fake_np)
    monkeypatch.setitem(sys.modules, "train", fake_train)
    monkeypatch.setattr(job, "write_train_config", lambda *a, **k: cfg_path)
    monkeypatch.setattr(job, "adapter_native", lambda a: block)
    monkeypatch.setattr(job, "prompt_lengths", lambda *a, **k: dict(LENGTHS))
    monkeypatch.setattr(job, "install_detector", lambda *a: None)
    a = argparse.Namespace(native_config="native.yaml", rl_tasks=home.pool, tokenizer=None, keep_mask=None, keep_weights_dir=None, stand_in_reward=None, seed=1)
    job.rl_step(a, out, None, None, 0.0, 4)
    assert seen == {"sealed_when_trained": True}
    sealed = json.loads((out / "run_identity.json").read_text())
    assert sealed["pins"] == PINS and sealed["selected_model"]["model"]["n_layer"] == 2
    monkeypatch.setattr(job, "_run", lambda a, o: 0)
    job.run(argparse.Namespace(), out)
    assert json.loads((out / "summary.json").read_text())["run_identity_sha256"] == hashlib.sha256((out / "run_identity.json").read_bytes()).hexdigest()
