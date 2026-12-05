"""The GRPO comparison's report reproduces the note's numbers from the committed evidence, and the three arms differ
only in their method settings (CPU, no Modal, no network)."""
import ast
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("grpo_compare_report", HERE / "report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def arm_config():
    """modal_app.arm_config without importing modal (the module builds a Modal image at import)."""
    tree = ast.parse((HERE / "modal_app.py").read_text())
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == "arm_config")
            or (isinstance(n, ast.Assign) and {t.id for t in n.targets if isinstance(t, ast.Name)} & {"MODEL", "WEIGHTS"})]
    ns = {}
    exec(compile(ast.Module(keep, []), "modal_app.py", "exec"), ns)  # noqa: S102
    return ns["arm_config"]


def test_arms_differ_only_in_method_settings():
    cfg = {arm: arm_config()(arm, 40, 1234, 64, 8, 1024, "/h", 10, 2, f"/out/{arm}", 1.0e-4, full_lr=5.0e-6)
           for arm in report.ARMS}
    for arm in ("lora", "dt"):
        a, b = json.loads(json.dumps(cfg["full"])), json.loads(json.dumps(cfg[arm]))
        for c in (a, b):
            c.pop("out_dir")
            for k in ("lr", "lora", "dt"):
                c["train"].pop(k, None)
        assert a == b, arm
    assert cfg["full"]["train"]["lr"] == 5.0e-6 and cfg["lora"]["train"]["lr"] == 1.0e-4
    assert cfg["dt"]["train"]["lr"] == 3.0e-4 and cfg["dt"]["train"]["dt"]["alpha_steps"] == 40


def test_committed_configs_match_arm_config():
    # the YAMLs the arms actually ran with = arm_config for the same arguments, apart from run paths
    for arm in report.ARMS:
        ran = report.load(report.EVIDENCE)[arm]["cfg"]
        want = arm_config()(arm, 40, 1234, 64, 8, 1024, "/h", 10, 2, "/o", 1.0e-4, full_lr=5.0e-6)
        for c in (ran, want):
            c.pop("out_dir")
            c["task"].pop("train_ids"), c["task"].pop("heldout_ids")
            for k in ("state_dir", "state_every", "deadline_unix"):
                c["train"].pop(k, None)
        assert ran == want, arm


def test_paired_rows_must_cover_the_same_steps():
    a = [{"step": 1, "train_reward": 0.5}, {"step": 2, "train_reward": 0.5}]
    for b in ([{"step": 1, "train_reward": 0.5}],                                    # a step missing
              [{"step": 1, "train_reward": 0.5}, {"step": 3, "train_reward": 0.5}]):  # same length, other steps
        with pytest.raises(ValueError):
            report.paired_diff(a, b, 1, 3)


def test_report_prints_the_notes_numbers(tmp_path, capsys):
    train_ids = (report.EVIDENCE / "train_ids_screened.txt").read_text().split()
    drop = tmp_path / "drop.json"
    drop.write_text(json.dumps({"flagged_docs": [{"doc_id": train_ids[0], "item_ids": ["math:test:1"]},
                                                 {"doc_id": "not-in-our-sets", "item_ids": ["mmlu_pro:test:2"]}]}))
    report.main(["--v3-drop-list", str(drop)])
    out = capsys.readouterr().out
    for line in ("full: 0: 2.5%, 10: 3.9%, 20: 7.0%, 30: 6.2%, 40: 7.0% | change +4.5 pt (+1.8 to +7.4), excludes 0: True",
                 "lora: 0: 2.5%, 10: 3.9%, 20: 4.1%, 30: 5.5%, 40: 4.3% | change +1.8 pt (-0.2 to +3.9), excludes 0: False",
                 "dt: 0: 2.3%, 10: 2.5%, 20: 3.1%, 30: 3.7%, 40: 3.5% | change +1.2 pt (-0.8 to +3.1), excludes 0: False",
                 "problems solved at least once across the five checkpoints: full 54, lora 48, dt 46 of 256",
                 "a true change would be caught 80% of the time only from about 4.1 pt",
                 "full: steps 1-10 / 11-20 / 21-30 / 31-40: 18.6% / 29.1% / 34.4% / 36.2% | climb (31-40 minus 1-10) +17.6 pt,"
                 " 31-40 minus step 1 +22.7 pt",
                 "lora: step 1 0.00079; by 10-step block 0.00073 / 0.00059 / 0.00059 / 0.00065",
                 "dt vs full, per kept token: old log-probs 36.3% less, update 47.3% less, old log-probs + update + sync 44.5% less",
                 "lora vs full, per kept token: old log-probs 16.3% more, update 11.8% less, old log-probs + update + sync 5.2% less",
                 "full - lora: steps 1-10 +3.9 pt (+2.1 to +6.1), steps 31-40 +6.2 pt (+4.2 to +8.4), gap grew +2.3 pt (-0.7 to +5.2)",
                 "dt - lora: steps 1-10 -2.4 pt (-3.3 to -1.3), steps 31-40 -14.3 pt (-15.8 to -13.0), gap grew -11.9 pt (-13.7 to -10.3)",
                 "full - dt: steps 1-10 +6.3 pt (+4.1 to +8.5), steps 31-40 +20.5 pt (+17.8 to +23.4), gap grew +14.2 pt (+10.8 to +17.8)",
                 "step-1 rollouts identical in full and lora (same base, prompts, seed): True",
                 "lora vs full: step time 21.0% more, update 14.5% more, old log-probs + update + sync 21.4% more, peak memory 47.5% less",
                 "dt vs full: step time 9.9% less, update 34.2% less, old log-probs + update + sync 31.0% less, peak memory 36.2% less",
                 "13.1 MB as a packed bitmap, 0.78 MB as int32 indices of the 195,195 deleted weights",
                 "end: 195,195 of 104,595,456 gate weights deleted = 0.1866% (0.0395% of all 494,032,768 weights)",
                 "45,470 to deleted, 42,405 back; net +3,065",
                 "lora: ok True | 0.0007 / 14.5401 / 0.0079 / 0.0011 | unsynced/synced 1,829x, synced/before 11.4x",
                 "rerun1 per arm: full 1.53 (1.37 h), lora 1.79 (1.60 h), dt 1.37 (1.22 h)",
                 "all runs: 4.68, of which 0.00 estimated",
                 "train_ids_screened.txt (437): 1 flagged, benchmarks ['math']",
                 "heldout_ids.txt (256): 0 flagged",
                 "full - lora by 10-step block: +3.9 / +7.7 / +8.4 / +6.2 pt",
                 "dt - lora by 10-step block: -2.4 / -6.0 / -11.0 / -14.3 pt",
                 "a fresh draw at step 1 gives 13.5% (full FT and LoRA)",
                 "full: cut off at max_new 26.2% -> 0.8%, mean tokens 635 -> 360; score among finished answers if cut-off"
                 " answers scored 0: 3.4% -> 7.1%; finishing more often accounts for +0.9 to +1.8 pt of the +4.5 pt",
                 "lora: cut off at max_new 26.2% -> 3.7%, mean tokens 635 -> 501; score among finished answers if cut-off"
                 " answers scored 0: 3.4% -> 4.5%; finishing more often accounts for +0.8 to +1.0 pt of the +1.8 pt",
                 "(dt_live_share): step 1 5.07%, step 10 0.64%, step 40 0.18%; alpha 1,225 -> 10,000",
                 "by totals (sum of method time over sum of kept tokens): lora vs full 1.2% less, dt vs full 45.0% less",
                 "full: step 1 100.00%, step 40 100.00%", "lora: step 1 50.00%, step 40 100.00%",
                 "dt: step 1 8.81%, step 40 0.24%",
                 "step 1 23%, step 40 91%, min 23% (floor 50%)",
                 "fp32 master copies of the trained values: full 494,032,768, lora 2,199,552, dt 0",
                 "full 10,298 tok/s, lora 9,954 tok/s, dt 10,971 tok/s; highest / lowest 1.102",
                 "per-step flips by 10-step block: 59,771 / 19,810 / 6,639 / 1,655 (68% in steps 1-10)",
                 "full: kl 0: 0.0000, 10: 0.0213, 20: 0.0545, 30: 0.1009, 40: 0.1488 | cut off at max_new 26.2%, 11.3%,"
                 " 5.5%, 2.7%, 0.8%",
                 "cut off at max_new 27.0%, 22.3%, 25.4%, 23.6%, 24.2%",
                 "cut off at max_new 26.2%, 22.7%, 13.1%, 8.2%, 3.7%"):
        assert line in out, line
    assert out.count("ok True") == 3


def test_forgetting_refuses_reports_that_measured_different_things(tmp_path, capsys):
    for f in list(report.EVIDENCE.glob("forget_*.json")) + [report.EVIDENCE / "forgetting_models.txt"]:
        (tmp_path / f.name).write_text(f.read_text())
    report.forgetting(tmp_path)  # the committed reports agree with each other and with the built models
    out = capsys.readouterr().out
    for line in ("base: 0.9154",
                 "full: 0.9255, change +0.0102 (+1.11%)",
                 "lora: 0.9168, change +0.0014 (+0.16%)",
                 "dt: 0.9170, change +0.0016 (+0.17%) | groups english +0.0008, code +0.0008, indic_mean +0.0019",
                 "15 of 15 slices up, from ml +0.0003 to or +0.0052 | no forgetting by the 0.05 rule",
                 "15 of 15 slices up, from kn +0.0009 to or +0.0249 | no forgetting by the 0.05 rule"):
        assert line in out, line
    for key, value in (("heldout_sha256", "0" * 64), ("tokenizer_sha256", "2" * 64), ("device", "mps"),
                       ("model_safetensors_sha256", "1" * 64)):
        r = json.loads((report.EVIDENCE / "forget_dt.json").read_text())
        (r["forgetting"] if key == "heldout_sha256" else r)[key] = value
        (tmp_path / "forget_dt.json").write_text(json.dumps(r))
        with pytest.raises(ValueError, match="forget_dt.json"):
            report.forgetting(tmp_path)
    r = json.loads((report.EVIDENCE / "forget_dt.json").read_text())  # a rise past the limit is called forgetting
    r["forgetting"]["bpb_all"] += 0.06
    (tmp_path / "forget_dt.json").write_text(json.dumps(r))
    capsys.readouterr()
    report.forgetting(tmp_path)
    dt_line = capsys.readouterr().out.split("\n  dt: ")[1].splitlines()[0]
    assert dt_line.startswith("0.9770, change +0.0616") and dt_line.endswith("| FORGETTING by the 0.05 rule"), dt_line


def test_report_equals_the_committed_output_up_to_the_team_9_check(capsys):
    # the whole report, not a list of lines: any changed number or label shows here
    report.main([])
    out = capsys.readouterr().out
    want = (report.EVIDENCE / "report_output.txt").read_text()
    assert out.rstrip("\n") == want.split("\n== Team 9 v3 check")[0].rstrip("\n")


def test_split_evidence_rebuilds_the_committed_files(tmp_path):
    spec = importlib.util.spec_from_file_location("split_evidence", HERE / "split_evidence.py")
    split = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(split)
    ev = report.EVIDENCE
    arms = {}
    for arm in report.ARMS:
        call = json.loads((ev / f"rerun1_{arm}_call.json").read_text())
        arms[arm] = {**call, "summary": (ev / f"rerun1_{arm}_summary.json").read_text(),
                     "metrics": (ev / f"rerun1_{arm}_metrics.jsonl").read_text(),
                     "evals": (ev / f"rerun1_{arm}_evals.jsonl").read_text()}
    collected = tmp_path / "rerun1.json"
    collected.write_text(json.dumps({"run_id": "rerun1", "arms": arms}))
    out = tmp_path / "out"
    split.main([str(collected), str(out), "--ledger", str(ev / "spend.jsonl")])
    for f in out.iterdir():
        assert f.read_bytes() == (ev / f.name).read_bytes(), f.name
    assert len(list(out.iterdir())) == 13  # 4 files per arm and the ledger
    arms["lora"]["returncode"] = 1  # an arm that did not finish is refused, not written down as a result
    collected.write_text(json.dumps({"run_id": "rerun1", "arms": arms}))
    with pytest.raises(ValueError, match="lora"):
        split.main([str(collected), str(tmp_path / "bad")])
