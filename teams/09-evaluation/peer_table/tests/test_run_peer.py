"""Tests for run_peer.py on made-up items (tests/synth/*.jsonl), so no benchmark item is needed (eval firewall).

    python -m pytest teams/09-evaluation/peer_table/tests -q

The plumbing tests use a fake model. The backend test (both backends give the same log-probabilities on one model)
needs a Hugging Face model and its GGUF; it runs only when PEER_TEST_GGUF is set:

    PEER_TEST_GGUF=<SmolLM2-135M f32 .gguf> PEER_TEST_MODEL=HuggingFaceTB/SmolLM2-135M \\
    PEER_TEST_REVISION=93efa2f097d58c2a74874c7e644dbc9b0cee75a2 python -m pytest teams/09-evaluation/peer_table/tests -q
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "harness_lab"))   # lm_eval_lab, as run_peer.py imports it
pytest.importorskip("lm_eval")   # run_peer imports lm-eval through lm_eval_lab: skip this file where it is not installed
import run_peer  # noqa: E402
from lm_eval.api.model import LM  # noqa: E402

SYNTH = HERE / "synth"
REV = "0" * 40
QUESTIONS = [json.loads(line)["question"] for f in ("test.jsonl", "train.jsonl") for line in open(SYNTH / f)]

TASK_YAML = """task: {name}
dataset_path: json
dataset_kwargs:
  data_files:
    test: {test}
    train: {train}
test_split: test
fewshot_split: train
output_type: multiple_choice
doc_to_text: "Question: {{{{question}}}}\\nAnswer:"
doc_to_choice: "{{{{choices}}}}"
doc_to_target: answer
metric_list:
  - metric: acc
  - metric: acc_norm
"""


def write_tasks(folder: Path, names) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / f"{name}.yaml").write_text(TASK_YAML.format(name=name, test=SYNTH / "test.jsonl",
                                                              train=SYNTH / "train.jsonl"))
    return folder


def lab_config(tmp: Path) -> Path:
    """An eval_lab_v1-shaped config over two made-up tasks: a 'limit' group and a 5-shot 'spec' group."""
    tasks = write_tasks(tmp / "tasks", ["synth_a", "synth_b"])
    spec = tmp / "spec.json"
    spec.write_text(json.dumps({"tasks": {"synth_b": {"doc_ids": [0, 2, 4, 6]}}}))
    sha = hashlib.sha256(spec.read_bytes()).hexdigest()
    cfg = {"version": "test", "labels": {"diagnostic": "diagnostic, not cleared for contamination",
                                         "freeze": "freeze set (guard)"},
           "spec": {"path": str(spec), "sha256": sha}, "lm_eval_version": "0.4.13",
           "lm_eval_task_dirs": [str(tasks)],
           "groups": [{"name": "mini", "profile": "mini", "items": "limit",
                       "seed": {"random": 42, "numpy": 42, "torch": 42, "fewshot": 42},
                       "tasks": [{"task": "synth_a", "num_fewshot": 0, "limit": 5, "role": "freeze", "primary": "acc"}]},
                      {"name": "code_indic", "profile": "code_indic", "items": "spec",
                       "seed": {"random": 0, "numpy": 1234, "torch": 1234, "fewshot": 1234},
                       "tasks": [{"task": "synth_b", "num_fewshot": 5, "role": "diagnostic", "primary": "acc"}]}]}
    path = tmp / "cfg.yaml"
    path.write_text(json.dumps(cfg))   # JSON is valid YAML
    return path


class FakeLM(LM):
    """Deterministic: the shortest continuation wins. Counts the requests it scores."""

    def __init__(self):
        super().__init__()
        self.requests = 0

    def loglikelihood(self, requests, disable_tqdm=False):
        self.requests += len(requests)
        return [(-float(len(r.args[1])), False) for r in requests]

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        raise NotImplementedError

    def generate_until(self, requests, disable_tqdm=False):
        raise NotImplementedError


@pytest.fixture
def fake(monkeypatch):
    lms = []

    def build(a):
        lms.append(FakeLM())
        return lms[-1], {"backend": "fake", "format": "fp32", "dtype": "float32"}

    monkeypatch.setattr(run_peer, "build_lm", build)
    return lms


def run(out: Path, cfg: Path, *extra) -> None:
    assert run_peer.main(["--model", "test/fake", "--revision", REV, "--backend", "hf", "--out", str(out),
                          "--eval-config", str(cfg), *extra]) == 0


def test_lab_records_items_and_restart(tmp_path, fake):
    cfg, out = lab_config(tmp_path), tmp_path / "out" / "fake.json"
    run(out, cfg)
    doc = json.loads(out.read_text())
    recs = {(r["task"], r["metric"]): r for r in doc["records"]}
    assert set(recs) == {("synth_a", "acc"), ("synth_a", "acc_norm"), ("synth_b", "acc"), ("synth_b", "acc_norm")}
    a, b = recs[("synth_a", "acc")], recs[("synth_b", "acc")]
    assert (a["n_items"], a["item_set"], a["num_fewshot"], a["profile"]) == (5, "limit:5", 0, "mini")
    assert (b["n_items"], b["num_fewshot"], b["profile"]) == (4, 5, "code_indic")
    assert b["item_set"] == "spec:" + hashlib.sha256((tmp_path / "spec.json").read_bytes()).hexdigest()
    assert a["seed"] == {"random": 42, "numpy": 42, "torch": 42, "fewshot": 42}
    assert b["notes"][0] == "diagnostic, not cleared for contamination" and a["notes"][0] == "freeze set (guard)"
    assert a["model_revision"] == REV and a["checkpoint"] is None and "raw" not in a

    # the shortest answer wins with FakeLM: test items 0..4 have their shortest choice right for ids 0, 4
    tests = [json.loads(line) for line in open(SYNTH / "test.jsonl")]
    shortest_right = [min(range(4), key=lambda k: len(" " + t["choices"][k])) == t["answer"] for t in tests]
    assert a["value"] == round(100 * sum(shortest_right[:5]) / 5, 2)
    assert b["value"] == round(100 * sum(shortest_right[i] for i in (0, 2, 4, 6)) / 4, 2)

    # per-item rows: item-free, one per item, the score they add up to
    items = [json.loads(line) for line in open(out.with_name(out.name + ".items.jsonl"))]
    assert all(set(r) <= {"task", "doc_id", "filter", "acc", "acc_norm"} for r in items)
    assert sorted(r["doc_id"] for r in items if r["task"] == "synth_b") == [f"synth_b/{i}" for i in (0, 2, 4, 6)]
    assert sum(r["acc"] for r in items if r["task"] == "synth_a") == sum(shortest_right[:5])
    for f in out.parent.iterdir():
        text = f.read_text()
        assert not any(q in text for q in QUESTIONS), f"item text in {f.name}"

    # restart: same arguments, nothing scored again, same file
    first = out.read_bytes()
    run(out, cfg)
    assert len(fake) == 1, "a finished run must not load the model again"
    assert out.read_bytes() == first


def test_restart_after_a_crash_keeps_finished_tasks(tmp_path, fake, monkeypatch):
    cfg, out = lab_config(tmp_path), tmp_path / "out" / "fake.json"
    import lm_eval_lab

    original = lm_eval_lab.records_for

    def crash_on_b(entry, *args, **kwargs):
        if entry["task"] == "synth_b":
            raise RuntimeError("killed")
        return original(entry, *args, **kwargs)

    monkeypatch.setattr(lm_eval_lab, "records_for", crash_on_b)
    with pytest.raises(RuntimeError):
        run(out, cfg)
    state = json.loads(out.with_name(out.name + ".state.json").read_text())
    assert {r["task"] for r in state["records"]} == {"synth_a"}
    monkeypatch.setattr(lm_eval_lab, "records_for", original)
    run(out, cfg)
    assert fake[1].requests == 4 * 4, "the second run scores only synth_b (4 items x 4 choices)"
    assert {r["task"] for r in json.loads(out.read_text())["records"]} == {"synth_a", "synth_b"}


def test_new_arguments_start_over(tmp_path, fake):
    cfg, out = lab_config(tmp_path), tmp_path / "out" / "fake.json"
    run(out, cfg)
    run(out, cfg, "--note", "second run")
    assert len(fake) == 2
    assert all("second run" in r["notes"] for r in json.loads(out.read_text())["records"])


def test_check_profile_full_split_and_arc_average(tmp_path, fake, monkeypatch):
    tasks = write_tasks(tmp_path / "check_tasks", ["arc_easy", "arc_challenge"])
    monkeypatch.setattr(run_peer, "CHECK_TASK_DIRS", [str(tasks)])
    cfg, out = lab_config(tmp_path), tmp_path / "out" / "check.json"
    run(out, cfg, "--profile", "check", "--check-tasks", "arc_easy", "arc_challenge")
    recs = {(r["task"], r["metric"]): r for r in json.loads(out.read_text())["records"]}
    e, c, avg = recs[("arc_easy", "acc_norm")], recs[("arc_challenge", "acc_norm")], recs[("arc_average", "acc_norm")]
    assert e["item_set"] == "full" and e["n_items"] == 8 and e["profile"] == "check" and e["num_fewshot"] == 0
    assert e["seed"] == run_peer.CHECK_SEED
    assert avg["derived_from"] == ["arc_easy", "arc_challenge"] and avg["primary"] and avg["n_items"] == 16
    assert avg["value"] == round((e["value"] + c["value"]) / 2, 2)
    assert e["notes"][0].startswith("matched-setting run") and "not cleared for contamination" in e["notes"][0]


def test_arc_average_matches_the_repo_record():
    """results/eval_mini_v1.json: SmolLM2-1.7B arc_average acc_norm 60.34, stderr 0.86, from 73.32 and 47.35."""
    base = {"metric": "acc_norm", "n_items_total": None}
    recs = [dict(base, task="arc_easy", raw=73.3207, stderr=0.91, n_items=2376),
            dict(base, task="arc_challenge", raw=47.3549, stderr=1.46, n_items=1172)]
    (avg,) = run_peer.arc_average(recs)
    assert (avg["value"], avg["stderr"], avg["n_items"]) == (60.34, 0.86, 3548)


def test_revision_must_be_a_full_sha(tmp_path):
    with pytest.raises(SystemExit):
        run_peer.main(["--model", "m", "--revision", "main", "--backend", "hf", "--out", str(tmp_path / "x.json")])


@pytest.mark.skipif(not os.environ.get("PEER_TEST_GGUF"), reason="needs PEER_TEST_GGUF (see the module docstring)")
def test_hf_and_gguf_backends_agree(tmp_path):
    """The two backends must give the same log-probabilities for the same model (f32 GGUF vs HF fp32)."""
    import argparse

    from lm_eval.api.instance import Instance

    model, rev = os.environ["PEER_TEST_MODEL"], os.environ["PEER_TEST_REVISION"]
    common = dict(model=model, revision=rev, dtype="float32", batch_size="1", parallelize=False, max_length=None,
                  n_ctx=2048, n_gpu_layers=0, gguf_sha256=None)
    hf, hf_info = run_peer.build_lm(argparse.Namespace(backend="hf", gguf=None, format=None, **common))
    gg, gg_info = run_peer.build_lm(argparse.Namespace(backend="gguf", gguf=Path(os.environ["PEER_TEST_GGUF"]),
                                                       format="f32", **common))
    tests = [json.loads(line) for line in open(SYNTH / "test.jsonl")]
    reqs = [Instance(request_type="loglikelihood", doc={}, arguments=(f"Question: {t['question']}\nAnswer:", " " + c),
                     idx=0) for t in tests for c in t["choices"]]
    a = [x[0] for x in hf.loglikelihood(reqs, disable_tqdm=True)]
    b = [x[0] for x in gg.loglikelihood(reqs, disable_tqdm=True)]
    worst = max(abs(x - y) for x, y in zip(a, b))
    print(f"\n{len(reqs)} requests; adds BOS: HF {hf_info['adds_bos']}, GGUF {gg_info['adds_bos']}; "
          f"largest log-probability gap {worst:.5f} nats")
    assert hf_info["adds_bos"] == gg_info["adds_bos"]
    assert worst < 0.05, f"largest log-probability gap {worst:.4f} nats"   # Team 12's guard tolerance (TOL)
