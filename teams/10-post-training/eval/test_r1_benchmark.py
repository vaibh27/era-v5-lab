"""CPU tests for the R1 interface (r1_benchmark.py). They take the model config as an input:

    R1_CONFIG=path/to/config.json python -m pytest teams/10-post-training/eval/test_r1_benchmark.py -q -p no:cacheprovider

Without R1_CONFIG they run at the dry-run-2 config (r1_config_dryrun2.json, context 2048). With the production config
TSAI sets on 5 Dec, the same tests check the Stage C ceilings and the run at that sequence length. No model, no
network: the Indic slots resolve from this tree; tool and general need the pinned source files, so they are covered
by `effort_suite.py verify` (see results/r1_benchmark_20261203.md)."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import effort_suite as es  # noqa: E402
import r1_benchmark as r1  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return r1.load_config()


@pytest.fixture(scope="module")
def manifest():
    return r1.load_benchmark()


class CharBackend(es.Backend):
    """One id per character of `label|text`; replies with `reply` and stops."""
    name, template, model_id = "char", "g10", "char"

    def __init__(self, context, reply="<answer>0</answer>"):
        self.context, self.reply = context, reply

    def prompt_ids(self, text, label):
        return [ord(c) for c in f"{label}|{text}"]

    def generate(self, ids, cap, seed, temperature):
        assert len(ids) + cap <= self.context          # the harness never asks for more than the context holds
        body = self.reply[:cap]
        return es.Generation([ord(c) for c in body] + [0], body, "stop:0")

    def count(self, text):
        return len(text)


def test_the_config_names_a_positive_context(cfg):
    assert cfg.context > 0 and cfg.name


def test_a_bad_config_is_refused(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"name": "x", "context": 0}))
    with pytest.raises(ValueError):
        r1.load_config(p)


def test_stage_c_ceilings_at_the_config(cfg):
    for plen in (0, 100, cfg.context // 2):
        for label, c in r1.label_ceilings(cfg, plen).items():
            budget = es.render.EFFORT_BUDGETS[label]
            assert c["cap"] <= max(cfg.context - plen, 0)
            assert c["testable"] == (cfg.context - plen >= budget)
            assert c["cap"] <= budget + r1.REPLY_ALLOWANCE


def test_the_dryrun2_context_tests_only_the_1k_label():
    c = r1.label_ceilings(r1.load_config(r1.DEFAULT_CONFIG), 100)
    assert [k for k, v in c.items() if v["testable"]] == ["1k"]


def test_the_benchmark_slots_are_the_45_new_ones_and_stage_c_holds_6(manifest):
    assert len(r1.benchmark_slots(manifest, "B")) == 45
    assert sorted(r1.benchmark_slots(manifest, "C")) == sorted(
        ["tool_agentic-00", "tool_agentic-01", "general-00", "general-01", "indic-00", "indic-01"])


@pytest.mark.parametrize("stage", ["B", "C"])
def test_plan_and_run_at_the_config(tmp_path, cfg, manifest, stage):
    prompts = r1.benchmark_prompts(manifest, stage=stage, categories=("indic",))
    be = CharBackend(cfg.context)
    caps = r1.plan(manifest, stage, be, prompts, cfg)
    for (slot, label), c in caps.items():
        if c["supported"]:
            assert c["prompt_tokens"] + c["cap"] <= cfg.context
        if stage == "C":
            assert c["supported"] == (cfg.context - c["prompt_tokens"] >= es.render.EFFORT_BUDGETS[label])
    s = r1.run(manifest, stage, be, prompts, cfg, tmp_path)
    assert s["config"] == {"name": cfg.name, "context": cfg.context}
    assert len(s["cells_ran"]) == sum(c["supported"] for c in caps.values())
    assert len(s["cells_ran"]) + len(s["cells_unsupported"]) == len(prompts) * len(es.LABELS)
    recs = [json.loads(x) for x in (tmp_path / f"effort_stage{stage}.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(r["do_not_train"] for r in recs)


def test_a_backend_at_another_context_is_refused(cfg, manifest):
    prompts = r1.benchmark_prompts(manifest, stage="C", categories=("indic",))
    with pytest.raises(r1.ConfigMismatch):
        r1.plan(manifest, "C", CharBackend(cfg.context + 1), prompts, cfg)


def test_the_cli_prints_ceilings_for_a_given_config(tmp_path, capsys):
    p = tmp_path / "prod.json"
    p.write_text(json.dumps({"name": "prod-example", "context": 32768}))
    assert r1.main(["ceilings", "--config", str(p), "--prompt-tokens", "200"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["context"] == 32768
    assert [k for k, v in out["labels"].items() if v["testable"]] == ["1k", "4k", "16k"]


class _DictTok:
    """A tokenizer whose apply_chat_template returns a dict, as transformers 5 does."""
    def apply_chat_template(self, msgs, add_generation_prompt, tokenize):
        return {"input_ids": [5, 6, 7], "attention_mask": [1, 1, 1]}


class _ListTok:
    """A tokenizer whose apply_chat_template returns a list, as transformers 4 does."""
    def apply_chat_template(self, msgs, add_generation_prompt, tokenize):
        return [5, 6, 7]


@pytest.mark.parametrize("tok", [_DictTok(), _ListTok()])
def test_hf_prompt_ids_are_token_ids_on_both_transformers_return_types(tok):
    be = es.HFBackend.__new__(es.HFBackend)   # no model load
    be.tok = tok
    assert be.prompt_ids("x", "1k") == [5, 6, 7]


def test_the_report_counts_ran_unsupported_and_correct():
    import r1_report
    base = {"category": "indic", "requested_effort": "4k", "enforced_cap": 5120}
    recs = [dict(base, ran=True, generated_tokens=10, wall_s=1.0, censored=False, functional={"success": 1}),
            dict(base, ran=True, generated_tokens=30, wall_s=1.0, censored=True, functional={"success": 0}),
            dict(base, ran=False)]
    (r,) = r1_report.rows(recs)
    assert (r["ran"], r["unsupported"], r["correct"], r["checked"], r["censored"]) == (2, 1, 1, 2, 1)
    assert r["median_tokens"] == 20 and r["tok_s"] == 20.0


def test_run_applies_the_suites_fixed_format_lines_by_default(tmp_path, cfg, manifest, monkeypatch):
    seen = {}

    def fake_run_stage(m, stage, backend, prompts, out, checkers, why, instructions, *a, **k):
        seen.update(instructions)
        return {"manifest_sha256": m["manifest_sha256"], "cells_ran": [], "cells_unsupported": []}

    monkeypatch.setattr(es, "run_stage", fake_run_stage)
    prompts = r1.benchmark_prompts(manifest, stage="C", categories=("indic",))
    r1.run(manifest, "C", CharBackend(cfg.context), prompts, cfg, tmp_path)
    assert seen["api_call"] == es.DEFAULT_INSTRUCTIONS["api_call"]
    assert seen["answer_key"] == es.DEFAULT_INSTRUCTIONS["answer_key"]


def test_benchmark_prompts_passes_the_math_answer_reader(manifest, monkeypatch):
    seen = {}
    monkeypatch.setattr(es, "load_checkers", lambda d, execute_code: ({}, {}, "LAST_BOXED"))
    monkeypatch.setattr(es, "resolve_prompts", lambda m, dirs, **k: seen.update(k) or {})
    r1.benchmark_prompts(manifest, {}, stage="C", categories=("math",))
    assert seen["last_boxed"] == "LAST_BOXED"
