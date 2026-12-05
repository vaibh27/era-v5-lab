"""T10 R1: the post-training benchmark beyond the effort suite (tool, Indic and general slots, and Stage C).

Standalone module. The review repository holds no evaluation file, so this is the interface TSAI ports into the
production tree. It wraps `effort_suite.py` (same manifest format, checkers, records and `do_not_train` marks) and
adds one thing: every plan and run takes a model config, so the same call runs at the production size and sequence
length the moment TSAI sets them (Saturday 5 Dec briefing).

Interface
    ModelConfig(name, context)                  context = the sequence length the model serves (prompt + reply)
    load_config(path=None) -> ModelConfig       path, else $R1_CONFIG, else r1_config_dryrun2.json
    load_benchmark(manifest_path=None) -> dict  the sealed v3 manifest (100 resolved slots)
    benchmark_prompts(manifest, source_dirs, stage, categories) -> {slot: Prompt}
    label_ceilings(config, prompt_tokens, reply_allowance) -> {label: {cap, testable, note}}
    plan(manifest, stage, backend, prompts, config, ...) -> {(slot, label): cap plan}
    run(manifest, stage, backend, prompts, config, out_dir, ...) -> summary dict

Stage C rule (unchanged from effort_suite.plan_caps): ceiling = label budget + reply allowance, bounded by the
context. A label whose budget does not fit next to the prompt is recorded as unsupported, never run at a smaller cap.

CLI
    python r1_benchmark.py ceilings [--config FILE] [--prompt-tokens N]
    python r1_benchmark.py run --stage B|C --backend hf --model DIR [--config FILE] --out DIR \
        [--categories tool_agentic,general,indic] [--source-dir qasc=DIR --source-dir api_bank=DIR] \
        [--instruction api_call=FILE --instruction answer_key=FILE] [--execute-code]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import effort_suite as es  # noqa: E402

V3_MANIFEST = HERE / "effort_manifest_v3_proposed.json"
DEFAULT_CONFIG = HERE / "r1_config_dryrun2.json"
NEW_CATEGORIES = ("tool_agentic", "general", "indic")
REPLY_ALLOWANCE = 1024


class ConfigMismatch(ValueError):
    """The backend does not serve the context the config names."""


@dataclass(frozen=True)
class ModelConfig:
    name: str
    context: int

    def __post_init__(self):
        if int(self.context) <= 0:
            raise ValueError(f"{self.name}: context must be positive, got {self.context}")


def load_config(path: str | Path | None = None) -> ModelConfig:
    p = Path(path or os.environ.get("R1_CONFIG") or DEFAULT_CONFIG)
    d = json.loads(p.read_text(encoding="utf-8"))
    return ModelConfig(str(d["name"]), int(d["context"]))


def load_benchmark(manifest_path: str | Path | None = None) -> dict:
    return es.load_manifest(Path(manifest_path or V3_MANIFEST))


def benchmark_slots(manifest: dict, stage: str, categories=NEW_CATEGORIES) -> list[str]:
    keep = es._category_slots(manifest, ",".join(categories)) if categories else None
    return [s for s in es.stage_slots(manifest, stage) if keep is None or s in keep]


def benchmark_prompts(manifest: dict, source_dirs: dict | None = None, stage: str = "B",
                      categories=NEW_CATEGORIES, verify_files: bool = True,
                      checker_dir: str | Path | None = None) -> dict:
    """Resolve and hash-check the prompts. Math reference answers come from rl-data/math_check.last_boxed, as in
    `effort_suite.py run`; without math-verify a math slot has no answer and scores None (never 0)."""
    dirs = {k: Path(v) for k, v in (source_dirs or {}).items()}
    _, _, last_boxed = es.load_checkers(Path(checker_dir or es.TEAM / "rl-data"), execute_code=False)
    return es.resolve_prompts(manifest, dirs, verify_files=verify_files, last_boxed=last_boxed,
                              slots=benchmark_slots(manifest, stage, categories))


def label_ceilings(config: ModelConfig, prompt_tokens: int = 0,
                   reply_allowance: int = REPLY_ALLOWANCE) -> dict[str, dict]:
    """Stage C ceiling per label at this config, before any model is loaded."""
    out = {}
    for label in es.LABELS:
        budget = es.render.EFFORT_BUDGETS[label]
        cap = min(budget + reply_allowance, config.context - prompt_tokens)
        testable = cap >= budget
        out[label] = {"budget": budget, "cap": max(cap, 0), "testable": testable,
                      "note": None if cap == budget + reply_allowance else
                      (f"bounded by context {config.context} to {cap}" if testable else
                       f"context {config.context} cannot hold prompt {prompt_tokens} + budget {budget}")}
    return out


def default_instructions() -> dict:
    """The suite's fixed harness lines (answer_key, api_call), exactly as `effort_suite.py run` applies them."""
    return es._instructions([])


def _check(backend: es.Backend, config: ModelConfig) -> None:
    if int(backend.context) != config.context:
        raise ConfigMismatch(f"backend {backend.name} serves context {backend.context}; "
                             f"config {config.name} says {config.context}")


def plan(manifest: dict, stage: str, backend: es.Backend, prompts: dict, config: ModelConfig,
         instructions: dict | None = None, reply_allowance: int = REPLY_ALLOWANCE) -> dict:
    _check(backend, config)
    cells = [c for c in es.iter_matrix(manifest, stage) if c.slot in prompts]
    ins = default_instructions() if instructions is None else instructions
    return es.plan_caps(backend, prompts, cells, stage, ins, reply_allowance)


def run(manifest: dict, stage: str, backend: es.Backend, prompts: dict, config: ModelConfig, out_dir: str | Path,
        checker_dir: str | Path | None = None, execute_code: bool = False, instructions: dict | None = None,
        temperature: float = 0.0, reply_allowance: int = REPLY_ALLOWANCE) -> dict:
    _check(backend, config)
    checkers, why, _ = es.load_checkers(Path(checker_dir or es.TEAM / "rl-data"), execute_code=execute_code)
    ins = default_instructions() if instructions is None else instructions
    s = es.run_stage(manifest, stage, backend, prompts, Path(out_dir), checkers, why, ins,
                     temperature, reply_allowance, only_slots=set(prompts))
    s["config"] = {"name": config.name, "context": config.context}
    (Path(out_dir) / f"r1_config_stage{stage}.json").write_text(json.dumps(s["config"]) + "\n", encoding="utf-8")
    return s


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("ceilings", help="Stage C ceiling per label at a config (no model)")
    c.add_argument("--config")
    c.add_argument("--prompt-tokens", type=int, default=0)
    c.add_argument("--reply-allowance", type=int, default=REPLY_ALLOWANCE)
    r = sub.add_parser("run", help="run a stage on the new categories at a config")
    r.add_argument("--config")
    r.add_argument("--manifest")
    r.add_argument("--stage", choices=["A", "B", "C"], default="B")
    r.add_argument("--categories", default=",".join(NEW_CATEGORIES))
    r.add_argument("--source-dir", action="append", default=[])
    r.add_argument("--backend", choices=["hf", "team5"], default="hf")
    r.add_argument("--model")
    r.add_argument("--adapter-config")
    r.add_argument("--device", default="auto")
    r.add_argument("--out", required=True)
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--reply-allowance", type=int, default=REPLY_ALLOWANCE)
    r.add_argument("--instruction", action="append", default=[],
                   help="checker=FILE: a team-written format line added to that checker's prompts (sha256 recorded)")
    r.add_argument("--execute-code", action="store_true",
                   help="score code slots with rl-data/stdio_check.py (Docker sandbox, no network); off by default")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.cmd == "ceilings":
        print(json.dumps({"config": cfg.name, "context": cfg.context,
                          "labels": label_ceilings(cfg, a.prompt_tokens, a.reply_allowance)}))
        return 0
    m = load_benchmark(a.manifest)
    cats = tuple(x for x in a.categories.split(",") if x)
    prompts = benchmark_prompts(m, es._dirs(a.source_dir), a.stage, cats)
    if a.backend == "hf":
        if not a.model:
            raise SystemExit("--backend hf needs --model")
        backend: es.Backend = es.HFBackend(a.model, a.device, cfg.context)
    else:
        if not a.adapter_config:
            raise SystemExit("--backend team5 needs --adapter-config")
        backend = es.TeamFiveBackend(a.adapter_config, "cpu" if a.device == "auto" else a.device)
    s = run(m, a.stage, backend, prompts, cfg, a.out, execute_code=a.execute_code,
            instructions=es._instructions(a.instruction),
            temperature=a.temperature, reply_allowance=a.reply_allowance)
    print(json.dumps({"stage": a.stage, "config": s["config"], "manifest_sha256": s["manifest_sha256"],
                      "cells_ran": len(s["cells_ran"]), "cells_unsupported": len(s["cells_unsupported"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
