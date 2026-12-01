#!/usr/bin/env python3
"""Peer table (Team 9 lead addition 7): score one open model on the tasks Team 9 reports for a lab checkpoint.

    # a model that fits the GPU: lm-eval's own Hugging Face class, fp32 (a T4 has no native bf16)
    python run_peer.py --model HuggingFaceTB/SmolLM3-3B-Base --revision d78a42f79198603e614095753484a04c10c2b940 \\
        --backend hf --tier AB --out out/smollm3-3b-base.fp32.json

    # a GGUF file (the 30B models), through Team 12's in-process llama.cpp class
    python run_peer.py --model Qwen/Qwen3-30B-A3B-Base --revision 1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9 \\
        --backend gguf --gguf Qwen3-30B-A3B-Base-Q6_K.gguf --format Q6_K --tier AB --out out/qwen3-30b-a3b-base.Q6_K.json

    # runs in a publisher's setting (full split, the publisher's shots), for the published-number comparison
    python run_peer.py ... --profile check --check-tasks mmlu_5shot

Same harness as the lab checkpoint: the task list, items, shots and seeds are those of harness_lab/eval_lab_v1.yaml,
and they are run by harness_lab/lm_eval_lab.py's own evaluate_group() and turned into eval-mini v1 records by its
records_for(), the code the watcher uses on our checkpoints (run_lab_ckpt.py --scorer lm_eval_lab:team5). Only the
object that turns a request into a log-probability changes: lm-eval's HFLM here, Team 5's model class there.

Outputs (no item text, firewall/eval_firewall.md section 2):
  <out>              eval-mini v1 file (results/eval_mini_v1_schema.md), checked with check(doc, 0)
  <out>.items.jsonl  one row per item: task, doc_id, filter, metric values (for paired comparisons)
  <out>.state.json   tasks done so far; a rerun with the same arguments skips them (restartable)
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import logging
import math
import os
import platform
import subprocess
import sys
import time
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent                                                   # teams/09-evaluation
LAB = TEAM / "harness_lab"
GGUF_LM = TEAM.parent / "12-quantization" / "eval_mini"              # llamacpp_lm.py

# Runs in a publisher's setting: full split, the publisher's shot count. Seeds as harness/run_eval_mini.py's
# "check" profile (42 for all four), the profile Team 9 used for its own published-number checks (compare_v0.md).
CHECK_SEED = {"random": 42, "numpy": 42, "torch": 42, "fewshot": 42}
CHECK_TASKS = {
    # name: (lm-eval task, shots, primary metric, fingerprinted by F2)
    "mmlu_5shot": ("mmlu", 5, "acc", True),             # Qwen3 report, Table 5: 5-shot
    "arc_easy": ("arc_easy", 0, "acc_norm", False),     # SmolLM3 card: ARC-CF (average), zero-shot
    "arc_challenge": ("arc_challenge", 0, "acc_norm", False),
    "hellaswag": ("hellaswag", 0, "acc_norm", False),   # SmolLM3 card: HellaSwag, zero-shot
    "piqa": ("piqa", 0, "acc_norm", False),             # SmolLM3 card: PIQA, zero-shot
}
CHECK_TASK_DIRS = ["mmlu/default", "arc", "hellaswag", "piqa"]
CHECK_NOTE = "matched-setting run: the full split at the publisher's shot count, for the published-number comparison"


def load_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def gpu_name() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout.strip()
        return out.replace("\n", " + ")
    except (OSError, subprocess.CalledProcessError):
        return f"{platform.system()} {platform.machine()} (no CUDA GPU)"


@contextmanager
def item_rows(sink: list):
    """Keep item-free per-item rows while lm_eval_lab.evaluate_group runs, without changing its arguments.

    evaluate_group calls lm_eval.simple_evaluate(..., log_samples=False). Here that one argument is turned on, the
    returned samples are reduced at once to (task, doc_id, filter, metric values) and dropped from the result, so no
    item text is kept or written. log_samples changes what simple_evaluate returns, not how it scores."""
    import lm_eval

    original = lm_eval.simple_evaluate

    def wrapped(*args, **kwargs):
        kwargs["log_samples"] = True
        res = original(*args, **kwargs)
        asked = list(kwargs.get("tasks") or [])
        for leaf, samples in (res.pop("samples", None) or {}).items():
            # the reported task: itself, or the one task asked for (MMLU's 57 subjects belong to "mmlu")
            task = leaf if leaf in asked or len(asked) != 1 else asked[0]
            for s in samples:
                # doc_id as run_wide_gguf.py writes it, "<leaf task>/<doc_id>", unique across MMLU's subjects
                row = {"task": task, "doc_id": f"{leaf}/{s['doc_id']}", "filter": s.get("filter", "none")}
                row.update({m: s[m] for m in ("acc", "acc_norm") if m in s})
                sink.append(row)
        return res

    lm_eval.simple_evaluate = wrapped
    try:
        yield
    finally:
        lm_eval.simple_evaluate = original


def build_lm(a):
    """The one part that differs between rows: the lm-eval model object."""
    if a.backend == "hf":
        import torch
        from lm_eval.models.huggingface import HFLM

        lm = HFLM(pretrained=a.model, revision=a.revision, dtype=a.dtype, batch_size=a.batch_size,
                  device="cuda" if torch.cuda.is_available() else "cpu", parallelize=a.parallelize,
                  max_length=a.max_length, trust_remote_code=False)
        info = {"backend": "hf", "format": {"float32": "fp32", "bfloat16": "bf16", "float16": "fp16"}[a.dtype],
                "dtype": a.dtype, "torch": torch.__version__, "transformers": metadata.version("transformers"),
                "batch_size": a.batch_size, "parallelize": a.parallelize, "max_length": lm.max_length,
                # lm-eval 0.4.13 leaves BOS to the tokenizer's own default; record what it does
                "adds_bos": lm.tok_encode("a")[:1] == [lm.tokenizer.bos_token_id]}
        return lm, info
    sys.path.insert(0, str(GGUF_LM))
    import llama_cpp
    from llamacpp_lm import LlamaCppLM

    class CountingLM(LlamaCppLM):
        """Counts requests left-truncated to n_ctx (5-shot Indic prompts can be long), as run_wide_gguf.py does."""
        truncated = 0

        def _score(self, context_tokens, continuation_tokens):
            self.truncated += len(context_tokens) + len(continuation_tokens) > self.n_ctx
            return super()._score(context_tokens, continuation_tokens)

    lm = CountingLM(str(a.gguf), n_ctx=a.n_ctx, n_gpu_layers=a.n_gpu_layers, seed=42)
    info = {"backend": f"llama-cpp-python {llama_cpp.__version__} (in-process, logits_all)", "format": a.format,
            "dtype": a.format, "gguf": a.gguf.name, "gguf_bytes": a.gguf.stat().st_size,
            "gguf_sha256": a.gguf_sha256 or sha256_file(a.gguf), "n_ctx": a.n_ctx, "n_gpu_layers": a.n_gpu_layers,
            "adds_bos": lm.add_bos}
    return lm, info


def check_groups(names: list[str], limit: int | None) -> list[dict]:
    """--profile check as one eval_lab_v1-style group. limit None = the full split (evaluate_group passes it on)."""
    tasks = [{"task": CHECK_TASKS[n][0], "num_fewshot": CHECK_TASKS[n][1], "limit": limit, "primary": CHECK_TASKS[n][2],
              "role": "freeze" if CHECK_TASKS[n][3] else "diagnostic"} for n in names]
    return [{"name": "check", "profile": "check", "items": "limit", "seed": dict(CHECK_SEED), "tasks": tasks}]


def arc_average(records: list[dict]) -> list[dict]:
    """ARC (Easy + Challenge average), as results/eval_mini_v1.json derives it: the unweighted mean of the two
    tasks' scores, stderr 0.5 * sqrt(se_easy^2 + se_challenge^2)."""
    out = []
    for metric in ("acc", "acc_norm"):
        pick = {r["task"]: r for r in records if r["task"] in ("arc_easy", "arc_challenge") and r["metric"] == metric}
        if len(pick) != 2:
            continue
        e, c = pick["arc_easy"], pick["arc_challenge"]
        se = None if None in (e["stderr"], c["stderr"]) else round(0.5 * math.hypot(e["stderr"], c["stderr"]), 2)
        out.append({**e, "task": "arc_average", "value": round((e["raw"] + c["raw"]) / 2, 2), "stderr": se,
                    "n_items": e["n_items"] + c["n_items"], "n_items_total": (e["n_items_total"] or 0)
                    + (c["n_items_total"] or 0), "derived_from": ["arc_easy", "arc_challenge"],
                    "primary": metric == "acc_norm"})
    return out


# --smoke: a load-and-score check of a backend before any benchmark is read (made-up text, not from any benchmark)
SMOKE_REQUESTS = [("The capital of France is", " Paris"), ("The capital of France is", " a banana"),
                  ("Two plus two equals", " four"), ("Two plus two equals", " seven")]


def smoke(a) -> int:
    from lm_eval.api.instance import Instance

    t0 = time.perf_counter()
    lm, info = build_lm(a)
    info["load_s"] = round(time.perf_counter() - t0, 1)
    reqs = [Instance(request_type="loglikelihood", doc={}, arguments=pair, idx=i)
            for i, pair in enumerate(SMOKE_REQUESTS)]
    t0 = time.perf_counter()
    scores = lm.loglikelihood(reqs, disable_tqdm=True)
    out = {"smoke": True, "model": a.model, "revision": a.revision, "hardware": gpu_name(), "info": info,
           "score_s": round(time.perf_counter() - t0, 2),
           "requests": [{"context": c, "continuation": x, "logprob": round(float(s[0]), 4), "greedy": bool(s[1])}
                        for (c, x), s in zip(SMOKE_REQUESTS, scores)]}
    # a working model prefers the sensible continuation of each made-up pair
    out["sensible_preferred"] = [out["requests"][i]["logprob"] > out["requests"][i + 1]["logprob"]
                                 for i in range(0, len(SMOKE_REQUESTS), 2)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face id of the model (for a GGUF: the repo it came from)")
    ap.add_argument("--revision", required=True, help="the repo's 40-character commit sha")
    ap.add_argument("--backend", choices=["hf", "gguf"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tier", choices=["A", "B", "AB"], default="AB", help="eval_lab_v1 tiers (profile lab)")
    ap.add_argument("--profile", choices=["lab", "check"], default="lab",
                    help="lab: eval_lab_v1 Tier A/B items; check: full splits in a publisher's setting")
    ap.add_argument("--check-tasks", nargs="+", choices=sorted(CHECK_TASKS), help="tasks of --profile check")
    ap.add_argument("--eval-config", type=Path, default=LAB / "eval_lab_v1.yaml")
    ap.add_argument("--note", action="append", default=[], help="a note added to every record (repeatable)")
    ap.add_argument("--hf-home", type=Path, help="Hugging Face cache for the datasets and the model (HF_HOME)")
    ap.add_argument("--limit", type=int, help="TEST ONLY: first N items per task (N per subject for MMLU)")
    hf = ap.add_argument_group("--backend hf")
    hf.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    hf.add_argument("--batch-size", default="1", help="lm-eval batch size (an integer or 'auto')")
    hf.add_argument("--parallelize", action="store_true", help="split the model over all visible GPUs")
    hf.add_argument("--max-length", type=int, help="context length (default: the model's own)")
    gg = ap.add_argument_group("--backend gguf")
    gg.add_argument("--gguf", type=Path)
    gg.add_argument("--gguf-sha256", help="known sha256 of the file (skips hashing it again)")
    gg.add_argument("--format", help="format name of the file, e.g. Q6_K, Q4_K_M, bf16")
    gg.add_argument("--n-ctx", type=int, default=8192)
    gg.add_argument("--n-gpu-layers", type=int, default=-1)
    ap.add_argument("--smoke", action="store_true",
                    help="load the model and score SMOKE_REQUESTS only (made-up text, no task, no eval file)")
    a = ap.parse_args(argv)
    if a.backend == "gguf" and not (a.gguf and a.format):
        ap.error("--backend gguf needs --gguf and --format")
    if a.profile == "check" and not a.check_tasks:
        ap.error("--profile check needs --check-tasks")
    if len(a.revision) != 40:
        ap.error("--revision must be the full 40-character commit sha")

    if a.hf_home:
        os.environ["HF_HOME"] = str(a.hf_home.resolve())
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    for name in ("lm-eval", "lm_eval", "transformers", "huggingface_hub", "urllib3", "datasets"):
        logging.getLogger(name).setLevel(logging.WARNING)

    if a.smoke:
        return smoke(a)

    import yaml

    sys.path.insert(0, str(LAB))
    import lm_eval_lab as lab                                         # Team 9's own task code, unchanged
    convert = load_path("convert_v0_to_v1", TEAM / "results" / "convert_v0_to_v1.py")

    cfg = yaml.safe_load(a.eval_config.read_text(encoding="utf-8"))
    lab.check_lm_eval_version(cfg)                                     # lm-eval 0.4.13, as the lab records
    spec_raw = lab.text_bytes(TEAM / cfg["spec"]["path"])
    spec_sha = hashlib.sha256(spec_raw).hexdigest()
    if spec_sha != cfg["spec"]["sha256"]:
        raise SystemExit(f"eval-mini spec sha256 {spec_sha} differs from {a.eval_config.name} ({cfg['spec']['sha256']})")
    spec = json.loads(spec_raw)
    label = dict(cfg["labels"])
    if a.profile == "lab":
        roles = lab.TIER_ROLE[a.tier]
        groups = [dict(g, tasks=[e for e in g["tasks"] if e["role"] in roles]) for g in cfg["groups"]]
        groups = [g for g in groups if g["tasks"]]
        task_dirs = [lab.TASKS_DIR] + [lab.LM_EVAL_TASKS / d for d in cfg["lm_eval_task_dirs"]]
    else:
        groups = check_groups(a.check_tasks, a.limit)
        task_dirs = [lab.LM_EVAL_TASKS / d for d in CHECK_TASK_DIRS]
        label["freeze"] = CHECK_NOTE
        label["diagnostic"] = f"{CHECK_NOTE}; {cfg['labels']['diagnostic']}"

    # restart: a task already scored with these arguments is skipped
    state_path = a.out.with_name(a.out.name + ".state.json")
    run_key = hashlib.sha256(json.dumps({k: str(v) for k, v in sorted(vars(a).items())
                                         if k not in ("out", "hf_home", "gguf_sha256")}).encode()).hexdigest()[:16]
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if state.get("run_key") != run_key:
        state = {"run_key": run_key, "records": [], "items": [], "seconds": {}, "info": None}
    done = {r["task"] for r in state["records"]}
    todo = [dict(g, tasks=[e for e in g["tasks"] if e["task"] not in done]) for g in groups]
    todo = [g for g in todo if g["tasks"]]
    for t in sorted(done):
        print(f"{t}: already scored, skipped", flush=True)

    hardware = gpu_name()
    if todo:
        t0 = time.perf_counter()
        lm, info = build_lm(a)
        info["load_s"] = round(time.perf_counter() - t0, 1)
        state["info"] = info
        tm = lab.task_manager(task_dirs, include_defaults=False)
        missing = [e["task"] for g in todo for e in g["tasks"] if e["task"] not in tm.all_tasks]
        if missing:
            raise SystemExit(f"lm-eval tasks not found under {[str(p) for p in task_dirs]}: {missing}")
        common = {"model": a.model, "model_revision": a.revision, "checkpoint": None, "format": info["format"],
                  "backend": info["backend"], "dtype": info["dtype"], "decoding": "loglikelihood",
                  "derived_from": None, "hardware": hardware,
                  "run_date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
                  "harness": {"name": "lm_eval", "version": metadata.version("lm_eval"),
                              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}}
        test_note = [f"TEST RUN (--limit {a.limit}): not a result"] if a.limit else []
        a.out.parent.mkdir(parents=True, exist_ok=True)
        for g in todo:
            rows = []
            if hasattr(lm, "truncated"):
                lm.truncated = 0
            t_call = time.perf_counter()
            with item_rows(rows):
                for entry, res in lab.evaluate_group(lm, g, spec, tm, a.limit):
                    task = entry["task"]
                    recs = lab.records_for(entry, res, g, spec_sha, label, a.limit, test_note + a.note, common)
                    for r in recs:
                        r["raw"] = res["results"][task][f"{r['metric']},none"] * 100     # unrounded, for arc_average
                        if g["profile"] == "check" and entry["limit"] is None:
                            r["item_set"] = "full"
                    state["records"] = [x for x in state["records"] if x["task"] != task] + recs
                    state["items"] = [x for x in state["items"] if x["task"] != task] + \
                                     [x for x in rows if x["task"] == task]
                    state["seconds"][task] = round(time.perf_counter() - t_call, 1)  # a spec group shares one call
                    if hasattr(lm, "truncated"):
                        state.setdefault("truncated", {})[task] = lm.truncated
                    state_path.write_text(json.dumps(state, indent=1))   # after every task: a crash loses one call
                    print(f"{task}: done, {state['seconds'][task]} s since the call began"
                          + (f", {lm.truncated} requests truncated to n_ctx so far" if hasattr(lm, "truncated") else ""),
                          flush=True)
                    t_call = time.perf_counter() if g["items"] == "limit" else t_call

    records = [dict(r) for r in state["records"]]
    records += arc_average(records) if a.profile == "check" else []
    for r in records:
        r.pop("raw", None)
    records.sort(key=lambda r: tuple(str(r[k]) for k in convert.KEY))
    doc = {"schema_version": "eval_mini_v1", "generated": records[0]["run_date"] if records else None,
           "sources": [], "notes": [f"Peer table (teams/09-evaluation/peer_table/run_peer.py): {a.model} @ "
                                    f"{a.revision[:12]}, {state['info']['backend']}, {state['info']['format']}.",
                                    "run_info: " + json.dumps({**state["info"], "seconds": state["seconds"],
                                                               "truncated": state.get("truncated")}, sort_keys=True)],
           "records": records}
    print(f"{len(records)} record(s)")
    if not convert.check(doc, 0):
        raise SystemExit("check(doc, 0) failed; nothing written")
    data = (json.dumps(doc, indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    a.out.write_bytes(data)
    with open(a.out.with_name(a.out.name + ".items.jsonl"), "w") as fh:
        for row in sorted(state["items"], key=lambda x: (x["task"], str(x["doc_id"]), x["filter"])):
            fh.write(json.dumps(row) + "\n")
    for r in records:
        if r["primary"]:
            print(f"RESULT {r['task']} {r['num_fewshot']}-shot {r['metric']} = {r['value']} +- {r['stderr']} "
                  f"(n={r['n_items']}, {r['item_set'][:20]})")
    print(f"wrote {a.out} ({len(data):,} bytes, sha256 {hashlib.sha256(data).hexdigest()[:16]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
