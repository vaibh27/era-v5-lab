"""GRPO on Qwen2.5-0.5B: Deletion Tuning vs LoRA vs full fine-tuning, with rl-loop/train.py (objective_v1), on Modal.

    export MODAL_PROFILE=<workspace>  G10_GRPO_DATA=<folder>  G10_GRPO_CAP_USD=5
    modal run modal_app.py::weights                    # Qwen/Qwen2.5-0.5B at a pinned revision into the volume
    caffeinate -i modal run --detach modal_app.py::pilot --run-id p3   # 3 arms x 3 steps: step time, memory, sync check
    caffeinate -i modal run --detach modal_app.py::arms --steps 100 --run-id r1 --seed 1234
    modal run modal_app.py::fetch --run-id p3          # read a run's results from the volume (after a client drop)

--detach keeps the run going if this machine loses its connection; every arm's outputs and the call's result are
written to the volume, so `fetch` recovers them.

<folder> holds math_tasks.jsonl, train_ids.txt, heldout_ids.txt (Team 1's RL math pool v1, exact-number rows,
made by build_tasks.py in this folder) and instruction.txt: the user message with a {problem} placeholder. The
instruction text is written or chosen by a team member (TSAI 3 Nov data rule), never by an assistant, and this app
refuses to run without it.

Only aggregates come back (summary.json, metrics.jsonl, evals.jsonl: numbers, no problem or completion text).
Spend guard: a call is refused when the local ledger plus its worst case (timeout x rate) would pass the cap.
Rates are `modal billing rates` as read on 29 Nov 2026 (24 GB GPU $0.80/h, CPU $0.0473/core/h, memory $0.008/GiB/h).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
TEAM = HERE.parents[2] if modal.is_local() else Path("/root/team")
REMOTE = "/root/team"
DATA = Path(os.environ.get("G10_GRPO_DATA", "")) if modal.is_local() else Path("/root/data")
MODEL = ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987")  # apache-2.0
WEIGHTS = f"/vol/hf/Qwen2.5-0.5B@{MODEL[1][:12]}"

GPU, GPU_RATE, CPU, MEM_GIB = "L4", 0.80 / 3600, 4.0, 16.0  # Modal's GPU type string: a 24 GB cloud GPU
RATE = GPU_RATE + CPU * 0.0473 / 3600 + MEM_GIB * 0.008 / 3600
CAP_USD = float(os.environ.get("G10_GRPO_CAP_USD", "5.0"))
HOME = Path(os.environ.get("G10_GRPO_HOME", str(HERE / "local")))  # local ledger and results
LEDGER = Path(os.environ.get("G10_GRPO_LEDGER", str(HOME / "SPEND.jsonl")))

VOL = modal.Volume.from_name("g10-grpo-rerun-2026-12-01", create_if_missing=True, version=2)
IGNORE = ["**/__pycache__/**", "**/out/**", "**/*.pyc", "**/.pytest_cache/**", "**/pilots/**"]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.32.0", "math-verify==0.9.0", "pyyaml", "huggingface_hub[hf_xet]")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": "/vol/hf_cache", "TOKENIZERS_PARALLELISM": "false",
          "VLLM_USE_FLASHINFER_SAMPLER": "0", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(TEAM / "rl-loop", f"{REMOTE}/rl-loop", ignore=IGNORE)
    .add_local_file(TEAM / "rl-data" / "math_check.py", f"{REMOTE}/rl-data/math_check.py")
    .add_local_file(TEAM / "dt" / "mask.py", f"{REMOTE}/dt/mask.py")                    # train.dt
    .add_local_file(TEAM / "sft" / "bench" / "train.py", f"{REMOTE}/sft/bench/train.py")  # train.lora (LoRALinear)
    .add_local_file(TEAM / "sft" / "bench" / "retok.py", f"{REMOTE}/sft/bench/retok.py")
    .add_local_file(TEAM / "sft" / "train_probe.py", f"{REMOTE}/sft/train_probe.py")      # imported by the bench
    .add_local_file(TEAM / "capstone" / "hybrid_optim.py", f"{REMOTE}/capstone/hybrid_optim.py")  # train.py's optimizer
)
if modal.is_local() and DATA.is_dir():
    image = image.add_local_dir(DATA, "/root/data")
app = modal.App("g10-grpo-rerun-2026-12-01", image=image)


def arm_config(arm: str, steps: int, seed: int, ppp: int, k: int, max_new: int, heldout: str, eval_every: int,
               eval_k: int, out: str, lora_lr: float, train_ids: str = "/root/data/train_ids.txt",
               state_dir: str | None = None, deadline: float | None = None, screen: dict | None = None,
               max_steps_this_call: int | None = None, full_lr: float = 1.0e-6) -> dict:
    """One arm's rl-loop config. Shared: objective_v1, vLLM sampler, the same base weights, data and seed."""
    train = {"algo": "objective_v1", "steps": steps, "prompts_per_step": ppp, "k": k, "max_new": max_new,
             "temperature": 1.0, "ppo_epochs": 1, "kl_coef": 0.0, "grad_clip": 1.0, "eval_every": eval_every,
             "eval_k": eval_k, "sampler": "vllm", "vllm": {"gpu_memory_utilization": 0.22, "max_model_len": 2048},
             # micro_rows: rows per forward/backward chunk, accumulated into the step's one update. 8 ran out of the
             # 24 GB GPU's 22 GB on the 151k-vocab logits (pilot3); 2 with vLLM at 0.30 ran full FT out of memory in step 2's
             # backward, once AdamW's state existed (asked for 1.16 GiB with 1.0 GiB free; pilot4).
             "micro_rows": 1, "time_sync": True, "kl_to_start": True}
    if state_dir:
        train.update(state_dir=state_dir, state_every=eval_every)
    if deadline:
        train["deadline_unix"] = deadline   # pause cleanly (state saved) before the function timeout
    if screen:
        train["screen"] = screen
    if max_steps_this_call is not None:
        train["max_steps_this_call"] = max_steps_this_call
    if arm == "full":    # the rerun used 5e-6, G10's main GRPO lr (the paper's FFT sweep, Table 15, is 5e-7 to 1e-6 at 7B and 8B)
        train["lr"] = full_lr
    elif arm == "lora":  # the SFT bench's LoRA (all q/k/v/o/gate/up/down_proj), r = 4 as one of the paper's ranks
        train.update(lr=lora_lr, lora={"r": 4, "alpha": 8.0})
    elif arm == "dt":    # the paper's GRPO Deletion Tuning settings (section 5.1)
        train.update(lr=3.0e-4, dt={"targets": "gate", "eta": 1 / 2048, "prior_strength": 3.0, "alpha_start": 1000.0,
                                    "alpha_end": 10000.0, "lambda": 1.0e-5, "calib_prompts": 64, "alpha_steps": steps})
    else:
        raise ValueError(f"unknown arm {arm!r}")
    return {"seed": seed, "device": "cuda", "out_dir": out,
            "model": {"kind": "hf", "path": WEIGHTS, "dtype": "bfloat16", "stop_at_eos": True, "dense": True},
            "task": {"kind": "math", "tasks": "/root/data/math_tasks.jsonl", "train_ids": train_ids,
                     "heldout_ids": heldout, "instruction_file": "/root/data/instruction.txt"},
            "train": train}


@app.function(volumes={"/vol": VOL}, timeout=1200, cpu=2.0, memory=4096)
def download_weights() -> dict:
    import hashlib  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    if not Path(WEIGHTS, "config.json").exists():
        snapshot_download(MODEL[0], revision=MODEL[1], local_dir=WEIGHTS)
    shas = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(Path(WEIGHTS).glob("*.safetensors"))}
    VOL.commit()
    return {"weights": WEIGHTS, "revision": MODEL[1], "safetensors_sha256": shas}


@app.function(gpu=GPU, volumes={"/vol": VOL}, timeout=3600, cpu=CPU, memory=int(MEM_GIB * 1024))
def run_arms(arms: list, steps: int, seed: int, ppp: int, k: int, max_new: int, heldout_n: int, eval_every: int,
             eval_k: int, run_id: str, lora_lr: float) -> dict:
    import yaml  # noqa: PLC0415
    t0 = time.time()
    run = Path("/vol/runs") / run_id
    run.mkdir(parents=True, exist_ok=True)
    held = run / "heldout_ids.txt"
    held.write_text("".join(Path("/root/data/heldout_ids.txt").read_text().splitlines(True)[:heldout_n]))
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    gpu_name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                              text=True).stdout.strip()
    res = {"run_id": run_id, "gpu": gpu_name, "arms": {}}
    for arm in arms:
        a0 = time.time()
        out = run / arm
        cfg = arm_config(arm, steps, seed, ppp, k, max_new, str(held), eval_every, eval_k, str(out), lora_lr)
        (run / f"{arm}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        with open(run / f"{arm}.log", "w") as log:
            rc = subprocess.run([sys.executable, f"{REMOTE}/rl-loop/train.py", "--config", str(run / f"{arm}.yaml")],
                                stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        read = lambda p: p.read_text() if p.exists() else None  # noqa: E731
        res["arms"][arm] = {"returncode": rc, "seconds": round(time.time() - a0, 1), "summary": read(out / "summary.json"),
                            "metrics": read(out / "metrics.jsonl"), "evals": read(out / "evals.jsonl"),
                            "log_tail": None if rc == 0 else (read(run / f"{arm}.log") or "")[-6000:]}
        VOL.commit()
    res["seconds"] = round(time.time() - t0, 1)
    res["usd"] = round(res["seconds"] * RATE, 4)
    (run / "result.json").write_text(json.dumps(res))
    VOL.commit()
    return res


@app.function(volumes={"/vol": VOL}, timeout=300, cpu=1.0, memory=1024)
def read_run(run_id: str) -> dict:
    """A run's result.json, or the per-arm outputs written so far (aggregates only), from the volume."""
    VOL.reload()
    run = Path("/vol/runs") / run_id
    if (run / "result.json").exists():
        return json.loads((run / "result.json").read_text())
    read = lambda p: p.read_text() if p.exists() else None  # noqa: E731
    arms = {a: {"returncode": None, "summary": read(run / a / "summary.json"), "metrics": read(run / a / "metrics.jsonl"),
                "evals": read(run / a / "evals.jsonl"), "log_tail": (read(run / f"{a}.log") or "")[-6000:]}
            for a in ("full", "lora", "dt") if (run / f"{a}.yaml").exists()}
    return {"run_id": run_id, "partial": True, "arms": arms}


ARM_TIMEOUT_S = 3 * 3600


@app.function(gpu=GPU, volumes={"/vol": VOL}, timeout=ARM_TIMEOUT_S, cpu=CPU, memory=int(MEM_GIB * 1024))
def run_arm(arm: str, steps: int, seed: int, ppp: int, k: int, max_new: int, heldout_n: int, eval_every: int,
            eval_k: int, run_id: str, lora_lr: float, train_ids_text: str | None = None, screen: dict | None = None,
            max_steps_this_call: int | None = None, budget_s: float = ARM_TIMEOUT_S - 900,
            full_lr: float = 1.0e-6) -> dict:
    """One arm in its own container. State goes to the volume every eval_every steps; the run pauses at budget_s
    (deadline_unix) so a later call with the same run_id continues it."""
    import yaml  # noqa: PLC0415
    t0 = time.time()
    run = Path("/vol/runs") / run_id
    run.mkdir(parents=True, exist_ok=True)
    # per-arm copies: the arms run in parallel containers, so no two of them write (and commit) the same file
    held = run / f"{arm}.heldout_ids.txt"
    held.write_text("".join(Path("/root/data/heldout_ids.txt").read_text().splitlines(True)[:heldout_n]))
    train_ids = "/root/data/train_ids.txt"
    if train_ids_text is not None:
        (run / f"{arm}.train_ids.txt").write_text(train_ids_text)
        train_ids = str(run / f"{arm}.train_ids.txt")
    out = run / arm
    cfg = arm_config(arm, steps, seed, ppp, k, max_new, str(held), eval_every, eval_k, str(out), lora_lr, train_ids,
                     state_dir=str(run / arm / "state"), deadline=t0 + budget_s, screen=screen,
                     max_steps_this_call=max_steps_this_call, full_lr=full_lr)
    (run / f"{arm}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    with open(run / f"{arm}.log", "a") as log:
        proc = subprocess.Popen([sys.executable, f"{REMOTE}/rl-loop/train.py", "--config", str(run / f"{arm}.yaml")],
                                stdout=log, stderr=subprocess.STDOUT, env=env)
        while True:  # commit every 5 min, so progress (metrics.jsonl, the log) can be read while the arm runs
            try:
                rc = proc.wait(timeout=300)
                break
            except subprocess.TimeoutExpired:
                log.flush()
                VOL.commit()
    read = lambda p: p.read_text() if p.exists() else None  # noqa: E731
    secs = time.time() - t0
    res = {"run_id": run_id, "arm": arm, "returncode": rc, "seconds": round(secs, 1), "usd": round(secs * RATE, 4),
           "summary": read(out / "summary.json"), "metrics": read(out / "metrics.jsonl"), "evals": read(out / "evals.jsonl"),
           "screen": read(out / "screen.json"), "status": read(out / "status.json"),
           "log_tail": None if rc == 0 else (read(run / f"{arm}.log") or "")[-6000:]}
    (run / f"{arm}.result.json").write_text(json.dumps(res))
    VOL.commit()
    return res


def _guard(worst_s: float) -> float:
    spent = sum(json.loads(x)["usd"] for x in LEDGER.read_text().splitlines()) if LEDGER.exists() else 0.0
    worst = worst_s * RATE
    if spent + worst > CAP_USD:
        raise SystemExit(f"refused: spent ${spent:.2f} + worst case ${worst:.2f} > cap ${CAP_USD:.2f}")
    return spent


def _check_data():
    missing = [n for n in ("math_tasks.jsonl", "train_ids.txt", "heldout_ids.txt", "instruction.txt")
               if not (DATA / n).is_file()]
    if missing:
        raise SystemExit(f"G10_GRPO_DATA={DATA} lacks {missing} (instruction.txt is written by a team member)")
    if "{problem}" not in (DATA / "instruction.txt").read_text():
        raise SystemExit("instruction.txt needs a {problem} placeholder")


def _record(kind: str, res: dict, extra: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind, "run_id": res.get("run_id"),
                            "usd": res.get("usd", 0.0), "seconds": res.get("seconds"), **extra}) + "\n")
    out = HOME / "results" / f"{res['run_id']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({"saved": str(out), "usd": res.get("usd"), "seconds": res.get("seconds"),
                      "returncodes": {a: v["returncode"] for a, v in res["arms"].items()}}))


@app.local_entrypoint()
def fetch(run_id: str):
    res = read_run.remote(run_id)
    out = HOME / "results" / f"{run_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({"saved": str(out), "partial": res.get("partial", False), "usd": res.get("usd"),
                      "arms": {a: v.get("returncode") for a, v in res.get("arms", {}).items()}}))


@app.local_entrypoint()
def weights():
    print(json.dumps(download_weights.remote(), indent=1))


@app.local_entrypoint()
def pilot(run_id: str = "pilot1", steps: int = 3, ppp: int = 64, k: int = 8, max_new: int = 1024):
    _check_data()
    spent = _guard(3600)
    print(json.dumps({"spent_before_usd": round(spent, 4), "cap_usd": CAP_USD, "worst_case_usd": round(3600 * RATE, 2)}))
    res = run_arms.remote(["full", "lora", "dt"], steps, 1234, ppp, k, max_new, 32, steps, 1, run_id, 1.0e-5)
    _record("pilot", res, {"steps": steps, "ppp": ppp, "k": k, "max_new": max_new})


@app.local_entrypoint()
def memtest(run_id: str = "memtest1", steps: int = 3):
    """Full fine-tuning alone for a few steps: does it fit the 24 GB GPU with the memory settings in arm_config?"""
    _check_data()
    _guard(3600)
    res = run_arms.remote(["full"], steps, 1234, 64, 8, 1024, 32, steps, 1, run_id, 1.0e-5)
    _record("memtest", res, {"steps": steps})


@app.local_entrypoint()
def screen(run_id: str = "screen1", n: int = 4096, k: int = 4):
    """The base model on the first n training problems, k samples each (the loop's own mixed-band screen); writes
    train_ids_screened.txt (problems solved on 1 to k-1 of k) next to the data. Ids only, no text."""
    _check_data()
    budget_s = 3000
    _guard(budget_s + 900)  # the worst case is the Modal timeout below, not the budget (a hang never reaches it)
    res = run_arm.with_options(timeout=budget_s + 900).remote(
        "full", 1, 1234, 64, k, 1024, 32, 1, 1, run_id, 1.0e-5, screen={"n": n, "k": k, "min_mixed": 1},
        max_steps_this_call=0, budget_s=budget_s)
    scr = json.loads(res["screen"]) if res.get("screen") else None
    if scr:
        (DATA / "train_ids_screened.txt").write_text("".join(i + "\n" for i in scr["mixed_ids"]))
        res["screen"] = json.dumps({k_: v for k_, v in scr.items() if k_ not in ("per_task", "mixed_ids")})
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": "screen", "run_id": run_id,
                            "usd": res["usd"], "seconds": res["seconds"], "n": n, "k": k}) + "\n")
    print(json.dumps({"returncode": res["returncode"], "usd": res["usd"], "seconds": res["seconds"],
                      "screen": json.loads(res["screen"]) if res.get("screen") else None,
                      "log_tail": res.get("log_tail")}, indent=1)[:4000])


@app.local_entrypoint()
def arms(run_id: str, steps: int = 80, seed: int = 1234, ppp: int = 64, k: int = 8, max_new: int = 1024,
         arm_list: str = "full,lora,dt", heldout_n: int = 256, eval_every: int = 20, eval_k: int = 4,
         lora_lr: float = 1.0e-4, full_lr: float = 5.0e-6, budget_h: float = 1.9, ids_file: str = "train_ids_screened.txt"):
    """The arms in parallel, one container each, on the same screened training problems."""
    _check_data()
    arm_names = arm_list.split(",")
    spent = _guard(len(arm_names) * (budget_h * 3600 + 900))
    ids_text = (DATA / ids_file).read_text()
    print(json.dumps({"spent_before_usd": round(spent, 4), "cap_usd": CAP_USD, "train_problems": len(ids_text.split()),
                      "worst_case_usd": round(len(arm_names) * (budget_h * 3600 + 900) * RATE, 2)}))
    args = [(a, steps, seed, ppp, k, max_new, heldout_n, eval_every, eval_k, run_id, lora_lr, ids_text, None, None,
             budget_h * 3600, full_lr) for a in arm_names]
    out = {"run_id": run_id, "arms": {}}
    for res in run_arm.with_options(timeout=int(budget_h * 3600 + 900)).starmap(args):
        out["arms"][res["arm"]] = res
    out["seconds"] = max(r["seconds"] for r in out["arms"].values())
    out["usd"] = round(sum(r["usd"] for r in out["arms"].values()), 4)
    _record("arms", out, {"steps": steps, "seed": seed, "ppp": ppp, "k": k, "max_new": max_new})
