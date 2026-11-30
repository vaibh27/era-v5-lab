"""G6 Lab 5, TSAI KAS head-speed task (30 Nov - 1 Dec 2026): jobs/bench_kas_head.py on a Modal data-centre GPU.

Runs teams/06-performance/jobs/bench_kas_head.py from a CLEAN CHECKOUT of a pinned commit (default 626d078e, Vaibhav
Lohar's harness on vaibh27/era-v5-lab g6/w5-kas-head-speed), not from local files: the container clones the fork
(partial clone, sparse: teams/06-performance + teams/04-ke2), checks the commit out, records `git rev-parse HEAD` and
`git status`, and runs the benchmark exactly as its docstring says. This is the second-GPU repro for the G6 table
(Colab GPUs were short on 1 Dec); the local RTX 5070 Ti row is run separately with the same command.

Needs `pip install modal` and a Modal account (`modal setup`). From teams/06-performance:

    modal run jobs/modal_bench_kas_head.py                         # A100-80GB, d 768 + 4096, 2 runs (~4 min of GPU)
    modal run jobs/modal_bench_kas_head.py --gpu H100
    modal run jobs/modal_bench_kas_head.py --smoke                 # d 768, 1 run, 3 iters
    modal run jobs/modal_bench_kas_head.py --commit <sha> --extra "--arms fold_cached,dense_cached --mtp"
    modal run jobs/modal_bench_kas_head.py --repo https://github.com/<you>/era-v5-lab.git --commit <sha>

Results go to results/kas_head/modal_<gpu>_<YYYYMMDD-HHMM>/ (local, not committed by the run): the benchmark's own
.json / .md / .log, its stdout, and summary.json (GPU, driver, torch, repo, commit, clean-tree check, command, seconds).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import modal

PERF = Path(__file__).resolve().parents[1]          # teams/06-performance
REPO = "https://github.com/vaibh27/era-v5-lab.git"
DEFAULT_COMMIT = "626d078e"
SPARSE = ["teams/06-performance", "teams/04-ke2"]

image = (modal.Image.debian_slim(python_version="3.13").apt_install("git", "build-essential")   # gcc: torch.compile / Triton
         .pip_install("torch==2.14.1", "numpy", "pyyaml", "packaging")
         .env({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"}))
app = modal.App("g6-kas-head-bench", image=image)   # packaging: kernels/triton_cce.py imports it


def sh(*cmd, cwd=None) -> str:
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@app.function(gpu="A100-80GB", timeout=3600, retries=0, max_containers=1, scaledown_window=2)
def bench(commit: str, bench_args: list[str], repo: str = REPO) -> dict:
    import torch

    src = Path("/src")
    t0 = time.perf_counter()
    sh("git", "clone", "--filter=blob:none", "--no-checkout", "--quiet", repo, str(src))
    sh("git", "sparse-checkout", "set", *SPARSE, cwd=src)
    sh("git", "checkout", "--quiet", commit, cwd=src)
    perf = src / "teams" / "06-performance"
    out_json = Path("/tmp/bench/result.json")
    cmd = [sys.executable, "jobs/bench_kas_head.py", *bench_args, "--out", str(out_json)]
    info = {"gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "python": sys.version.split()[0], "repo": repo, "commit_requested": commit,
            "commit": sh("git", "rev-parse", "HEAD", cwd=src),
            "clean_tree": sh("git", "status", "--porcelain", cwd=src) == "",
            "nvidia_smi": sh("nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit",
                             "--format=csv,noheader"),
            "command": "PYTHONPATH=. python " + " ".join(cmd[1:]), "checkout_s": round(time.perf_counter() - t0, 1),
            "function_call_id": modal.current_function_call_id()}
    t1 = time.perf_counter()
    p = subprocess.run(cmd, cwd=perf, env={"PYTHONPATH": ".", "PATH": "/usr/local/bin:/usr/bin:/bin",
                                           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"},
                       capture_output=True, text=True)
    info.update(returncode=p.returncode, bench_s=round(time.perf_counter() - t1, 1))
    files = {"stdout.log": p.stdout[-200000:] + "\n--- stderr ---\n" + p.stderr[-50000:]}
    for suffix in (".json", ".md", ".log"):
        f = out_json.with_suffix(suffix)
        if f.exists():
            files["result" + suffix] = f.read_text()
    return {"info": info, "files": files}


@app.local_entrypoint()
def main(gpu: str = "A100-80GB", commit: str = DEFAULT_COMMIT, smoke: bool = False, extra: str = "",
         repo: str = REPO) -> None:
    args = ["--widths", "768", "--runs", "1", "--iters", "3", "--warmup", "1"] if smoke else \
        ["--widths", "768,4096", "--runs", "2", "--profile"]
    args += extra.split()
    tag = gpu.lower().replace("-", "").replace("80gb", "")
    dest = PERF / "results" / "kas_head" / time.strftime(f"modal_{tag}{'_smoke' if smoke else ''}_%Y%m%d-%H%M")
    dest.mkdir(parents=True, exist_ok=False)
    result = bench.with_options(gpu=gpu).remote(commit, args, repo)
    for name, text in result["files"].items():
        (dest / name).write_text(text)
    (dest / "summary.json").write_text(json.dumps(result["info"], indent=2) + "\n")
    print(json.dumps(result["info"], indent=2))
    md = result["files"].get("result.md")
    if md:
        print("\n" + md)
    print(f"results in {dest}")
    if result["info"]["returncode"] != 0 or not result["info"]["clean_tree"]:
        sys.exit(1)
