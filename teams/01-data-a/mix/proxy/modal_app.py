"""Modal app for the D6 proxy runs: train_proxy.py + eval_proxy.py for a list of (arm, seed) on one cloud GPU.

Run on Modal: the probe of 29 Nov (one cloud GPU: 146k tokens/s compute only, the cuDNN masked-attention self-test passed) and full 100M-token
runs. Nothing executes until someone runs `modal run` / `modal deploy` on it.

Money safety (this app starts paid GPUs):
* every function has a hard timeout (probe 20 min; a full run 75 min by default, `--timeout-min` overrides), `retries=0`,
  4 CPUs, and a cap on parallel containers (`--max-containers`, default 4);
* `main` first looks at every (arm, seed) folder on the Volume. A folder with a run_manifest.json is compared, locally and read-only,
  with the run asked for (reuse.py: the code files that decide the result, the training config, the mix, the doc-weights file, the train
  shards, the token budget, the eval inputs). If anything differs it prints the run and the old/new values and exits 1 before the cost guard:
  nothing is launched, overwritten or deleted. A finished run that matches (manifest and eval outputs on the Volume) is dropped (and `main`
  says which); a folder with a manifest but no eval outputs that matches is run again as before. Then it estimates the cost of the REMAINING jobs before it launches anything. It refuses above `--max-usd`, when
  the WORST case (every remaining job running to its `--timeout-min`) is above `--max-worst-usd`, or when no probe
  throughput is known (latest probe on the Volume, or `--tok-s`):
      cost = n_jobs x (tokens / tok_s / 3600 + 0.05 h overhead) x the hourly rate of the GPU class (`--gpu-usd-h`)
  No amount is written in this file: the rate and both limits are given as `--gpu-usd-h`, `--max-usd` and `--max-worst-usd` or, if the flag
  is left out, by the environment variables GPU_USD_PER_HOUR, MAX_USD and MAX_WORST_USD. If one of them is missing the guard stops and
  names it; nothing is launched.
  The throughput is the WALL-CLOCK tokens/s of the probe (batch fetch and logging included); an old probe_result.json
  that only has the compute-only figure is accepted with a warning. It prints a recommended `--timeout-min`
  (2 x estimated minutes per job + 5): the default 75 min timeout makes the worst case much larger than the estimate, so set it.
* jobs run with return_exceptions=True: one failed job does not cancel the others, and each failure is reported.

Layout of the Modal Volume `g1-d6-proxy` (mounted at /vol):
    /vol/shards/<anything>/...   train and validation shard-v1 files (.bin .idx.npy .docs.parquet .json), searched recursively
    /vol/heldout/                heldout_v1.jsonl, heldout_v1_sources.jsonl, SHA256SUMS (teams/05-architecture/heldout_v1/data)
    /vol/tokenizer/tokenizer.json   the frozen p1536 (sha256 e6b93a93...)
    /vol/doc_weights/<name>      per-document weight files (csv or parquet, columns doc_id,weight) for `--doc-weights <name>`
    /vol/runs/<arm>/s<seed>/     model.pt, run_manifest.json, metrics.jsonl, composition.jsonl, eval/ (h1_*, h2_*)
                                 (with a doc-weights file: /vol/runs/<arm>+<file stem>-<sha8 of the file>/s<seed>/, its own arm)
    /vol/probe/<UTC stamp>-<id>/ one folder per probe: probe_result.json, selftest.json, run/ (metrics.jsonl, run_manifest.json, eval/)

Inside a job the needed shards and heldout_v1 are first copied from the Volume to the container's local disk, and the run is
written to local disk and copied back at the end (the manifest last), so a job killed half way leaves no run_manifest.json.

Commands (from teams/01-data-a/mix/proxy; every one needs the environment variable GPU_CLASS, the Modal GPU class, e.g. `GPU_CLASS=<class> modal run ...`;
the cost guard also needs the hourly rate of that class, the estimate limit and the worst-case limit, see above):
    modal run modal_app.py::upload --shards-dir <the shards folder of d6-sample33-noh3> --heldout-dir <heldout_v1/data> --tokenizer <tokenizer.json>
    modal run modal_app.py::probe                       # 300 steps of B0 + H1 eval + device self-test; writes a fresh probe folder
    modal run --detach modal_app.py::main               # 8 arms x seeds 1234,1235 x 100M tokens, after the cost guard
    modal run modal_app.py::upload_doc_weights --file <doc_weights.csv>   # then: main --arms B0 --doc-weights <doc_weights.csv>
    modal volume get g1-d6-proxy /runs ./runs           # (only eval/ and manifests are needed locally, see README)

The image pins torch to the version of the local environment (PROXY_TORCH_VERSION overrides it).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REMOTE_REPO = "/root/repo"
# Modal runs this file inside the container as /root/modal_app.py, where HERE has one parent; the repo is mounted at REMOTE_REPO.
REPO = HERE.parents[3] if modal.is_local() else Path(REMOTE_REPO)
REMOTE_PROXY = f"{REMOTE_REPO}/teams/01-data-a/mix/proxy"
VOL_PATH = "/vol"
VOLUME_NAME = "g1-d6-proxy"
FALLBACK_TORCH = "2.15.0"  # the torch of the lab venv when this was written
LOCAL = Path("/tmp/d6")  # container-local disk

# money limits
PROBE_TIMEOUT_S = 20 * 60
DEFAULT_RUN_TIMEOUT_MIN = 75
DEFAULT_MAX_CONTAINERS = 4
GPU_CLASS = os.environ.get("GPU_CLASS", "")  # Modal's name for the GPU class, read from the environment: no GPU name is written in this file
if not GPU_CLASS and modal.is_local():
    raise SystemExit("modal_app.py: set the environment variable GPU_CLASS to the Modal GPU class to run on (the `gpu=` argument of "
                     "Modal's functions), for example `GPU_CLASS=<class> modal run modal_app.py::probe`. Nothing was launched.")
STARTUP_TIMEOUT_S = 15 * 60  # Modal otherwise lets a container spend up to `timeout` starting
OVERHEAD_HOURS = 0.05  # image start, staging the shards, evaluation: added to every job in the estimate
DEFAULT_ARMS = "B0,Cup,Mup,Sup,Aup,Eup,Cdn,E30C42"
DEFAULT_SEEDS = "1234,1235"
DEFAULT_TOKENS = 100_000_000
PROBE_STEPS = 300


# ------------------------------------------------------------------------------------------------- cost guard
def money_setting(value, env_name, flag):
    """The rate or limit of the cost guard: `value` if it was given (> 0), else the environment variable `env_name`, else stop.
    No amount is written in this file, so a missing one must stop the guard (and with it the launch), not fall back to a default."""
    if value:
        if not math.isfinite(value) or value < 0:
            raise SystemExit(f"cost guard: {flag} must be a number greater than 0 (it is {value!r}). Nothing was launched.")
        return float(value)
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        raise SystemExit(f"cost guard: no {flag} given and the environment variable {env_name} is not set. Give one of them "
                         f"(a number greater than 0). Nothing was launched.")
    try:
        got = float(raw)
    except ValueError:
        got = 0.0
    if not got > 0 or not math.isfinite(got):
        raise SystemExit(f"cost guard: the environment variable {env_name} must be a number greater than 0 (it is {raw!r}). Nothing was launched.")
    return got


def estimate_cost_usd(n_jobs, tokens, tok_s, usd_per_hour, overhead_hours=OVERHEAD_HOURS):
    """n_jobs x (tokens / tok_s / 3600 + overhead hours) x rate per hour."""
    return n_jobs * (tokens / tok_s / 3600.0 + overhead_hours) * usd_per_hour


def recommended_timeout_min(per_job_min):
    """2 x the estimated minutes per job + 5, rounded up."""
    return int(math.ceil(2 * per_job_min + 5))


def check_budget(n_jobs, tokens, tok_s, max_usd=None, usd_per_hour=None, timeout_min=DEFAULT_RUN_TIMEOUT_MIN, max_worst_usd=None):
    """Returns (estimate, message). Raises SystemExit: no known throughput, no rate or limit (argument or environment variable),
    estimate above max_usd, jobs longer than the timeout, or the worst case (every job running to its timeout) above max_worst_usd."""
    if not tok_s or tok_s <= 0:
        raise SystemExit("cost guard: no probe throughput known. Run `modal run modal_app.py::probe` first (it writes "
                         "probe_result.json to the Volume) or pass --tok-s <tokens per second>. Nothing was launched.")
    usd_per_hour = money_setting(usd_per_hour, "GPU_USD_PER_HOUR", "--gpu-usd-h")
    max_usd = money_setting(max_usd, "MAX_USD", "--max-usd")
    max_worst_usd = money_setting(max_worst_usd, "MAX_WORST_USD", "--max-worst-usd")
    est = estimate_cost_usd(n_jobs, tokens, tok_s, usd_per_hour)
    per_job_min = (tokens / tok_s / 3600.0 + OVERHEAD_HOURS) * 60
    worst = n_jobs * timeout_min / 60.0 * usd_per_hour  # every job running to its timeout
    rec = recommended_timeout_min(per_job_min)
    msg = (f"cost guard: {n_jobs} jobs x {tokens:,} tokens at {tok_s:,.0f} tok/s = {per_job_min:.0f} min each "
           f"-> estimate ${est:.2f} at ${usd_per_hour}/h; worst case (every job to its {timeout_min} min timeout) ${worst:.2f} "
           f"(limit --max-worst-usd {max_worst_usd}); recommended --timeout-min {rec} (2 x {per_job_min:.0f} + 5)")
    if est > max_usd:
        raise SystemExit(msg + f"\nREFUSED: estimate above --max-usd {max_usd}. Nothing was launched.")
    if per_job_min > timeout_min:
        raise SystemExit(msg + f"\nREFUSED: the estimated {per_job_min:.0f} min per job is longer than --timeout-min {timeout_min}; "
                               "the jobs would be killed before they finish. Raise --timeout-min (and --max-usd) or lower --tokens.")
    if worst > max_worst_usd:
        raise SystemExit(msg + f"\nREFUSED: worst case ${worst:.2f} above --max-worst-usd {max_worst_usd}. Lower --timeout-min "
                               f"(recommended {rec}) or raise --max-worst-usd. Nothing was launched.")
    return est, msg


def _torch_pin():
    if os.environ.get("PROXY_TORCH_VERSION"):
        return os.environ["PROXY_TORCH_VERSION"]
    try:
        import torch  # noqa: PLC0415
        return torch.__version__.split("+")[0]
    except ImportError:
        return FALLBACK_TORCH


def _git_commit():
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=20, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


app = modal.App("g1-d6-proxy")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

_ignore = ["**/__pycache__", "**/*.pyc", "**/tests", "**/.pytest_cache"]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"torch=={_torch_pin()}", "numpy", "pandas", "pyarrow", "pyyaml", "tokenizers")
    .env({"PROXY_GIT_COMMIT": _git_commit(), "PROXY_TOKENIZER": f"{VOL_PATH}/tokenizer/tokenizer.json",
          "PYTHONDONTWRITEBYTECODE": "1", "GPU_CLASS": GPU_CLASS})  # GPU_CLASS: the container imports this file again
    # the code (this folder, the mix files) and the three files of other teams it reuses, at their repo paths
    .add_local_dir(str(HERE), f"{REMOTE_PROXY}", ignore=_ignore)
    .add_local_dir(str(HERE.parent / "weights"), f"{REMOTE_REPO}/teams/01-data-a/mix/weights")
    .add_local_dir(str(REPO / "teams/05-architecture/harness/week2"), f"{REMOTE_REPO}/teams/05-architecture/harness/week2",
                   ignore=_ignore + ["**/kas_v2.py"])
    .add_local_dir(str(REPO / "teams/06-performance/dataio"), f"{REMOTE_REPO}/teams/06-performance/dataio", ignore=_ignore)
    .add_local_file(str(REPO / "teams/01-data-a/shards/pack_table.json"), f"{REMOTE_REPO}/teams/01-data-a/shards/pack_table.json")
)


# ------------------------------------------------------------------------------------------------ in-container
def wall_tokens_per_s(rows, step_tokens):
    """Wall-clock tokens/s over the timed steps (all but the first third of the logged rows, as for the compute-only median):
    tokens trained between the last warm-up row and the last row / the elapsed_s between them. elapsed_s runs from the start of the
    training loop, so batch fetch, logging and the composition log are included."""
    k = len(rows) // 3
    step0, t0 = (rows[k - 1]["step"], rows[k - 1]["elapsed_s"]) if k > 0 else (0, 0.0)
    return (rows[-1]["step"] - step0) * step_tokens / (rows[-1]["elapsed_s"] - t0)


def run_is_complete(files, eval_h2=True):
    """A run folder (file paths relative to it) is finished: manifest (written last) and the eval summaries (H1, and H2 if asked for)."""
    need = {"run_manifest.json", "eval/h1_summary.json"} | ({"eval/h2_summary.json"} if eval_h2 else set())
    return need <= set(files)


def _run(cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=REMOTE_PROXY)


def _excluded_packs(weights_yaml):
    import yaml  # noqa: PLC0415
    return list((yaml.safe_load(Path(weights_yaml).read_text()) or {}).get("exclude_packs") or [])


def shard_pack_id(name, splits):
    """Pack id of a shard file '<pack>-<split>-<index>.<ext>': everything before the LAST '-<split>-' (pack ids may contain '-', so
    excluding pack `x` must not drop pack `x-y`). None if the name has no such part."""
    for sp in splits:
        if f"-{sp}-" in name:
            return name.rsplit(f"-{sp}-", 1)[0]
    return None


def stage(src_root, dst_root, splits, exclude_packs=(), train_docs=False):
    """Copy files from the Volume to local disk. `splits` None: every file (heldout_v1). Else the shard files of those splits:
    train needs .bin .idx.npy .json; validation also .docs.parquet (train too with `train_docs`: --doc-weights reads its doc_id column).
    Packs in `exclude_packs` are skipped (exact pack ids).
    Returns {files, gb, seconds}."""
    t0, n, nbytes = time.time(), 0, 0
    src_root, dst_root = Path(src_root), Path(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)
    for f in sorted(src_root.rglob("*")):
        if not f.is_file():
            continue
        name = f.name
        if splits is None:
            keep = True
        else:
            keep = any(f"-{sp}-" in name for sp in splits) and not name.endswith((".quality_report.json", ".dump.md"))
            if keep and name.endswith(".docs.parquet") and "-validation-" not in name and not train_docs:
                keep = False
            if keep and shard_pack_id(name, splits) in set(exclude_packs):
                keep = False
        if keep:
            shutil.copyfile(f, dst_root / name)
            n += 1
            nbytes += f.stat().st_size
    res = {"files": n, "gb": round(nbytes / 2**30, 3), "seconds": round(time.time() - t0, 1)}
    print("staged", src_root, "->", dst_root, res, flush=True)
    return res


def _publish(local_dir: Path, final: Path, skip=()):
    """Copy a finished local run folder to the Volume; run_manifest.json goes last (its presence means the run is complete)."""
    if final.exists():
        shutil.rmtree(final)
    final.mkdir(parents=True)
    manifests = ("run_manifest.json", "run/run_manifest.json")
    for f in sorted(local_dir.rglob("*")):
        rel = f.relative_to(local_dir)
        if f.is_dir():
            (final / rel).mkdir(parents=True, exist_ok=True)
        elif str(rel) not in (*manifests, *skip):
            shutil.copyfile(f, final / rel)
    for m in manifests:
        if (local_dir / m).exists():
            shutil.copyfile(local_dir / m, final / m)
    volume.commit()


def doc_weights_label(arm, doc_weights="", sha256=""):
    """Name of the run folder: the arm, or `<arm>+<file stem>-<first 8 hex of the file's sha256>` with a doc-weights file: its own arm, never
    mixed with the plain one, and a changed file under the same name is another arm. Same format as common.doc_weights_arm (train_proxy's
    manifest arm; a test checks they agree)."""
    if not doc_weights:
        return arm
    if len(sha256) < 8:
        raise ValueError("doc_weights_label: the sha256 of the weight file is needed for the run label")
    return f"{arm}+{Path(doc_weights).stem}-{sha256[:8]}"


def _sha256_of_chunks(chunks):
    h = hashlib.sha256()
    for c in chunks:
        h.update(c)
    return h.hexdigest()


def _sha256_of_file(path):
    with open(path, "rb") as f:
        return _sha256_of_chunks(iter(lambda: f.read(1 << 20), b""))


def check_doc_weights_name(name):
    """The doc-weights argument is a plain file name inside /vol/doc_weights/ (no folders, no '..')."""
    if name and (Path(name).name != name or name in (".", "..") or not name.lower().endswith((".csv", ".parquet"))):
        raise SystemExit(f"--doc-weights {name!r}: give the file name of a .csv or .parquet in /vol/doc_weights/ (upload it with ::upload_doc_weights)")
    return name


def _stage_doc_weights(name):
    """Copy /vol/doc_weights/<name> to local disk; returns its local path."""
    src = Path(VOL_PATH, "doc_weights", name)
    if not src.is_file():
        raise FileNotFoundError(f"{src} is not on the Volume (upload it with `modal run modal_app.py::upload_doc_weights --file ...`)")
    dst = LOCAL / "doc_weights"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst / name)
    return dst / name


def _prepare(weights, with_validation, train_docs=False):
    """Local copies of the train shards (minus the mix's excluded packs), validation shards if asked, and heldout_v1."""
    for d in (LOCAL / "shards", LOCAL / "heldout"):
        if d.exists():
            shutil.rmtree(d)
    info = {"train": stage(f"{VOL_PATH}/shards", LOCAL / "shards", ["train"], _excluded_packs(weights), train_docs=train_docs)}
    if with_validation:
        info["validation"] = stage(f"{VOL_PATH}/shards", LOCAL / "shards", ["validation"])
    info["heldout"] = stage(f"{VOL_PATH}/heldout", LOCAL / "heldout", None)
    return info


@app.function(image=image, gpu=GPU_CLASS, cpu=4, volumes={VOL_PATH: volume}, timeout=DEFAULT_RUN_TIMEOUT_MIN * 60, startup_timeout=STARTUP_TIMEOUT_S, retries=0,
              max_containers=DEFAULT_MAX_CONTAINERS)
def run_arm(arm: str, seed: int, tokens: int, eval_h2: bool = True, eval_every: int = 0, doc_weights: str = "") -> dict:
    """Train one (arm, seed) then score it on heldout_v1 (H1) and the validation shards (H2). A finished run is returned as is (`main` has already checked its identity: reuse.py).
    `doc_weights`: name of a per-document weight file in /vol/doc_weights/ (passed to train_proxy as --doc-weights; the run folder is then
    /vol/runs/<arm>+<file stem>-<sha8 of the file>/s<seed>, the same arm label train_proxy writes in the manifest)."""
    check_doc_weights_name(doc_weights)
    volume.reload()
    sha = ""
    if doc_weights:
        src = Path(VOL_PATH, "doc_weights", doc_weights)
        if not src.is_file():
            raise FileNotFoundError(f"{src} is not on the Volume (upload it with `modal run modal_app.py::upload_doc_weights --file ...`)")
        sha = _sha256_of_file(src)
    label = doc_weights_label(arm, doc_weights, sha)
    final = Path(VOL_PATH, "runs", label, f"s{seed}")
    present = {str(f.relative_to(final)) for f in final.rglob("*") if f.is_file()} if final.exists() else set()
    if run_is_complete(present, eval_h2):
        h1 = json.loads((final / "eval" / "h1_summary.json").read_text())
        return {"arm": label, "seed": seed, "h1_bpb": h1["pooled"]["bpb"], "cached": True}
    py = sys.executable
    weights = f"{REMOTE_REPO}/teams/01-data-a/mix/weights/{arm}.yaml"
    prep = _prepare(weights, eval_h2, train_docs=bool(doc_weights))
    out = LOCAL / "out" / label / f"s{seed}"
    if out.exists():
        shutil.rmtree(out)
    cmd = [py, "train_proxy.py", "--weights", weights, "--shards", str(LOCAL / "shards"), "--seed", str(seed),
           "--tokens", str(tokens), "--device", "cuda", "--out", str(out)]
    if eval_every:
        cmd += ["--eval-every", str(eval_every), "--heldout", str(LOCAL / "heldout")]
    if doc_weights:
        cmd += ["--doc-weights", str(_stage_doc_weights(doc_weights))]
    _run(cmd)
    cmd = [py, "eval_proxy.py", "--checkpoint", str(out / "model.pt"), "--out", str(out / "eval"), "--device", "cuda",
           "--heldout", str(LOCAL / "heldout")]
    if eval_h2:
        cmd += ["--val-shards", str(LOCAL / "shards")]
    _run(cmd)
    _publish(out, final)
    h1 = json.loads((out / "eval" / "h1_summary.json").read_text())
    return {"arm": label, "seed": seed, "h1_bpb": h1["pooled"]["bpb"], "staging": prep}


@app.function(image=image, gpu=GPU_CLASS, cpu=4, volumes={VOL_PATH: volume}, timeout=PROBE_TIMEOUT_S, startup_timeout=STARTUP_TIMEOUT_S, retries=0,
              max_containers=1)
def probe_job(arm: str = "B0", steps: int = PROBE_STEPS) -> dict:
    """The probe: device self-test, `steps` training steps of one arm, H1 evaluation (full heldout_v1, totals asserted).
    Every probe writes to a NEW folder /vol/probe/<UTC stamp>-<id>/ and returns the result of THIS run (never a stale one)."""
    t_start = time.time()
    volume.reload()
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:6]
    final = Path(VOL_PATH, "probe", stamp)
    if final.exists():
        raise RuntimeError(f"{final} already exists")
    py = sys.executable
    weights = f"{REMOTE_REPO}/teams/01-data-a/mix/weights/{arm}.yaml"
    prep = _prepare(weights, False)
    out = LOCAL / "probe" / stamp
    out.mkdir(parents=True)
    _run([py, "model.py", "--selftest", "--device", "cuda", "--out", str(out / "selftest.json")])  # exits 1 if the mask test fails
    selftest = json.loads((out / "selftest.json").read_text())
    _run([py, "train_proxy.py", "--weights", weights, "--shards", str(LOCAL / "shards"), "--seed", "1234",
          "--tokens", str(steps * 16 * 1024), "--device", "cuda", "--out", str(out / "run")])
    t0 = time.time()
    _run([py, "eval_proxy.py", "--checkpoint", str(out / "run" / "model.pt"), "--out", str(out / "run" / "eval"), "--device", "cuda",
          "--heldout", str(LOCAL / "heldout")])
    eval_s = time.time() - t0
    rows = [json.loads(x) for x in (out / "run" / "metrics.jsonl").read_text().splitlines()]
    tail = rows[len(rows) // 3:]  # skip warm-up (first third)
    h1 = json.loads((out / "run" / "eval" / "h1_summary.json").read_text())
    step_tokens = json.loads((out / "run" / "run_manifest.json").read_text())["step_tokens"]
    res = {"probe_id": stamp, "arm": arm, "steps": len(rows),
           "tokens_per_s": sorted(r["tokens_per_s"] for r in tail)[len(tail) // 2],  # median, compute only (fwd + bwd + optimizer)
           "wall_tokens_per_s": wall_tokens_per_s(rows, step_tokens),  # batch fetch and logging included: what the cost guard uses
           "step_s_median": sorted(r["step_s"] for r in tail)[len(tail) // 2], "peak_mem_gb": rows[-1]["peak_mem_gb"],
           "optimizer_share": sum(r["optimizer_share"] for r in tail) / len(tail), "final_loss": rows[-1]["loss"],
           "eval_h1_s": eval_s, "h1_bpb": h1["pooled"]["bpb"], "h1_tokens": h1["pooled"]["tokens"], "h1_bytes": h1["pooled"]["bytes"],
           "metric_v1_totals_checked": h1["metric_v1_totals_checked"], "selftest": selftest, "sdpa_backend": selftest["sdpa"]["selected"],
           "staging": prep, "wall_s_total": time.time() - t_start}
    (out / "probe_result.json").write_text(json.dumps(res, indent=1))
    _publish(out, final, skip=("run/model.pt",))
    print("PROBE", json.dumps(res), flush=True)
    return res


# ------------------------------------------------------------------------------------------------ local entrypoints
def _latest_probe_tok_s():
    """Wall-clock tokens/s of the newest probe_result.json on the Volume (whose self-test passed), or None. A probe from before
    `wall_tokens_per_s` existed only has the compute-only `tokens_per_s`: used, with a warning (it overstates the speed)."""
    try:
        names = sorted(e.path.rstrip("/").split("/")[-1] for e in volume.listdir("/probe"))
    except Exception as e:  # noqa: BLE001
        print("could not list probes on the Volume:", type(e).__name__)
        return None
    for name in reversed(names):
        try:
            r = json.loads(b"".join(volume.read_file(f"/probe/{name}/probe_result.json")))
        except Exception:  # noqa: BLE001 - an incomplete probe folder: try the next older one
            continue
        if r.get("selftest", {}).get("pass") is False:
            continue
        if r.get("wall_tokens_per_s"):
            print(f"latest probe {name}: {r['wall_tokens_per_s']:,.0f} tok/s wall-clock ({r['tokens_per_s']:,.0f} compute only)")
            return float(r["wall_tokens_per_s"])
        print(f"WARNING: probe {name} has no wall_tokens_per_s (older probe): using its compute-only {r['tokens_per_s']:,.0f} tok/s, "
              "which ignores batch fetch and logging and so underestimates the cost. Re-run the probe, or pass --tok-s.")
        return float(r["tokens_per_s"])
    return None


def _volume_doc_weights_sha(name):
    """sha256 of /doc_weights/<name> on the Volume, or None if the file is not there. A listing that fails for another reason than
    "not found" raises (the callers must not take an unreadable Volume for an empty one)."""
    try:
        present = any(e.path.rstrip("/").split("/")[-1] == name for e in volume.listdir("/doc_weights"))
    except Exception as e:  # noqa: BLE001
        if isinstance(e, FileNotFoundError) or type(e).__name__ == "NotFoundError":  # no /doc_weights folder yet
            return None
        raise
    return _sha256_of_chunks(volume.read_file(f"/doc_weights/{name}")) if present else None


def _volume_run_files(arm, seed):
    """File paths (relative to the run folder) of /runs/<arm>/s<seed> on the Volume; empty only if the folder does not exist.
    Any other listing error raises: an unreadable Volume must not pass for an empty folder, or the reuse check would be skipped."""
    base = f"runs/{arm}/s{seed}/"
    try:
        entries = volume.listdir(f"/{base}", recursive=True)
    except Exception as e:  # noqa: BLE001
        if isinstance(e, FileNotFoundError) or type(e).__name__ == "NotFoundError":  # no such run folder yet
            return set()
        raise
    out = set()
    for e in entries:
        rel = e.path.strip("/")
        out.add(rel[len(base):] if rel.startswith(base) else rel)
    return out


def _reuse():
    """reuse.py (what makes a finished run the one asked for). Imported here, not at the top: inside the container this file is /root/modal_app.py
    and the proxy folder is not on sys.path; only the local entrypoint needs it."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import reuse  # noqa: PLC0415
    return reuse


def _volume_read(path):
    return b"".join(volume.read_file(path))


def _volume_shard_manifests():
    """{split: {shard_id: (pack_id, sha256 of the manifest file)}} of the shard-v1 manifests under /shards on the Volume (read-only), selected
    as common.discover_shards does: a .json with schema_version shard-v1 and a shard_id."""
    out = {}
    for e in volume.listdir("/shards", recursive=True):
        path = "/" + e.path.strip("/")
        if not path.endswith(".json") or path.endswith(".quality_report.json"):
            continue
        data = _volume_read(path)
        try:
            m = json.loads(data)
        except ValueError:
            continue
        if isinstance(m, dict) and m.get("schema_version") == "shard-v1" and "shard_id" in m:
            out.setdefault(m.get("split"), {})[m["shard_id"]] = (m.get("pack_id"), hashlib.sha256(data).hexdigest())
    return out


def _volume_file_sha256(path):
    return _sha256_of_chunks(volume.read_file(path))


def _reuse_differences(arm, seed, tokens, doc_weights, doc_sha, files, eval_h2, cache):
    """Compare the run on the Volume at runs/<label>/s<seed> with the run `main` would launch, locally and before any container starts:
    returns the (key, old, new) differences (reuse.reuse_differences), [] when the run may be reused or when there is no run_manifest.json
    to compare (nothing finished there, the job runs as before). Everything it reads on the Volume is read-only; `cache` holds what is the
    same for every job (shard manifests, heldout_v1 hash). Eval inputs are compared for the eval summaries that exist (H2 only if asked for)."""
    if "run_manifest.json" not in files:
        return []
    R = _reuse()
    from common import P1536_SHA256  # noqa: PLC0415
    label = doc_weights_label(arm, doc_weights, doc_sha)
    base = f"/runs/{label}/s{seed}"
    try:
        manifest = json.loads(_volume_read(f"{base}/run_manifest.json"))
        parts = [p for p in ("h1", "h2") if (p != "h2" or eval_h2) and f"eval/{p}_summary.json" in files]
        summaries = {p: json.loads(_volume_read(f"{base}/eval/{p}_summary.json")) for p in parts}
    except Exception as e:  # noqa: BLE001 - an unreadable record is not a reason to overwrite the run
        return [("run_manifest.json", f"unreadable: {type(e).__name__}: {e}", "a readable manifest")]
    mix = R.mix_identity(HERE.parent / "weights" / f"{arm}.yaml")  # the copy the image carries
    if "shards" not in cache:
        cache["shards"] = _volume_shard_manifests()
    all_shards = cache["shards"]
    train = {sid: sha for sid, (pack, sha) in all_shards.get("train", {}).items() if pack not in mix["exclude_packs"]}
    h1_sha = h2 = None
    if "h1" in parts:
        if "h1_sha" not in cache:
            cache["h1_sha"] = _volume_file_sha256("/heldout/heldout_v1.jsonl")
        h1_sha = cache["h1_sha"]
    if "h2" in parts:
        h2 = {sid: sha for sid, (_, sha) in all_shards.get("validation", {}).items()}
    expected = R.expected_identity(code=R.local_code_sha256(), args={"seed": seed, "tokens": tokens, "device": "cuda"}, mix=mix, doc_weights_sha256=doc_sha or None,
                                  train_shards=train, tokenizer_sha256=P1536_SHA256, torch_version=_torch_pin(), h1_file_sha256=h1_sha, h2_val_shards=h2)
    return R.reuse_differences(manifest, expected, summaries.get("h1"), summaries.get("h2"), eval_parts=tuple(parts))


@app.local_entrypoint()
def probe(arm: str = "B0", steps: int = PROBE_STEPS):
    """One probe job (<= 20 min, one cloud GPU): self-test, `steps` steps, H1 eval. Prints the result."""
    print(json.dumps(probe_job.remote(arm, steps), indent=1))


@app.local_entrypoint()
def main(arms: str = DEFAULT_ARMS, seeds: str = DEFAULT_SEEDS, tokens: int = DEFAULT_TOKENS, tok_s: float = 0.0,
         max_usd: float = 0.0, gpu_usd_h: float = 0.0, timeout_min: int = DEFAULT_RUN_TIMEOUT_MIN,
         max_containers: int = DEFAULT_MAX_CONTAINERS, no_h2: bool = False, eval_every: int = 0, dry_run: bool = False,
         max_worst_usd: float = 0.0, doc_weights: str = ""):
    """One cloud GPU job per (arm, seed) not yet finished on the Volume, after the cost guard. Launch with `modal run --detach modal_app.py::main`.
    `--max-usd`, `--max-worst-usd` and `--gpu-usd-h` (0 = not given) fall back to MAX_USD, MAX_WORST_USD and GPU_USD_PER_HOUR; the guard stops if one is missing.
    `--doc-weights <name>`: every job trains with /vol/doc_weights/<name> (per-document weights); the runs are filed as <arm>+<name stem>-<sha8 of the file>."""
    check_doc_weights_name(doc_weights)
    arm_list, seed_list = [a for a in arms.split(",") if a], [int(s) for s in seeds.split(",") if s]
    if tokens <= 0:
        raise SystemExit("--tokens must be positive (total training tokens per run, the same for every arm)")
    sha = ""
    if doc_weights:
        sha = _volume_doc_weights_sha(doc_weights)
        if not sha:
            raise SystemExit(f"--doc-weights: /doc_weights/{doc_weights} is not on the Volume. Upload it first: "
                             f"modal run modal_app.py::upload_doc_weights --file <{doc_weights}>. Nothing was launched.")
        print(f"doc weights {doc_weights}: sha256 {sha[:16]}, runs are filed as <arm>+{Path(doc_weights).stem}-{sha[:8]}")
    jobs, skipped, refused, cache = [], [], [], {}
    for a in arm_list:
        for s in seed_list:
            label = doc_weights_label(a, doc_weights, sha)
            files = _volume_run_files(label, s)
            diffs = _reuse_differences(a, s, tokens, doc_weights, sha, files, not no_h2, cache)  # [] unless a manifest exists and differs
            if diffs:
                refused.append((label, s, diffs))
            elif run_is_complete(files, not no_h2):
                skipped.append((label, s))
            else:
                jobs.append((a, s, tokens, not no_h2, eval_every, doc_weights))
    if refused:
        for label, s, diffs in refused:
            print(f"REFUSED {label} s{s}: the run on the Volume is not the run asked for. Differs in:")
            for line in _reuse().format_differences(diffs):
                print("    " + line)
        raise SystemExit(f"{len(refused)} run(s) on the Volume were made with other code, settings, mix, shards or token budget than this request "
                         f"(listed above). Nothing was launched and nothing on the Volume was changed or deleted. Use another arm / --doc-weights name, "
                         f"or move the old run folder away yourself (modal volume); re-using it under this name is never done automatically.")
    if skipped:
        print(f"skipped, already complete on the Volume with the same identity (run_manifest.json, eval outputs; code, settings, mix, shards, token budget checked): {[f'{a} s{s}' for a, s in skipped]}")
    if not jobs:
        print("every (arm, seed) is already complete on the Volume: nothing to launch")
        return
    known = tok_s if tok_s > 0 else _latest_probe_tok_s()
    _, msg = check_budget(len(jobs), tokens, known, max_usd, gpu_usd_h, timeout_min, max_worst_usd)
    print(msg)
    if dry_run:
        print("dry run: nothing launched")
        return
    fn = run_arm.with_options(timeout=int(timeout_min) * 60, max_containers=int(max_containers), retries=0)
    results = list(fn.starmap(jobs, return_exceptions=True))
    failed = []
    for job, r in zip(jobs, results):
        if isinstance(r, BaseException):
            failed.append(job)
            print(f"FAILED {doc_weights_label(job[0], job[5], sha)} seed {job[1]}: {type(r).__name__}: {r}")
        else:
            print(json.dumps(r))
    print(f"{len(jobs) - len(failed)} of {len(jobs)} jobs finished; failed: {[(doc_weights_label(j[0], j[5], sha), j[1]) for j in failed] or 'none'}")
    if failed:
        raise SystemExit(1)


@app.local_entrypoint()
def upload_doc_weights(file: str, force: bool = False):
    """Copy one per-document weight file (csv or parquet, columns doc_id,weight) to /doc_weights/<its name> on the Volume.
    Refuses to overwrite a file of the same name whose content differs (runs filed under the old content keep their own label, but the name
    would then mean two files): rename the new file, or pass --force."""
    p = Path(file).expanduser()
    check_doc_weights_name(p.name)
    if not p.is_file():
        raise SystemExit(f"{p} is not a file")
    local_sha = _sha256_of_file(p)
    on_volume = _volume_doc_weights_sha(p.name)
    if on_volume == local_sha:
        print(f"{p.name} is already on the Volume with the same content (sha256 {local_sha[:16]}): nothing uploaded")
        return
    if on_volume and not force:
        raise SystemExit(f"REFUSED: /doc_weights/{p.name} is already on the Volume with different content (Volume sha256 {on_volume[:16]}, "
                         f"yours {local_sha[:16]}). Give the new file another name, or pass --force to overwrite it. Nothing was uploaded.")
    if on_volume:
        print(f"--force: overwriting /doc_weights/{p.name} (sha256 {on_volume[:16]} -> {local_sha[:16]}); runs of the old content stay under their own label")
    with volume.batch_upload(force=True) as b:
        b.put_file(str(p), f"/doc_weights/{p.name}")
    print("uploaded", p.name, "sha256", local_sha[:16])


@app.local_entrypoint()
def upload(shards_dir: str, heldout_dir: str, tokenizer: str):
    """Copy the shards folder (d6-sample33-noh3/shards), heldout_v1 and the tokenizer to the Volume (existing files are overwritten)."""
    with volume.batch_upload(force=True) as b:
        b.put_directory(shards_dir, "/shards")
        b.put_directory(heldout_dir, "/heldout")
        b.put_file(tokenizer, "/tokenizer/tokenizer.json")
    print("uploaded")
