#!/usr/bin/env python3
"""Build peer_table.ipynb (Kaggle, 2 x T4) from run_peer.py and the settings below.

    python build_notebook.py

The notebook embeds this folder's run_peer.py and takes the rest of Team 9's code (harness_lab, the eval-mini spec,
the MILU task configs, the v1 checker, canary_scan.py) and Team 12's llama.cpp class (eval_mini/llamacpp_lm.py and
its guard test) from upstream main at UPSTREAM_COMMIT, so it runs without this branch being pushed.

Two sessions, so the 15 to 30 minute CUDA build of llama-cpp-python is paid once:
  SESSION = "hf"    models that fit in fp32 (HF class): sarvam-1, and SmolLM3-3B-Base's matched-setting runs
  SESSION = "gguf"  GGUF files (llama.cpp class): sarvam-1 bf16 (the backend check), SmolLM3-3B-Base bf16 (its Tier
                    A/B), Qwen3-30B-A3B-Base Q6_K (made here at llama.cpp b11669) with its MMLU 5-shot run, and Sarvam's
                    own Sarvam-30B Q4_K_M
Kaggle: Accelerator GPU T4 x2, Internet on, Add-ons > Secrets: HF_TOKEN (a read token of an account that accepted the
terms of ai4bharat/MILU), a model input qwen-lm/qwen-3/transformers/30b-a3b-base/1 for the Qwen3 jobs. Start the run in
the editor: Save Version > Save & Run All (Commit); a run started by `kaggle kernels push` does not get the secret.
The outputs are item-free; canary_scan.py checks them before the zip is made.
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


SETTINGS = '''
# --- settings -----------------------------------------------------------------------------------------------
SESSION = "__SESSION__"   # "hf" or "gguf" (see the first cell)
LIMIT = __LIMIT__         # a timing run: first N items per task (MMLU: N per subject); None = the real run
ONLY = None               # None = every job of the session; or a list of job names
SETUP_ONLY = __SETUP_ONLY__       # True: build and load-test everything, score made-up text only, read no benchmark
RUN_BY = "sourav-dhar"
UPSTREAM_COMMIT = "__UPSTREAM_COMMIT__"   # theschoolofai/era-v5-lab main: Team 9 and Team 12 code used as is
LLAMA_TAG, LLAMA_CPP_PYTHON = "b11669", "0.3.36"   # Team 12's pins
NOTEBOOK_VERSION = "__NOTEBOOK_VERSION__"           # sha256 of the embedded run_peer.py (first 12)

# Each job is one run_peer.py call. A job whose output file exists is skipped; a job cut off half way resumes
# from its state file (same arguments).
HF_JOBS = [
    dict(name="sarvam-1.fp32.lab", model="sarvamai/sarvam-1", revision="e9607337286ddf496d4a2562b194e489dcf3feea",
         args="--tier AB"),
    # SmolLM3's Tier A/B is in GGUF_JOBS: through HF fp32 it failed twice on Kaggle's T4 (30 Nov, README section 9)
    dict(name="smollm3-3b-base.fp32.check", model="HuggingFaceTB/SmolLM3-3B-Base",
         revision="d78a42f79198603e614095753484a04c10c2b940",
         # HellaSwag's full run is left out: TSAI on #909 keeps it out of public tables, and its Tier B score is enough
         args="--profile check --check-tasks arc_easy arc_challenge piqa"),
]
GGUF_JOBS = [
    # the backend check: the same model through llama.cpp (bf16 GGUF made here) as through the HF class above
    dict(name="sarvam-1.bf16-gguf.lab", model="sarvamai/sarvam-1", revision="e9607337286ddf496d4a2562b194e489dcf3feea",
         gguf=dict(source="convert", fmt="bf16"), args="--tier AB"),
    # SmolLM3 through HF fp32 failed twice on Kaggle's T4 at the same point (CUDA launch failure 47 s into the 5-shot
    # group, 30 Nov 16:50 and 21:11, also with the context capped at 8,192), so its Tier A/B row is scored here instead
    dict(name="smollm3-3b-base.bf16-gguf.lab", model="HuggingFaceTB/SmolLM3-3B-Base",
         revision="d78a42f79198603e614095753484a04c10c2b940", gguf=dict(source="convert", fmt="bf16"), args="--tier AB",
         note="HF fp32 failed twice on Kaggle T4 x2 (CUDA launch failure in the 5-shot group); scored through llama.cpp"),
    dict(name="qwen3-30b-a3b-base.Q6_K.lab", model="Qwen/Qwen3-30B-A3B-Base",
         revision="1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9", gguf=dict(source="convert", fmt="Q6_K", kaggle_model="30b-a3b-base"),
         args="--tier AB"),
    # Sarvam publishes only this GGUF (its weights are fp32, 128.6 GB); post-trained, no base model released
    dict(name="sarvam-30b.Q4_K_M.lab", model="sarvamai/sarvam-30b-gguf", revision="54e15edbbcb112e7d6c69b612e5041973e953c2f",
         gguf=dict(source="hub", fmt="Q4_K_M", pattern="sarvam-30b-Q4_K_M.gguf-*"), args="--tier AB",
         note="Sarvam's own GGUF of sarvamai/sarvam-30b @ 2784c524a2f2; a post-trained model, scored as a base model is"),
    # the longest job (14,042 items, 5-shot) goes last, so the Tier A/B rows are in before it
    dict(name="qwen3-30b-a3b-base.Q6_K.check", model="Qwen/Qwen3-30B-A3B-Base",
         revision="1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9", gguf=dict(source="convert", fmt="Q6_K", kaggle_model="30b-a3b-base"),
         args="--profile check --check-tasks mmlu_5shot"),
]
N_CTX = 8192
'''

SETUP = r'''
import datetime, glob, hashlib, json, os, platform, shlex, shutil, subprocess, sys, time
IN_KAGGLE = os.path.isdir("/kaggle/working")
OUT = "/kaggle/working/peer_out" if IN_KAGGLE else os.path.expanduser("~/peer_out_local")
WORK = "/kaggle/tmp/peer_work" if IN_KAGGLE else os.path.expanduser("~/peer_work_local")
for d in (OUT, f"{OUT}/logs", f"{OUT}/runs", WORK):
    os.makedirs(d, exist_ok=True)
HF_HOME = f"{WORK}/hf_home"      # eval work keeps its own Hugging Face cache (firewall section 4, rule 4)
os.environ["HF_HOME"] = HF_HOME

def sh(cmd, log=None):
    """Run a shell command, stream its output (and append it to a log), stop the notebook if it fails."""
    print("$", cmd, flush=True)
    full = f"set -o pipefail; ( {cmd} ) 2>&1" + (f" | tee -a {log}" if log else "")
    rc = subprocess.run(full, shell=True, executable="/bin/bash").returncode
    if rc != 0:
        raise RuntimeError(f"command failed (exit {rc}): {cmd}" + (f"; see {log}" if log else ""))

def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()

ENV = {"started": datetime.datetime.now().isoformat(timespec="seconds"), "session": SESSION, "limit": LIMIT,
       "run_by": RUN_BY, "notebook_version": NOTEBOOK_VERSION, "upstream_commit": UPSTREAM_COMMIT,
       "python": platform.python_version(), "jobs": {}, "gguf": {}}
def save_env():
    json.dump(ENV, open(f"{OUT}/environment.json", "w"), indent=1)
if shutil.which("nvidia-smi"):
    ENV["gpu"] = subprocess.run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader",
                                shell=True, capture_output=True, text=True).stdout.strip()
sh(f"df -h {WORK} | tail -1; free -g | head -2; nproc")
sh("curl -fsS -o /dev/null https://huggingface.co || (echo 'NO INTERNET: turn it on in the notebook settings' && false)")
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception as e:
    if not os.environ.get("HF_TOKEN") and not SETUP_ONLY:
        raise RuntimeError(f"HF_TOKEN missing ({e!r}): Add-ons > Secrets > HF_TOKEN (MILU is gated)")
ENV["hf_token"] = bool(os.environ.get("HF_TOKEN"))
if ENV["hf_token"]:   # a metadata call only: it reads no dataset file
    sh("curl -fsS -o /dev/null -H 'Authorization: Bearer '$HF_TOKEN https://huggingface.co/api/datasets/ai4bharat/MILU "
       "|| (echo 'HF_TOKEN cannot read ai4bharat/MILU: accept its terms with that account' && false)")
else:
    print("HF_TOKEN not attached (setup-only run): attach it under Add-ons > Secrets before the real run")
save_env()
'''

CODE_CELL = r'''
# Team 9 and Team 12 code from upstream main at a pinned commit, used as is; this folder's run_peer.py is embedded
REPO = f"{WORK}/era-v5-lab"
if not os.path.isdir(f"{REPO}/.git"):
    sh(f"git clone -q --filter=blob:none --no-checkout https://github.com/theschoolofai/era-v5-lab {REPO}")
    sh(f"git -C {REPO} sparse-checkout set teams/09-evaluation/harness_lab teams/09-evaluation/harness_code_indic "
       f"teams/09-evaluation/results teams/09-evaluation/decontam "
       f"teams/12-quantization/eval_mini && git -C {REPO} checkout -q {UPSTREAM_COMMIT}")
PEER = f"{REPO}/teams/09-evaluation/peer_table"
os.makedirs(PEER, exist_ok=True)
open(f"{PEER}/run_peer.py", "w").write(RUN_PEER)
assert hashlib.sha256(RUN_PEER.encode()).hexdigest()[:12] == NOTEBOOK_VERSION
ENV["run_peer_sha256"] = hashlib.sha256(RUN_PEER.encode()).hexdigest(); save_env()
print("code at", REPO, "commit", UPSTREAM_COMMIT[:12])
'''

VENV = r'''
# One evaluation venv at Team 9's pins (harness/requirements.txt). Kaggle's own torch does not import cleanly
# (Team 12's notes), so nothing of Kaggle's Python is used. The gguf session adds llama-cpp-python built with CUDA
# (15 to 30 min) and uses a CPU torch, which lm_eval_lab.py only imports.
EVAL = f"{WORK}/eval-venv"
PY = f"env -u PYTHONPATH {EVAL}/bin/python"     # without Kaggle's PYTHONPATH sitecustomize hook
PINS = "lm_eval==0.4.13 transformers==5.20.2 accelerate==1.15.0 datasets==5.1.0 sentencepiece==0.2.2 pyyaml"
if not os.path.exists(f"{EVAL}/.ready"):
    sh("pip install -q uv==0.13.6", log=f"{OUT}/logs/pip.log")
    sh(f"rm -rf {EVAL} && uv venv -q --python python3 {EVAL}", log=f"{OUT}/logs/venv.log")
    if SESSION == "hf":
        sh(f"uv pip install -q --python {EVAL}/bin/python torch==2.14.1 {PINS}", log=f"{OUT}/logs/venv.log")
    else:
        caps = sorted({c.replace(".", "") for c in subprocess.run("nvidia-smi --query-gpu=compute_cap --format=csv,noheader",
                       shell=True, capture_output=True, text=True).stdout.split()}) or ["75"]
        wheels = f"{WORK}/wheels"; os.makedirs(wheels, exist_ok=True)
        if not glob.glob(f"{wheels}/llama_cpp_python-{LLAMA_CPP_PYTHON}-*.whl"):
            print("compiling llama-cpp-python with CUDA (15 to 30 min)", flush=True)
            sh(f'CMAKE_ARGS="-DGGML_CUDA=on -DGGML_CUDA_NO_VMM=ON -DCMAKE_CUDA_ARCHITECTURES={";".join(caps)}" '
               f'pip wheel --no-deps --no-cache-dir -w {wheels} llama-cpp-python=={LLAMA_CPP_PYTHON}',
               log=f"{OUT}/logs/build_llama_cpp_python.log")
        wheel = glob.glob(f"{wheels}/llama_cpp_python-{LLAMA_CPP_PYTHON}-*.whl")[0]
        sh(f"uv pip install -q --python {EVAL}/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.14.1",
           log=f"{OUT}/logs/venv.log")
        sh(f"uv pip install -q --python {EVAL}/bin/python {wheel} {PINS}", log=f"{OUT}/logs/venv.log")
    open(f"{EVAL}/.ready", "w").write("ok")
probe = ("import json, platform, importlib.util as u, lm_eval, torch, transformers; "
         "d = {'python': platform.python_version(), 'lm_eval': lm_eval.__version__, 'torch': torch.__version__, "
         "'cuda': torch.cuda.is_available(), 'transformers': transformers.__version__}; "
         "d['llama_cpp_python'] = __import__('llama_cpp').__version__ if u.find_spec('llama_cpp') else None; "
         "print(json.dumps(d))")
res = subprocess.run(f'{PY} -c "{probe}"', shell=True, capture_output=True, text=True)
if res.returncode:
    raise RuntimeError("the evaluation venv does not work: " + res.stderr[-3000:])
ENV["packages"] = json.loads(res.stdout.strip().splitlines()[-1]); save_env(); print(ENV["packages"])
assert ENV["packages"]["lm_eval"] == "0.4.13"
assert SESSION == "gguf" or ENV["packages"]["cuda"], "torch sees no GPU: set the accelerator to GPU T4 x2"
'''

GGUF_TOOLS = r'''
# gguf session only: llama.cpp at the team's build for convert_hf_to_gguf.py and a CPU-only llama-quantize
if SESSION == "gguf":
    LCPP = f"{WORK}/llama.cpp"
    QUANTIZE = f"{LCPP}/build/bin/llama-quantize"
    if not os.path.exists(QUANTIZE):
        if not os.path.isdir(LCPP):
            sh(f"git clone -q --depth 1 --branch {LLAMA_TAG} https://github.com/ggml-org/llama.cpp {LCPP}")
        sh(f"cmake -S {LCPP} -B {LCPP}/build -DLLAMA_CURL=OFF -DGGML_CUDA=OFF && "
           f"cmake --build {LCPP}/build -j --target llama-quantize", log=f"{OUT}/logs/build_llama_quantize.log")
    CONV = f"{WORK}/convert-venv"
    if not os.path.exists(f"{CONV}/.ready"):
        sh(f"rm -rf {CONV} && uv venv -q --python python3 {CONV} && uv pip install -q --python {CONV}/bin/python "
           f"--index-strategy unsafe-best-match -r {LCPP}/requirements/requirements-convert_hf_to_gguf.txt {LCPP}/gguf-py "
           f"&& touch {CONV}/.ready", log=f"{OUT}/logs/convert_venv.log")

def gguf_for(job):
    """The job's GGUF file: made here from the pinned safetensors (bf16 as is; a quantized format via a Q8_0
    conversion, then llama-quantize with the output layer at Q8_0, as Team 12's quantize_eval.py), or the
    publisher's file from the Hub. Every safetensors or GGUF file is checked against the Hub's sha256 at the pinned
    revision, also when it comes from a mounted Kaggle model. Returns (path of the file or first shard, notes)."""
    from huggingface_hub import HfApi, snapshot_download
    g = job["gguf"]; key = f"{job['model']}@{job['revision'][:12]}:{g['fmt']}"
    if key in ENV["gguf"] and os.path.exists(ENV["gguf"][key]["path"]):
        return ENV["gguf"][key]["path"], ENV["gguf"][key]["notes"]
    name = job["model"].split("/")[-1]
    lfs_sha = lambda s: getattr(s.lfs, "sha256", None) or (s.lfs.get("sha256") if isinstance(s.lfs, dict) else None)
    if g["source"] == "hub":
        info = HfApi().model_info(job["model"], revision=job["revision"], files_metadata=True)
        local = snapshot_download(job["model"], revision=job["revision"], allow_patterns=[g["pattern"]],
                                  local_dir=f"{WORK}/{name}")
        shards = sorted(glob.glob(f"{local}/{g['pattern']}"))
        want = {s.rfilename: lfs_sha(s) for s in info.siblings if s.lfs}
        got = {os.path.basename(p): sha256(p) for p in shards}
        assert got and all(want[f] == h for f, h in got.items()), f"sha256 mismatch: {got} vs {want}"
        path, notes = shards[0], [f"GGUF {job['model']} @ {job['revision'][:12]}: {len(shards)} file(s), sha256 equal to "
                                  f"the Hub's: " + ", ".join(f"{f} {h[:12]}" for f, h in sorted(got.items()))]
    else:
        # Disk: Kaggle's disk (~120 GB) cannot hold a 30B model's safetensors (61 GB) and a bf16 GGUF (61 GB) together
        # (Qwen3-30B-A3B ran out at 30 Nov 15:30). So a quantized file is converted straight to Q8_0 (half the size), the
        # safetensors are deleted, and llama-quantize makes the format from the Q8_0 file (--allow-requantize). bf16 as before.
        path = f"{WORK}/{name}-{g['fmt']}.gguf"
        first = "bf16" if g["fmt"] == "bf16" else "q8_0"
        conv = path if g["fmt"] in ("bf16", "Q8_0") else f"{WORK}/{name}-q8_0.gguf"
        src = ""
        if not os.path.exists(path):
            small = ["*.json", "*.model", "*.txt", "*.tiktoken"]
            shutil.rmtree(f"{WORK}/hf_{name}", ignore_errors=True)   # a retry starts clean (no stale links or files)
            if os.path.exists(conv):
                os.remove(conv)
            if g.get("kaggle_model"):   # the safetensors from a mounted Kaggle model, each equal to the Hub's sha256
                info = HfApi().model_info(job["model"], revision=job["revision"], files_metadata=True)
                want = {s.rfilename: lfs_sha(s) for s in info.siblings if s.lfs and s.rfilename.endswith(".safetensors")}
                found = {os.path.basename(p): p for p in
                         glob.glob(f"/kaggle/input/**/{g['kaggle_model']}/**/*.safetensors", recursive=True)}
                assert want and set(found) == set(want), f"Kaggle input {g['kaggle_model']}: {sorted(found)} vs the Hub's {sorted(want)}"
                bad = [f for f, p in sorted(found.items()) if sha256(p) != want[f]]
                assert not bad, f"sha256 differs from the Hub's at {job['revision'][:12]}: {bad}"
                hf = snapshot_download(job["model"], revision=job["revision"], local_dir=f"{WORK}/hf_{name}", allow_patterns=small)
                for f, p in found.items():
                    os.symlink(p, f"{hf}/{f}")
                src = (f"; safetensors from the Kaggle model input {g['kaggle_model']}, all {len(found)} sha256 equal to "
                       f"the Hub's at {job['revision'][:12]}")
            else:
                hf = snapshot_download(job["model"], revision=job["revision"], local_dir=f"{WORK}/hf_{name}",
                                       allow_patterns=small + ["*.safetensors"])
            sh(f"df -h {WORK} | tail -1")
            sh(f"env -u PYTHONPATH {CONV}/bin/python {LCPP}/convert_hf_to_gguf.py {hf} --outtype {first} --outfile {conv}",
               log=f"{OUT}/logs/convert_{name}.log")
            shutil.rmtree(hf, ignore_errors=True)
            if conv != path:
                sh(f"{QUANTIZE} --allow-requantize --output-tensor-type q8_0 {conv} {path} {g['fmt']}",
                   log=f"{OUT}/logs/quantize_{name}_{g['fmt']}.log")
                os.remove(conv)
        notes = [f"GGUF made here from {job['model']} @ {job['revision'][:12]} with llama.cpp {LLAMA_TAG} "
                 f"(convert_hf_to_gguf.py --outtype {first}" + ("" if conv == path else
                 f", then llama-quantize --allow-requantize {g['fmt']} --output-tensor-type q8_0; no bf16 copy fits "
                 f"Kaggle's disk") + f"{src}), sha256 {sha256(path)[:16]}"]
    # Team 12's shifted-logprob guard (instructor, 28 Oct) on every file before it is scored; a failure stops the job
    sh(f"cd {REPO}/teams/12-quantization/eval_mini && {PY} test_llamacpp_lm.py {path}",
       log=f"{OUT}/logs/guard_{name}_{g['fmt']}.log")
    ENV["gguf"][key] = {"path": path, "bytes": sum(os.path.getsize(p) for p in glob.glob(path.replace("00001-of", "*-of")))
                        if "00001-of" in path else os.path.getsize(path), "notes": notes}
    save_env()
    return path, notes
'''

RUN = r'''
# SETUP_ONLY: each backend and model file is built, guarded and loaded, and scores made-up text (run_peer.py --smoke);
# no task is loaded and no benchmark file is read. A failure is recorded and the next check still runs.
if SETUP_ONLY:
    ENV["setup"] = {}
    checks = HF_JOBS[:2] if SESSION == "hf" else [j for j in GGUF_JOBS if j["name"] in ("sarvam-1.bf16-gguf.lab", "sarvam-30b.Q4_K_M.lab")]
    for job in checks:
        t0 = time.time(); out = f"{OUT}/setup/{job['name']}.smoke.json"
        try:
            cmd = (f"cd {PEER} && {PY} run_peer.py --smoke --model {job['model']} --revision {job['revision']} "
                   f"--out {out} --hf-home {HF_HOME}")
            if SESSION == "hf":
                cmd += " --backend hf --dtype float32 --parallelize"
            else:
                path, _ = gguf_for(job)
                cmd += f" --backend gguf --gguf {path} --format {job['gguf']['fmt']} --n-ctx {N_CTX}"
            sh(cmd, log=f"{OUT}/logs/setup_{job['name']}.log")
            ENV["setup"][job["name"]] = {"ok": True, "wall_clock_s": round(time.time() - t0),
                                         "smoke": json.load(open(out))}
        except Exception as e:
            ENV["setup"][job["name"]] = {"ok": False, "wall_clock_s": round(time.time() - t0), "error": repr(e)[-500:]}
        save_env(); print(job["name"], "ok" if ENV["setup"][job["name"]]["ok"] else "FAILED")

# the jobs of this session, in order; each one's log, records, item rows and state go to OUT
jobs = [] if SETUP_ONLY else HF_JOBS if SESSION == "hf" else GGUF_JOBS
jobs = [j for j in jobs if ONLY is None or j["name"] in ONLY]
tag = f"_limit{LIMIT}" if LIMIT else ""
failed = {}
for i, job in enumerate(jobs):
    out = f"{OUT}/runs/{job['name']}{tag}.json"
    if os.path.exists(out):
        print(job["name"], "done, skipped"); continue
    t0 = time.time()
    try:   # a failed job is recorded and the next one still runs, so the canary scan and the zip below always run
        cmd = (f"cd {PEER} && {PY} run_peer.py --model {job['model']} --revision {job['revision']} --out {out} "
               f"--hf-home {HF_HOME} {job['args']}" + (f" --limit {LIMIT}" if LIMIT else ""))
        if SESSION == "hf":
            # the context is capped at N_CTX, as the llama.cpp runs (lm-eval cuts a longer prompt from the left); SmolLM3's
            # own 65,536 let a 5-shot prompt fill a T4 (30 Nov 16:50: CUDA launch failure in the 5-shot group)
            cmd = "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True " + cmd
            cmd += f" --backend hf --dtype float32 --parallelize --max-length {N_CTX}"
        else:
            path, notes = gguf_for(job)
            cmd += f" --backend gguf --gguf {path} --format {job['gguf']['fmt']} --n-ctx {N_CTX}"
            cmd += "".join(f" --note {shlex.quote(n)}" for n in notes + ([job["note"]] if job.get("note") else []))
        sh(cmd, log=f"{OUT}/logs/{job['name']}{tag}.log")
        ENV["jobs"][job["name"]] = {"wall_clock_s": round(time.time() - t0), "out": os.path.basename(out),
                                    "finished": datetime.datetime.now().isoformat(timespec="seconds")}
    except Exception as e:
        failed[job["name"]] = repr(e)[-500:]
        ENV["jobs"][job["name"]] = {"wall_clock_s": round(time.time() - t0), "error": failed[job["name"]]}
        print(job["name"], "FAILED:", failed[job["name"]], flush=True)
    if SESSION == "gguf":   # free the disk: a GGUF no later job uses is deleted (its sha256 is in the notes)
        later = {f"{j['model']}@{j['revision'][:12]}:{j['gguf']['fmt']}" for j in jobs[i + 1:]}
        for key, g in ENV["gguf"].items():
            if key not in later and not g.get("deleted"):
                for f in glob.glob(g["path"].replace("00001-of", "*-of")) if "00001-of" in g["path"] else [g["path"]]:
                    if os.path.exists(f):
                        os.remove(f)
                g["deleted"] = True
    save_env()
'''

FINISH = r'''
# item-free check (eval firewall): the lab canary must not occur in anything that leaves the notebook; then the zip
ENV["finished"] = datetime.datetime.now().isoformat(timespec="seconds"); save_env()
if SESSION == "gguf" and os.path.isdir(f"{WORK}/wheels"):   # the CUDA wheel, kept for a later session
    shutil.copytree(f"{WORK}/wheels", f"{OUT}/wheels", dirs_exist_ok=True)
# a folder is scanned for .json/.jsonl/.md/.txt files only, so the logs are named one by one
logs = " ".join(sorted(glob.glob(f"{OUT}/logs/*.log")))
sh(f"cd {REPO}/teams/09-evaluation/decontam && {PY} canary_scan.py {OUT} {logs} --lab-only",
   log=f"{OUT}/logs/canary_scan.log")
for p in sorted(glob.glob(f"{OUT}/runs/*.json")):
    if p.endswith(".state.json"):
        continue
    for r in json.load(open(p))["records"]:
        if r["primary"]:
            print(f"{os.path.basename(p):45s} {r['task']:24s} {r['num_fewshot']}-shot {r['value']:6.2f} +- {r['stderr']} (n={r['n_items']})")
zip_path = shutil.make_archive(f"/kaggle/working/peer_{SESSION}{tag}" + ("_setup" if SETUP_ONLY else ""), "zip", OUT)
print("\nEverything is in", OUT, "and", zip_path, "(Kaggle: the version's Output tab)")
if not SETUP_ONLY and failed:   # after the scan and the zip, so the outputs are there to read
    raise RuntimeError(f"{len(failed)} job(s) failed: " + "; ".join(f"{k}: {v}" for k, v in failed.items()))
'''


def build(upstream_commit: str, session: str = "hf", limit: int | None = 20, out: Path | None = None,
          setup_only: bool = False) -> Path:
    run_peer = (HERE / "run_peer.py").read_text()
    version = hashlib.sha256(run_peer.encode()).hexdigest()[:12]
    settings = (SETTINGS.replace("__UPSTREAM_COMMIT__", upstream_commit).replace("__NOTEBOOK_VERSION__", version)
                .replace("__SESSION__", session).replace("__LIMIT__", str(limit))
                .replace("__SETUP_ONLY__", str(setup_only)))
    cells = [md(__doc__.split("\n\n", 1)[1].replace("    python build_notebook.py\n", "")),
             code(settings), code(SETUP), code("RUN_PEER = " + json.dumps(run_peer) + "\n" + CODE_CELL), code(VENV),
             code(GGUF_TOOLS), code(RUN), code(FINISH)]
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}, "accelerator": "GPU"}}
    out = out or HERE / "peer_table.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=True) + "\n")
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream-commit", required=True, help="theschoolofai/era-v5-lab commit with Team 9's code")
    ap.add_argument("--session", choices=["hf", "gguf"], default="hf")
    ap.add_argument("--limit", type=int, default=20, help="items per task for a timing run; 0 = the real run")
    ap.add_argument("--out", type=Path, help="notebook path (default: peer_table.ipynb here)")
    ap.add_argument("--setup-only", action="store_true", help="build and load-test only; no benchmark is read")
    a = ap.parse_args()
    print("wrote", build(a.upstream_commit, a.session, a.limit or None, a.out, a.setup_only))
