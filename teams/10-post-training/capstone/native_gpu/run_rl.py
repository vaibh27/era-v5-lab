"""Drive capstone/rl_job_v1.py with --native-config on one 24 GB GPU: a random-init fixture model at the padded head width, the real final dictionary,
encoder and byte table, fixture tasks with a STAND-IN reward in the training step (a seeded coin: nothing is a result). The docker verifier runner
(guard, known-answer probe) is the real one.

    python run_rl.py OUTDIR [--stop-after-first] [rl_job_v1 args ...]
"""
import json
import os
import sys
from pathlib import Path

HOME = Path.home()
REPO = HOME / "gpu_native"
W = HOME / "gpu_work"
sys.path[:0] = [str(REPO / "teams/10-post-training/capstone"), str(REPO / "teams/10-post-training/rl-loop"), str(REPO / "teams/10-post-training/rl-data"),
                str(REPO / "teams/10-post-training/sft")]
os.environ["G10_STDIO_SECRET_PATHS"] = str(W / "fixture/cc.jsonl")
import rl_job_v1 as job  # noqa: E402
# the docker daemon here refuses --memory-swap equal to --memory: ~/gpu_work/bin/docker (first on PATH) passes -1 for it, nothing else changed


out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
extra = sys.argv[2:]
argv = ["--g5-root", str(REPO), "--run-folder", str(W / "run"), "--tokenizer", str(W / "tokenizer.json"), "--byte-table", str(HOME / "e2e/work/out/bt"),
        "--rl-tasks", str(W / "fixture/cc.jsonl"), "--train-pool", str(W / "fixture/train.pool.jsonl"), "--heldout-pool", str(W / "fixture/heldout.pool.jsonl"),
        "--device", "cuda", "--out", str(out), "--no-pack-check", "--no-git", "--origin", "g5_delivery",
        "--native-config", str(W / "native.yaml"), "--probe-file", str(W / "probe.json"), "--max-tokens", "512", "--k", "4", "--prompts-per-step", "2",
        "--max-new", "48", "--updates", "2", "--stand-in-reward", "0.5", "--screen-n", "4", "--heldout-n", "2", "--eval-k", "2", "--state-every", "1",
        "--reward-pool", "1", "--decode-seconds-per-prompt", "1.0", "--time-sync", *extra]
import atexit  # noqa: E402
import resource  # noqa: E402


def _write_peak_rss():     # the process peak resident set (kilobytes on Linux), for a run whose trainer records no device allocator peak
    (out / "peak_rss.json").write_text(json.dumps({"peak_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3)}))


atexit.register(_write_peak_rss)
sys.exit(job.main(argv))
