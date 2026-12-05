"""The full streamed chain on a part cleaned by claim (R7): run from the worktree root after r7_claim_timing.py.
out/r7-claim-timing/C holds train/en-dclm/part-99999.parquet (not in the manifest), cleaned with --claim and the run's
cfg/clean.json. This runs F2 (f2_part.py), then the shards stage in streaming mode (run_shards.py --manifest <run>/
pipeline_manifest.json, a manifest that records the clean stage only), then verify_shards.py --final, and prints what the
part manifest records."""
import hashlib, json, subprocess, sys, time
from pathlib import Path

run = Path("out/r7-claim-timing")
tok = Path("teams/03-tokenizer/release/tokenizer.json")
spec = ["--tokenizer", str(tok), "--tokenizer-sha256", hashlib.sha256(tok.read_bytes()).hexdigest(), "--vocab-size", "131072",
        "--eos-id", "130822", "--special-start", "130725"]
(run / "pipeline_manifest.json").write_text(json.dumps({"tool": "run_pipeline.py", "run_id": "r7-claim-timing", "git_commit": None,
                                                        "stages": [{"stage": "clean"}], "checks": []}), encoding="utf-8")
steps = {
    "f2": ["teams/01-data-a/pipeline/f2_part.py", "--inputs", str(run / "C"), "--out", str(run / "C-f2")],
    "shards": ["teams/01-data-a/shards/run_shards.py", "--input", str(run / "C-f2"), "--manifest", str(run / "pipeline_manifest.json"),
               *spec, "--dataset-version", "corpus-v1", "--out", str(run / "C-shards")],
    "verify": ["teams/01-data-a/shards/verify_shards.py", "--out", str(run / "C-shards"), "--manifest", str(run / "pipeline_manifest.json"),
               "--final", str(run / "C-f2"), *spec],
}
res = {}
for name, cmd in steps.items():
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, "-I", *cmd], capture_output=True, text=True)
    res[name] = {"exit": r.returncode, "wall_s": round(time.perf_counter() - t0, 2), "last": (r.stdout.strip().splitlines() or [""])[-1][:200]}
    if r.returncode:
        print(json.dumps(res, indent=1)); print(r.stdout[-1500:], r.stderr[-1500:]); sys.exit(f"{name} exited {r.returncode}")
summary = json.loads((run / "C-shards/shards_summary.json").read_text(encoding="utf-8"))
pm = json.loads((run / "C-shards/parts/train/en-dclm/part-99999.parquet.json").read_text(encoding="utf-8"))
cfg_sha = hashlib.sha256((run / "cfg/clean.json").read_bytes()).hexdigest()
res["summary"] = {"provenance": summary["settings"].get("provenance"), "verified": summary.get("verified"), "counts": summary.get("counts")}
res["part_manifest"] = {"mode": pm.get("mode"), "clean_scope": pm["clean"].get("scope"), "claim": pm["clean"].get("claim"),
                        "config_sha256_is_cfg": pm["clean"].get("config_sha256") == cfg_sha,
                        "raw_sha256_is_claim": pm["raw_input"]["sha256"] == (pm["clean"].get("claim") or {}).get("sha256"),
                        "signature_files": sorted((pm.get("minhash") or {}).get("files", {})), "drop_list": pm.get("drop_list")}
print(json.dumps(res, indent=1))
