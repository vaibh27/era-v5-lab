"""Timing for clean_job.py --claim (R7): one real sample-1pct part, cleaner v1.3 with the repo's pipeline/clean.json.
Run from the worktree root (clean_job.py writes below ./out). argv: <sample_1pct folder> <part path in its manifest>.
  A: --only <part>        (the manifest run)
  B: --claim, same part   (the part checked against its claim; the manifest is not read)
  C: --claim, the same bytes under a part name that is not in the manifest, alone in a download folder
Prints each run's wall time and the cleaned part's sha256; A, B and C must clean to the same bytes."""
import hashlib, json, shutil, subprocess, sys, time
from collections import Counter
from pathlib import Path

root, part = Path(sys.argv[1]).resolve(), sys.argv[2]
out = Path("out/r7-claim-timing")
if out.exists():
    sys.exit(f"{out} exists; move it aside first")
manifest_path = root / "sample_manifest.json"
m = json.loads(manifest_path.read_text(encoding="utf-8"))
entry = next(s for s in m["shards"] if s["path"] == part)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

config = json.loads(Path("teams/01-data-a/pipeline/clean.json").read_text(encoding="utf-8"))
config.update(manifest=str(manifest_path), manifest_sha256=sha(manifest_path), sample="sample_1pct",
              expected_parts=dict(Counter(s["split"] for s in m["shards"])), input_root=str(root), output_root=str(out / "unused"))
cfg = out / "cfg" / "clean.json"
cfg.parent.mkdir(parents=True)
cfg.write_text(json.dumps(config, indent=2), encoding="utf-8")
cfg_sha = sha(cfg)

outside = f"{entry['split']}/{entry['pack_id']}/part-99999.parquet"
download = out / "download"
download.mkdir()
shutil.copyfile(root / part, download / "000_00000.parquet")
claims = {}
for name, p in (("B", part), ("C", outside)):
    claims[name] = out / f"claim-{name}.json"
    claims[name].write_text(json.dumps({"schema": "part-claim-v1", "part": p, "sha256": entry["sha256"],
                                        "bytes": entry["bytes"], "rows": entry["rows"]}), encoding="utf-8")

runs = {
    "A": ["--input-root", str(root), "--out", str(out / "A"), "--only", part],
    "B": ["--input-root", str(root), "--out", str(out / "B"), "--claim", str(claims["B"])],
    "C": ["--input-root", str(download), "--out", str(out / "C"), "--claim", str(claims["C"])],
}
res = {"part": part, "rows": entry["rows"], "bytes": entry["bytes"], "config_sha256": cfg_sha}
for name, extra in runs.items():
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, "-I", "teams/01-data-a/pipeline/clean_job.py", "--config", str(cfg), *extra],
                       capture_output=True, text=True)
    wall = round(time.perf_counter() - t0, 2)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:])
        sys.exit(f"run {name} exited {r.returncode}")
    s = json.loads((out / name / "job_summary.json").read_text(encoding="utf-8"))
    p = s["parts"][0]
    res[name] = {"wall_s": wall, "job_wall_seconds": s["wall_seconds"], "scope": s["scope"], "config_sha256_ok": s["config_sha256"] == cfg_sha,
                 "part": p["part"], "input_rows": p["input_rows"], "output_rows": p["output_rows"], "output_sha256": p["output_sha256"][:12],
                 "minhash_files": len((p.get("minhash") or {}).get("files", {}))}
res["same_cleaned_bytes"] = len({res[n]["output_sha256"] for n in runs}) == 1
res["config_unchanged"] = sha(cfg) == cfg_sha
print(json.dumps(res, indent=1))
