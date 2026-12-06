"""Capstone 6 evidence: real raw parts streamed by stream_v1.py with Team 1's production stages, then the new streamed-run
checks on the store. Validation, not pipeline code.

    python -I teams/01-data-a/jobs/logs/2026-12-05-c6-production-checks/scripts/run_store_check.py \
        --raw <raw root> --log <log dir> [--direct] [--s3 s3://<bucket>/<prefix>] <split>/<pack>/<file>.parquet ...

Run from the repository root, at a commit (stream_v1.py pins it in each done marker). Writes data under out/c6-store-check/
(refused if it exists) and logs into --log:
  1. the run of record corpus-v1-stream-v13 (its committed cfg/clean.json and pipeline_manifest.json, byte for byte);
  2. the queue (the rehearsal's make_queue.py: each raw part with its part-claim-v1 file), worker class shared;
  3. stream_v1.py run with the stages of 2026-12-04-stream-rehearsal-two-parts (clean --claim, shards --no-f2 with p1536,
     keep_clean), plus --special-end 131072 on the shards stage (TSAI's argument; p1536's block ends at the vocabulary's end,
     so the shards are the same as without it);
     --direct (where stream_v1.py cannot run: its local store's claims need fcntl, POSIX only): each part's stages are run
     as stream_v1.py runs them (the raw part and its claim.json in {in}, then each stage's {out} is the next one's {in}),
     the last stage's output is copied to out/<part id>/ and done/<part id>.json is stream_v1.done_record() of it;
  4. part_invariants.py --store --queue on the store (rows, tokens, files, links, coverage);
  5. s3_readback.py --store --queue: --dry-run, or with --s3 a real read-back of every part's out/<id>/ after uploading the
     store there (aws s3 sync or boto3; the S3 test uses moto, see colab_s3.py);
  6. verify_shards.py strict (no --allow-no-header-sha) on every part's upload, against its kept clean output.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[6]
REHEARSAL = "teams/01-data-a/jobs/logs/2026-12-04-stream-rehearsal-two-parts"
RECORD = "teams/01-data-a/jobs/2026-12-04-corpus-v1-stream-v13"
ROOT = Path("out/c6-store-check")
RUN, STORE, WORK, KEEP = ROOT / "run", ROOT / "corpus/shared/c6-run", ROOT / "work", ROOT / "clean-kept"
P1536 = ["--tokenizer", "teams/03-tokenizer/release/tokenizer.json", "--tokenizer-sha256",
         "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b", "--vocab-size", "131072", "--eos-id", "130822",
         "--special-start", "130725"]


SCRUB = []  # (local path, what the logs show instead)
BLOCKS = "--first-shard" in (REPO / "teams/01-data-a/shards/run_shards.py").read_text(encoding="utf-8")  # with #1422


def step(log, name, cmd):
    t = time.time()
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, encoding="utf-8", errors="replace")
    text = f"$ {' '.join(map(str, cmd))}\n{p.stdout}{p.stderr}exit {p.returncode}, {time.time() - t:.1f} s wall\n"
    for local, shown in SCRUB + [(sys.executable, "python"), (str(REPO), "<repo>"), (REPO.as_posix(), "<repo>")]:  # no machine paths
        text = text.replace(local, shown)
    (log / f"{name}.log").write_text(text, encoding="utf-8")
    print(f"== {name}: exit {p.returncode}, {time.time() - t:.1f} s")
    return p.returncode


def direct(log, py, commit):
    """The stages of every queued part, run and stored as stream_v1.py does (see the module text, step 3 --direct)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("stream_v1", REPO / "teams/02-data-b/pipeline/stream_v1.py")
    stream_v1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stream_v1)
    stages = json.loads((REPO / ROOT / "stages.json").read_text(encoding="utf-8"))
    worst = 0
    queue = [json.loads(line) for line in (REPO / STORE / "queue.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if BLOCKS:  # #1422: stream_v1.py gives every queue part its first_shard and max_shards when it makes the queue
        queue = stream_v1.assign_first_shards(queue)
        (REPO / STORE / "queue.jsonl").write_text("".join(json.dumps(q, sort_keys=True) + "\n" for q in queue), encoding="utf-8")
    for q in queue:
        pid, work = q["part"], REPO / WORK / q["part"]
        prev = work / "raw"
        prev.mkdir(parents=True)
        for f in q["files"]:
            shutil.copyfile(f["url"], prev / f["name"])
        for n, st in enumerate(stages["stages"]):
            out = work / f"{n:02d}-{st['name']}"
            out.mkdir()
            cmd = [c.replace("{python}", py).replace("{in}", str(prev)).replace("{out}", str(out)).replace("{part}", pid)
                   .replace("{first_shard}", str(q.get("first_shard", 0))).replace("{max_shards}", str(q.get("max_shards", 0))) for c in st["cmd"]]
            worst = max(worst, step(log, f"02_{pid}_{n:02d}_{st['name']}", cmd))
            prev = out
        up = REPO / STORE / "out" / pid
        shutil.copytree(prev, up, ignore=shutil.ignore_patterns(*stages.get("skip", [])))
        (REPO / STORE / "done").mkdir(parents=True, exist_ok=True)
        outputs = [{"key": f"out/{pid}/{f.relative_to(up).as_posix()}", "bytes": f.stat().st_size, "sha256": stream_v1.sha256_file(f)}
                   for f in sorted(up.rglob("*")) if f.is_file()]  # stream_v1.py's upload list, as upload_verified() records it
        record = {"part": pid, "outputs": outputs, **stream_v1.done_record(up, commit), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        (REPO / STORE / "done" / f"{pid}.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return worst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--s3")
    ap.add_argument("--direct", action="store_true")
    ap.add_argument("parts", nargs="+")
    a = ap.parse_args(argv)
    if (REPO / ROOT).exists():
        raise SystemExit(f"{ROOT} exists; move it aside first")
    log = a.log.resolve()
    SCRUB.extend([(str(a.raw.resolve()), "<raw>"), (a.raw.resolve().as_posix(), "<raw>")])
    log.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    (REPO / RUN / "cfg").mkdir(parents=True)
    shutil.copyfile(REPO / RECORD / "run_of_record/cfg/clean.json", REPO / RUN / "cfg/clean.json")
    shutil.copyfile(REPO / RECORD / "run_of_record/pipeline_manifest.json", REPO / RUN / "pipeline_manifest.json")
    stages = json.loads((REPO / REHEARSAL / "stages.json").read_text(encoding="utf-8"))
    stages["_note"] = "Capstone 6: the rehearsal's stages with this run's folders, and --special-end on the shards stage."
    for s in stages["stages"]:
        s["cmd"] = [c.replace("out/pipeline/corpus-v1-stream-v13-clean", RUN.as_posix())
                     .replace("out/corpus-v1-stream-v13-inputs/pack_metadata.json", f"{RECORD}/inputs/pack_metadata.json")
                     .replace("out/corpus-v1-stream-v13-clean-kept", KEEP.as_posix()) for c in s["cmd"]]
        if s["name"] == "shards":
            s["cmd"][s["cmd"].index("--special-start") + 2:s["cmd"].index("--special-start") + 2] = ["--special-end", "131072"]
            if BLOCKS:  # #1422: each part's block of shard numbers, from its queue line
                s["cmd"][-2:-2] = ["--first-shard", "{first_shard}", "--max-shards", "{max_shards}"]
    (REPO / ROOT / "stages.json").write_text(json.dumps(stages, indent=1), encoding="utf-8")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    (log / "00_env.txt").write_text(f"git {commit}\npython {sys.version.split()[0]} on {sys.platform}\n", encoding="utf-8")
    t0 = time.time()
    codes = {}
    codes["01_make_queue"] = step(log, "01_make_queue", [py, "-I", f"{REHEARSAL}/scripts/make_queue.py", "--raw", a.raw.resolve(),
                                                         "--claims", ROOT / "claims", "--out", STORE / "queue.jsonl",
                                                         "--worker-class", "shared", *a.parts])
    if a.direct:
        codes["02_stream"] = direct(log, py, commit)
    else:
        codes["02_stream"] = step(log, "02_stream", [py, "-I", "teams/02-data-b/pipeline/stream_v1.py", "run", "--queue",
                                                 STORE / "queue.jsonl", "--stages", ROOT / "stages.json", "--store", STORE,
                                                 "--worker-class", "shared", "--work", WORK / "w1", "--idle-shutdown", "0", "--poll", "0"])
    pins = REPO / ROOT / "approved_pins.json"  # the approved run: p1536, no F2 by decision; the cleaner pins come from the run of record
    pins.write_text(json.dumps({"tokenizer_sha256": P1536[3], "f2": "not run by decision", "f2_set_sha256": ""}, indent=1) + "\n", encoding="utf-8")
    codes["03_part_invariants"] = step(log, "03_part_invariants", [py, "-I", "teams/01-data-a/pipeline/part_invariants.py", "--store", STORE,
                                                                   "--queue", STORE / "queue.jsonl", "--run-of-record", RUN,
                                                                   "--expect-pins", pins, "--out", ROOT / "invariants"])
    rb = [py, "-I", "teams/01-data-a/pipeline/s3_readback.py", "--store", STORE, "--queue", STORE / "queue.jsonl", "--out", ROOT / "receipt.json"]
    codes["04_s3_readback"] = step(log, "04_s3_readback", rb + (["--s3", a.s3] if a.s3 else ["--s3", "s3://not-uploaded/c6-run", "--dry-run"]))
    for up in sorted((REPO / STORE / "out").iterdir()):
        codes[f"05_verify_{up.name}"] = step(log, f"05_verify_shards_{up.name}", [py, "-I", "teams/01-data-a/shards/verify_shards.py", "--out",
                                                                               up, "--final", KEEP / up.name, *P1536, "--special-end", "131072",
                                                                               "--pack-table", f"{RECORD}/inputs/pack_metadata.json"])
    for f in ("invariants/part_invariants.json", "invariants/part_invariants.csv", "receipt.json", "stages.json", "approved_pins.json"):
        shutil.copyfile(REPO / ROOT / f, log / Path(f).name)
    (log / "store_files.txt").write_text("".join(f"{p.relative_to(REPO / STORE).as_posix()}\n" for p in sorted((REPO / STORE).rglob("*")) if p.is_file()),
                                         encoding="utf-8")
    (log / "99_summary.txt").write_text(json.dumps({"exit_codes": codes, "wall_seconds": round(time.time() - t0, 1)}, indent=1) + "\n",
                                        encoding="utf-8")
    print(json.dumps(codes))
    return 0 if not any(codes.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
