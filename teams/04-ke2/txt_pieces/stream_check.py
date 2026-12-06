"""Two real .txt pieces through stream_v1 with Team 1's clean and shards stages, at the production piece size (T04, 6 Dec 2026).

    python -I teams/04-ke2/txt_pieces/stream_check.py --work out/t04-txt \
        --json teams/04-ke2/txt_pieces/results/stream_check_hi_joint.json

Run it from the repository root, in Team 1's environment (teams/01-data-a/jobs/2026-11-19-first-training/
requirements_pipeline.txt), from a clean checkout (stream_v1 pins its commit in every done marker) whose files have LF line
endings (the cleaner's sha256 is a pin). --work must be under ./out: clean_job.py writes only there.

The queue is the two 128,000,000-byte pieces at the hi-1/hi-2 joint of ind-hi-indiccorp:
  ind-hi-indiccorp--data__hi-1.txt--p00208, the last piece of hi-1 (37,096,882 bytes), which reads into hi-2 to finish the
  line that runs over the joint, and ind-hi-indiccorp--data__hi-2.txt--p00000, which skips that line.
Each queue line names no file to download ("files": []): the part stage fetches its piece. first_shard is the piece's place
in the whole pack times stream_v1's block, as make-queue numbers the files of a pack, and the line carries the pack's lane
and lane cap (indic-hi, 12.4) as make-queue --lanes writes them.

--mode run (the default) runs stream_v1.py run with stages_txt_part_nof2.json, which does for each part: claim; part
(txt_to_part.py); clean (cleaner v1.3); shards (p1536); the done record, which refuses a part whose manifests record a
cleaner or tokenizer other than pins_v1.json's, or none (#1502); upload; read-back; done marker. Its claims lock files with
fcntl, so it needs a POSIX host. --mode steps makes the same per-part calls as stream_v1's run(), in its order, without the
claims: check_upload_allow, check_worker_class, script_commit_of, expected_pins (pins_v1.json), then for each part
download (no file), input_sha256s, run_stages, done_record(out, commit, pins), upload_verified (the upload list, the skip
list and the raw-bytes check, each upload read back) and the done marker. It runs on any host.

This script then reads the done markers (their pins must be pins_v1.json's), converts each piece again on its own in a
child process that reports its time and peak memory, to get its claim (the part's sha256 must be the one the clean job
recorded from the claim: the conversion gives the same bytes each time), checks the counts (rows into the cleaner = the
part's rows), and checks that the piece's sha256 is in the part manifest's clean.claim and in the done marker (TSAI on
#1511). Counts, hashes and offsets only: no text is
kept. Local paths are taken out of the logs it copies next to --json.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import txt_to_part as tt  # noqa: E402

LAB = tt.LAB
PIPE = LAB / "teams/02-data-b/pipeline"
sys.path.insert(0, str(PIPE))
import stream_v1  # noqa: E402

PACK = "ind-hi-indiccorp"
PARTS = ["ind-hi-indiccorp--data__hi-1.txt--p00208", "ind-hi-indiccorp--data__hi-2.txt--p00000"]
STAGES = HERE / "stages_txt_part_nof2.json"
CAPS = LAB / "teams/02-data-b/supply/source_list_v1_caps_1t.csv"  # #1406: each pack's lane and lane cap
# A child process converts a piece again and prints its claim, its wall time (download included) and its own peak memory
# (ru_maxrss where the resource module exists, else the operating system's peak-memory counter for the process).
CONVERT_AND_MEASURE = """
import json, sys, time
sys.path.insert(0, sys.argv[1])
import txt_to_part as tt
t = time.perf_counter()
claim = tt.convert(sys.argv[2], sys.argv[3])
seconds = time.perf_counter() - t
if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes as wt
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD)] + [(n, ctypes.c_size_t) for n in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
            "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
    k32.GetCurrentProcess.restype = wt.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(Counters), wt.DWORD]
    c = Counters()
    c.cb = ctypes.sizeof(c)
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        raise OSError("GetProcessMemoryInfo failed")
    peak = c.PeakWorkingSetSize
else:
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
print(json.dumps({"claim": claim, "seconds": round(seconds, 1), "peak_memory_bytes": peak}))
"""


def convert_and_measure(pid: str, out: str) -> dict:
    """The piece converted again in a child process: its claim, seconds and peak memory."""
    r = subprocess.run([sys.executable, "-I", "-c", CONVERT_AND_MEASURE, str(HERE), pid, out], capture_output=True,
                       text=True, check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def queue_lines(parts: list[str]) -> list[dict]:
    """stream_v1 queue lines for pieces of PACK: no file to download, first_shard from the place in the whole pack, and the
    pack's lane and lane cap from #1406's caps file (make-queue --lanes, #1471: the sharded global dedup needs them)."""
    every = tt.part_ids(PACK)
    place = {pid: (k, len(every)) for k, pid in enumerate(every)}
    queue = [{"part": pid, "worker": "shared", "files": []} for pid in parts]
    stream_v1.assign_first_shards(queue, place)
    return stream_v1.add_lanes(queue, stream_v1.source_lanes(CAPS))


def steps(queue: list[dict], store_spec: str, work: Path, log) -> int:
    """stream_v1 run()'s per-part calls, in its order, without the claims (which need fcntl). 0 if every part is done."""
    spec_file = json.loads(STAGES.read_text(encoding="utf-8"))
    stages = spec_file["stages"]
    upload = stream_v1.check_upload_allow(spec_file.get("upload"))
    skip = stream_v1.check_upload_allow(spec_file.get("skip"), "skip", required=False)
    stream_v1.check_worker_class(queue, "shared", store_spec, stream_v1.known_workers())
    commit = stream_v1.script_commit_of()
    expected = stream_v1.expected_pins(stream_v1.PINS_FILE)
    store = stream_v1.open_store(store_spec)
    log(f"commit {commit}; pins {expected}")
    code = 0
    for part in queue:
        pid = part["part"]
        pwork = work / pid
        t = time.perf_counter()
        try:
            raw = stream_v1.download(part, pwork / "raw")  # the queue line names no file: an empty folder
            inputs = stream_v1.input_sha256s(part, raw)
            out = stream_v1.run_stages(part, raw, pwork, stages)
            pins = stream_v1.done_record(out, commit, expected)  # #1502: another cleaner or tokenizer, or none, fails here
            outputs, left = stream_v1.upload_verified(part, out, store, allow=upload, inputs=inputs, skip=skip)
        except Exception as err:  # noqa: BLE001 (any failure fails the part, as in stream_v1's run())
            log(f"FAILED {pid}: {type(err).__name__}: {err}")
            code = 1
            continue
        finally:
            for f in sorted(pwork.glob("*.log")):  # the stage logs, kept next to the work folder
                (work.parent / "logs" / pid).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, work.parent / "logs" / pid / f.name)
        shutil.rmtree(pwork)  # raw data and local outputs go only after every upload is verified
        store.put_json(f"done/{pid}.json", {"part": pid, "outputs": outputs, "at": stream_v1.now(), **pins})
        log(f"done {pid}: {len(outputs)} files uploaded and verified; left out {left}; {time.perf_counter() - t:.1f} s")
    return code


def scrub(text: str) -> str:
    """The text without this machine's paths."""
    for path, name in ((LAB.resolve(), "<lab>"), (Path.home().resolve(), "<home>")):
        for form in (str(path), path.as_posix()):
            text = text.replace(form, name)
    return text


def find_claim(manifests: list[dict]) -> dict | None:
    """The part-claim-v1 that the clean job recorded, wherever the part manifest holds it."""
    stack = list(manifests)
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            if x.get("schema") == "part-claim-v1":
                return x
            stack.extend(x.values())
        elif isinstance(x, list):
            stack.extend(x)
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="a folder under ./out for the queue, the store and the work folders")
    ap.add_argument("--json", required=True, help="where to write the results")
    ap.add_argument("--mode", choices=("run", "steps"), default="run",
                    help="run: stream_v1.py run (POSIX); steps: run()'s per-part calls without the claims (any host)")
    a = ap.parse_args(argv)
    work = Path(a.work)
    if work.exists():
        raise SystemExit(f"{work} exists: give a new folder, so the run starts with an empty store")
    work.mkdir(parents=True)
    t0 = time.perf_counter()
    queue = queue_lines(PARTS)
    qpath = work / "queue.jsonl"
    qpath.write_text("".join(json.dumps(q) + "\n" for q in queue), encoding="utf-8", newline="\n")
    store = work / "corpus" / "shared"
    log_path = work / f"stream_v1_{a.mode}.log"
    if a.mode == "run":
        cmd = [sys.executable, "-I", str(PIPE.relative_to(LAB) / "stream_v1.py"), "run", "--queue", str(qpath),
               "--worker-class", "shared", "--stages", str(STAGES.relative_to(LAB)), "--store", str(store),
               "--work", str(work / "work"), "--worker-id", "t04-w1", "--idle-shutdown", "0", "--poll", "0"]
        with open(log_path, "w", encoding="utf-8") as log:
            exit_code = subprocess.run(cmd, cwd=LAB, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    else:
        with open(log_path, "w", encoding="utf-8") as log:
            def say(msg):
                print(msg, file=log, flush=True)
            exit_code = steps(queue, str(store), work / "work", say)
    run_seconds = round(time.perf_counter() - t0, 1)
    print(f"stream_v1 {a.mode} exited {exit_code} in {run_seconds} s (log {log_path})", flush=True)
    pins = stream_v1.expected_pins(stream_v1.PINS_FILE)
    parts = []
    for q in queue:
        pid = q["part"]
        done_path = store / "done" / f"{pid}.json"
        done = json.loads(done_path.read_text(encoding="utf-8")) if done_path.is_file() else None
        res = {"part": pid, "first_shard": q["first_shard"], "max_shards": q["max_shards"], "done_marker": done is not None}
        if done is not None:
            res["pins"] = done["pins"]
            res["pins_equal_pins_v1"] = all(done["pins"].get(k) == v for k, v in pins.items())
            res["counts"] = done["counts"]
            res["outputs"] = [{"key": o["key"].split(f"/{pid}/", 1)[-1], "bytes": o["bytes"], "sha256": o["sha256"]}
                              for o in done["outputs"]]
            manifests = [json.loads((store / o["key"]).read_text(encoding="utf-8")) for o in done["outputs"]
                         if o["key"].endswith(".json") and (store / o["key"]).is_file()]
            recorded = find_claim(manifests)
            with tempfile.TemporaryDirectory(prefix="t04-again-") as tmp:
                again = convert_and_measure(pid, tmp)  # the same piece, converted again on its own
            claim = again["claim"]
            res["convert_again"] = {"seconds_download_included": again["seconds"],
                                    "peak_memory_bytes": again["peak_memory_bytes"]}
            res["claim"] = {k: claim[k] for k in ("part", "sha256", "bytes", "rows", "piece_sha256")}
            res["piece"] = {k: claim["piece"][k] for k in ("start", "end", "sha256", "owned", "owned_sha256", "lines",
                                                          "blank_lines", "non_empty_lines", "documents", "repeated_lines",
                                                          "bytes_fetched_around")}
            res["clean_job_recorded_claim"] = recorded
            res["same_part_as_the_run"] = recorded is not None and all(recorded.get(k) == claim[k] for k in
                                                                       ("part", "sha256", "bytes", "rows"))
            res["rows_into_the_cleaner_equal_the_parts_rows"] = done["counts"].get("rows_raw") == claim["rows"]
            # TSAI on #1511: the piece's sha256 in the part manifest (the claim the clean job recorded) and the done marker
            res["piece_sha256_in_the_part_manifest"] = (recorded or {}).get("piece_sha256") == claim["piece"]["sha256"]
            res["piece_sha256_in_the_done_marker"] = done.get("piece_sha256") == claim["piece"]["sha256"]
            res["pass"] = (res["pins_equal_pins_v1"] and res["same_part_as_the_run"]
                           and res["rows_into_the_cleaner_equal_the_parts_rows"]
                           and res["piece_sha256_in_the_part_manifest"] and res["piece_sha256_in_the_done_marker"])
        else:
            res["pass"] = False
        parts.append(res)
        print(f"{pid}: done marker {res['done_marker']}; pins = pins_v1.json {res.get('pins_equal_pins_v1')}; counts "
              f"{res.get('counts')}; same part as the run {res.get('same_part_as_the_run')}; piece sha256 in the part "
              f"manifest {res.get('piece_sha256_in_the_part_manifest')}, in the done marker "
              f"{res.get('piece_sha256_in_the_done_marker')}", flush=True)
    (b1, b2) = (parts[0].get("piece", {}).get("owned", [None, None])[1], parts[1].get("piece", {}).get("owned", [None])[0])
    leftover = sorted(str(p.relative_to(work)) for p in (work / "work").rglob("*") if p.is_file()) if (work / "work").exists() else []
    ok = exit_code == 0 and all(p["pass"] for p in parts) and b1 is not None and b1 == b2
    out = {
        "check": "two real .txt pieces of ind-hi-indiccorp (the hi-1/hi-2 joint, 128,000,000-byte pieces) through stream_v1 "
                 "with Team 1's clean and shards stages; the done markers must pin pins_v1.json's cleaner and tokenizer",
        "verdict": "PASS" if ok else "FAIL",
        "mode": a.mode,
        "commit": stream_v1.script_commit_of(),
        "stages": STAGES.relative_to(LAB).as_posix(),
        "pins_v1": pins,
        "code_sha256": {n: tt.sha256_file(HERE / n) for n in ("txt_pieces.py", "txt_to_part.py", "stream_check.py",
                                                               "stages_txt_part_nof2.json")},
        "cleaner_sha256_on_disk": tt.sha256_file(LAB / "teams/01-data-a/spec_v1_3/clean.py"),
        "python": sys.version.split()[0],
        "stream_v1_exit": exit_code,
        "stream_v1_seconds": run_seconds,
        "queue": queue,
        "parts": parts,
        "pieces_meet_at_the_joint": b1 is not None and b1 == b2,
        "files_left_in_the_work_folder": leftover,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    dest = Path(a.json)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(scrub(json.dumps(out, indent=1, ensure_ascii=False)) + "\n", encoding="utf-8", newline="\n")
    logs = [log_path] + sorted((work / "logs").rglob("*.log")) if (work / "logs").exists() else [log_path]
    with open(dest.with_suffix(".stages.log"), "w", encoding="utf-8", newline="\n") as f:  # the run's and each stage's log
        for p in logs:
            f.write(f"==== {p.relative_to(work).as_posix()}\n{scrub(p.read_text(encoding='utf-8', errors='replace'))}\n")
    print(f"verdict {out['verdict']}; {out['seconds']} s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
