"""How much MinHash signing slows the clean stage, and where the signing time goes.

Run from the repository root (a main checkout), on Linux or WSL:

    python bench_sign_cost.py <raw part.parquet> [<raw part.parquet> ...] [--repeats 3] [--out out/bench_sign]

For each raw part (a pack's Part_N/part-*.parquet, as in the sample packs), it:

A. runs the real clean stage the way a streaming worker does (clean_job.py --claim, 1 worker), with the run of record's
   cfg/clean.json, once with "minhash": false and once with "minhash": true, --repeats times each, alternating.
   It records wall time and the child process's CPU time, and reports MB/s per core = input MB / CPU seconds, for the
   raw part's file bytes and for the UTF-8 bytes of its text. The ratio off/on is the slowdown KE2 reported.
B. signs the cleaned part from an "on" run again in this process, timing each piece of PartSigner.add separately:
   the H1 key, the word 5-gram hashes, the 128-hash MinHash, the key's sha256, the number digest, the spool write, and
   for code packs the code tokens (Pygments) and their MinHash; then PartSigner.write.

C. with --dictionary, --encoder and --byte-table (the indic3 archive), runs the shards stage on the MinHash-off
   cleaned part with the production command (run_shards.py in dictionary mode: KE2's encoder v2, --no-f2 --rt-check),
   --repeats times, with --threads encoder threads (default 1, so CPU seconds compare per core). It then prints each
   stage's CPU seconds and its share of the worker's time on the part: clean, signing (on minus off), shards.
   The part stage (download and convert) is not measured: the input is an already converted part.

Nothing is uploaded and no repository file is changed; everything goes under --out (inside ./out/, as clean_job requires).
The pack id is the name of the folder above Part_N (or give --pack). Prints a table and writes <out>/results.json.
"""
import argparse, hashlib, json, os, resource, shutil, statistics, subprocess, sys, tempfile, time
from pathlib import Path

REPO = Path.cwd()
RUN = REPO / "teams/01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record"
RUN_CFG = RUN / "cfg/clean.json"
RUN_SHARDS = REPO / "teams/01-data-a/shards/run_shards.py"
CLEAN_JOB = REPO / "teams/01-data-a/pipeline/clean_job.py"
DEDUP = REPO / "teams/01-data-a/dedup"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def text_stats(p):
    import pyarrow.parquet as pq
    t = pq.read_table(p, columns=["text"]).column("text").to_pylist()
    return len(t), sum(len((x or "").encode("utf-8")) for x in t)


def config(minhash, path):
    """The run of record's clean config with "minhash" set to `minhash` (false, true, or a settings dict)."""
    c = json.loads(RUN_CFG.read_text(encoding="utf-8"))
    c["minhash"] = minhash
    c["workers"] = 1
    path.write_text(json.dumps(c, indent=1), encoding="utf-8")
    return path


def timed(argv, what, env=None):
    """Wall seconds, CPU seconds and peak RSS (MB) of one command. os.wait4 gives this child's own rusage, which on Linux
    includes the processes it started and waited for (CPU summed, ru_maxrss the largest of them), so the peak is per run."""
    with tempfile.TemporaryFile() as err:
        t0 = time.perf_counter()
        p = subprocess.Popen(argv, cwd=REPO, stdout=subprocess.DEVNULL, stderr=err, env=env)
        _, status, ru = os.wait4(p.pid, 0)
        wall = time.perf_counter() - t0
        p.returncode = os.waitstatus_to_exitcode(status)
        if p.returncode != 0:
            err.seek(0)
            sys.exit(f"{what} failed:\n{err.read().decode('utf-8', 'replace')[-3000:]}")
    return wall, ru.ru_utime + ru.ru_stime, ru.ru_maxrss / 1024


def clean_once(cfg, claim, inp, out, kernel=""):
    """One clean run; kernel: a sigkernel binary for the compiled signer (DEDUP_SIGKERNEL), "" for the Python signer."""
    if out.exists():
        shutil.rmtree(out)
    env = {k: v for k, v in os.environ.items() if k != "DEDUP_SIGKERNEL"}
    if kernel:
        env["DEDUP_SIGKERNEL"] = kernel
    return timed([sys.executable, "-I", str(CLEAN_JOB), "--config", str(cfg), "--claim", str(claim),
                  "--input-root", str(inp), "--out", str(out)], f"clean_job ({cfg.name})", env)


def shards_once(a, cleaned_out, out):
    if out.exists():
        shutil.rmtree(out)
    d = a.dictionary.resolve()
    bt = a.byte_table.resolve()
    man = json.loads((d / "MANIFEST.json").read_text())
    return timed([sys.executable, "-I", str(RUN_SHARDS), "--input", str(cleaned_out), "--manifest", str(RUN / "pipeline_manifest.json"),
                  "--dictionary", str(d), "--encoder", str(a.encoder.resolve()), "--threads", str(a.threads),
                  "--byte-table", str(bt), "--byte-table-sha256", sha256_file(bt / "byte_table.sha256"),
                  "--vocab-size", str(man["vocab_size"]), "--eos-id", str(man["eos_token_id"]),
                  "--tokenizer-sha256", man["dictionary_sha256"], "--special-start", "130725", "--special-end", "131072",
                  "--forced-rows", "12", "--forced-start", "1131072", "--forced-placeholders", str(d / "MANIFEST.json"),
                  "--first-shard", "0", "--max-shards", "1000", "--no-f2", "--rt-check", "--dataset-version", "corpus-v1",
                  "--pack-table", "teams/01-data-a/shards/pack_table.json", "--out", str(out)], "run_shards")


def breakdown(cleaned, pack):
    """Sign the cleaned part again, timing each step of PartSigner.add as it runs there."""
    sys.path.insert(0, str(DEDUP))
    import numpy as np
    import pyarrow.parquet as pq
    import part_signature as ps
    from h1_sha256 import h1_key
    from jaccard_matrix import shingles
    from minhash_overlap import signature
    from overlap_rules import code_shingles, domain
    t = pq.read_table(cleaned)
    texts = t.column("text").to_pylist()
    signer = ps.PartSigner({}, tempfile.mkdtemp(prefix="bench-spool-"))
    a, b = signer.a, signer.b
    is_code = domain(pack) == "code"
    tm = dict.fromkeys(["h1_key", "word_5gram_hashes", "minhash_words", "key_sha256", "numbers_digest", "spool_write",
                        "code_tokens_pygments", "minhash_code"], 0.0)
    shingles_n = 0
    pc = time.perf_counter
    for text in texts:
        text = text or ""
        t0 = pc(); key = h1_key(text); t1 = pc(); tm["h1_key"] += t1 - t0
        blob, _ = shingles(key, 5); t2 = pc(); tm["word_5gram_hashes"] += t2 - t1
        s = np.frombuffer(blob, dtype=np.uint64); shingles_n += len(s)
        signature(s, a, b); t3 = pc(); tm["minhash_words"] += t3 - t2
        hashlib.sha256(key.encode("utf-8")).digest(); t4 = pc(); tm["key_sha256"] += t4 - t3
        ps.numbers_digest(key); t5 = pc(); tm["numbers_digest"] += t5 - t4
        signer._spool("wsh", blob); t6 = pc(); tm["spool_write"] += t6 - t5
        if is_code:
            cblob, _ = code_shingles(text, pack); t7 = pc(); tm["code_tokens_pygments"] += t7 - t6
            signature(np.frombuffer(cblob, dtype=np.uint64), a, b); tm["minhash_code"] += pc() - t7
    signer.close()
    # PartSigner.add + write end to end, in a fresh signer, for the total the clean job pays
    import gc
    gc.collect()
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    signer = ps.PartSigner({}, tempfile.mkdtemp(prefix="bench-spool-"))
    t0 = pc()
    for row, text in enumerate(texts):
        signer.add(row, pack, str(row), text or "")
    t_add = pc() - t0
    root = Path(tempfile.mkdtemp(prefix="bench-sig-"))
    t0 = pc()
    signer.write(root, f"train/{pack}/part-00000.parquet", "train", pack, "0" * 64)
    t_write = pc() - t0
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    shutil.rmtree(root, ignore_errors=True)
    if not is_code:
        for k in ("code_tokens_pygments", "minhash_code"):
            tm.pop(k)
    return {"documents": len(texts), "word_5grams": shingles_n, "seconds": {k: round(v, 3) for k, v in tm.items()},
            "add_total_seconds": round(t_add, 3), "write_seconds": round(t_write, 3),
            "signer_peak_growth_mb": round(max(rss1 - rss0, 0)),
            "note": "signer_peak_growth_mb: how far this process's peak RSS rose while signing (a lower bound if the "
                    "earlier timing pass had already set a higher peak)"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parts", nargs="+", type=Path)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--pack", help="pack id, when the folder above Part_N is not the pack")
    ap.add_argument("--out", type=Path, default=Path("out/bench_sign"))
    ap.add_argument("--dictionary", type=Path, help="the indic3 archive's dictionary/ (adds the shards stage)")
    ap.add_argument("--encoder", type=Path, help="the encoder v2 binary")
    ap.add_argument("--byte-table", type=Path, help="the archive's byte_table/")
    ap.add_argument("--threads", type=int, default=1, help="encoder threads for the shards stage (default 1)")
    ap.add_argument("--kernel", help="a built sigkernel binary: also run the signing modes with the compiled signer")
    ap.add_argument("--also-fast", action="store_true",
                    help='also run the clean stage with "minhash": {"code_tokens": "fast"} (needs the t01-signer-speed branch)')
    args = ap.parse_args()
    if any((args.dictionary, args.encoder, args.byte_table)) and not all((args.dictionary, args.encoder, args.byte_table)):
        ap.error("--dictionary, --encoder and --byte-table go together")
    if args.encoder:
        os.chmod(args.encoder, 0o755)
    if not RUN_CFG.exists() or not CLEAN_JOB.exists():
        sys.exit("run this from the repository root of a main checkout")
    out = (REPO / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg_off, cfg_on = config(False, out / "cfg_off.json"), config(True, out / "cfg_on.json")
    modes = [("off", cfg_off, ""), ("on", cfg_on, "")]
    if args.also_fast:
        modes.append(("on_fast", config({"code_tokens": "fast"}, out / "cfg_on_fast.json"), ""))
    if args.kernel:
        kernel = str(Path(args.kernel).resolve())
        modes.append(("on_kernel", cfg_on, kernel))
        if args.also_fast:
            modes.append(("on_fast_kernel", out / "cfg_on_fast.json", kernel))
    results = {"cleaner": json.loads(RUN_CFG.read_text())["clean"], "cpu": os.cpu_count(), "repeats": args.repeats,
               "python": sys.version.split()[0], "parts": []}
    for part in args.parts:
        part = part.resolve()
        pack = args.pack or part.parent.parent.name
        work = out / pack / part.stem
        inp = work / "in"
        inp.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(part, inp / part.name)
        rows, text_bytes = text_stats(part)
        file_bytes = part.stat().st_size
        claim = work / "claim.json"
        claim.write_text(json.dumps({"schema": "part-claim-v1", "part": f"train/{pack}/{part.name}",
                                     "sha256": sha256_file(part), "bytes": file_bytes, "rows": rows}), encoding="utf-8")
        runs = {m: [] for m, _, _ in modes}
        for i in range(args.repeats):
            for mode, cfg, kern in modes:                          # alternate, so drift hits every mode alike
                runs[mode].append(clean_once(cfg, claim, inp, work / f"clean_{mode}", kern))
                print(f"{pack} {part.name} run {i + 1} {mode}: wall {runs[mode][-1][0]:.1f} s, cpu {runs[mode][-1][1]:.1f} s, "
                      f"peak {runs[mode][-1][2]:.0f} MB", flush=True)
        med = {m: {"wall": statistics.median(x[0] for x in r), "cpu": statistics.median(x[1] for x in r),
                   "peak_mb": max(x[2] for x in r)} for m, r in runs.items()}
        stages = None
        if args.dictionary:
            sh = []
            for i in range(args.repeats):
                sh.append(shards_once(args, work / "clean_off", work / "shards"))
                print(f"{pack} {part.name} run {i + 1} shards: wall {sh[-1][0]:.1f} s, cpu {sh[-1][1]:.1f} s, peak {sh[-1][2]:.0f} MB", flush=True)
            shards_cpu = statistics.median(x[1] for x in sh)
            sign_cpu = max(med["on"]["cpu"] - med["off"]["cpu"], 0.0)
            total = med["off"]["cpu"] + sign_cpu + shards_cpu
            stages = {"threads": args.threads, "shards_runs": sh,
                      "cpu_seconds": {"clean": round(med["off"]["cpu"], 2), "signing": round(sign_cpu, 2), "shards": round(shards_cpu, 2)},
                      "shards_peak_mb": round(max(x[2] for x in sh)),
                      "share_of_worker": {"clean": round(med["off"]["cpu"] / total, 3), "signing": round(sign_cpu / total, 3),
                                          "shards": round(shards_cpu / total, 3)},
                      "worker_slowdown_with_signing": round(total / (total - sign_cpu), 2)}
        cleaned = next((work / "clean_on").rglob(f"{part.stem}.parquet"))
        rec = {"pack": pack, "part": str(part.name), "rows": rows, "file_mb": round(file_bytes / 1e6, 3),
               "text_mb": round(text_bytes / 1e6, 3), "runs": runs,
               "median": {m: {k: round(v, 2) for k, v in d.items()} for m, d in med.items()},
               "mb_per_core_s": {m: {"file": round(file_bytes / 1e6 / d["cpu"], 3), "text": round(text_bytes / 1e6 / d["cpu"], 3)}
                                 for m, d in med.items()},
               "peak_mb": {"off": round(med["off"]["peak_mb"]), "on": round(med["on"]["peak_mb"])},
               "slowdown_cpu": round(med["on"]["cpu"] / med["off"]["cpu"], 2),
               "slowdown_cpu_fast": round(med["on_fast"]["cpu"] / med["off"]["cpu"], 2) if "on_fast" in med else None,
               "extra_cpu_s_for_signing": round(med["on"]["cpu"] - med["off"]["cpu"], 2),
               "stage_budget": stages,
               "signing_breakdown": breakdown(cleaned, pack)}
        results["parts"].append(rec)
        shutil.rmtree(inp, ignore_errors=True)
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"\ncleaner {results['cleaner']}, {results['cpu']} CPUs, median of {args.repeats}, 1 clean worker")
    print("CPU seconds include about a second of start-up per run; use parts of 20 MB or more, or read 'extra CPU'.")
    print(f"{'pack':28} {'rows':>9} {'text MB':>8} {'off MB/s/core':>14} {'on MB/s/core':>13} {'slowdown':>9} {'extra CPU s':>12}"
          f" {'peak MB off':>12} {'peak MB on':>11} {'KB/doc extra':>13}")
    for r in results["parts"]:
        m, md = r["mb_per_core_s"], r["median"]
        extra_kb = (md["on"]["peak_mb"] - md["off"]["peak_mb"]) * 1024 / r["rows"] if r["rows"] else 0
        print(f"{r['pack']:28} {r['rows']:>9} {r['text_mb']:>8} {m['off']['text']:>14} {m['on']['text']:>13} {r['slowdown_cpu']:>8}x"
              f" {r['extra_cpu_s_for_signing']:>12} {md['off']['peak_mb']:>12.0f} {md['on']['peak_mb']:>11.0f} {extra_kb:>13.2f}")
    if any(r["stage_budget"] for r in results["parts"]):
        print(f"\nstage budget per part (CPU seconds; shards with {args.threads} encoder thread(s); the part stage not measured)")
        print(f"{'pack':28} {'clean':>8} {'signing':>8} {'shards':>8}   {'clean %':>7} {'sign %':>7} {'shards %':>8}  {'worker slowdown':>15}")
        for r in results["parts"]:
            sb = r["stage_budget"]
            c, sh_ = sb["cpu_seconds"], sb["share_of_worker"]
            print(f"{r['pack']:28} {c['clean']:>8} {c['signing']:>8} {c['shards']:>8}   {100 * sh_['clean']:>6.1f}% {100 * sh_['signing']:>6.1f}%"
                  f" {100 * sh_['shards']:>7.1f}%  {sb['worker_slowdown_with_signing']:>14}x")
    others = [m for m, _, _ in modes if m not in ("off", "on")]
    if others:
        print("\nclean stage CPU seconds by signing mode (slowdown against signing off):")
        print(f"  {'pack':24} {'off':>8} " + " ".join(f"{m:>18}" for m in ["on"] + others))
        for r in results["parts"]:
            m = r["median"]
            cells = " ".join(f"{m[x]['cpu']:>9} ({m[x]['cpu'] / m['off']['cpu']:>4.1f}x)" for x in ["on"] + others)
            print(f"  {r['pack']:24} {m['off']['cpu']:>8} {cells}")
    for r in results["parts"]:
        b = r["signing_breakdown"]
        tot = sum(b["seconds"].values())
        print(f"\n{r['pack']}: signing {b['documents']} documents, {b['word_5grams']} word 5-grams "
              f"(add {b['add_total_seconds']} s, write {b['write_seconds']} s, signer peak +{b['signer_peak_growth_mb']} MB)")
        for k, v in sorted(b["seconds"].items(), key=lambda kv: -kv[1]):
            print(f"  {k:22} {v:9.2f} s  {100 * v / tot:5.1f}%")
    print(f"\nwritten: {out / 'results.json'}")


if __name__ == "__main__":
    main()
