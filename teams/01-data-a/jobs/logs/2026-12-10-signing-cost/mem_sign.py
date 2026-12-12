"""Peak memory of the clean stage with MinHash off and on, and of the signer on its own, measured correctly.

Run from the repository root (a main checkout), on Linux or WSL:

    python mem_sign.py <raw part.parquet> [<raw part.parquet> ...] [--pack <id>] [--out out/mem_sign]

Why a separate script: on Linux a started process inherits its parent's peak memory (ru_maxrss), so a parent that has
loaded data makes every child look at least that big. This script never loads data itself; every measurement is its own
fresh child, read with os.wait4:

  clean off / clean on   clean_job.py --claim on the raw part (the run of record's config, 1 worker), minhash false / true
  read only              a fresh process that reads the cleaned part's text column and walks it (the baseline)
  signer                 a fresh process that reads the same text and runs PartSigner.add for every document, then write

signer minus read only is the signer's own memory; divided by the documents it gives bytes per document. Prints a table
and writes <out>/results.json. Nothing in the repository changes; everything goes under --out (inside ./out/).
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

REPO = Path.cwd()
RUN_CFG = REPO / "teams/01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record/cfg/clean.json"
CLEAN_JOB = REPO / "teams/01-data-a/pipeline/clean_job.py"
DEDUP = REPO / "teams/01-data-a/dedup"

CHILD = r'''
import sys, json, resource
sys.path.insert(0, sys.argv[4])
import pyarrow.parquet as pq
mode, path, pack = sys.argv[1], sys.argv[2], sys.argv[3]
texts = pq.read_table(path, columns=["text"]).column("text").to_pylist()
n = 0
if mode == "read":
    for t in texts:
        n += len(t or "")
else:
    import tempfile, part_signature as ps
    s = ps.PartSigner({}, tempfile.mkdtemp(prefix="memsign-spool-"))
    for row, t in enumerate(texts):
        s.add(row, pack, str(row), t or "")
    root = tempfile.mkdtemp(prefix="memsign-out-")
    s.write(root, f"train/{pack}/part-00000.parquet", "train", pack, "0" * 64)
    import shutil; shutil.rmtree(root, ignore_errors=True)
print(json.dumps({"docs": len(texts)}))
'''


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(argv):
    """Peak RSS (MB) and stdout of one fresh child (and the processes it waited for)."""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        p = subprocess.Popen(argv, cwd=REPO, stdout=out, stderr=err)
        _, status, ru = os.wait4(p.pid, 0)
        if os.waitstatus_to_exitcode(status) != 0:
            err.seek(0)
            sys.exit(f"failed: {' '.join(map(str, argv[:4]))}\n{err.read().decode('utf-8', 'replace')[-3000:]}")
        out.seek(0)
        return ru.ru_maxrss / 1024, out.read().decode()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parts", nargs="+", type=Path)
    ap.add_argument("--pack", help="pack id, when the folder above Part_N is not the pack")
    ap.add_argument("--out", type=Path, default=Path("out/mem_sign"))
    a = ap.parse_args()
    if not RUN_CFG.exists():
        sys.exit("run this from the repository root of a main checkout")
    out = (REPO / a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfgs = {}
    for mode, flag in (("off", False), ("on", True)):
        c = json.loads(RUN_CFG.read_text())
        c["minhash"], c["workers"] = flag, 1
        cfgs[mode] = out / f"cfg_{mode}.json"
        cfgs[mode].write_text(json.dumps(c, indent=1))
    rows = []
    for part in a.parts:
        part = part.resolve()
        pack = a.pack or part.parent.parent.name
        work = out / pack / part.stem
        inp = work / "in"
        inp.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(part, inp / part.name)
        import pyarrow.parquet as pq            # metadata only: no table is loaded in this process
        nrows = pq.ParquetFile(part).metadata.num_rows
        claim = work / "claim.json"
        claim.write_text(json.dumps({"schema": "part-claim-v1", "part": f"train/{pack}/{part.name}", "sha256": sha256_file(part),
                                     "bytes": part.stat().st_size, "rows": nrows}))
        peak = {}
        for mode in ("off", "on"):
            dest = work / f"clean_{mode}"
            if dest.exists():
                shutil.rmtree(dest)
            peak[mode], _ = run([sys.executable, "-I", str(CLEAN_JOB), "--config", str(cfgs[mode]), "--claim", str(claim),
                                 "--input-root", str(inp), "--out", str(dest)])
            print(f"{pack}: clean {mode} peak {peak[mode]:.0f} MB", flush=True)
        cleaned = next((work / "clean_off").rglob(f"{part.stem}.parquet"))
        base, o = run([sys.executable, "-I", "-c", CHILD, "read", str(cleaned), pack, str(DEDUP)])
        docs = json.loads(o)["docs"]
        sign, _ = run([sys.executable, "-I", "-c", CHILD, "sign", str(cleaned), pack, str(DEDUP)])
        per_doc = (sign - base) * 1024 * 1024 / docs if docs else 0
        print(f"{pack}: read only {base:.0f} MB, signer {sign:.0f} MB, {docs} docs, {per_doc:,.0f} B per document", flush=True)
        rows.append({"pack": pack, "part": part.name, "raw_mb": round(part.stat().st_size / 1e6, 1), "docs": docs,
                     "clean_peak_mb": {k: round(v) for k, v in peak.items()}, "read_only_peak_mb": round(base),
                     "signer_peak_mb": round(sign), "signer_bytes_per_doc": round(per_doc)})
        shutil.rmtree(inp, ignore_errors=True)
    (out / "results.json").write_text(json.dumps({"python": sys.version.split()[0], "cpu": os.cpu_count(), "parts": rows}, indent=1))
    print(f"\n{'pack':24} {'raw MB':>7} {'docs':>8} {'clean off':>10} {'clean on':>9} {'read only':>10} {'signer':>8} {'B/doc':>8}")
    for r in rows:
        print(f"{r['pack']:24} {r['raw_mb']:>7} {r['docs']:>8} {r['clean_peak_mb']['off']:>9}M {r['clean_peak_mb']['on']:>8}M"
              f" {r['read_only_peak_mb']:>9}M {r['signer_peak_mb']:>7}M {r['signer_bytes_per_doc']:>8,}")
    print("\nTo estimate a production part: signer B/doc x documents per part + the read-only peak of that part.")
    print(f"written: {out / 'results.json'}")


if __name__ == "__main__":
    main()
