r"""Memory of R2b's last step (dedup.py over the documents in qualifying pairs) per document in a pair, measured.

first_1t_sizing.py sizes this step as documents in pairs x DEDUP_KB (1 KB, an assumption until now). This rebuilds the
step as global_dedup_sharded.py runs it, on made-up clusters with K documents in pairs: the qualifying pairs as Python
tuples (rule_rows), the per-document columns and pack_of_row, overlap_docs.parquet and overlap_matches.csv written as R2b
writes them, then dedup.run with R2b's urls_of. Each K runs in a fresh process; its peak RSS minus the peak after imports
is the step's memory, and the slope over K is the memory per document in a pair (fixed costs cancel).

Clusters: 80% of documents in triangles (3 pairs) and 20% in groups of four (6 pairs): 1.1 pairs per document, as on
the full sample (2,683 qualifying pairs over 2,420 documents, #1487); 5% of pairs H1, the rest H2.

    python3 -B teams/01-data-a/jobs/logs/2026-12-05-r2b-21x6-sizing/measure_dedup_memory.py 50000 100000 200000 400000

Linux only: it reads peak memory from ru_maxrss, which Linux gives in KB and macOS in bytes (TSAI on #1495), and
Windows has no resource module. On anything else it stops before measuring.
"""
import json, os, resource, subprocess, sys, tempfile, time
from pathlib import Path

DEDUP = Path(__file__).resolve().parents[3] / "dedup"
PACKS = ["en-fineweb-edu", "en-dclm", "math-finemath", "code-python", "ind-hi-fw2", "cadj-commits"]


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024      # Linux: KB


def one(k, work):
    sys.path.insert(0, str(DEDUP))
    import numpy as np, pyarrow as pa, pyarrow.parquet as pq
    import dedup
    from minhash_overlap import sha256_file
    base = peak_mb()
    t0 = time.time()
    # clusters: triangles for 80% of documents, groups of four for the rest
    rule_rows, row, groups = [], 0, []
    while row < k:
        size = 3 if row < 0.8 * k else 4
        g = list(range(row, min(row + size, k)))
        row += size
        groups.append(g)
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                rule = "H1" if (g[i] + g[j]) % 20 == 0 else "H2"
                rule_rows.append((g[i], g[j], rule, 1.0 if rule == "H1" else 0.85, -1.0))
    n = row
    rng = np.random.default_rng(0)
    cols = {"row": np.arange(n, dtype=np.int64), "pack": [PACKS[(x // 7) % len(PACKS)] for x in range(n)],
            "doc_id": [f"{v:016x}" for v in rng.integers(0, 2**63, n)], "split": ["train"] * n,
            "part": [f"part-{(x // 50000):05d}.parquet" for x in range(n)],
            "row_in_part": np.arange(n, dtype=np.int64) % 50000, "words": rng.integers(50, 3000, n),
            "shingles": rng.integers(50, 3000, n)}
    has_url_of = {x: bool(x % 2) for x in range(n)}
    ov = Path(work) / "overlap"
    ov.mkdir(parents=True)
    pq.write_table(pa.table({"row": cols["row"], "id": [f"{a}-{b}" for a, b in zip(cols["pack"], cols["doc_id"])],
                             "doc_id": cols["doc_id"], "pack": pa.array(cols["pack"], pa.string()),
                             "split": pa.array(cols["split"], pa.string()), "part": pa.array(cols["part"], pa.string()),
                             "row_in_part": cols["row_in_part"], "words": cols["words"], "shingles": cols["shingles"]}),
                   ov / "overlap_docs.parquet", compression="zstd")
    pack_of_row = dict(zip(cols["row"].tolist(), cols["pack"]))
    with open(ov / "overlap_matches.csv", "w", encoding="utf-8", newline="") as f:
        f.write("row_a,row_b,rule,stage,pack_a,pack_b,word_jaccard,code_jaccard\n")
        for a, b, rule, ws, cs in rule_rows:
            st = "within_pack" if pack_of_row[a] == pack_of_row[b] else "cross_pack"
            f.write(f"{a},{b},{rule},{st},{pack_of_row[a]},{pack_of_row[b]},{ws},{cs}\n")
    files = {x: {"bytes": (ov / x).stat().st_size, "sha256": sha256_file(ov / x)}
             for x in ("overlap_matches.csv", "overlap_docs.parquet")}
    (ov / "overlap_summary.json").write_text(json.dumps({"status": "complete", "method": "global_dedup_sharded",
                                                         "documents_all": n, "outputs": files}), encoding="utf-8")
    cfg = {**dedup.DEFAULTS, "cross_pack": True, "pack_order": PACKS, "licence_usable": {},
           "default_licence_usable": True, "results": str(ov), "inputs": "", "out": str(Path(work) / "dedup")}
    cfg.pop("h3", None)

    def urls_of(docs):
        return {r: "url" if has_url_of[r] else "" for r in docs}, 0, 0
    dedup.run(cfg, urls_of=urls_of)
    removed = sum(1 for _ in open(Path(work) / "dedup" / "remove_list.csv", encoding="utf-8")) - 1
    print(json.dumps({"docs_in_pairs": n, "pairs": len(rule_rows), "removed": removed,
                      "peak_after_imports_mb": round(base, 1), "peak_mb": round(peak_mb(), 1),
                      "step_mb": round(peak_mb() - base, 1), "seconds": round(time.time() - t0, 1)}))


def main(argv):
    if not sys.platform.startswith("linux"):
        sys.exit(f"measure_dedup_memory.py: Linux only (ru_maxrss is KB on Linux, bytes on macOS); this is {sys.platform}")
    if argv and argv[0] == "--one":
        return one(int(argv[1]), argv[2])
    rows = []
    for k in map(int, argv or ["50000", "100000", "200000", "400000"]):
        with tempfile.TemporaryDirectory() as work:
            out = subprocess.run([sys.executable, "-B", __file__, "--one", str(k), work], capture_output=True, text=True)
            if out.returncode:
                sys.exit(out.stderr[-2000:])
            rows.append(json.loads([x for x in out.stdout.splitlines() if x.startswith("{")][-1]))
            print(json.dumps(rows[-1]), flush=True)
    if len(rows) > 1:
        xs, ys = [r["docs_in_pairs"] for r in rows], [r["step_mb"] for r in rows]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        print(f"slope: {slope * 1024 * 1024 / 1000:.2f} KB per document in a pair "
              f"({slope * 1024 * 1024:.0f} B; MiB fit over {len(rows)} sizes); fixed: {my - slope * mx:.0f} MiB")


if __name__ == "__main__":
    main(sys.argv[1:])
