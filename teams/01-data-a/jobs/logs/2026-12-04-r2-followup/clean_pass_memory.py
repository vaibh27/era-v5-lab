"""Peak RSS and CPU of signing one part the way the clean job does: batches of rows, one PartSigner (or none).

    python3 -B clean_pass_memory.py <repository root> <cleaned part> on|off <scratch folder>
"""
import sys, time, resource, json
import pyarrow.parquet as pq
root, part, mode, scratch = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
sys.path.insert(0, root + "/teams/01-data-a/dedup")
import part_signature as ps
t, w = time.process_time(), time.time()
signer = ps.PartSigner({}, spool_dir=scratch + "/spool") if mode == "on" and "spool_dir" in ps.PartSigner.__init__.__code__.co_varnames else (ps.PartSigner({}) if mode == "on" else None)
n = 0
for batch in pq.ParquetFile(part).iter_batches(batch_size=1000, columns=["doc_id", "pack_id", "text"]):
    for row in batch.to_pylist():
        if signer is not None:
            signer.add(n, row["pack_id"], row["doc_id"], row["text"])
        n += 1
if signer is not None:
    signer.write(scratch + "/sig", "train/en-fineweb-edu/x.parquet", "train", "en-fineweb-edu", "0" * 64)
print(json.dumps({"code": root.rstrip("/").rsplit("/", 1)[-1], "signing": mode, "documents": n,
                  "cpu_s": round(time.process_time() - t, 1), "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / ((1 << 20) if sys.platform == "darwin" else 1024), 1)}))
