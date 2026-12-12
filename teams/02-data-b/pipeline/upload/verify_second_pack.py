"""Step 4 of run_second_pack.sh: verify the COMMITTED object set of the store and write RESULT.json (V5-LD-003).

    python3 verify_second_pack.py STORE OUT_BASE RUN_ID PACK COMMIT NPARTS    (run from the repository root)
"""
import hashlib, json, os, subprocess, sys, tempfile
store, base, run_id, pack, commit, nparts = sys.argv[1:6] + [int(sys.argv[6])]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()
def _write_atomic(path, obj):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)
# V8-LD-002: a verification that starts REPLACES the current result with a failure record, so an interrupted or crashing verification can never leave an
# older success for the transfer to trust. The real result below replaces this record.
os.makedirs(base, exist_ok=True)
_write_atomic(os.path.join(base, "RESULT.json"), {"run_id": run_id, "state": "verification_not_finished", "problems": ["verification did not finish"], "files": []})
PINNED_CLEANER = json.load(open("teams/02-data-b/pipeline/pins_v1.json"))["pins"]["cleaner_sha256"]
problems, files, checks = [], [], []
done = sorted(f for f in os.listdir(os.path.join(store, "done")) if f.endswith(".json")) if os.path.isdir(os.path.join(store, "done")) else []
if len(done) != nparts:
    problems.append(f"{len(done)} done markers for {nparts} parts")
# V5-LD-003, V6-LD-003: the files are the COMMITTED object set (the keys the done markers list), not everything under the store: an orphan attempt that no marker
# refers to is not verified, counted or hashed. Each listed object is read once to check its size and sha256 against the marker, and each shard is checked IN PLACE
# from its committed manifest (no copy, no link folder, no directory listing), so an unlisted sibling is never looked at.
sys.path.insert(0, "teams/01-data-a/pipeline")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import store_layout
import check_shard_v1
committed = store_layout.committed_objects(store)      # [(part, key, bytes, sha256)]
keys = {key for _, key, _, _ in committed}
for part, key, nbytes, want in committed:
    p = os.path.join(store, key)
    rel = os.path.relpath(p, base)
    try:
        size = os.path.getsize(p)
    except OSError:
        problems.append(f"{part}: {key} is listed by the done marker and is not in the store")
        continue
    got = sha(p)
    if size != nbytes or got != want:
        problems.append(f"{part}: {key} differs from the done marker (bytes {size} vs {nbytes}, sha256 {got[:12]} vs {str(want)[:12]})")
    files.append({"path": rel, "bytes": size, "sha256": got})
# V7-LD-002: the shards are driven from EVERY committed manifest (the loader's own predicate and committed dependency resolver), not from the index files that
# happen to be listed. A manifest whose index is not listed, or is listed with another sha256, is a problem even when another shard is valid.
n_shards = 0
try:
    manifest_paths = store_layout.committed_manifests(store, store_layout.is_shard_manifest)
except store_layout.StoreLayoutError as e:
    manifest_paths = []
    problems.append(f"committed manifests: {e}")
n_manifest_keys = sum(1 for _, key, _, _ in committed if store_layout.is_shard_manifest(os.path.basename(key)))
if not problems and len(manifest_paths) != n_manifest_keys:
    problems.append(f"{n_manifest_keys} committed manifest(s) are listed but the resolver returned {len(manifest_paths)}")
for mpath in manifest_paths:
    mpath = str(mpath)
    stem = mpath[: -len(".json")]
    try:
        _, rep = check_shard_v1.check_manifest(mpath)
    except Exception as e:                                           # a bad file must be a reported problem, not a crash with no result file
        problems.append(f"check_shard_v1 {os.path.basename(stem)}: {e}")
        continue
    if rep["problems"]:
        problems.append(f"check_shard_v1 {os.path.basename(stem)}: {rep['problems']}")
    else:
        checks.append(rep)
    n_shards += 1
if len(checks) + len([p for p in problems if p.startswith("check_shard_v1")]) != len(manifest_paths):
    problems.append("the semantic checks do not cover every committed manifest")
markers = {}
for f in done:
    m = json.load(open(os.path.join(store, "done", f)))
    markers[f] = {k: m.get(k) for k in ("pins", "counts", "script_commit", "at") if k in m}
    pins = m.get("pins", {})
    for k in ("cleaner_sha256", "dictionary_sha256", "encoder_sha256", "tokenizer_sha256"):
        if not pins.get(k):
            problems.append(f"{f}: no {k} in the done marker")
    if pins.get("cleaner_sha256") != PINNED_CLEANER:
        problems.append(f"{f}: the cleaner in the done marker is not the pinned v1.5 cleaner {PINNED_CLEANER[:8]}")
if n_shards == 0:
    problems.append("no shard written")
if len(keys) != len(committed):
    problems.append(f"the committed set lists {len(committed)} objects but {len(keys)} distinct keys: a key is listed twice")
marker_digest = hashlib.sha256("\n".join(f"{f} {sha(os.path.join(store, 'done', f))}" for f in done).encode()).hexdigest()
# V9-LD-002: the digests of the small operational records next to the result (queue, its admission and request records, the verify sample) are sealed in the result,
# so the transfer can refuse a record that changed after this verification. STATE is written after it and is checked for a terminal state, not hashed.
from transfer_tools import RECORD_FILES, request_problem
records = {n: sha(os.path.join(base, n)) for n in RECORD_FILES if os.path.isfile(os.path.join(base, n))}
if os.path.isfile(os.path.join(base, "queue.jsonl.request.json")):    # V10-LD-002: a request the queue script cannot parse is not sealed as a good recovery record
    _bad = request_problem(os.path.join(base, "queue.jsonl.request.json"))
    if _bad:
        problems.append(_bad)
store_rel = os.path.relpath(store, base)
authority = hashlib.sha256(json.dumps({"run_id": run_id, "store": store_rel, "marker_digest": marker_digest,
                                       "objects": sorted([k, b, h] for _, k, b, h in committed)}, sort_keys=True).encode()).hexdigest()
res = {"run_id": run_id, "pack": pack, "script_commit": commit, "parts": nparts, "done_markers": len(done), "shards": n_shards,
       "state": "verified" if not problems else "verification_failed", "store": store_rel, "marker_digest": marker_digest, "authority_digest": authority,
       "problems": problems, "records": records, "shard_checks": checks, "done_markers_summary": markers, "files": files}
_write_atomic(os.path.join(base, "RESULT.json"), res)
print(f"verify: {n_shards} shard(s), {len(files)} file(s), problems: {problems or 'none'}")
sys.exit(1 if problems else 0)
