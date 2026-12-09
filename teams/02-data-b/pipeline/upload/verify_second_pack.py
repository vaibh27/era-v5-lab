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
n_shards = 0
for part, key, _, _ in committed:
    if not key.endswith(".idx.npy"):
        continue
    stem = key[: -len(".idx.npy")]
    mkey = stem + ".json"
    if mkey not in keys:
        problems.append(f"{part}: {key} has no committed manifest {mkey}")
        continue
    mpath = os.path.join(store, mkey)
    try:
        man = json.load(open(mpath, encoding="utf-8"))
        folder = os.path.dirname(mkey)
        for field in ("payload_uri", "index_uri"):
            want_key = (folder + "/" if folder else "") + man[field]
            if want_key not in keys:
                problems.append(f"{part}: the manifest {mkey} names {man[field]}, which is not a committed object of this store")
    except (OSError, ValueError, KeyError) as e:
        problems.append(f"{part}: {mkey} is not a readable shard manifest ({e})")
        continue
    if any(pr.startswith(f"{part}: the manifest {mkey}") for pr in problems):
        continue
    try:
        _, rep = check_shard_v1.check_manifest(mpath)
    except Exception as e:                                           # a bad file must be a reported problem, not a crash with no result file
        problems.append(f"check_shard_v1 {stem}: {e}")
        continue
    if rep["problems"]:
        problems.append(f"check_shard_v1 {stem}: {rep['problems']}")
    else:
        checks.append(rep)
    n_shards += 1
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
res = {"run_id": run_id, "pack": pack, "script_commit": commit, "parts": nparts, "done_markers": len(done), "shards": n_shards,
       "problems": problems, "shard_checks": checks, "done_markers_summary": markers, "files": files}
json.dump(res, open(os.path.join(base, "RESULT.json"), "w"), indent=1, sort_keys=True)
print(f"verify: {n_shards} shard(s), {len(files)} file(s), problems: {problems or 'none'}")
sys.exit(1 if problems else 0)
