#!/usr/bin/env python3
"""transfer_tools.py - the small, tested parts of mac_upload_and_readback.sh `readback` (V2-PK-003, V2-PK-009). Standard library only.

    catalog  --root DIR --out catalog.tsv      every file under DIR except .writable: "relpath<TAB>bytes<TAB>sha256", sorted, hashed in 16 MiB chunks.
                                               Refuses (exit 1) an empty store, a missing RESULT.json and a name with a tab or newline.
    receipt  --root DIR --catalog catalog.tsv --run ID --dictionary-sha256 H --out FILE
                                               UPLOAD_COMPLETE.json bound to the catalog digest and the total bytes; refuses when a listed file is
                                               missing or its size differs from the catalog. The same inputs give the same bytes (idempotent).
    metrics  --log metrics.tsv --out FILE      requests, bytes and the p50/p95 object latency from the per-operation log "op<TAB>bytes<TAB>seconds".
"""
import argparse
import hashlib
import json
import os
import re
import sys

CHUNK = 1 << 24


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(CHUNK), b""):
            h.update(c)
    return h.hexdigest()


# V7-LD-003, V8-LD-003: what a handoff carries besides the committed objects RESULT.json lists. REQUIRED_FILES are exact names: each must exist (the transfer is refused
# before any upload when one is missing) and only that exact name is taken, never a name that merely starts with it (STATE.old, queue.jsonl.orphan.bin). OPTIONAL_FILES
# are exact names that may be absent. ALLOWED_DIRS are folders whose files are all taken; the store folders come from the store RESULT.json recorded (the shared or the
# private route), so the private store's done, allocation and state records travel too. One definition, used by the first-hop rules and the catalog.
REQUIRED_FILES = ("RESULT.json", "queue.jsonl", "queue.jsonl.admission.json", "queue.jsonl.request.json", "verify_sample.json", "STATE")
OPTIONAL_FILES = ("queue_build.log",)
# V9-LD-002: the small operational records that must be validated and bound to the verification that wrote RESULT.json (their sha256 are in RESULT.json "records").
# STATE is not one of them: it is written AFTER the verification (a terminal record of the run), so it is checked for a successful terminal state instead of a hash.
RECORD_FILES = ("queue.jsonl", "queue.jsonl.admission.json", "queue.jsonl.request.json", "verify_sample.json")
STORE_DIRS = ("done", "allocation", "state")
DEFAULT_STORE = "corpus/shared"


def store_of(result):
    """The committed-store folder a RESULT.json records (relative, no .. and no absolute path), or the default shared one."""
    try:
        rel = json.load(open(result, encoding="utf-8")).get("store") or DEFAULT_STORE
    except (OSError, ValueError, AttributeError):
        rel = DEFAULT_STORE
    if os.path.isabs(rel) or ".." in rel.split("/") or "\n" in rel or "\t" in rel:
        sys.exit(f"transfer: RESULT.json records an unusable store folder {rel!r}")
    return rel.rstrip("/")


def allowed_dirs(store):
    return ("logs_keep/",) + tuple(f"{store}/{d}/" for d in STORE_DIRS)


def _glob_escape(name):
    """An rsync filter pattern for exactly this name: * ? [ and backslash escaped. A control character or newline in a name is refused."""
    if any(ord(c) < 32 or ord(c) == 127 for c in name):
        sys.exit(f"transfer: a control character in the name {name!r}")
    return "".join("\\" + c if c in "*?[\\" else c for c in name)


def rsync_rules(result_json, out):
    """Write rsync filter rules for the FIRST hop (box to recovery copy): include the committed files of RESULT.json, the exact required and optional files and the
    allowed folders, with their parent folders, and exclude everything else. An orphan attempt or an unlisted sibling is never pulled; names are matched literally."""
    try:
        committed = [f["path"] for f in json.load(open(result_json, encoding="utf-8"))["files"]]
    except (OSError, ValueError, KeyError, TypeError):
        sys.exit("rules: RESULT.json has no committed file list")
    rules, seen = [], set()

    def add(line):
        if line not in seen:
            seen.add(line)
            rules.append(line)

    def parents(rel):
        parts = rel.rstrip("/").split("/")
        for i in range(1, len(parts)):
            add("+ /" + "/".join(_glob_escape(x) for x in parts[:i]) + "/")
    for rel in committed:
        parents(rel)
        add("+ /" + "/".join(_glob_escape(x) for x in rel.split("/")))
    for name in REQUIRED_FILES + OPTIONAL_FILES:
        add("+ /" + _glob_escape(name))
    for d in allowed_dirs(store_of(result_json)):
        parents(d)
        add("+ /" + "/".join(_glob_escape(x) for x in d.rstrip("/").split("/")) + "/***")
    add("- *")
    with open(out, "w") as f:
        f.write("\n".join(rules) + "\n")
    print(f"rules: {len(committed)} committed files, {len(REQUIRED_FILES) + len(OPTIONAL_FILES)} named files, {len(allowed_dirs(store_of(result_json)))} folders")


def bind(root, run, lab_repo):
    """V8-LD-002: refuse unless RESULT.json in `root` is a successful verification of THIS run whose recorded authority still matches the pulled files: the done markers
    hash to the recorded marker_digest, the committed listing hashes to the recorded authority_digest, and the committed-store resolver at the recorded store root
    accepts every manifest (a missing winner, a malformed marker, a duplicate or an omitted dependency refuses). Exits 1 on any gap, before any upload."""
    try:
        res = json.load(open(os.path.join(root, "RESULT.json"), encoding="utf-8"))
    except (OSError, ValueError):
        sys.exit("bind: RESULT.json is missing or unreadable")
    if res.get("state") != "verified" or res.get("problems"):
        sys.exit(f"bind: RESULT.json is not a successful verification (state {res.get('state')!r}, problems {res.get('problems')!r})")
    if res.get("run_id") != run:
        sys.exit(f"bind: RESULT.json is for run {res.get('run_id')!r}, not {run!r}")
    store_rel = res.get("store")
    if not store_rel or os.path.isabs(store_rel) or ".." in store_rel.split("/"):
        sys.exit("bind: RESULT.json records no valid committed-store folder")
    store = os.path.join(root, store_rel)
    done_dir = os.path.join(store, "done")
    names = sorted(f for f in os.listdir(done_dir) if f.endswith(".json")) if os.path.isdir(done_dir) else []
    digest = hashlib.sha256("\n".join(f"{f} {sha_file(os.path.join(done_dir, f))}" for f in names).encode()).hexdigest()
    if not names or digest != res.get("marker_digest"):
        sys.exit("bind: the done markers in the pulled store are not the ones RESULT.json verified (a marker changed, is missing or is extra)")
    sys.path.insert(0, os.path.join(lab_repo, "teams", "01-data-a", "pipeline"))
    import store_layout
    try:
        objs = store_layout.committed_objects(store)
        store_layout.committed_manifests(store, store_layout.is_shard_manifest)
    except store_layout.StoreLayoutError as e:
        sys.exit(f"bind: the committed store at {store_rel} is not consistent: {e}")
    if len({k for _, k, _, _ in objs}) != len(objs):
        sys.exit("bind: the committed set lists a key twice")
    auth = hashlib.sha256(json.dumps({"run_id": run, "store": store_rel, "marker_digest": digest, "objects": sorted([k, b, h] for _, k, b, h in objs)},
                                      sort_keys=True).encode()).hexdigest()
    if auth != res.get("authority_digest"):
        sys.exit("bind: the committed object listing differs from the authority RESULT.json recorded")
    print(f"bind: run {run} verified, {len(objs)} committed objects, authority {auth[:12]}")


def terminal_state(root):
    """V9-LD-002: STATE must be the successful terminal record "done <epoch> 0" that the run wrote when it ended. A failed or still running run, a missing or a
    malformed STATE is refused: the handoff would otherwise be marked complete for a run that is not a finished success."""
    try:
        text = open(os.path.join(root, "STATE"), encoding="utf-8").read()
    except (OSError, ValueError):
        sys.exit("records: STATE is missing or unreadable; the run has no terminal record")
    if not re.fullmatch(r"done [0-9]+ 0\n?", text):
        sys.exit(f"records: STATE is {text.strip()[:60]!r}, not the successful terminal record 'done <epoch> 0'; a failed or active run is not handed off")


REQUEST_KEYS = ("pack", "source_list", "registry", "lanes", "max_parts", "min_bytes", "pick_smallest", "piece_bytes", "split_bytes", "sources", "allocation_catalog")
REQUEST_MAX_BYTES = 64 * 1024
_SHA_KEYS = ("source_list", "registry", "lanes", "sources")


def request_problem(path):
    """V10-LD-002: the request record that second_pack_queue.sh writes is a small, versioned-by-keys object. Returns the reason it is not one, or None. The same check runs
    before the verifier seals the record, before the transfer hands it off and before the queue script adopts it, so a bundle that cannot be resumed is never completed."""
    try:
        if os.path.islink(path) or os.path.getsize(path) > REQUEST_MAX_BYTES:
            return "the request record is a link or larger than 64 KiB"
        obj = json.loads(open(path, encoding="utf-8").read())
    except (OSError, ValueError) as e:
        return f"the request record is not readable JSON ({type(e).__name__})"
    if not isinstance(obj, dict):
        return f"the request record is a {type(obj).__name__}, not an object"
    if set(obj) != set(REQUEST_KEYS):
        return f"the request record keys differ from the expected set (missing {sorted(set(REQUEST_KEYS) - set(obj))}, extra {sorted(set(obj) - set(REQUEST_KEYS))})"
    for k, v in obj.items():
        if v is not None and not isinstance(v, str):
            return f"the request record value of {k} is a {type(v).__name__}, not a string or null"
    if not obj["pack"]:
        return "the request record has an empty pack"
    for k in _SHA_KEYS:
        v = obj[k]
        if v is not None and not re.fullmatch(r"[0-9a-f]{64}", v):
            return f"the request record value of {k} is not a sha256 digest or null"
    return None


def records(root, run):
    """V9-LD-002: the pulled operational records are the ones the verification of THIS run saw: each of RECORD_FILES hashes to the digest RESULT.json recorded, none is
    missing, and STATE is a successful terminal record. A record that changed after the verification (or between the two pulls), one that is absent at the source,
    or an older RESULT.json that recorded none is refused before any upload."""
    try:
        res = json.load(open(os.path.join(root, "RESULT.json"), encoding="utf-8"))
    except (OSError, ValueError):
        sys.exit("records: RESULT.json is missing or unreadable")
    if res.get("run_id") != run:
        sys.exit(f"records: RESULT.json is for run {res.get('run_id')!r}, not {run!r}")
    want = res.get("records")
    if not isinstance(want, dict) or set(want) != set(RECORD_FILES):
        sys.exit(f"records: RESULT.json does not record the digests of {', '.join(RECORD_FILES)}; verify the run again")
    for name in RECORD_FILES:
        p = os.path.join(root, name)
        if os.path.islink(p) or not os.path.isfile(p):
            sys.exit(f"records: {name} is missing at the source (a file of that name left in the recovery folder is not taken)")
        if sha_file(p) != want[name]:
            sys.exit(f"records: {name} is not the record the verification of run {run} bound (its sha256 changed)")
    bad = request_problem(os.path.join(root, "queue.jsonl.request.json"))
    if bad:
        sys.exit(f"records: {bad}; the queue script could not resume from it")
    terminal_state(root)
    print(f"records: run {run}, {len(RECORD_FILES)} records match the sealed digests, STATE is a successful terminal record")


def catalog(root, out):
    if not os.path.isfile(os.path.join(root, "RESULT.json")):
        sys.exit("catalog: no RESULT.json in " + root)
    # V6-LD-003: the transfer input is the COMMITTED object set RESULT.json recorded (what the verifier checked) plus a small explicit metadata set. An orphan
    # attempt or any file that no done marker lists is never catalogued, so it is never transferred.
    try:
        committed = {f["path"] for f in json.load(open(os.path.join(root, "RESULT.json"), encoding="utf-8"))["files"]}
    except (OSError, ValueError, KeyError, TypeError):
        sys.exit("catalog: RESULT.json has no committed file list")
    missing = [n for n in REQUIRED_FILES if not os.path.isfile(os.path.join(root, n))]
    if missing:
        sys.exit(f"catalog: required recovery record(s) missing: {', '.join(missing)}; nothing is transferred")
    dirs = allowed_dirs(store_of(os.path.join(root, "RESULT.json")))
    exact = set(REQUIRED_FILES) | set(OPTIONAL_FILES)
    rows = []
    for d, _, names in os.walk(root):
        for n in names:
            rel = os.path.relpath(os.path.join(d, n), root)
            if rel == ".writable":
                continue
            if rel not in committed and rel not in exact and not rel.startswith(dirs):
                continue
            if "\t" in rel or "\n" in rel:
                sys.exit(f"catalog: a tab or newline in the name {rel!r}")
            p = os.path.join(root, rel)
            if os.path.islink(p) or not os.path.isfile(p):
                sys.exit(f"catalog: {rel} is not a regular file")
            rows.append((rel, os.path.getsize(p), sha_file(p)))
    rows.sort()
    if len(rows) < 2:
        sys.exit("catalog: the store holds no data file besides RESULT.json")
    with open(out, "w") as f:
        for rel, size, sha in rows:
            f.write(f"{rel}\t{size}\t{sha}\n")
    print(f"catalog: {len(rows)} files, {sum(r[1] for r in rows)} bytes")


def read_catalog(path):
    rows = []
    for line in open(path).read().splitlines():
        parts = line.split("\t")
        if len(parts) != 3 or not parts[1].isdigit() or len(parts[2]) != 64:
            sys.exit(f"receipt: bad catalog line {line!r}")
        rows.append((parts[0], int(parts[1]), parts[2]))
    if not rows:
        sys.exit("receipt: the catalog is empty")
    return rows


def receipt(root, cat, run, dict_sha, out):
    rows = read_catalog(cat)
    for rel, size, _ in rows:
        p = os.path.join(root, rel)
        if not os.path.isfile(p) or os.path.getsize(p) != size:
            sys.exit(f"receipt: {rel} is missing or its size differs from the catalog")
    result_sha = next((s for r, _, s in rows if r == "RESULT.json"), None)
    if result_sha is None:
        sys.exit("receipt: RESULT.json is not in the catalog")
    rec = {"run_id": run, "files": len(rows), "bytes": sum(r[1] for r in rows), "catalog_sha256": sha_file(cat),
           "dictionary_sha256": dict_sha, "verified_by": "readback_check.py", "result_json_sha256": result_sha}
    with open(out, "w") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else 0.0


def metrics(log, out):
    ops = {}
    for line in open(log).read().splitlines():
        op, b, s = line.split("\t")
        ops.setdefault(op, []).append((int(b), float(s)))
    lat = [s for v in ops.values() for _, s in v]
    m = {"objects": len(ops.get("put", [])) + len(ops.get("skip", [])),
         "put_requests": len(ops.get("put", [])),
         "get_requests": len(ops.get("get", [])), "get_skipped_by_receipt": len(ops.get("get_skipped", [])),
         "uploaded_bytes": sum(b for b, _ in ops.get("put", [])), "downloaded_bytes": sum(b for b, _ in ops.get("get", [])),
         "p50_s": round(pct(lat, 0.5), 3), "p95_s": round(pct(lat, 0.95), 3), "total_object_seconds": round(sum(lat), 3)}
    json.dump(m, open(out, "w"), indent=1, sort_keys=True)
    print(json.dumps(m, sort_keys=True))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("catalog"); c.add_argument("--root", required=True); c.add_argument("--out", required=True)
    b = sub.add_parser("bind"); b.add_argument("--root", required=True); b.add_argument("--run", required=True); b.add_argument("--lab-repo", required=True)
    sub.add_parser("record-names", help="the operational record names (one per line) that the recovery folder must not carry over from an earlier copy")
    cr = sub.add_parser("check-request", help="V10-LD-002: refuse a request record that second_pack_queue.sh could not resume from"); cr.add_argument("--file", required=True)
    rc = sub.add_parser("records"); rc.add_argument("--root", required=True); rc.add_argument("--run", required=True)
    u = sub.add_parser("rules"); u.add_argument("--result", required=True); u.add_argument("--out", required=True)
    r = sub.add_parser("receipt")
    for k in ("root", "catalog", "run", "dictionary-sha256", "out"):
        r.add_argument("--" + k, required=True)
    m = sub.add_parser("metrics"); m.add_argument("--log", required=True); m.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "catalog":
        catalog(a.root, a.out)
    elif a.cmd == "bind":
        bind(a.root, a.run, a.lab_repo)
    elif a.cmd == "record-names":
        print("\n".join(RECORD_FILES + ("STATE",)))
    elif a.cmd == "check-request":
        bad = request_problem(a.file)
        if bad:
            sys.exit(bad)
    elif a.cmd == "records":
        records(a.root, a.run)
    elif a.cmd == "rules":
        rsync_rules(a.result, a.out)
    elif a.cmd == "receipt":
        receipt(a.root, a.catalog, a.run, a.dictionary_sha256, a.out)
    else:
        metrics(a.log, a.out)


if __name__ == "__main__":
    main()
