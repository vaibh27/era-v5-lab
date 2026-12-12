"""Where a streamed part's upload is in a store (stream_v1.py, #1604): the done marker names it, the folder listing does not.

stream_v1.py publishes a part's objects under out/<part id>/<attempt>/<file> (attempt = 12 hex of the run id, "-", the part's
attempt number). A worker that lost its claim may have left its own attempt's objects there: orphans, referenced by no done
marker. Every reader of a synced store takes the folder from done/<part id>.json (its `outputs`' keys) and reads only that
folder, so an orphan is never read, counted, hashed or stamped. A marker whose keys are directly under out/<part id>/ is the
legacy layout (a store written before #1604): that folder, as before.
"""
import json
import re
from pathlib import Path

ATTEMPT_DIR = re.compile(r"[0-9a-f]{12}-\d{3}")


class StoreLayoutError(ValueError):
    """A done marker or the objects it names cannot be trusted (V3-LD-002): the reader refuses, it does not guess a folder."""


HEX64 = re.compile(r"[0-9a-f]{64}")


def committed_prefix(pid, outputs):
    """(prefix, layout, problems) of the upload a done marker commits to, from the keys of its `outputs`. layout "attempt":
    every key is out/<pid>/<attempt>/<file> of ONE attempt; layout "legacy": every key is out/<pid>/<file>. Keys of two
    layouts or two attempts, a key outside out/<pid>/, or no keys at all are problems and give no prefix (None, None)."""
    prefixes, problems = set(), []
    if not isinstance(outputs, list) or not outputs:
        problems.append(f"{pid}: the done marker lists no outputs (missing, empty or not a list)")
        return None, None, problems
    for o in outputs:
        key = o.get("key") if isinstance(o, dict) else None
        m = re.fullmatch(rf"out/{re.escape(pid)}/({ATTEMPT_DIR.pattern})/.+", key) if isinstance(key, str) else None
        if m:
            prefixes.add(f"out/{pid}/{m.group(1)}")
        elif isinstance(key, str) and key.startswith(f"out/{pid}/"):
            prefixes.add(f"out/{pid}")
        else:
            problems.append(f"{pid}: the done marker lists {key!r}, which is not an object of out/{pid}/")
    if len(prefixes) > 1:
        problems.append(f"{pid}: the done marker's outputs are under more than one prefix: {sorted(prefixes)}")
    if len(prefixes) != 1:
        return None, None, problems
    prefix = next(iter(prefixes))
    return prefix, ("legacy" if prefix == f"out/{pid}" else "attempt"), problems


def read_marker(store, pid):
    """(outputs, problems) of done/<pid>.json. An unreadable, malformed or empty marker is a problem and gives outputs None: there is no
    fallback to a folder listing (V3-LD-002)."""
    path = Path(store) / "done" / f"{pid}.json"
    try:
        marker = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return None, [f"{pid}: the done marker {path.name} cannot be read ({type(e).__name__})"]
    outputs = marker.get("outputs") if isinstance(marker, dict) else None
    problems = []
    if not isinstance(outputs, list) or not outputs:
        problems.append(f"{pid}: the done marker lists no outputs (missing, empty or not a list)")
    else:
        for o in outputs:
            if not (isinstance(o, dict) and isinstance(o.get("key"), str) and isinstance(o.get("bytes"), int) and not isinstance(o.get("bytes"), bool)
                    and isinstance(o.get("sha256"), str) and HEX64.fullmatch(o["sha256"])):
                problems.append(f"{pid}: the done marker lists an output without a key, a byte count and a sha256: {o!r}"[:200])
                break
    return outputs, problems


def upload_dir(store, pid):
    """(folder, layout, problems): the part's committed upload folder in the synced store, from done/<pid>.json. A marker that cannot be
    read, lists no outputs or lists malformed ones gives problems (V3-LD-002) and layout None; the folder is then only the legacy out/<pid>/
    path, for a caller that wants to name what is missing. A reader must refuse on problems (upload_dir_strict does)."""
    store = Path(store)
    outputs, problems = read_marker(store, pid)
    prefix, layout, more = committed_prefix(pid, outputs) if not problems else (None, None, [])
    problems = problems + more
    if problems:
        layout = None
    return store / (prefix or f"out/{pid}"), layout, problems


def upload_dir_strict(store, pid):
    """The committed upload folder of a part, or StoreLayoutError when its done marker is unreadable, empty or malformed."""
    folder, _, problems = upload_dir(store, pid)
    if problems:
        raise StoreLayoutError("; ".join(problems))
    return folder


def is_store(folder):
    """True for the root of a synced store: it has done/ with at least one done marker (V2-LD-004)."""
    d = Path(folder) / "done"
    return d.is_dir() and any(d.glob("*.json"))


def committed_objects(store):
    """[(part, key, bytes, sha256)] of every output of every done marker, sorted; StoreLayoutError when any marker is unreadable, empty,
    malformed or names keys of more than one folder (V3-LD-002). This is the one object set the loader and the ledger both resolve."""
    store, objs, problems = Path(store), [], []
    for marker in sorted((store / "done").glob("*.json")):
        outs, p = read_marker(store, marker.stem)
        more = committed_prefix(marker.stem, outs)[2] if not p else []
        problems += p + more
        if not p and not more:
            objs += [(marker.stem, o["key"], o["bytes"], o["sha256"]) for o in outs]
    if problems:
        raise StoreLayoutError("; ".join(problems[:5]) + (f"; and {len(problems) - 5} more" if len(problems) > 5 else ""))
    return sorted(objs)


def committed_catalog_sha256(store):
    """sha256 of the committed catalog of a synced store: one canonical JSON line per output object of every done marker (part, key,
    bytes, sha256), sorted. The loader and the token ledger both print it, so a number can be traced to the same set of objects.
    A malformed marker raises StoreLayoutError instead of counting as zero outputs."""
    import hashlib
    lines = [json.dumps({"part": p, "key": k, "bytes": b, "sha256": h}, sort_keys=True, separators=(",", ":"))
             for p, k, b, h in committed_objects(store)]
    return hashlib.sha256(("\n".join(sorted(lines)) + "\n").encode()).hexdigest()


def committed_roots(store):
    """(roots, problems): the committed upload folder of every done part of a synced store, sorted. problems are the done markers that name
    no single folder (unreadable, empty, malformed, mixed prefixes), and committed folders that are not in the store (an incomplete sync)."""
    store = Path(store)
    roots, problems = [], []
    for marker in sorted((store / "done").glob("*.json")):
        folder, _, p = upload_dir(store, marker.stem)
        problems += p
        if p:
            continue
        if not folder.is_dir():
            problems.append(f"{marker.stem}: the committed folder {folder.relative_to(store)} is not in the store")
        else:
            roots.append(folder)
    return sorted(set(roots)), problems


SHARD_MANIFEST_NAME = re.compile(r"^(?P<pack>.+)-(?P<split>train|validation)-(?P<num>\d{6})\.json$")   # the loader's own predicate (dataio/mixture/shards.py SHARD_NAME)


def is_shard_manifest(name):
    """True for the file name of a shard manifest: <pack>-<split>-<6 digits>.json. The one predicate the loader, the verifier and the evaluation readers share
    (V7-LD-002); quality reports and other json files in the same folder are not manifests."""
    return bool(SHARD_MANIFEST_NAME.match(name))


def committed_manifests(store, is_manifest):
    """The shard manifests of a synced store, taken from the done markers' output keys only (V3-LD-002): the paths of the listed outputs whose
    file name `is_manifest` accepts, sorted. Every listed object must exist with the listed size, every manifest must match its listed sha256,
    and its payload_sha256 must match the listed .bin of the same folder. A file in the folder that no marker lists is never returned. Any
    mismatch raises StoreLayoutError. Call once per catalog, not per row."""
    import hashlib
    store, found, problems = Path(store), [], []
    objs = committed_objects(store)
    listed = {k: (b, h) for _, k, b, h in objs}
    for part, key, nbytes, sha in objs:
        path = store / key
        try:
            size = path.stat().st_size
        except OSError:
            problems.append(f"{part}: {key} is listed by the done marker and is not in the store")
            continue
        if size != nbytes:
            problems.append(f"{part}: {key} has {size} bytes, the done marker says {nbytes}")
            continue
        if not is_manifest(Path(key).name):
            continue
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            problems.append(f"{part}: {key} differs from the sha256 in the done marker")
            continue
        try:
            m = json.loads(raw)
            payload = m["payload_uri"], m["payload_sha256"]
        except (ValueError, KeyError, TypeError):
            problems.append(f"{part}: {key} is not a shard manifest with payload_uri and payload_sha256")
            continue
        want = listed.get(f"{Path(key).parent.as_posix()}/{payload[0]}")
        if want is None or want[1] != payload[1]:
            problems.append(f"{part}: {key} names a payload the done marker does not list with the same sha256")
            continue
        # V4-LD-002: the index the loader reads (index_uri, default <shard_id>.idx.npy) is a required dependency: it must be listed by the same
        # committed attempt folder, with the manifest's own index_sha256. A file the receipt does not list is never part of the dataset.
        index_uri = m.get("index_uri") or f"{m.get('shard_id') or Path(key).stem}.idx.npy"
        if Path(index_uri).name != index_uri:
            problems.append(f"{part}: {key} names an index outside its committed attempt folder ({index_uri})")
            continue
        iwant = listed.get(f"{Path(key).parent.as_posix()}/{index_uri}")
        if iwant is None:
            problems.append(f"{part}: {key} names an index ({index_uri}) the done marker does not list")
            continue
        if not m.get("index_sha256") or iwant[1] != m.get("index_sha256"):
            problems.append(f"{part}: {key} names an index whose sha256 differs from the one the done marker lists")
            continue
        found.append(path)
    if problems:
        raise StoreLayoutError("; ".join(problems[:5]) + (f"; and {len(problems) - 5} more" if len(problems) > 5 else ""))
    return sorted(found)


def attempt_folders(folder, limit=5):
    """Attempt folders (out/<part>/<attempt>/) found directly in a raw, unsynced `out/` tree, with or without the leading out/: folders
    no done marker has chosen between. [] for a committed folder or an ordinary shard folder."""
    folder = Path(folder)
    found = []
    for base in (folder / "out", folder):
        if not base.is_dir():
            continue
        for part in sorted(p for p in base.iterdir() if p.is_dir()):
            found += [a for a in sorted(part.iterdir()) if a.is_dir() and ATTEMPT_DIR.fullmatch(a.name)]
        if found:
            break
    return found[:limit] if limit else found
