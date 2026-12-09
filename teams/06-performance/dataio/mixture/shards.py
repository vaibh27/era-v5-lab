"""Shard-v1 reader for the mixture loader: manifests, document indexes, checks and the shard-list sha256.

Format: teams/01-data-a/shards/shard_format_v1.md. One shard is `<shard_id>.json` (manifest), `<shard_id>.bin`
(1,024-byte header, then uint32 tokens; the same layout dataio.loader.open_shard reads) and `<shard_id>.idx.npy`
(int64, doc_count + 1 start offsets, the last one = token_count). Every document ends with one EOS.

Dictionary pin (TSAI, 7 Dec): every shard must name the run's dictionary, `dictionary_sha256`, twice: in the
manifest and in the .bin header slots 3-10 (bytes 12-43, the 32 bytes of the sha256; Team 1's R5 layout,
teams/01-data-a/shards/shard_format_v1.md). A shard made with another dictionary is refused even when it names the
same base tokenizer (p1536). The manifest's `encoder_sha256` (the encoder binary that made the ids) must be there,
and every shard of a run must name the same one.

The shard list is one `<payload_sha256>  <shard_id>` line per shard, sorted by shard_id; its sha256 is the loader
state's `manifest` (shard format "Dataset level"; ADR 0001 section 7), so a resume on another shard set is refused.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from dataio.loader import HEADER_BYTES, open_shard

SCHEMA = "shard-v1"
SHARD_NAME = re.compile(r"^(?P<pack>.+)-(?P<split>train|validation)-(?P<num>\d{6})\.json$")
HEADER_SHA_SLOTS = slice(3, 11)      # header slots 3-10: the dictionary's sha256 (32 bytes, little-endian int32 slots)
SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
VERIFY = ("size", "full")            # size: header, sizes and index checks; full: also the sha256 of every .bin


@dataclass(frozen=True)
class Shard:
    shard_id: str
    pack_id: str
    lane: str
    language: str
    split: str
    token_count: int
    doc_count: int
    payload_sha256: str
    bin_path: Path
    idx_path: Path
    manifest: dict = field(repr=False, compare=False, hash=False)
    source_id: str | None = None       # manifest `source_id` (one Hub ID or URL); not in shard-v1 yet
    dictionary_sha256: str = ""        # the dictionary that made the ids (manifest and header slots 3-10 agree)
    encoder_sha256: str = ""           # the encoder binary that made the ids (manifest)


@dataclass
class DocTable:
    """The documents of one pack, over its shards in shard_id order. `shard` indexes the pack's `shards` list;
    `start` is the document's first token inside that shard; `length` includes the EOS."""
    pack_id: str
    lane: str
    language: str
    shards: list
    shard: np.ndarray
    start: np.ndarray
    length: np.ndarray
    source_id: str | None = None
    key: str = ""                      # sha256 of the pack's shard list and indexes (names its cache files)

    @property
    def tokens(self) -> int:
        return int(self.length.sum())

    @property
    def docs(self) -> int:
        return len(self.length)


def _sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _local(manifest_path: Path, uri: str, fallback: str) -> Path:
    """A manifest's payload/index URI as a file next to the manifest. A remote URI (scheme://...) or no URI uses
    `<shard_id>` next to the manifest; a local name that is missing is an error (no silent fallback)."""
    if not uri or "://" in uri:
        return manifest_path.parent / fallback
    p = manifest_path.parent / Path(uri).name
    if not p.exists():
        raise ValueError(f"{manifest_path.name}: {uri!r} is not next to the manifest")
    return p


def _code_sha() -> str:
    """sha256 of this package's code and the numpy version: part of every cache key, so a cache written by other
    code (another doc order, another check) is never read."""
    h = hashlib.sha256(np.__version__.encode())
    for f in sorted(Path(__file__).parent.glob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()


CODE_SHA = _code_sha()
# "Already checked" shard markers need ctime to change on every write (POSIX). On Windows ctime is the creation time,
# so a rewrite that puts mtime back would keep its marker: there, markers are not used and shards are checked at
# every start (the doc tables and epoch orders are still cached; their keys come from the manifest's content shas).
TRUST_MARKERS = os.name == "posix"


def cache_key(*parts) -> str:
    return hashlib.sha256(json.dumps([CODE_SHA, *parts], default=str).encode()).hexdigest()[:24]


def save_npy(path: Path, array) -> None:
    """Write a .npy atomically (temp file, then rename), so ranks writing the same cache file cannot clash. A cache
    that cannot be written is not an error: the run goes on with the arrays in memory (a warning says so)."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open("wb") as f:
            np.save(f, array, allow_pickle=False)
        os.replace(tmp, path)
    except OSError as e:
        warnings.warn(f"index cache: cannot write {path} ({e}); going on without it")
        tmp.unlink(missing_ok=True)


def load_cached(files: dict, check) -> dict | None:
    """The cached arrays memory-mapped, or None (then they are rebuilt and written again) when a file is missing,
    unreadable, or fails `check(arrays)`: a stale or broken cache is never used."""
    if not all(f.exists() for f in files.values()):
        return None
    try:
        arrays = {n: np.load(f, mmap_mode="r", allow_pickle=False) for n, f in files.items()}
        if check(arrays):
            return arrays
    except (OSError, ValueError, EOFError):
        pass
    warnings.warn(f"index cache: {sorted(str(f) for f in files.values())[0]} is stale or broken; rebuilding it")
    return None


def mapped(files: dict, arrays: dict) -> dict:
    """Write the arrays to the cache and return them memory-mapped (or as they are, if the cache is not writable)."""
    for n, f in files.items():
        save_npy(f, arrays[n])
    try:
        return {n: np.load(f, mmap_mode="r", allow_pickle=False) for n, f in files.items()}
    except (OSError, ValueError):
        return arrays


def check_sha256(value, what: str) -> str:
    """`value` as a sha256 in 64 lowercase hex digits, or ValueError naming `what`."""
    if not isinstance(value, str) or not SHA256_HEX.match(value):
        raise ValueError(f"{what} must be a sha256 in 64 lowercase hex digits, got {value!r}")
    return value


def header_sha256(bin_path: Path) -> str | None:
    """The sha256 in a .bin header's slots 3-10 as 64 hex digits, or None when the slots are all zero (a shard
    written before Team 1's R5)."""
    with Path(bin_path).open("rb") as f:
        slots = np.frombuffer(f.read(HEADER_BYTES), dtype="<i4")[HEADER_SHA_SLOTS]
    return slots.tobytes().hex() if slots.any() else None


def read_shard(path: Path, tokenizer_sha256: str, eos_id: int, verify: str = "size",
               cache: Path | None = None, *, dictionary_sha256: str) -> Shard:
    """One shard-v1 manifest and its files, checked. Raises ValueError naming the shard and the check that failed.
    `dictionary_sha256` is required: the manifest and the .bin header slots 3-10 must both name it.
    With a cache folder, the costly checks (every doc ends with EOS; with verify full, the .bin sha256) run once per
    shard: a marker keyed by the manifest, the .bin size and mtime, the pins, EOS and verify skips them later. The
    dictionary checks are cheap (the manifest and the 1,024-byte header) and run at every start."""
    if verify not in VERIFY:
        raise ValueError(f"verify={verify!r}: one of {VERIFY}")
    check_sha256(dictionary_sha256, "shards.dictionary_sha256")
    m = json.loads(Path(path).read_text())
    sid = m.get("shard_id", Path(path).stem)

    def bad(why):
        return ValueError(f"shard {sid} ({path}): {why}")

    if m.get("schema_version") != SCHEMA:
        raise bad(f"schema_version {m.get('schema_version')!r}, expected {SCHEMA!r}")
    if m.get("dictionary_sha256") != dictionary_sha256:
        raise bad(f"made with dictionary {m.get('dictionary_sha256')!r} (manifest dictionary_sha256), "
                  f"expected {dictionary_sha256}")
    try:
        encoder = check_sha256(m.get("encoder_sha256"), "manifest encoder_sha256")
    except ValueError as e:
        raise bad(str(e)) from None
    if m.get("tokenizer_sha256") != tokenizer_sha256:
        raise bad(f"tokenizer_sha256 {m.get('tokenizer_sha256')!r}, expected {tokenizer_sha256}")
    if m.get("eos_token_id") != eos_id:
        raise bad(f"eos_token_id {m.get('eos_token_id')!r}, expected {eos_id}")
    if m.get("token_dtype") != "uint32":
        raise bad(f"token_dtype {m.get('token_dtype')!r}, expected uint32")
    n_tok, n_doc = int(m["token_count"]), int(m["doc_count"])
    if n_tok <= 0 or n_doc <= 0:
        raise bad("empty shard")
    if int(m["payload_bytes"]) != HEADER_BYTES + 4 * n_tok:
        raise bad(f"payload_bytes {m['payload_bytes']} != {HEADER_BYTES} + 4 x token_count {n_tok}")
    bin_path = _local(Path(path), m.get("payload_uri", ""), f"{sid}.bin")
    idx_path = _local(Path(path), m.get("index_uri", ""), f"{sid}.idx.npy")
    for p in (bin_path, idx_path):
        if not p.exists():
            raise bad(f"missing {p.name}")
    if bin_path.stat().st_size != int(m["payload_bytes"]):
        raise bad(f"{bin_path.name} is {bin_path.stat().st_size} bytes, manifest says {m['payload_bytes']}")
    in_header = header_sha256(bin_path)
    if in_header is None:
        raise bad(f"{bin_path.name}: header slots 3-10 are zero (no dictionary sha256; written before R5), "
                  f"expected {dictionary_sha256}")
    if in_header != dictionary_sha256:
        raise bad(f"{bin_path.name}: header slots 3-10 hold dictionary {in_header}, expected {dictionary_sha256}")
    if _sha256_file(idx_path) != m.get("index_sha256"):
        raise bad(f"{idx_path.name} sha256 differs from index_sha256")
    st = bin_path.stat()
    marker = None
    if cache is not None and TRUST_MARKERS:  # ctime and inode change on any write, even if mtime is put back
        key = cache_key(str(bin_path.resolve()), m.get("payload_sha256"), m.get("index_sha256"), st.st_size,
                        st.st_mtime_ns, st.st_ctime_ns, st.st_ino, tokenizer_sha256, dictionary_sha256, eos_id, verify)
        marker = Path(cache) / "verified" / f"{sid}-{key}"
    checked = marker is not None and marker.exists()
    if verify == "full" and not checked and _sha256_file(bin_path) != m.get("payload_sha256"):
        raise bad(f"{bin_path.name} sha256 differs from payload_sha256")
    tokens = open_shard(bin_path)                       # header magic/version/count and file size
    if len(tokens) != n_tok:
        raise bad(f"header token count {len(tokens)} != token_count {n_tok}")
    idx = np.load(idx_path, allow_pickle=False)
    if idx.dtype != np.int64 or idx.ndim != 1 or len(idx) != n_doc + 1:
        raise bad(f"index must be int64 [doc_count + 1], got {idx.dtype} {idx.shape}")
    if idx[0] != 0 or idx[-1] != n_tok or (np.diff(idx) <= 0).any():
        raise bad("index must start at 0, end at token_count and increase strictly")
    if not checked and (np.asarray(tokens[idx[1:] - 1]) != eos_id).any():
        raise bad("a document does not end with EOS")
    for key in ("pack_id", "capability_lane", "language", "split", "payload_sha256"):
        if not m.get(key):
            raise bad(f"no {key}")
    if marker is not None and not checked:
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
        except OSError as e:
            warnings.warn(f"index cache: cannot write {marker} ({e}); going on without it")
    return Shard(shard_id=sid, pack_id=m["pack_id"], lane=m["capability_lane"], language=m["language"],
                 split=m["split"], token_count=n_tok, doc_count=n_doc, payload_sha256=m["payload_sha256"],
                 bin_path=bin_path, idx_path=idx_path, manifest=m, source_id=m.get("source_id") or None,
                 dictionary_sha256=dictionary_sha256, encoder_sha256=encoder)


def _store_layout():
    """01-data-a/pipeline/store_layout.py: how a synced store says which attempt folder of a part is committed (done/<part>.json). The loader
    loads that one module by path, so it takes the committed view from the same code as reconcile_drop_list.store_roots (V2-LD-004)."""
    import importlib.util
    path = Path(__file__).resolve().parents[3] / "01-data-a" / "pipeline" / "store_layout.py"
    spec = importlib.util.spec_from_file_location("_axiom_store_layout", path)
    if not path.is_file() or spec is None:
        raise FileNotFoundError(f"{path} is missing: the loader cannot tell which attempt folders of a store are committed")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def committed_roots(roots) -> list:
    """The folders to read for `roots`. A synced store (done/ with markers) becomes the committed upload folder of each done part, so a
    partial or losing attempt next to it is never read. A raw out/ tree with several attempt folders and no done/ is refused (it cannot be
    told which attempt won). Any other folder is read as it is. V2-LD-004."""
    sl = None
    out = []
    for root in [roots] if isinstance(roots, (str, Path)) else roots:
        root = Path(root).expanduser()
        if not root.is_dir():
            raise FileNotFoundError(f"shard root {root} is not a directory")
        sl = sl or _store_layout()
        if sl.is_store(root):
            found, problems = sl.committed_roots(root)
            if problems:
                raise ValueError(f"store {root}: " + "; ".join(problems[:5]) + (f"; and {len(problems) - 5} more" if len(problems) > 5 else ""))
            out += found
            continue
        attempts = sl.attempt_folders(root)
        if attempts:
            raise ValueError(
                f"{root} holds attempt folders ({', '.join(str(a.relative_to(root)) for a in attempts[:3])}, ...) and no done/ markers, so it cannot be "
                "told which attempt is committed: an orphan or losing attempt would be read next to the winner. Point at the synced store root (the "
                "folder with done/ and out/), or at the committed folders from reconcile_drop_list.store_roots(store)")
        out.append(root)
    return out


def catalog_of_roots(roots):
    """sha256 of the committed catalog (done markers' outputs) when `roots` is one synced store, the sha256 of the sorted list of those
    digests for several stores, None when no root is a store. The token ledger prints the same value for the same store."""
    sl = _store_layout()
    digests = sorted(sl.committed_catalog_sha256(r) for r in ([roots] if isinstance(roots, (str, Path)) else roots)
                     if sl.is_store(Path(r).expanduser()))
    if not digests:
        return None
    return digests[0] if len(digests) == 1 else hashlib.sha256("\n".join(digests).encode()).hexdigest()


def find_manifests(roots) -> list:
    """Every `<pack>-<split>-<6 digits>.json` of the roots (quality reports and summaries are not matched). A synced store is read through
    its done markers only (V3-LD-002): the manifests are the ones the markers list as outputs, each checked against the listed size and
    sha256, so an unlisted file in a committed folder is never read and a malformed marker refuses. A raw attempt tree is refused; any other
    folder is searched as it is."""
    out, sl = [], None
    for root in [roots] if isinstance(roots, (str, Path)) else roots:
        root = Path(root).expanduser()
        if not root.is_dir():
            raise FileNotFoundError(f"shard root {root} is not a directory")
        sl = sl or _store_layout()
        if sl.is_store(root):
            try:
                out += sl.committed_manifests(root, lambda name: bool(SHARD_NAME.match(name)))
            except sl.StoreLayoutError as e:
                raise ValueError(f"store {root}: {e}") from e
        else:
            out += [p for r in committed_roots([root]) for p in r.rglob("*.json") if SHARD_NAME.match(p.name)]
    return sorted(out)


def read_shards(roots, tokenizer_sha256: str, eos_id: int, split: str = "train", verify: str = "size",
                cache: Path | None = None, *, dictionary_sha256: str) -> list:
    """The checked shards of one split under the roots, sorted by shard_id. Other splits are left out. Every shard
    (of every split) must name `dictionary_sha256` and one shared `encoder_sha256`."""
    shards = [read_shard(p, tokenizer_sha256, eos_id, verify, cache, dictionary_sha256=dictionary_sha256)
              for p in find_manifests(roots)]
    encoders = sorted({s.encoder_sha256 for s in shards})
    if len(encoders) > 1:
        names = {e: next(s.shard_id for s in shards if s.encoder_sha256 == e) for e in encoders}
        raise ValueError(f"shards name {len(encoders)} encoders (encoder_sha256), one run needs one: "
                         + ", ".join(f"{e[:12]}... in {names[e]}" for e in encoders))
    shards = sorted((s for s in shards if s.split == split), key=lambda s: s.shard_id)
    if not shards:
        raise FileNotFoundError(f"no {split} shard-v1 manifests under {roots}")
    ids = [s.shard_id for s in shards]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"shard_id found more than once: {dup}")
    return shards


def shard_list(shards) -> str:
    """`<payload_sha256>  <shard_id>` per shard, sorted by shard_id, newline-terminated."""
    return "".join(f"{s.payload_sha256}  {s.shard_id}\n" for s in sorted(shards, key=lambda s: s.shard_id))


def manifest_sha256(shards) -> str:
    """The loader state's `manifest`: sha256 of the shard list."""
    return hashlib.sha256(shard_list(shards).encode()).hexdigest()


def catalog_sha256(shards) -> str:
    """LD-005: sha256 of the full shard catalog, one canonical JSON line per shard sorted by shard_id: payload and index sha256, token and
    document counts, the dictionary and encoder that made the ids, and the pack, lane, language, split and source the scheduler groups by.
    The shard list (manifest_sha256) names only payload and id, so changed document boundaries (index) or labels with the same payload bytes
    left it unchanged; this catches them at resume, without the next-batches comparison having to see them."""
    lines = []
    for s in sorted(shards, key=lambda s: s.shard_id):
        lines.append(json.dumps({"id": s.shard_id, "payload": s.payload_sha256, "index": s.manifest.get("index_sha256"), "tokens": s.token_count,
                                 "docs": s.doc_count, "dictionary": s.dictionary_sha256, "encoder": s.encoder_sha256, "pack": s.pack_id,
                                 "lane": s.lane, "language": s.language, "split": s.split, "source": s.source_id}, sort_keys=True, separators=(",", ":")))
    return hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()


def doc_tables(shards, cache: Path | None = None) -> dict:
    """pack_id -> DocTable. A pack's shards must agree on lane, language and source_id. With a cache folder, each
    pack's arrays are built once, saved, and memory-mapped, so the ranks on a node share one copy."""
    by_pack: dict = {}
    for s in sorted(shards, key=lambda s: s.shard_id):
        by_pack.setdefault(s.pack_id, []).append(s)
    tables = {}
    for pack, group in sorted(by_pack.items()):
        lanes, langs = {s.lane for s in group}, {s.language for s in group}
        if len(lanes) > 1 or len(langs) > 1:
            raise ValueError(f"pack {pack}: shards disagree on lane {sorted(lanes)} or language {sorted(langs)}")
        srcs = {s.source_id for s in group}
        if len(srcs) > 1:
            raise ValueError(f"pack {pack}: shards disagree on source_id {sorted(map(str, srcs))}")
        key = cache_key([(s.shard_id, s.payload_sha256, s.manifest.get("index_sha256")) for s in group])
        files = {n: Path(cache) / "tables" / f"{pack}-{key}.{n}.npy" for n in ("shard", "start", "length")} \
            if cache is not None else None
        n_doc, n_tok = sum(s.doc_count for s in group), sum(s.token_count for s in group)

        def ok(a, group=group, n_doc=n_doc, n_tok=n_tok):
            return (a["shard"].dtype == np.int32 and a["start"].dtype == a["length"].dtype == np.int64
                    and a["shard"].shape == a["start"].shape == a["length"].shape == (n_doc,)
                    and int(a["length"].sum()) == n_tok and int(a["length"].min()) > 0
                    and 0 <= int(a["shard"].min()) and int(a["shard"].max()) < len(group))

        arrays = load_cached(files, ok) if files else None
        if arrays is None:
            shard_ix, starts, lengths = [], [], []
            for i, s in enumerate(group):
                idx = np.load(s.idx_path, allow_pickle=False)
                starts.append(idx[:-1])
                lengths.append(np.diff(idx))
                shard_ix.append(np.full(len(idx) - 1, i, dtype=np.int32))
            arrays = {"shard": np.concatenate(shard_ix), "start": np.concatenate(starts).astype(np.int64),
                      "length": np.concatenate(lengths).astype(np.int64)}
            if files:
                arrays = mapped(files, arrays)
        tables[pack] = DocTable(pack_id=pack, lane=group[0].lane, language=group[0].language, shards=group,
                                shard=arrays["shard"], start=arrays["start"], length=arrays["length"],
                                source_id=group[0].source_id, key=key)
    return tables
