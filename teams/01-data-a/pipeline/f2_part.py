"""F2 one part at a time, batched, with G9's fingerprint set v3.2 pinned.

  python -I teams/01-data-a/pipeline/f2_part.py --inputs <deduped_dir> --out <final_dir> [--workers N]

In a pipeline config: "f2": {"script": "teams/01-data-a/pipeline/f2_part.py", "pool": true, "workers": N}.

Called on one part in memory, for example from a cleaning job:

    import f2_part
    fp = f2_part.fingerprints()                   # the pinned set, checked, loaded once per process
    kept, report = f2_part.check_part(table, fp)  # table: a pyarrow Table with doc_id and text columns

F2 is G9's decontamination check (teams/09-evaluation/decontam/fpset.py), as spec_v1/run_f2.py runs it. A doc is
dropped when one run of its words, of a length the set holds, is in the set, or when it holds a benchmark canary
string. This file gives fpset.Fingerprints.check's answers, doc for doc, with a different lookup:
  - The set is held as one sorted uint64 array of gram hashes per run length, with each hash's items in a second array,
    not as Python dicts of Python ints. So it takes less memory, and forked f2_pool workers share its pages.
  - A batch of docs is checked at once, in chunks of about CHUNK_WORDS words. G9's normalizer runs on each doc, with
    each raw token's words cached, and blake2b on each gram, the set's own hash. Then, per run length, a bit filter and
    one searchsorted on its candidates cover every gram of the chunk, and pyarrow's match_substring checks each canary
    over the batch's text column.
  - Only a flagged doc gets G9's hit list (items, grams, coverage, offset), built from the same arrays.

fingerprints(), run_file(), sha256() and inputs() have run_f2.py's names, arguments and outputs. So f2_pool.py and
run_pipeline.py run this file as their F2 --script. Every output part, <part>.f2.json and f2_summary.json holds what
run_f2.py writes for the same set and --inputs, byte for byte, except "seconds" and run_f2_py_sha256 (this file's
sha256, as f2_pool.py writes for any --script). The tests check this against run_f2.py running G9's own check. A part
done before is reused, as in run_f2.py, but only when its report also names this file's sha256 and its output still has
the sha256 the report records (reusable()); otherwise it is done again.

The set is pinned. SET and SET_SHA256 are v3.2 (teams/09-evaluation/fingerprints/v32, #1194), and they must be Team 9's
production pin too (fpset.PRODUCTION_VERSION and PINS, #1307). F2_FINGERPRINTS can point to a copy of it elsewhere. A
set with another set_sha256 is refused before anything loads, and the whole set is checked on disk by Team 9's own
fpset.verify_set. check_part refuses a set that is not the whole pinned set, unless it is called with pinned=False.

The token cache rebuilds g9-v2's words from G9's normalizer files. It is used only while those two files have the
sha256 in NORMALIZE_SHA256; when either differs, f2_part says so and uses G9's own words_with_offsets, so the answers
stay G9's.

Two steps stay in Python, per doc or per token: G9's normalizer (spec v1's match words) and the blake2b of each gram
(map() over the grams, so the loop itself runs in C). The set is defined by that normalizer and that hash, and neither
has a batched form in numpy or pyarrow.
"""
import sys
sys.dont_write_bytecode = True  # no __pycache__ in the pipeline folder

import argparse, hashlib, importlib.util, json, os, time
from functools import cache, lru_cache, partial
from operator import methodcaller
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
G9 = HERE.parents[1] / "09-evaluation" / "decontam"
SET = "v32"  # G9's fingerprint set v3.2: teams/09-evaluation/fingerprints/v32 (G9's folder names carry no dot)
SET_SHA256 = "6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c"  # v3.2, #1194
BATCH = 1000  # docs per record batch; as in run_f2.py, also the output's row groups
CHUNK_WORDS = 1 << 18  # a batch's docs are hashed in chunks of about this many words, to bound memory
HASH_BLOCK = 1 << 18  # grams hashed at once within a chunk (a single long doc can be a chunk of its own)
FILTER_BITS = 29  # a 2^29-bit (64 MiB) filter of the set's hashes, read before the sorted arrays
HASH_BYTES = 8  # G9's gram hash: blake2b, 64 bits
TOKEN_CACHE = 1 << 17  # raw tokens whose normalized words are kept (g9-v2): words repeat across docs
TOKEN_CACHE_CHARS = 32  # only tokens this short are cached; longer ones (hashes, base64, long identifiers) rarely repeat
NORMALIZE_SHA256 = {  # G9's g9-v2 normalizer files as the token cache was checked against them (teams/09-evaluation/decontam)
    "normalize.py": "570dcb820ac2ae6c667b1abc5ea1d781a6795aa42a7735aa94377e756d7d70e9",
    "g1_spec_v1_normalize.py": "b96e39af6b048cf135e5915acb13c2d5630d1a238760df494776c6783a0a6669",
}
_DIGEST = methodcaller("digest")


@cache
def g9():
    """G9's fpset.py as a module. It imports G9's normalize, which is loaded for this import only, as run_f2.py does."""
    saved = sys.modules.pop("normalize", None)
    sys.path.insert(0, str(G9))
    try:
        spec = importlib.util.spec_from_file_location("g9_fpset", G9 / "fpset.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(G9))
        sys.modules.pop("normalize", None)
        if saved is not None:
            sys.modules["normalize"] = saved
    if mod.HASH_BYTES != HASH_BYTES:
        raise ValueError(f"fpset.py hashes grams to {mod.HASH_BYTES} bytes; this file reads {HASH_BYTES}")
    return mod


def _token_cached(norm):
    """For G9's g9-v2 normalizer: (a words_with_offsets that gives the same (word, offset) pairs, with each raw token's
    words cached, None), or (None, why) when G9's own words_with_offsets must be used instead.

    g9-v2 is normalize._spec_v1_match_words: Team 1's spec v1 words_with_offsets (g1_spec_v1_normalize.py), with ZWJ and
    ZWNJ removed from each word. Both are a loop over the raw tokens of the text, and a token's words depend on the
    token alone. So this runs the same loop, with the same module objects the normalizer uses, and caches per token:
    _key(), WORD_RE, _ONLY_JOINERS and the joiners are theirs, not copies. The loop itself is written here, so it is
    used only while both files have the sha256 it was checked against (NORMALIZE_SHA256).
    """
    words = getattr(norm, "words", None)
    if norm.id != "g9-v2" or norm.missing or getattr(words, "__name__", "") != "_spec_v1_match_words":
        return None, f"the normalizer is {norm.id}, not g9-v2's"
    g1, joiners = words.__globals__["g1_spec_v1"], words.__globals__["JOINERS"]
    for path in (Path(words.__globals__["__file__"]), Path(g1.__file__)):
        if sha256(path) != NORMALIZE_SHA256.get(path.name):
            return None, f"G9's {path.name} has changed since the token cache was checked against it"
    raw, word_re, only_joiners, key = g1._RAW_WORD_RE, g1.WORD_RE, g1._ONLY_JOINERS, g1._key

    def token_words(token):
        out = []
        for w in word_re.findall(key(token)):
            if not only_joiners.fullmatch(w):
                for j in joiners:
                    w = w.replace(j, "")
                if w:
                    out.append(w)
        return tuple(out)

    cached = lru_cache(maxsize=TOKEN_CACHE)(token_words)

    def words_with_offsets(text):
        return [(w, m.start()) for m in raw.finditer(text)
                for w in (cached(m.group()) if m.end() - m.start() <= TOKEN_CACHE_CHARS else token_words(m.group()))]

    return words_with_offsets, None


class Fingerprints:
    """G9's fingerprint set as sorted arrays. check() and check_batch() answer as fpset.Fingerprints.check does.

    For each run length n: keys[n], every (hash, item) entry of the set's shard lines, sorted by hash, and items[n], the
    item of each entry. A hash's items are items[n][a:b], where a and b are its left and right places in keys[n]: one
    entry per time G9's table records it. refs and size are G9's: each item's reference and its number of grams.
    filter: one bit per value of a hash's top FILTER_BITS bits, set when the set holds such a hash.
    words: the g9-v2 words with the token cache, or G9's own words_with_offsets; words_note says which and why.
    expect_sha256: the pinned set_sha256 (fpset.check_pin). verify: the whole set checked by fpset.verify_set.
    """

    def __init__(self, set_dir, benchmarks=None, verify=True, expect_sha256=None):
        fpset = g9()
        d = Path(set_dir)
        self.manifest = json.loads((d / "MANIFEST.json").read_text(encoding="utf-8"))
        if verify:
            fpset.verify_set(d, expect_sha256=expect_sha256)  # Team 9's checks of the folder (#1307), and the pin
        elif expect_sha256:
            fpset.check_pin(d, self.manifest, expect_sha256)
        self.norm = fpset.norms.get(self.manifest["normalize_id"])
        cached, why = _token_cached(self.norm)
        self.words = cached or self.norm.words_with_offsets
        self.words_note = "token cache" if cached else f"G9's words_with_offsets ({why})"
        if not cached and self.norm.id == "g9-v2":
            print(f"f2_part: {why}: G9's own words_with_offsets is used, without the token cache", file=sys.stderr)
        self.set_sha256 = self.manifest["set_sha256"]
        chosen = list(benchmarks or self.manifest["benchmarks"])
        unknown = set(chosen) - set(self.manifest["benchmarks"])
        if unknown:
            raise ValueError(f"not in this set: {sorted(unknown)}")
        self.benchmarks = chosen
        self.refs, self.size, index = [], [], {}
        self.canaries = {fpset.LAB_CANARY: fpset.LAB_CANARY_ID}  # canary string -> benchmark ID, in G9's order
        hashes, owners = {}, {}  # run length -> [uint64 arrays], [(item index, number of hashes) per line]
        for bid in chosen:
            bm = json.loads((d / bid / "MANIFEST.json").read_text(encoding="utf-8"))
            if bm.get("canaries"):
                for c in fpset.read_canary_file(d / bid / "canaries.txt"):
                    self.canaries.setdefault(c, bid)
            for length, names in bm["shards"].items():
                n = int(length)
                chunks, own = hashes.setdefault(n, []), owners.setdefault(n, [])
                for fname in names:
                    hexes = []
                    with open(d / bid / fname, encoding="utf-8") as f:
                        for line in f:  # one line per item and run length
                            ref, hs = line.rstrip("\n").split("\t")
                            count = hs.count(" ") + 1
                            if len(hs) != (2 * HASH_BYTES + 1) * count - 1:
                                raise ValueError(f"{bid}/{fname}: {ref}: a hash that is not {2 * HASH_BYTES} hex digits")
                            idx = index.get(ref)
                            if idx is None:
                                idx = index[ref] = len(self.refs)
                                self.refs.append(ref)
                                self.size.append(0)
                            self.size[idx] += count
                            hexes.append(hs.replace(" ", ""))
                            own.append((idx, count))
                    chunks.append(np.frombuffer(bytes.fromhex("".join(hexes)), dtype=">u8").astype(np.uint64))
        self.lengths, self.keys, self.items = [], {}, {}
        self.filter = np.zeros(1 << (FILTER_BITS - 3), dtype=np.uint8)  # bit b set: some hash has top bits b
        shift = np.uint64(64 - FILTER_BITS)
        for n in list(hashes):  # G9's order of run lengths; each length's lists are freed as it is built
            h = np.concatenate(hashes.pop(n))
            own = np.asarray(owners.pop(n), dtype=np.int64).reshape(-1, 2)
            item = np.repeat(own[:, 0].astype(np.int32), own[:, 1])
            del own
            order = np.argsort(h)  # the order of a hash's items does not matter: hits are sorted by item
            item = item[order]
            del order
            h.sort()  # in place: the same order as h[order], without a second copy
            for s in range(0, len(h), 1 << 20):  # the filter's bits, a slice at a time: no full-size temporaries
                top = h[s:s + (1 << 20)] >> shift
                np.bitwise_or.at(self.filter, (top >> np.uint64(3)).astype(np.int64),
                                 np.left_shift(1, (top & np.uint64(7)).astype(np.uint8)).astype(np.uint8))
            self.lengths.append(n)
            self.keys[n], self.items[n] = h, item

    def nbytes(self):
        """Bytes held in the arrays: the hashes, their items and the filter."""
        return self.filter.nbytes + sum(a[n].nbytes for a in (self.keys, self.items) for n in self.lengths)

    def check_batch(self, texts, raise_errors=False):
        """F2 on many docs at once. texts: a pyarrow string array or a list; None counts as "", as run_f2.py passes it.
        A string_view array (from polars, for example) is cast to large_string for the canary pass.

        Returns (flagged, errors, hits): flagged, a bool array, one per doc; errors, {position: error type} for each doc
        whose normalizer raised (never flagged; with raise_errors, the error is raised); hits, {position: G9's hit
        list} for each flagged doc, canary hits first, then items by coverage, grams and reference.
        """
        if isinstance(texts, (pa.Array, pa.ChunkedArray)):
            arr, texts = texts, texts.to_pylist()
            if not (pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type)):
                arr = arr.cast(pa.large_string())  # match_substring takes string or large_string, not string_view
        else:
            texts = list(texts)
            arr = pa.array([t if isinstance(t, str) else None for t in texts], pa.large_string())
        flagged = np.zeros(len(texts), dtype=bool)
        errors, gram_hits, chunk, n_words = {}, {}, [], 0
        for i, t in enumerate(texts):  # G9's normalizer is a function of one text
            try:
                ws = self.words(t or "")
            except Exception as e:
                if raise_errors:
                    raise
                errors[i] = type(e).__name__
                continue
            chunk.append((i, ws))
            n_words += len(ws)
            if n_words >= CHUNK_WORDS:  # hash what is normalized so far: memory stays bounded on long docs
                self._grams(chunk, flagged, gram_hits)
                chunk, n_words = [], 0
        if chunk:
            self._grams(chunk, flagged, gram_hits)
        for c in self.canaries:  # one vectorized pass over the batch per canary string
            flagged |= np.asarray(pc.fill_null(pc.match_substring(arr, c), False), dtype=bool)
        if errors:
            flagged[list(errors)] = False  # G9 raises before it looks for a canary
        hits = {}
        for i in np.flatnonzero(flagged).tolist():  # flagged docs only
            text = texts[i] or ""
            hits[i] = [{"item": f"{bid}:canary", "canary": c, "offset": text.find(c)}
                       for c, bid in self.canaries.items() if c in text] + gram_hits.get(i, [])
        return flagged, errors, hits

    def _grams(self, chunk, flagged, gram_hits):
        """Every gram of a chunk of normalized docs [(position, words with offsets)], looked up in the set. Sets
        flagged[position] for each doc with a gram in the set, and gram_hits[position] to its sorted item hits."""
        enc = [w.encode("utf-8") for _, ws in chunk for w, _ in ws]
        n_words = len(enc)
        offsets = np.fromiter((o for _, ws in chunk for _, o in ws), dtype=np.int64, count=n_words)
        doc = np.repeat(np.arange(len(chunk), dtype=np.int64),
                        np.fromiter((len(ws) for _, ws in chunk), dtype=np.int64, count=len(chunk)))
        lens = np.fromiter(map(len, enc), dtype=np.int64, count=n_words)
        starts = np.zeros(n_words, dtype=np.int64)
        starts[1:] = np.cumsum(lens[:-1] + 1)  # the chunk's words joined by one space, as G9 joins a doc's words
        ends = starts + lens
        buf = memoryview(b" ".join(enc))
        del enc
        hasher = partial(hashlib.blake2b, digest_size=HASH_BYTES)
        shift = np.uint64(64 - FILTER_BITS)
        found = {}  # run length -> (first word, key position) of every gram in the set
        for n in self.lengths:
            keys = self.keys[n]
            g = np.arange(max(n_words - n + 1, 0), dtype=np.int64)
            g = g[doc[g] == doc[g + n - 1]]  # grams inside one doc
            if not len(g) or not len(keys):
                continue
            h = np.empty(len(g), dtype=np.uint64)
            for s in range(0, len(g), HASH_BLOCK):  # a block of grams at a time: a long doc's lists stay small
                b = g[s:s + HASH_BLOCK]
                # blake2b of each gram's bytes, the set's own hash; map() keeps the loop in C
                digests = b"".join(map(_DIGEST, map(hasher, map(buf.__getitem__,
                                                                  map(slice, starts[b].tolist(), ends[b + n - 1].tolist())))))
                h[s:s + len(b)] = np.frombuffer(digests, dtype=">u8")
            top = h >> shift
            maybe = ((self.filter[(top >> np.uint64(3)).astype(np.int64)] >> (top & np.uint64(7)).astype(np.uint8)) & 1)
            maybe = np.flatnonzero(maybe)  # the filter's candidates: every gram in the set, and a few others
            pos = np.searchsorted(keys, h[maybe])
            hit = keys[np.minimum(pos, len(keys) - 1)] == h[maybe]
            if hit.any():
                found[n] = (g[maybe[hit]], h[maybe[hit]], pos[hit])
        for j in np.unique(np.concatenate([doc[g] for g, _, _ in found.values()])).tolist() if found else []:
            i = chunk[j][0]
            flagged[i] = True
            gram_hits[i] = self._gram_hits(j, doc, offsets, found)

    def _gram_hits(self, j, doc, offsets, found):
        """fpset.Fingerprints.check's item hits for doc j of a chunk, from the grams the chunk found."""
        matched, first = {}, {}
        for n, (g, h, pos) in found.items():
            mine = doc[g] == j
            g, h, pos = g[mine], h[mine], pos[mine]
            _, at = np.unique(h, return_index=True)  # a gram counts once, at its first place in the doc
            ends = np.searchsorted(self.keys[n], h[at], side="right")  # past the hash's last entry
            for k, b in zip(at.tolist(), ends.tolist()):
                off = int(offsets[g[k]])
                for idx in self.items[n][int(pos[k]):b].tolist():
                    matched[idx] = matched.get(idx, 0) + 1
                    first[idx] = min(first.get(idx, off), off)
        hits = [{"item": self.refs[idx], "grams": c, "item_grams": self.size[idx],
                 "coverage": round(c / self.size[idx], 3), "offset": first[idx]}
                for idx, c in matched.items()]
        hits.sort(key=lambda x: (-x["coverage"], -x["grams"], x["item"]))
        return hits

    def check(self, text, min_hits=1):
        """(flagged, hits) for one text, as fpset.Fingerprints.check(text) with run_f2.py's min_hits of 1."""
        if min_hits != 1:
            raise ValueError("only min_hits=1, the F2 rule, is supported")
        flagged, _, hits = self.check_batch([text], raise_errors=True)
        return bool(flagged[0]), hits.get(0, [])


@cache
def fingerprints(benchmarks=None):
    """The pinned set, checked against SET_SHA256 and its SHA256SUMS, loaded once. benchmarks (a tuple of IDs) is for
    the tests only."""
    path = Path(os.environ.get("F2_FINGERPRINTS") or G9.parent / "fingerprints" / SET)
    if not (path / "SHA256SUMS").is_file():
        raise FileNotFoundError(f"no fingerprint set at {path}: SET or F2_FINGERPRINTS names a missing folder")
    got = hashlib.sha256((path / "SHA256SUMS").read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    if got != SET_SHA256:
        raise ValueError(f"the fingerprint set at {path} has set_sha256 {got}, not the pinned {SET_SHA256}. "
                         "A new set needs its own harm test before SET and SET_SHA256 change.")
    fpset = g9()
    if getattr(fpset, "PINS", {}).get(SET) != SET_SHA256 or getattr(fpset, "PRODUCTION_VERSION", None) != SET:
        raise ValueError(f"Team 9's fpset.py does not name {SET} {SET_SHA256} as the production F2 set "
                         "(PINS, PRODUCTION_VERSION): the two teams' pins must agree before F2 runs")
    return Fingerprints(path, list(benchmarks) if benchmarks else None, expect_sha256=SET_SHA256)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def inputs(paths):
    """(file, its path relative to the folder given, or its name), as run_f2.py."""
    for p in paths:
        if p.is_file():
            yield p, Path(p.name)
        elif p.is_dir():
            yield from ((f, f.relative_to(p)) for f in sorted(p.rglob("*.parquet")))
        else:
            sys.exit(f"--inputs: {p} is not a file or folder")


def _batch(rb, fp):
    """F2 on one record batch: (keep mask, dropped entries, error entries), in doc order, as run_f2.py reports them."""
    flagged, errs, hits = fp.check_batch(rb.column("text"))
    ids = rb.column("doc_id").to_pylist()
    bad = np.zeros(len(ids), dtype=bool)
    if errs:
        bad[list(errs)] = True
    errors = [[ids[i], errs[i]] for i in sorted(errs)]
    dropped = [{"doc_id": ids[i], "items": [x["item"] for x in hits[i][:5]], "offset": hits[i][0]["offset"]}
               for i in np.flatnonzero(flagged).tolist()]
    return ~(flagged | bad), dropped, errors


def check_part(table, fp=None, batch=BATCH, pinned=True):
    """F2 on one part in memory: (the rows F2 keeps, the report). table: a pyarrow Table with doc_id and text columns;
    other columns pass through. The report has run_f2.py's counts and lists, without file names or file hashes, and the
    set's version and set_sha256.

    fp is refused unless it holds the whole pinned set (SET_SHA256, every benchmark), so a part is never checked against
    another or a partial set by mistake. pinned=False allows any set, for tests and experiments.
    string_view and binary_view columns (polars can give them) come back as large_string and large_binary: pyarrow's
    filter has no kernel for the view types.
    """
    fp = fp or fingerprints()
    views = {pa.types.is_string_view: pa.large_string(), pa.types.is_binary_view: pa.large_binary()}
    fields = [next((f.with_type(t) for is_view, t in views.items() if is_view(f.type)), f) for f in table.schema]
    if fields != list(table.schema):
        table = table.cast(pa.schema(fields, metadata=table.schema.metadata))
    if pinned and (fp.set_sha256 != SET_SHA256 or list(fp.benchmarks) != list(fp.manifest["benchmarks"])):
        raise ValueError(f"check_part: the set is {fp.manifest.get('version')} {fp.set_sha256[:12]}… with "
                         f"{len(fp.benchmarks)} of {len(fp.manifest['benchmarks'])} benchmarks, not the whole pinned "
                         f"{SET} {SET_SHA256[:12]}…; pass pinned=False to check against it anyway")
    missing = {"doc_id", "text"} - set(table.column_names)
    if missing:
        raise ValueError(f"no {', '.join(sorted(missing))} column")
    t0, kept_parts, dropped, errors, kept = time.time(), [], [], [], 0
    for rb in table.to_batches(max_chunksize=batch):
        keep, d, e = _batch(rb, fp)
        dropped += d
        errors += e
        kept += int(keep.sum())
        kept_parts.append(rb.filter(pa.array(keep)))
    out = pa.Table.from_batches(kept_parts, schema=table.schema)
    if kept + len(dropped) + len(errors) != table.num_rows:
        raise ValueError(f"counts do not add up: rows {table.num_rows}, kept {kept}, dropped {len(dropped)}, "
                         f"errors {len(errors)}")
    return out, {"set_version": fp.manifest.get("version"), "set_sha256": fp.set_sha256, "rows": table.num_rows,
                 "kept": kept, "dropped_by_f2": len(dropped), "errors": errors, "seconds": round(time.time() - t0, 1),
                 "dropped": dropped}


def reusable(report_path, dst, in_sha, set_sha, code_sha):
    """(the report of an earlier run of this part, None) when its output can be reused as it is, else (None, why).

    Reused only when the report reads as JSON and names the same input sha256, the same set_sha256 and the same code
    (run_f2_py_sha256, this file's sha256 or the --script's), and the output file exists with the sha256 the report
    records. run_f2.py checks the input, the set and that the output exists; the code and the output's bytes are
    checked here too, so a part written by other code, or an output changed or cut short since, is done again.
    """
    if not report_path.exists():
        return None, "no report"
    try:
        old = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, "the report cannot be read"
    if not isinstance(old, dict):
        return None, "the report cannot be read"
    if old.get("input_sha256") != in_sha:
        return None, "another input"
    if old.get("set_sha256") != set_sha:
        return None, "another fingerprint set"
    if old.get("run_f2_py_sha256") != code_sha:
        return None, "written by other code"
    if not dst.exists():
        return None, "no output"
    if sha256(dst) != old.get("output_sha256"):
        return None, "the output's sha256 is not the report's"
    return old, None


def run_file(src, dst, fp, code_sha):
    """F2 on one Parquet file: writes dst and dst.f2.json, returns the report. run_f2.run_file's files and checks, and
    a part done before is reused only as reusable() allows."""
    report_path = dst.with_name(dst.name + ".f2.json")
    in_sha = sha256(src)
    old, why = reusable(report_path, dst, in_sha, fp.set_sha256, code_sha)
    if old is not None:
        print(f"{src}: done before, skipped", file=sys.stderr)
        return old
    if report_path.exists():
        print(f"{src}: the earlier output is not reused ({why}): done again", file=sys.stderr)
    pf = pq.ParquetFile(src)
    missing = {"doc_id", "text"} - set(pf.schema_arrow.names)
    if missing:
        sys.exit(f"{src}: no {', '.join(sorted(missing))} column")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    t0, rows, kept, dropped, errors = time.time(), 0, 0, [], []
    with pq.ParquetWriter(tmp, pf.schema_arrow) as w:
        for rb in pf.iter_batches(batch_size=BATCH):
            keep, d, e = _batch(rb, fp)
            dropped += d
            errors += e
            rows += rb.num_rows
            kept += int(keep.sum())
            w.write_table(pa.Table.from_batches([rb]).filter(pa.array(keep)))
            print(f"{src.name}: {rows}/{pf.metadata.num_rows} dropped={len(dropped)} errors={len(errors)}", file=sys.stderr, flush=True)
    if kept + len(dropped) + len(errors) != rows or rows != pf.metadata.num_rows:
        tmp.unlink()
        sys.exit(f"{src}: counts do not add up: rows {rows}, kept {kept}, dropped {len(dropped)}, errors {len(errors)}")
    tmp.replace(dst)
    report = {"input": src.as_posix(), "input_sha256": in_sha, "output_sha256": sha256(dst), "set_sha256": fp.set_sha256,
              "run_f2_py_sha256": code_sha, "rows": rows, "kept": kept, "dropped_by_f2": len(dropped), "errors": errors,
              "seconds": round(time.time() - t0, 1), "dropped": dropped}
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, nargs="+", required=True, help="deduped Parquet folders or files")
    ap.add_argument("--out", type=Path, required=True, help="the final folder")
    ap.add_argument("--workers", type=int, default=1, help="parts checked at once, through f2_pool.py (default 1)")
    args = ap.parse_args()
    # imported by name, not from its path: spawned workers unpickle f2_pool._setup, so they must be able to import
    # f2_pool (they get this sys.path; python -I leaves the script's folder out of it)
    sys.path.insert(0, str(HERE))
    import f2_pool as pool
    try:
        summary, details = pool.run(args.inputs, args.out, args.workers, Path(__file__),
                                    log=lambda m: print(m, file=sys.stderr, flush=True))
    except pool.Stop as e:
        sys.exit(f"f2_part: {e}")
    print(json.dumps({**{k: v for k, v in summary.items() if k != "per_file"}, "pool": details}))
    sys.exit(1 if summary["errors"] else 0)


if __name__ == "__main__":
    main()
