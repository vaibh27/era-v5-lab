"""The fingerprint set on disk, and the lookup that decontam_check.py uses.

    fingerprints/v1/
        MANIFEST.json          version, normalize ID, set_sha256, one entry per benchmark
        SHA256SUMS             sha256 of every file, path relative to the set folder
        <benchmark>/MANIFEST.json, n13-000.tsv, n20-000.tsv ..., canaries.txt

Shard line: <item_ref> TAB <hash> <hash> ...   (hashes sorted and unique for each item)
A shard holds the hashes of one run length (n13 = 13 words, n20 = 20 code tokens).
set_sha256 is the sha256 of SHA256SUMS. Each benchmark folder can be rebuilt alone.
"""

import hashlib
import json
import re
from pathlib import Path

import normalize as norms
from lab_canary import LAB_CANARY, LAB_CANARY_ID, read_canary_file

VERSION = "v32"           # the newest set shipped: v32 = v31 + IndicGenBench XorQA-IN, XQuAD-IN and
# CrossSum-IN. v31 = v3 + IndicQA, and v3 itself is frozen at
# db85c9a0. v3 is never edited again (see fingerprints/V3_FROZEN.md); additions go into a new version
# with its own set_sha256, and consumers pin the sha they expect.
# DEFAULT_VERSION is what the checkers use when --fingerprints is not given. It stays at v2 on purpose:
# a run that has to stay comparable with earlier results (the corpus-v1 F2 step, every shard check whose
# reports quote a set_sha256) must not switch sets because a newer one was added. Pass --fingerprints to
# opt in to v3 (TSAI review, #909 point 3).
DEFAULT_VERSION = "v2"
# The set_sha256 of each shipped set. A set folder is only that version when its set_sha256 equals this pin.
# A pin never changes: an edit to a set gives a new version with its own pin (fingerprints/V3_FROZEN.md).
PINS = {
    "v1": "11e290a44d1467875fdf8bebc55eab21f0a6367f411aab98a4a027a546fd372e",
    "v2": "2826a3b883210c653979103c09ce1c79e40fc4f7034b54027f2836482370d22a",
    "v3": "db85c9a070ced3efe6ef9d798ca32be3133671de516083c2adef0d6106b89150",
    "v31": "454e129ced40957cb5d33cf12279e708c8d64e47d84d333d820b80667de10166",
    "v32": "6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c",
}
# The set for the F2 step of production training (fingerprints/V32_FROZEN.md). Pass it with
# --fingerprints and --expect-set-sha256. DEFAULT_VERSION above does not change, for the reason given there.
PRODUCTION_VERSION = "v32"
# The normalizer of each shipped set. build_fingerprints.py uses it when --normalize is not given.
SET_NORMALIZE = {"v1": "g9-v1", "v2": "g9-v2", "v3": "g9-v2", "v31": "g9-v2", "v32": "g9-v2"}
DEFAULT_NORM = norms.get(norms.DEFAULT_ID)
# The benchmark MANIFEST.json files of v1 were written before they named their normalizer.
UNSTATED_NORMALIZE_ID = "g9-v1"
HASH_BYTES = 8  # blake2b, 64 bits, written as 16 hex characters
MAX_SHARD_BYTES = 4_000_000  # the repo limit is 5 MB for each file

# Build-time filters. A gram that a filter matches carries no benchmark content, so it is not
# written. Measured on the 38 sample packs (19,000 documents):
#   numeric_only  "1 2 3 ... 13" in solutions and patches
#   single_chars  "a b c d ... m" (alphabets in tests)
GRAM_FILTERS = {
    "numeric_only": lambda g: all(w.isdigit() for w in g),
    "single_chars": lambda g: all(len(w) == 1 for w in g),
}
DEFAULT_GRAM_FILTERS = ("numeric_only", "single_chars")

# Boilerplate: text that is in benchmark items but also in millions of other documents
# (licence headers in SWE-bench patches, lorem ipsum). A gram is not written when at least
# half of its words are inside a boilerplate run of BOILERPLATE_N words.
# The *.txt files in BOILERPLATE_DIR apply to every benchmark. A benchmark can add its own files
# ('boilerplate' in benchmarks.toml, paths relative to BOILERPLATE_DIR, for example
# "scoped/heldout_g5_v1.txt"). Those apply only to that benchmark, so other benchmarks do not change.
BOILERPLATE_DIR = Path(__file__).resolve().parent / "boilerplate"
BOILERPLATE_N = 8


def gram_hash(gram_words):
    return hashlib.blake2b(" ".join(gram_words).encode("utf-8"), digest_size=HASH_BYTES).hexdigest()


class Boilerplate:
    def __init__(self, folder=BOILERPLATE_DIR, norm=DEFAULT_NORM, extra=()):
        self.files = {}
        self.grams = set()
        self.normalize_id = norm.id
        paths = sorted(Path(folder).glob("*.txt")) if folder else []
        paths += [Path(folder or BOILERPLATE_DIR) / rel for rel in extra]
        for f in paths:
            data = f.read_bytes()  # a missing extra file stops the build
            self.files[f.relative_to(Path(folder or BOILERPLATE_DIR)).as_posix()] = hashlib.sha256(data).hexdigest()
            ws = norm.normalize(data.decode("utf-8"))
            self.grams.update(tuple(ws[i:i + BOILERPLATE_N]) for i in range(len(ws) - BOILERPLATE_N + 1))

    def covered(self, ws):
        """For each word: is it inside a boilerplate run?"""
        cov = [False] * len(ws)
        if self.grams:
            for i in range(len(ws) - BOILERPLATE_N + 1):
                if tuple(ws[i:i + BOILERPLATE_N]) in self.grams:
                    cov[i:i + BOILERPLATE_N] = [True] * BOILERPLATE_N
        return cov


# Short texts: a prose text of SHORT_MIN to n-1 words has no n-gram. It is stored as one hash of
# the whole text (at its own length), but only when no other item of the benchmark has the same
# text: shared short texts are templates ("which of the following statements is correct").
# Measured on the 38 sample packs: 37,539 short texts, the only matches were such templates.
SHORT_MIN = 8


def item_hashes(texts, n, gram_filters=DEFAULT_GRAM_FILTERS, boilerplate=None, short_min=None,
                norm=DEFAULT_NORM):
    """Hashes of the texts of one item (an item can have several text forms): {run length: set}.

    Every n-gram, and with short_min, the whole text when it has short_min to n-1 words.
    """
    drop = [GRAM_FILTERS[f] for f in gram_filters]
    out = {}
    for t in texts:
        ws = norm.normalize(t)
        if short_min and short_min <= len(ws) < n:
            if not any(f(ws) for f in drop):
                out.setdefault(len(ws), set()).add(gram_hash(ws))
            continue
        cov = boilerplate.covered(ws) if boilerplate else None
        for i in range(len(ws) - n + 1):
            g = ws[i:i + n]
            if any(f(g) for f in drop) or (cov and 2 * sum(cov[i:i + n]) >= n):
                continue
            out.setdefault(n, set()).add(gram_hash(g))
    return out


def write_benchmark(set_dir, bid, items, n, meta=None, gram_filters=DEFAULT_GRAM_FILTERS, canaries=None,
                    boilerplate=None, short_min=SHORT_MIN, norm=DEFAULT_NORM):
    """Write one benchmark folder.

    items: iterable of (item_ref, {"prose": [texts], "code": [texts]}).
    n: run length for each kind, for example {"prose": 13, "code": 20}.
    canaries: a set that the items iterator fills while it runs (benchmark canary strings,
    for example the GPQA and HLE GUIDs). They are written to canaries.txt after the items.
    short_min: store whole short prose texts (see SHORT_MIN). None: no short texts.
    norm: the normalizer (normalize.get). The boilerplate must use the same one.
    """
    if boilerplate and boilerplate.normalize_id != norm.id:
        raise ValueError(f"boilerplate uses normalize {boilerplate.normalize_id}, the build uses {norm.id}")
    out = Path(set_dir) / bid
    out.mkdir(parents=True, exist_ok=True)
    for old in list(out.glob("*.tsv")) + list(out.glob("canaries.txt")):
        old.unlink()

    # Pass 1: hashes of every item. Short-text hashes of more than one item are templates.
    all_items, short_owners = [], {}
    for ref, texts in items:
        by_len = {}
        for kind, ts in texts.items():
            if ts:
                sm = short_min if kind == "prose" else None
                for length, hs in item_hashes(ts, n[kind], gram_filters, boilerplate, sm, norm).items():
                    by_len.setdefault(length, set()).update(hs)
        for length, hs in by_len.items():
            if length < n["prose"]:
                for h in hs:
                    short_owners[h] = short_owners.get(h, 0) + 1
        all_items.append((ref, by_len))
    templates = {h for h, c in short_owners.items() if c > 1}

    # Pass 2: write the shards.
    shards = {}                          # run length -> list of file names
    lines = {}                           # run length -> (lines, size) not yet written
    n_items = n_empty = n_grams = n_short = 0

    def flush(length):
        buf, _ = lines.pop(length, ([], 0))
        if buf:
            names = shards.setdefault(length, [])
            fname = f"n{length}-{len(names):03d}.tsv"
            (out / fname).write_text("".join(buf), encoding="utf-8", newline="\n")
            names.append(fname)

    for ref, by_len in all_items:
        n_items += 1
        for length in [k for k in by_len if k < n["prose"]]:
            by_len[length] -= templates
        if not any(by_len.values()):
            n_empty += 1
            continue
        for length, hs in sorted(by_len.items()):
            if not hs:
                continue
            n_grams += len(hs)
            if length < n["prose"]:
                n_short += len(hs)
            line = ref + "\t" + " ".join(sorted(hs)) + "\n"
            buf, size = lines.get(length, ([], 0))
            if size + len(line) > MAX_SHARD_BYTES:
                flush(length)
                buf, size = [], 0
            buf.append(line)
            lines[length] = (buf, size + len(line))
    for length in list(lines):
        flush(length)
    if canaries:
        (out / "canaries.txt").write_text("".join(c + "\n" for c in sorted(canaries)), encoding="utf-8", newline="\n")
    manifest = {**(meta or {}), "id": bid, "normalize_id": norm.id, "n": n, "gram_filters": list(gram_filters),
                "boilerplate": boilerplate.files if boilerplate else {},
                "short_min": short_min, "short_texts": n_short, "short_templates_dropped": len(templates),
                "items": n_items, "items_without_ngram": n_empty, "item_grams": n_grams,
                "canaries": len(canaries or ()),
                "shards": {str(k): v for k, v in sorted(shards.items())}}
    if norm.id == UNSTATED_NORMALIZE_ID:
        # v1 files do not name their normalizer. Leave the key out, so a v1 rebuild gives the v1 bytes.
        del manifest["normalize_id"]
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def _files(bm):
    return [f for names in bm["shards"].values() for f in names] + (["canaries.txt"] if bm.get("canaries") else [])


# The top MANIFEST.json is not in SHA256SUMS (it holds set_sha256). Its parts are checked another way:
# the summary of each benchmark against the benchmark's own MANIFEST.json, and not_covered against
# not_covered.json, which is in SHA256SUMS.
SUMMARY_KEYS = ("name", "tags", "n", "items", "items_without_ngram", "item_grams", "short_texts", "canaries")
NOT_COVERED_FILE = "not_covered.json"


def _summary(bm):
    return {k: bm[k] for k in SUMMARY_KEYS if k in bm}


def write_index(set_dir, not_covered=None, norm=DEFAULT_NORM, version=VERSION):
    """Write the top MANIFEST.json, not_covered.json and SHA256SUMS. Returns set_sha256.

    Every benchmark folder must be built with norm: a set with two normalizers finds nothing
    in the benchmarks of the other one.
    """
    d = Path(set_dir)
    benches, sums = {}, []
    for m in sorted(d.glob("*/MANIFEST.json")):
        bm = json.loads(m.read_text(encoding="utf-8"))
        built = bm.get("normalize_id", UNSTATED_NORMALIZE_ID)
        if built != norm.id:
            raise ValueError(f"{m.parent.name}: built with normalize {built}, the set uses {norm.id}")
        benches[bm["id"]] = _summary(bm)
        for fname in [m.name] + _files(bm):
            rel = f"{m.parent.name}/{fname}"
            sums.append(f"{hashlib.sha256((d / rel).read_bytes()).hexdigest()}  {rel}\n")
    nc = d / NOT_COVERED_FILE
    nc.write_text(json.dumps(not_covered or {}, indent=2) + "\n", encoding="utf-8", newline="\n")
    sums.append(f"{hashlib.sha256(nc.read_bytes()).hexdigest()}  {NOT_COVERED_FILE}\n")
    sums_text = "".join(sums)
    (d / "SHA256SUMS").write_text(sums_text, encoding="utf-8", newline="\n")
    set_id = hashlib.sha256(sums_text.encode("utf-8")).hexdigest()
    manifest = {
        "version": version,
        "set_sha256": set_id,
        "normalize_id": norm.id,
        "normalize": norm.description,
        "hash": f"blake2b, digest_size={HASH_BYTES}, hex, of the n words joined by one space (UTF-8)",
        "line_format": "<item_ref>\\t<hash> <hash> ...",
        "benchmarks": benches,
        "not_covered": not_covered or {},
    }
    (d / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return set_id


def pin_arg(text):
    """argparse type for --expect-set-sha256: a full sha256 in hex. Capital letters are accepted."""
    import argparse

    sha = text.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise argparse.ArgumentTypeError(f"{text!r} is not a full sha256 (64 hex characters)")
    return sha


def check_pin(set_dir, manifest, expect_sha256):
    """Refuse a set whose SHA256SUMS or MANIFEST.json does not give the pinned set_sha256."""
    got = hashlib.sha256((Path(set_dir) / "SHA256SUMS").read_bytes()).hexdigest()
    if got != expect_sha256 or manifest["set_sha256"] != expect_sha256:
        raise ValueError(f"{set_dir}: set_sha256 is {got} (MANIFEST.json: {manifest['set_sha256']}), "
                         f"not the pinned {expect_sha256}")


def verify_set(set_dir, expect_sha256=None):
    """Check a whole set on disk without loading its hashes. Returns a summary dict. Raises ValueError.

    The checks: SHA256SUMS gives set_sha256 (and the pin, when given), every file has its sha256 in
    SHA256SUMS, each benchmark lists the same files as SHA256SUMS, the top MANIFEST.json agrees with each
    benchmark MANIFEST.json and with not_covered.json, and every benchmark uses the normalizer of the set.
    """
    d = Path(set_dir)
    manifest = json.loads((d / "MANIFEST.json").read_text(encoding="utf-8"))
    norm_id = norms.get(manifest["normalize_id"]).id
    sums = (d / "SHA256SUMS").read_text(encoding="utf-8")
    if hashlib.sha256(sums.encode("utf-8")).hexdigest() != manifest["set_sha256"]:
        raise ValueError("SHA256SUMS does not match set_sha256 in MANIFEST.json")
    if expect_sha256:
        check_pin(d, manifest, expect_sha256)
    n_bytes = 0
    for line in sums.splitlines():
        want, rel = line.split("  ", 1)
        data = (d / rel).read_bytes()
        n_bytes += len(data)
        if hashlib.sha256(data).hexdigest() != want:
            raise ValueError(f"{rel}: sha256 does not match SHA256SUMS")
    rels = [line.split("  ", 1)[1] for line in sums.splitlines()]
    folders = {rel.split("/")[0] for rel in rels if "/" in rel}
    if folders != set(manifest["benchmarks"]):
        raise ValueError("the benchmarks in MANIFEST.json do not match SHA256SUMS")
    totals = dict.fromkeys(("items", "item_grams", "short_texts", "canaries"), 0)
    for bid, summary in manifest["benchmarks"].items():
        bm = json.loads((d / bid / "MANIFEST.json").read_text(encoding="utf-8"))
        if summary != _summary(bm):
            raise ValueError(f"{bid}: MANIFEST.json does not match {bid}/MANIFEST.json")
        built = bm.get("normalize_id", UNSTATED_NORMALIZE_ID)
        if built != norm_id:
            raise ValueError(f"{bid}: built with normalize {built}, the set uses {norm_id}")
        listed = sorted(rel.split("/", 1)[1] for rel in rels if rel.split("/")[0] == bid)
        if listed != sorted(["MANIFEST.json"] + _files(bm)):
            raise ValueError(f"{bid}: the files in {bid}/MANIFEST.json do not match SHA256SUMS")
        for k in totals:
            totals[k] += bm.get(k, 0)
    if NOT_COVERED_FILE not in rels:
        raise ValueError(f"{NOT_COVERED_FILE} is not in SHA256SUMS")
    nc = json.loads((d / NOT_COVERED_FILE).read_text(encoding="utf-8"))
    if nc != manifest.get("not_covered", {}):
        raise ValueError(f"not_covered in MANIFEST.json does not match {NOT_COVERED_FILE}")
    return {"version": manifest["version"], "set_sha256": manifest["set_sha256"],
            "normalize_id": manifest["normalize_id"], "benchmarks": len(manifest["benchmarks"]), **totals,
            "files": len(rels), "bytes": n_bytes}


class Fingerprints:
    """Load a set (all benchmarks, or only some) and check texts against it.

    benchmarks: list of benchmark IDs. tags: list of tags; a benchmark with any of them is loaded.
    With neither, all benchmarks are loaded. Only the full set counts as the formal check.
    exclude: benchmark IDs to leave out. Use it to check a protected set against the others,
    for example the G5 held-out file without heldout_g5_v1, which would match itself.
    Documents are normalized with the normalizer that the set names in MANIFEST.json.
    expect_sha256: the pinned set_sha256. A set with another set_sha256 is refused. With verify=False only
    SHA256SUMS and MANIFEST.json are compared with the pin, not the other files.
    """

    def __init__(self, set_dir, benchmarks=None, verify=True, tags=None, exclude=None, expect_sha256=None):
        d = Path(set_dir)
        self.manifest = json.loads((d / "MANIFEST.json").read_text(encoding="utf-8"))
        self.norm = norms.get(self.manifest["normalize_id"])
        if verify:
            verify_set(d, expect_sha256)
        elif expect_sha256:
            check_pin(d, self.manifest, expect_sha256)
        self.set_sha256 = self.manifest["set_sha256"]
        all_b = self.manifest["benchmarks"]
        chosen = list(benchmarks or all_b)
        unknown = (set(chosen) | set(exclude or ())) - set(all_b)
        if unknown:
            raise ValueError(f"not in this set: {sorted(unknown)}")
        if tags:
            chosen = [b for b in chosen if set(tags) & set(all_b[b].get("tags", []))]
            if not chosen:
                raise ValueError(f"no benchmark has the tags {tags}")
        chosen = [b for b in chosen if b not in set(exclude or ())]
        if not chosen:
            raise ValueError("no benchmark is left after exclude")
        self.benchmarks = chosen
        self.refs, self.size = [], []   # per item: ref and number of grams (all run lengths)
        index = {}                      # ref -> item index
        self.owner = {}                 # run length -> {hash (int) -> item index, or tuple of indexes}
        self.canaries = {LAB_CANARY: LAB_CANARY_ID}  # canary string -> benchmark ID (or the lab canary)
        for bid in chosen:
            bm = json.loads((d / bid / "MANIFEST.json").read_text(encoding="utf-8"))
            if bm.get("canaries"):
                for c in read_canary_file(d / bid / "canaries.txt"):  # stripped, no blank lines
                    self.canaries.setdefault(c, bid)
            for length, names in bm["shards"].items():
                table = self.owner.setdefault(int(length), {})
                for fname in names:
                    with open(d / bid / fname, encoding="utf-8") as f:
                        for line in f:
                            ref, hs = line.rstrip("\n").split("\t")
                            hs = hs.split(" ")
                            idx = index.get(ref)
                            if idx is None:
                                idx = index[ref] = len(self.refs)
                                self.refs.append(ref)
                                self.size.append(0)
                            self.size[idx] += len(hs)
                            for h in hs:
                                k = int(h, 16)
                                old = table.get(k)
                                if old is None:
                                    table[k] = idx
                                elif isinstance(old, tuple):
                                    table[k] = old + (idx,)
                                else:
                                    table[k] = (old, idx)

    def check(self, text, min_hits=1):
        """Return (flagged, hits). hits: list of dicts, best item first."""
        ws = self.norm.words_with_offsets(text)
        # The same key as int(gram_hash(words), 16), without a list, a str join and a hex round trip per gram:
        # the UTF-8 words are joined once, and each gram is a slice of that buffer (its words joined by one space).
        enc = [w.encode("utf-8") for w, _ in ws]
        starts, pos = [], 0
        for e in enc:
            starts.append(pos)
            pos += len(e) + 1
        buf = memoryview(b" ".join(enc))
        blake2b, from_bytes = hashlib.blake2b, int.from_bytes
        matched, first = {}, {}   # matched: item -> unique grams found
        for n, table in self.owner.items():
            seen = set()
            get = table.get
            for i in range(len(ws) - n + 1):
                j = i + n - 1
                k = from_bytes(blake2b(buf[starts[i]:starts[j] + len(enc[j])], digest_size=HASH_BYTES).digest(),
                               "big")
                o = get(k)
                if o is None or k in seen:
                    continue
                seen.add(k)
                off = ws[i][1]
                for idx in (o if isinstance(o, tuple) else (o,)):
                    matched[idx] = matched.get(idx, 0) + 1
                    first[idx] = min(first.get(idx, off), off)
        hits = [{"item": self.refs[idx], "grams": c, "item_grams": self.size[idx],
                 "coverage": round(c / self.size[idx], 3), "offset": first[idx]}
                for idx, c in matched.items()]
        hits.sort(key=lambda h: (-h["coverage"], -h["grams"], h["item"]))
        # A benchmark canary string is an exact marker: one occurrence flags the document.
        canary_hits = [{"item": f"{bid}:canary", "canary": c, "offset": text.find(c)}
                       for c, bid in self.canaries.items() if c in text]
        flagged = bool(canary_hits) or any(h["grams"] >= min_hits for h in hits)
        return flagged, canary_hits + hits
