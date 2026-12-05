r"""Per-part MinHash signature file, written in the same pass as cleaning (TSAI production readiness R2).

The clean job (pipeline/clean_job.py, "minhash" setting) gives every document it keeps to a PartSigner, in the order it
writes them, and writes the part's signature file after the cleaned part, before the part's report. The global job
(global_dedup.py) then reads only these files: no cleaned text is read again, and no shard is rewritten.

What a document gets is exactly what minhash_overlap.py's step 1 computes from the same cleaned text, so the global job
finds the same candidates and applies the same rules:
  - its H1 key (h1_sha256.h1_key) and the key's sha256: exact copies (rule H1);
  - the key's word 5-grams as 64-bit hashes (jaccard_matrix.shingles) and their MinHash signature (`hashes` values);
  - for a code pack, the code-token 5-grams (overlap_rules.code_shingles), their count of nonblank lines and signature;
  - a 16-byte digest of the multiset of numbers in the key (overlap_rules.NUMBERS), for EVERY document: a math pair needs
    identical numbers, and the rule applies whenever one side is a math document, so a prose document's numbers count too.
Two more things are stored so the global job never needs the text: the word 5-gram hashes themselves (the exact Jaccard
that decides every H2 pair) and the number digests. The word and code-token hashes are spooled to disk as each document is
signed, so a clean worker's memory does not grow with the part.

FILES (one set per cleaned part; <stem> = the part's path under the signature root, without .parquet)
  <stem>.sig.npy    uint64, hashes x documents: word signatures (hash-major, as minhash_overlap.py's work files)
  <stem>.csig.npy   uint64, hashes x code documents: code-token signatures (empty for other packs)
  <stem>.docs.npz   per document: row (row in the cleaned part), doc_id, pack, words, shingles, sha (32 bytes);
                    code_row, code_lines, code_size for code documents
  <stem>.code.npy   uint64: the code-token hashes of the code documents, one block each (code_size)
  <stem>.wsh.npy    uint64: the word 5-gram hashes of every document, one block each (docs.npz "shingles")
  <stem>.numd.npy   S16 per document: blake2b-128 of the document's sorted (number, count) list (equal digests = equal numbers)
  <stem>.url.npy    uint8 per document: 1 when its url is not empty, else 0 (also 0 when the part has no url column).
                    All dedup.py's rule 2 needs, so the global job can apply it without the cleaned parts (a streamed run)
  <stem>.json       written last: settings, part, split, pack_id, documents, the cleaned part's sha256, the library
                    versions, whether the part has a url column, and the sha256 of every file above. A part whose .json is missing or does not verify is not finished.

USE
    signer = PartSigner(settings, spool_dir)         # settings: {"hashes": 128, "seed": 20261122, "k": 5}
    for row, doc in enumerate(kept_documents):       # row = the document's row in the cleaned part
        signer.add(row, doc["pack_id"], doc["doc_id"], doc["text"])
    signer.write(root, relative, split, pack_id, cleaned_part_sha256)

Or, for parts that are already cleaned: python teams/01-data-a/dedup/part_signature.py --inputs <cleaned root>
--out <signature root> [--workers N]  (signs every part under <inputs>/train and <inputs>/heldout).
"""
import sys
sys.dont_write_bytecode = True

import argparse, hashlib, json, os, time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from h1_sha256 import NORMALIZE_ID, h1_key  # noqa: E402
from jaccard_matrix import shingles  # noqa: E402
from minhash_overlap import hash_params, read_file, save_work, sha256_file, signature  # noqa: E402
from overlap_rules import NUMBERS, code_shingles, domain  # noqa: E402

FORMAT = "part_signature/3"
DEFAULT_SETTINGS = {"hashes": 128, "seed": 20261122, "k": 5}
SUFFIXES = (".sig.npy", ".csig.npy", ".docs.npz", ".code.npy", ".wsh.npy", ".numd.npy", ".url.npy")


def check_settings(settings):
    """The settings with defaults filled in; k must be 5 (the H2 rules are defined on word 5-grams)."""
    if settings is True:
        settings = {}
    if not isinstance(settings, dict) or set(settings) - set(DEFAULT_SETTINGS):
        raise ValueError(f"minhash settings must be a dict with keys from {sorted(DEFAULT_SETTINGS)}")
    s = {**DEFAULT_SETTINGS, **settings}
    for name in ("hashes", "seed", "k"):
        if type(s[name]) is not int or s[name] <= 0:
            raise ValueError(f"minhash {name} must be a positive integer")
    if s["k"] != 5:
        raise ValueError("minhash k must be 5 for the H2 rules")
    return s


def spec(settings):
    """What the files hold, for the clean job's fingerprint and summary."""
    s = check_settings(settings)
    return {"format": FORMAT, **s, "normalize_id": NORMALIZE_ID,
            "key": "h1_key of dedup/h1_sha256.py; word 5-grams by jaccard_matrix.shingles; code by overlap_rules"}


def numbers_digest(key):
    """16 bytes that are equal exactly when two H1 keys hold the same multiset of numbers (overlap_rules.NUMBERS)."""
    items = sorted(Counter(NUMBERS.findall(key)).items())
    return hashlib.blake2b(json.dumps(items, separators=(",", ":")).encode("utf-8"), digest_size=16).digest()


def versions():
    import platform
    import numpy, pyarrow, pygments
    return {"python": platform.python_version(), "numpy": numpy.__version__, "pyarrow": pyarrow.__version__,
            "pygments": pygments.__version__}


def stem_of(root, relative):
    relative = str(relative).replace("\\", "/")
    if relative.endswith(".parquet"):
        relative = relative[: -len(".parquet")]
    if relative.startswith("/") or ".." in relative.split("/"):
        raise ValueError(f"unsafe part path {relative!r}")
    return Path(root) / relative


class PartSigner:
    def __init__(self, settings=None, spool_dir=None):
        import tempfile
        import numpy as np
        self.np = np
        self.settings = check_settings(settings or {})
        self.a, self.b = hash_params(self.settings["hashes"], self.settings["seed"])
        self.rows, self.doc_ids, self.packs, self.words, self.nsh, self.shas, self.sigs = [], [], [], [], [], [], []
        self.code_rows, self.code_lines, self.code_sigs, self.code_sizes, self.numd = [], [], [], [], []
        self.urls = []
        if spool_dir is not None:
            Path(spool_dir).mkdir(parents=True, exist_ok=True)
        # The word and code-token hashes go straight to disk (raw uint64), so memory does not grow with the part.
        self.spools = {name: tempfile.NamedTemporaryFile(prefix=f"sig-{name}-", suffix=".u64", dir=spool_dir, delete=False)
                       for name in ("wsh", "code")}
        self.counts = {"wsh": 0, "code": 0}
        self.started = time.time()

    def _spool(self, name, blob):
        self.spools[name].write(blob)
        self.counts[name] += len(blob) // 8

    def close(self):
        """Remove the spool files (write() does this itself; call it when a part is abandoned)."""
        for f in self.spools.values():
            f.close()
            try:
                os.unlink(f.name)
            except FileNotFoundError:
                pass

    def _spool_to_npy(self, name, path):
        """The spooled raw hashes as a .npy file: the .npy header, then the spool's bytes copied in 32 MiB reads (no
        memory map, so neither the copy nor its pages count against the worker's memory)."""
        import shutil
        np = self.np
        f = self.spools[name]
        f.flush()
        n = self.counts[name]
        with open(path, "wb") as out:
            np.lib.format.write_array_header_1_0(out, {"descr": np.lib.format.dtype_to_descr(np.dtype("<u8")),
                                                         "fortran_order": False, "shape": (n,)})
            with open(f.name, "rb") as src:
                shutil.copyfileobj(src, out, 1 << 25)

    def add(self, row, pack, doc_id, text, url=None):
        """One kept document, in the order of the cleaned part (row = its row there); url: its url column's value."""
        np = self.np
        if self.rows and row <= self.rows[-1]:
            raise ValueError("rows must be added in increasing order")
        key = h1_key(text or "")
        blob, n_words = shingles(key, self.settings["k"])
        s = np.frombuffer(blob, dtype=np.uint64)
        self.rows.append(row); self.doc_ids.append(doc_id); self.packs.append(pack); self.words.append(n_words)
        self.nsh.append(len(s)); self.shas.append(hashlib.sha256(key.encode("utf-8")).digest())
        self.sigs.append(signature(s, self.a, self.b)); self._spool("wsh", blob)
        self.numd.append(numbers_digest(key))
        self.urls.append(1 if url else 0)
        if domain(pack) == "code":
            cblob, lines = code_shingles(text or "", pack)
            self.code_rows.append(len(self.rows) - 1); self.code_lines.append(lines); self.code_sizes.append(len(cblob) // 8)
            self.code_sigs.append(signature(np.frombuffer(cblob, dtype=np.uint64), self.a, self.b))
            self._spool("code", cblob)

    def write(self, root, relative, split, pack_id, cleaned_sha256, url_column=False):
        """Write the part's files under root; the .json last. Returns its record (for the part's report).
        url_column: whether the cleaned part has a url column (rule 2 counts parts without one, as dedup.py does)."""
        np = self.np
        stem = stem_of(root, relative)
        stem.parent.mkdir(parents=True, exist_ok=True)
        n, hashes = len(self.rows), self.settings["hashes"]
        try:
            save_work(stem, hashes, self.rows, self.doc_ids, self.packs, self.words, self.nsh, self.shas,
                      [np.stack(self.sigs).T] if n else [], self.code_rows, self.code_lines, self.code_sizes,
                      [np.stack(self.code_sigs).T] if self.code_sigs else [], [])
            fixed_zip_times(stem.with_suffix(".docs.npz"))
            self._spool_to_npy("code", stem.with_suffix(".code.npy"))   # replaces save_work's empty one
            self._spool_to_npy("wsh", stem.with_suffix(".wsh.npy"))
            np.save(stem.with_suffix(".numd.npy"), np.array(self.numd, dtype="S16"))
            np.save(stem.with_suffix(".url.npy"), np.array(self.urls, dtype=np.uint8))
        finally:
            self.close()
        record = {"format": FORMAT, "settings": self.settings, "normalize_id": NORMALIZE_ID, "versions": versions(),
                  "part": str(relative).replace("\\", "/"), "split": split, "pack_id": pack_id, "documents": n,
                  "code_documents": len(self.code_rows), "cleaned_part_sha256": cleaned_sha256,
                  "url_column": bool(url_column),
                  "files": {sfx: sha256_file(stem.with_suffix(sfx)) for sfx in SUFFIXES},
                  "seconds": round(time.time() - self.started, 3)}
        tmp = stem.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
        os.replace(tmp, stem.with_suffix(".json"))
        return record


def fixed_zip_times(path):
    """Rewrite a NumPy .npz with every entry dated 1980-01-01: the same arrays give the same bytes, so a part's sha256
    does not depend on when it was signed (np.savez dates each entry with the time it was written)."""
    import zipfile
    with zipfile.ZipFile(path) as z:
        entries = [(info.filename, z.read(info)) for info in z.infolist()]
    tmp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        for name, data in entries:
            z.writestr(zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0)), data)
    os.replace(tmp, path)


def verify(root, relative, settings=None):
    """The part's record if every file is there and matches its sha256 (and the settings, when given); else None."""
    stem = stem_of(root, relative)
    try:
        record = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if record.get("format") != FORMAT or (settings is not None and record.get("settings") != check_settings(settings)):
        return None
    for sfx, digest in record.get("files", {}).items():
        p = stem.with_suffix(sfx)
        if not p.is_file() or sha256_file(p) != digest:
            return None
    return record


def sign_cleaned_part(job):
    """Sign one part that is already cleaned (offline back-fill; same files as the clean job writes)."""
    path, relative, split, out, settings = job
    import pyarrow.parquet as pq
    signer, pack = PartSigner(settings, spool_dir=Path(out) / ".spool"), None
    try:
        url_column = "url" in pq.read_schema(path).names
        urls = pq.read_table(path, columns=["url"])["url"].to_pylist() if url_column else None
        for row, p, doc_id, text in read_file(path):
            pack = pack or p
            if p != pack:
                raise ValueError(f"{path} holds more than one pack")
            signer.add(row, p, doc_id, text, urls[row] if urls is not None else None)
        cleaned_sha256 = sha256_file(path)
    except BaseException:
        signer.close()
        raise
    return signer.write(out, relative, split, pack, cleaned_sha256, url_column)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="cleaned root holding train/ and heldout/")
    ap.add_argument("--out", required=True, help="signature root (one file set per part)")
    ap.add_argument("--splits", nargs="+", default=["train", "heldout"])
    ap.add_argument("--settings", default="{}", help='JSON, e.g. {"hashes": 128, "seed": 20261122}')
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args(argv)
    from concurrent.futures import ProcessPoolExecutor
    spool = Path(a.out) / ".spool"  # spool files of a back-fill worker that was killed (only this command writes here)
    for leftover in sorted(spool.glob("sig-*.u64")) if spool.is_dir() else []:
        leftover.unlink()
    settings = check_settings(json.loads(a.settings))
    inputs = Path(a.inputs)
    jobs = []
    for split in a.splits:
        for p in sorted((inputs / split).rglob("*.parquet")):
            rel = f"{split}/{p.relative_to(inputs / split).as_posix()}"
            rec = verify(a.out, rel, settings)
            # reuse a part's signatures only if they were made from this exact cleaned part
            if rec is None or rec.get("cleaned_part_sha256") != sha256_file(p):
                jobs.append((str(p), rel, split, a.out, settings))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers or os.cpu_count() or 1) as pool:
        records = list(pool.map(sign_cleaned_part, jobs, chunksize=1))
    print(json.dumps({"parts_signed": len(records), "documents": sum(r["documents"] for r in records),
                      "seconds": round(time.time() - t0, 1)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
