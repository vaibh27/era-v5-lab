"""T03 R2: encoding speed of the production tokenizer (p1536) on one CPU core, on a 2 MB chunk per lane.

Lanes (TSAI, 3 Dec): code, math, English, science, Indic. Text comes from the tokenizer sample v0
(the 38 Stage 1 packs; SHA256SUMS, heldout/<pack>/part-*.parquet, train/<pack>/part-*.parquet). Every file read is
checked against the sample's SHA256SUMS. Without the sample, --public CACHE builds the same five lanes from public
text fetched at pinned commits and sha256-checked (public_lanes.py: CPython stdlib, GSM8K, Gutenberg, PubMed RCT,
Universal Dependencies treebanks); the report then says so on every table.

    code     code-python
    math     math-finemath
    English  en-fineweb-edu
    science  sci-finepdfs
    Indic    every ind-*-fw2 pack (11 languages + Sanskrit), one document from each in turn

For each lane: documents in file order (heldout part first, then train), whole documents until the next one would pass
2,000,000 UTF-8 bytes, then the last document is cut at a character boundary so the chunk is exactly 2,000,000 bytes
(or 1-3 bytes less, never more). The chunk's sha256 is printed so anyone can rebuild the same text.

Timed: Tokenizer.encode(doc, add_special_tokens=False) for every document of the chunk, one after another, in one
process with RAYON_NUM_THREADS=1 (set before tokenizers loads), so one core. Loading and UTF-8 encoding happen
before the clock starts. One warm-up pass, then --runs passes; the median is reported (min and max too).
MB/s = input UTF-8 bytes / 1e6 / seconds. tokens/s = tokens / seconds.

    python teams/03-tokenizer/speed_r2/bench_lanes.py --sample <sample v0 dir>   (or --public /tmp/r2_public) \
        --tokenizer teams/03-tokenizer/release/tokenizer.json --out teams/03-tokenizer/speed_r2/results_r2
"""
import os

os.environ["RAYON_NUM_THREADS"] = "1"          # one core: must be set before tokenizers is imported
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

P1536 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
CHUNK_BYTES = 2_000_000
LANES = {"code": ["code-python"], "math": ["math-finemath"], "English": ["en-fineweb-edu"],
         "science": ["sci-finepdfs"], "Indic": None}          # None: every ind-*-fw2 pack, round robin
PUBLIC_NAMES = {"code": "CPython 3.12.8 Lib/*.py", "math": "GSM8K train", "English": "NLTK Gutenberg",
                "science": "PubMed 20k RCT abstracts", "Indic": "UD treebanks hi ta te or ml mr gu bn"}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cut_chunk(docs, limit=CHUNK_BYTES):
    """Whole documents in order until the next would pass `limit` bytes; the last one is cut at a char boundary."""
    out, used = [], 0
    for d in docs:
        if not d:
            continue
        b = d.encode("utf-8")
        if used + len(b) <= limit:
            out.append(d)
            used += len(b)
            if used == limit:
                break
            continue
        rest = b[: limit - used].decode("utf-8", errors="ignore")
        if rest:
            out.append(rest)
            used += len(rest.encode("utf-8"))
        break
    return out, used


def chunk_sha(docs):
    h = hashlib.sha256()
    for d in docs:
        h.update(d.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def measure(tok, docs, runs=5, warmup=1):
    nbytes = sum(len(d.encode("utf-8")) for d in docs)
    ntok = 0
    for _ in range(warmup):
        ntok = sum(len(tok.encode(d, add_special_tokens=False).ids) for d in docs)
    secs = []
    for _ in range(runs):
        t0 = time.perf_counter()
        n = 0
        for d in docs:
            n += len(tok.encode(d, add_special_tokens=False).ids)
        secs.append(time.perf_counter() - t0)
        ntok = n
    med = statistics.median(secs)
    return {"docs": len(docs), "bytes": nbytes, "tokens": ntok, "bytes_per_token": round(nbytes / ntok, 3),
            "seconds_median": round(med, 4), "seconds_min": round(min(secs), 4), "seconds_max": round(max(secs), 4),
            "MB_per_s": round(nbytes / 1e6 / med, 3), "tokens_per_s": round(ntok / med)}


def lane_docs(sample, sums, packs):
    import pyarrow.parquet as pq

    def files(pack):
        return [n for part in ("heldout", "train") for n in sorted(sums) if n.startswith(f"{part}/{pack}/")
                and n.endswith(".parquet")]

    def docs_of(pack):
        for rel in files(pack):
            p = sample / rel
            if sha256_file(p) != sums[rel]:
                sys.exit(f"{rel}: sha256 does not match the sample's SHA256SUMS")
            for batch in pq.ParquetFile(p).iter_batches(batch_size=256, columns=["text"]):
                for t in batch.column("text").to_pylist():
                    if t:
                        yield t

    if len(packs) == 1:
        return docs_of(packs[0])

    def round_robin():
        its = [docs_of(p) for p in packs]
        while its:
            for it in list(its):
                try:
                    yield next(it)
                except StopIteration:
                    its.remove(it)
    return round_robin()


def hardware():
    """CPU class only (no model name in public results, TSAI 4 Dec): arch, OS, Python."""
    kind = "Apple silicon CPU" if sys.platform == "darwin" and platform.machine() == "arm64" else "server CPU"
    return {"cpu": f"{kind} (one core)", "arch": platform.machine(), "os": platform.system(),
            "python": platform.python_version()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--sample", type=Path, help="tokenizer sample v0 dir (SHA256SUMS, heldout/, train/)")
    src.add_argument("--public", type=Path, metavar="CACHE",
                     help="build the lanes from pinned public text instead (public_lanes.py); files are cached here")
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True, help="writes <out>.json and <out>.md")
    a = ap.parse_args()
    import tokenizers
    from tokenizers import Tokenizer

    got = sha256_file(a.tokenizer)
    if got != P1536:
        sys.exit(f"{a.tokenizer}: sha256 {got} is not the production p1536 {P1536}")
    tok = Tokenizer.from_file(str(a.tokenizer))
    if a.sample:
        sums = {}
        for line in (a.sample / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            if line.strip():
                d, n = line.split(maxsplit=1)
                sums[n.lstrip("*").strip()] = d
        all_packs = sorted({n.split("/")[1] for n in sums if n.count("/") >= 2})
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import public_lanes
    rows = {}
    for lane, packs in LANES.items():
        if a.public:
            packs = [PUBLIC_NAMES[lane]]
            docs, used = cut_chunk(public_lanes.lane_docs(lane, a.public))
        else:
            if packs is None:
                packs = [p for p in all_packs if p.startswith("ind-") and p.endswith("-fw2")]
            missing = [p for p in packs if p not in all_packs]
            if missing or not packs:
                sys.exit(f"lane {lane}: packs {missing or packs} not in the sample")
            docs, used = cut_chunk(lane_docs(a.sample, sums, packs))
        if used < CHUNK_BYTES - 3:
            sys.exit(f"lane {lane}: only {used} bytes of text available")
        r = measure(tok, docs, runs=a.runs)
        r.update(packs=packs, chunk_sha256=chunk_sha(docs))
        rows[lane] = r
        print(f"{lane:8s} {r['MB_per_s']:7.3f} MB/s  {r['tokens_per_s']:>9,} tokens/s  "
              f"({r['docs']} docs, {r['bytes']:,} bytes, {r['tokens']:,} tokens, median of {a.runs})", flush=True)
    source = "tokenizer sample v0" if a.sample else "public text at pinned commits (public_lanes.py), NOT sample v0"
    report = {"task": "T03 R2", "text_source": source, "tokenizer_sha256": P1536, "chunk_bytes": CHUNK_BYTES, "cores": 1,
              "timing": "Tokenizer.encode per document, add_special_tokens=False, RAYON_NUM_THREADS=1, 1 warm-up, "
                        f"median of {a.runs}", "tokenizers": tokenizers.__version__, "hardware": hardware(), "lanes": rows}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    hw = report["hardware"]
    md = ["# T03 R2: p1536 encoding speed, one core, 2 MB per lane", "",
          f"Tokenizer sha256 `{P1536}` (release/tokenizer.json). tokenizers {tokenizers.__version__}, Python {hw['python']}, "
          f"{hw['cpu']} ({hw['arch']}, {hw['os']}). {report['timing']}.", "",
          f"Text: {source}.", "",
          "| lane | packs | docs | bytes | tokens | bytes/token | MB/s | tokens/s |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for lane, r in rows.items():
        pk = "ind-*-fw2 (" + str(len(r["packs"])) + ")" if lane == "Indic" and a.sample else ", ".join(r["packs"])
        md.append(f"| {lane} | {pk} | {r['docs']} | {r['bytes']:,} | {r['tokens']:,} | {r['bytes_per_token']} | "
                  f"{r['MB_per_s']} | {r['tokens_per_s']:,} |")
    md += ["", "Chunk sha256 per lane (documents joined with a NUL byte) is in the JSON, so the same text can be rebuilt."]
    a.out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {a.out.with_suffix('.json')} and {a.out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
