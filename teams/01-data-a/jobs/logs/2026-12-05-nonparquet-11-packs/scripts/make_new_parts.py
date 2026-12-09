"""One raw part, with its part-claim-v1 file, for each of the 11 non-parquet packs, from the first bytes of their source files.

  python3 -I make_new_parts.py <samples dir> <out root>

<samples dir> holds the first 64 KB of one source file per pack (one per subset for code-opc-annealing and
math-swallow-math-v2), each named <pack_id>--<name>, as fetched with HTTP ranges at the source list's pinned revisions.
A test input only, not the converter (KE2 writes that): only complete lines are read. An IndicCorpV2 .txt document is one
non-empty line (TSAI, 5 Dec 2026: blank lines are separators only); a .jsonl or .json.gz record's document is its "text".
Writes <out root>/<part id>/in/part-00000.parquet, with the columns of tokenizer sample v0's raw parts (doc_id, text, url,
lang_label, pack_id, source), and <out root>/<part id>/in/claim.json, the claim clean_job.py --claim reads.
"""
import hashlib
import json
import sys
import zlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SOURCE = {"indiccorp": "ai4bharat/IndicCorpV2", "code-swallow-code-v2": "tokyotech-llm/swallow-code-v2",
          "code-opc-annealing": "OpenCoder-LLM/opc-annealing-corpus", "math-swallow-math-v2": "tokyotech-llm/swallow-math-v2",
          "sci-pes2o": "allenai/peS2o"}
LANG = {"code": "code", "math": "en", "sci": "en"}  # sample v0's lang_label: code for code packs, the language otherwise
SCHEMA = pa.schema([(c, pa.string()) for c in ("doc_id", "text", "url", "lang_label", "pack_id", "source")])


def lines(path):
    data = path.read_bytes()
    if path.name.endswith(".gz"):
        data = zlib.decompressobj(31).decompress(data)
    return data[: data.rfind(b"\n") + 1].decode("utf-8").split("\n")[:-1]


def documents(path):
    if path.name.endswith(".txt"):
        return [line for line in lines(path) if line.strip()]
    return [json.loads(line)["text"] for line in lines(path) if line.strip()]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(samples, out):
    if out.exists():
        sys.exit(f"make_new_parts: {out} exists; use a new folder")
    packs = {}
    for f in sorted(samples.iterdir()):
        packs.setdefault(f.name.split("--")[0], []).append(f)
    for pack, files in packs.items():
        family = pack.split("-")[0]
        lang = pack.split("-")[1] if family == "ind" else LANG[family]
        source = SOURCE["indiccorp" if pack.endswith("-indiccorp") else pack]
        rows = [{"doc_id": hashlib.sha256(f"{pack}\n{f.name}\n{i}".encode()).hexdigest()[:16], "text": text, "url": None,
                 "lang_label": lang, "pack_id": pack, "source": source}
                for f in files for i, text in enumerate(documents(f))]
        part_id = f"train--{pack}--part-00000"
        raw = out / part_id / "in" / "part-00000.parquet"
        raw.parent.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), raw)
        claim = {"schema": "part-claim-v1", "part": f"train/{pack}/part-00000.parquet", "sha256": sha256(raw),
                 "bytes": raw.stat().st_size, "rows": len(rows)}
        (raw.parent / "claim.json").write_text(json.dumps(claim, indent=2) + "\n", encoding="utf-8")
        print(f"{part_id}: {len(rows)} documents from {len(files)} file(s), raw sha256 {claim['sha256'][:12]}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
