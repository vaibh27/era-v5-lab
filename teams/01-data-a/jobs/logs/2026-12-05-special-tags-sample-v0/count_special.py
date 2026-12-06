"""Documents whose text holds a special added token of the release tokenizer as literal text (Team 3's #1470 finding).

The shard writer encodes with special-token splitting on, so such text becomes the special id, and verify_shards
refuses a special id inside a document. For every Parquet file under <packs dir>/<pack>/<folder>/ (the week-1 sample v0
packs: Part_1, Part_2, Heldout) it counts the documents whose text contains any special added token, per token, and for
each such document records its doc_id, the tags, and the special ids the tokenizer gives its text. IDs and counts only:
no text is written. One JSON per file in <out dir>, so a stopped run resumes.

    python3 count_special.py <packs dir> teams/03-tokenizer/release/tokenizer.json <out dir> [seconds]
"""
import json, re, sys, time
from pathlib import Path
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tokenizers import Tokenizer


def main(packs_dir, tok_path, out_dir, budget=1e9):
    packs_dir, out_dir = Path(packs_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(tok_path)
    special = {t.content: i for i, t in tok.get_added_tokens_decoder().items() if t.special}
    pattern = "|".join(re.escape(c) for c in sorted(special, key=len, reverse=True))
    t0 = time.time()
    for f in sorted(packs_dir.glob("*/*/*.parquet")):
        key = "__".join(f.relative_to(packs_dir).parts)
        res = out_dir / (key + ".json")
        if res.exists():
            continue
        if time.time() - t0 > budget:
            print("time budget reached: run again to go on")
            return 1
        pf = pq.ParquetFile(f)
        n, per_tag, affected = 0, {}, []
        for g in range(pf.num_row_groups):
            t = pf.read_row_group(g, columns=["doc_id", "text"])
            n += t.num_rows
            idx = pc.indices_nonzero(pc.fill_null(pc.match_substring_regex(t["text"], pattern), False)).to_pylist()
            if not idx:
                continue
            sub = t.take(idx)
            for d, text in zip(sub["doc_id"].to_pylist(), sub["text"].to_pylist()):
                tags = sorted(c for c in special if c in text)
                for c in tags:
                    per_tag[c] = per_tag.get(c, 0) + 1
                ids = sorted({i for i in tok.encode(text, add_special_tokens=False).ids if i in special.values()})
                affected.append({"doc_id": d, "tags": tags, "special_ids_in_encoding": ids})
        res.write_text(json.dumps({"file": key, "docs": n, "docs_with_special": len(affected), "per_tag": per_tag,
                                   "affected": affected}))
        print(key, n, len(affected), per_tag, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4], *(float(x) for x in sys.argv[4:5])))
