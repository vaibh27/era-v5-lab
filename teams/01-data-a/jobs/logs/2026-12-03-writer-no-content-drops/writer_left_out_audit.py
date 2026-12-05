"""Counts only. For each part of sample v0: clean(), then what the OLD writer (base commit) would have left out of what is kept.
Usage: python -I writer_left_out_audit.py <clean.py> <old shard_writer.py> <tokenizer.json> <out.json> <workers> <part.parquet>..."""
import ast, importlib.util, json, re, sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
import pyarrow.parquet as pq
from tokenizers import Tokenizer
CL, WR, TK, OUT, W, *PARTS = sys.argv[1:]
def init():
    global clean, EMAIL, KEY, SPEC, tok
    s = importlib.util.spec_from_file_location("clean", CL); clean = importlib.util.module_from_spec(s); s.loader.exec_module(clean)
    node = next(n for n in ast.parse(Path(WR).read_text()).body if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "SECRET" for t in n.targets))
    sc = {"re": re}; exec(compile(ast.Module([node], []), WR, "exec"), sc); pat = sc["SECRET"].pattern
    alts, cur, depth = [], "", 0
    for ch in pat:
        depth += ch in "(["; depth -= ch in ")]"
        if ch == "|" and depth == 0: alts.append(cur); cur = ""
        else: cur += ch
    alts.append(cur); assert len(alts) == 6
    KEY = re.compile("|".join(alts[:5]), re.I); EMAIL = re.compile(alts[5], re.I)
    tok = Tokenizer.from_file(TK)
    SPEC = re.compile("|".join(re.escape(x) for x in sorted({t.content for t in tok.get_added_tokens_decoder().values() if t.special}, key=len, reverse=True)))
def task(path):
    pack = Path(path).parent.name; c = Counter()
    for b in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=["doc_id", "text", "lang_label"]):
        for doc in b.to_pylist():
            c["rows"] += 1
            r = clean.clean(dict(doc, pack_id=pack))
            if r[0] == "drop": c["cleaner_drop"] += 1; continue
            t = r[1]; c["kept"] += 1
            e, k = bool(EMAIL.search(t)), bool(KEY.search(t))
            if e or k: c["secret"] += 1
            if e and k: c["secret_both"] += 1
            elif e: c["secret_email_only"] += 1
            elif k: c["secret_key_only"] += 1
            if SPEC.search(t): c["special_string"] += 1
            if not t.strip() or len(t) < 24:
                if not tok.encode(t, add_special_tokens=False).ids: c["empty"] += 1
    return pack, dict(c)
if __name__ == "__main__":
    out = {}
    with Pool(int(W), initializer=init) as p:
        for pack, c in p.imap_unordered(task, PARTS): out.setdefault(pack, Counter()).update(c)
    json.dump({k: dict(sorted(v.items())) for k, v in sorted(out.items())}, open(OUT, "w"), indent=1)
    t = Counter()
    for v in out.values(): t.update(v)
    print(dict(t))
