"""Counts and doc_ids only. For each part of sample v0: clean(), then how many of the kept documents each credential format of the shard writer's
key backstop (KEY_FORMS) matches, and how many the whole backstop (KEY_PATTERN) would leave out.
Usage: python -I backstop_forms_audit.py <clean.py> <shard_writer.py of this branch> <out.json> <workers> <part.parquet>..."""
import importlib.util, json, re, sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
import pyarrow.parquet as pq

CL, WR, OUT, W, *PARTS = sys.argv[1:]
NAMES = ["aws", "pem_header", "github", "sk", "slack", "google", "github_fine_grained", "stripe_live", "slack_webhook", "jwt"]  # the order of KEY_FORMS


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def init():
    global clean, FORMS, ANY
    clean = load("clean", CL)
    sys.path.insert(0, str(Path(WR).parent))
    writer = load("shard_writer_branch", WR)
    assert len(writer.KEY_FORMS) == len(NAMES)
    FORMS = [re.compile(f, re.I) for f in writer.KEY_FORMS]
    ANY = writer.KEY_PATTERN


def task(path):
    pack = Path(path).parent.name
    c, ids = Counter(), {}
    for b in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=["doc_id", "text", "lang_label"]):
        for doc in b.to_pylist():
            c["rows"] += 1
            r = clean.clean(dict(doc, pack_id=pack))
            if r[0] == "drop":
                continue
            c["kept"] += 1
            if not ANY.search(r[1]):
                continue
            c["backstop_drops"] += 1
            ids.setdefault("backstop_drops", []).append(doc["doc_id"])
            for name, rx in zip(NAMES, FORMS):
                if rx.search(r[1]):
                    c[name] += 1
                    ids.setdefault(name, []).append(doc["doc_id"])
    return pack, dict(c), ids


if __name__ == "__main__":
    counts, ids = {}, {}
    with Pool(int(W), initializer=init) as p:
        for pack, c, i in p.imap_unordered(task, PARTS):
            counts.setdefault(pack, Counter()).update(c)
            for k, v in i.items():
                ids.setdefault(pack, {}).setdefault(k, []).extend(v)
    total = Counter()
    for v in counts.values():
        total.update(v)
    out = {"total": dict(total), "by_pack": {k: dict(sorted(v.items())) for k, v in sorted(counts.items())},
           "doc_ids": {k: {n: sorted(x) for n, x in sorted(v.items())} for k, v in sorted(ids.items())}}
    Path(OUT).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(dict(total))
