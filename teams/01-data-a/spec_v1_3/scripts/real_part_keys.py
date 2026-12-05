"""Cleaner v1.2 against v1.3 on real parts: what the key rule (DA-E3-005) changes, and whether a key is left in the cleaned text.
IDs and counts only, never text. v1.3 writes <SECRET> where v1.2 wrote EXAMPLE_SECRET (TSAI, #1342): a difference is "placeholder only"
when v1.2's output with that one string mapped equals v1.3's, "key rule" when v1.3 has more <SECRET> than that, and "other" otherwise.
v1.3 also masks every e-mail address as <EMAIL> (DA-F1-007, TSAI): the script runs v1.3 once more without that card, and a document where the
two differ is "email" (and "other" if it also differs from v1.2 in any other way). "address_left_v1_3" lists kept documents where the e-mail card
would still change the cleaned text (should be none).

python -I teams/01-data-a/spec_v1_3/scripts/real_part_keys.py --out result.json <split>/<pack>/<part>.parquet ...

"writer key patterns" are the five key patterns of the shard writer's secret check (AWS, PEM header, GitHub, sk-, Slack); the writer's
e-mail pattern is not used. v1.3 also masks github_pat_ and AIza keys, which those five do not name.
"""
import argparse, importlib.util, json, re
from multiprocessing import Pool
from pathlib import Path
import pyarrow.parquet as pq

A = Path(__file__).resolve().parents[2]
WRITER_KEYS = re.compile("|".join([r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----", r"gh[pousr]_[A-Za-z0-9]{30,}",
                                   r"\bsk-[A-Za-z0-9_-]{20,}", r"xox[baprs]-[A-Za-z0-9-]{10,}"]), re.IGNORECASE)

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def init():
    global old, new, no_email
    old = load("clean_v12", A / "spec_v1_1/clean.py"); new = load("clean_v13", A / "spec_v1_3/clean.py")
    no_email = load("clean_v13_no_email", A / "spec_v1_3/clean.py"); no_email._SHARED = (no_email._shared_e3_005,)

def work(args):
    pack, rows = args
    out = []
    for r in rows:
        d = dict(r, pack_id=pack, url="")
        a, b, b0 = old.clean(d), new.clean(d), no_email.clean(d)
        ta = a[1] if a[0] != "drop" else None
        tb = b[1] if b[0] != "drop" else None
        am = (a[0], ta.replace("EXAMPLE_" + "SECRET", "<SECRET>")) if ta is not None else a
        def base(x):  # v1.2 against x, where x has no e-mail masking
            tx = x[1] if x[0] != "drop" else None
            return "same" if a == x else "placeholder" if am == x else "key" if (tx is not None and ta is not None and tx.count("<SECRET>") > am[1].count("<SECRET>")) else "other"
        kind = "same" if a == b else ("email" if base(b0) != "other" else "other") if b != b0 else base(b)
        left = tb is not None and new._shared_f1_007()(dict(d, text=tb))[0] == "fix"
        out.append((r["doc_id"], a[0], b[0], kind, bool(ta and WRITER_KEYS.search(ta)), bool(tb and WRITER_KEYS.search(tb)), left))
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("parts", nargs="+", type=Path); a = ap.parse_args()
    results = {}
    with Pool(a.workers, initializer=init) as pool:
        for path in a.parts:
            pack = path.parent.name
            rows = pq.read_table(path, columns=["doc_id", "text", "lang_label"]).to_pylist()
            res = [x for chunk in pool.imap(work, [(pack, rows[i:i + 512]) for i in range(0, len(rows), 512)]) for x in chunk]
            differ = [x for x in res if x[3] != "same"]
            results[f"{path.parent.parent.name}-{pack}-{path.stem}"] = {
                "rows_read": len(res), "kept_v1_2": sum(x[1] != "drop" for x in res), "kept_v1_3": sum(x[2] != "drop" for x in res),
                "documents_that_differ": len(differ), "differ_placeholder_only": [x[0] for x in differ if x[3] == "placeholder"],
                "differ_key_rule": [x[0] for x in differ if x[3] == "key"], "differ_email": [x[0] for x in differ if x[3] == "email"],
                "address_left_v1_3": [x[0] for x in res if x[6]], "differ_other": [x[0] for x in differ if x[3] == "other"],
                "kept_with_a_writer_key_pattern_v1_2": [x[0] for x in res if x[4]],
                "kept_with_a_writer_key_pattern_v1_3": [x[0] for x in res if x[5]],
            }
            print(path.name, pack, {k: (v if not isinstance(v, list) else len(v)) for k, v in results[f"{path.parent.parent.name}-{pack}-{path.stem}"].items()}, flush=True)
    a.out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")

if __name__ == "__main__":
    main()
