"""Does the fast code tokeniser (dedup/fast_code_tokens.py) keep the same code duplicates as Pygments, and how fast is it?

Run from the root of a checkout that has teams/01-data-a/dedup/fast_code_tokens.py (the t01-signer-speed branch), on
Linux or WSL:

    python code_tokens_eval.py --docs <cleaned sample>/train [--packs code-python code-js-ts ...] [--max-docs 20000]

For each code pack (every train/<code-*> folder by default) it reads the cleaned documents and:
  1. tokenises each document both ways (overlap_rules.code_shingles with Pygments; code_shingles_fast), timing each;
  2. signs every eligible document (at least 20 nonblank lines after comment removal, at least one 5-gram) both ways
     (minhash_overlap.signature, 128 hashes, the production seed) and takes LSH 32 x 4 candidate pairs from either;
  3. scores every candidate pair with the exact code Jaccard both ways, and applies the code H2 rule (>= 0.85, both
     documents eligible) both ways.
It prints, per pack: ms per document both ways; documents whose eligibility differs; qualifying pairs with Pygments,
with the fast tokeniser, in both, only in one; documents in qualifying pairs both ways and how many differ. Pairs are
within a pack (the production rule also compares across the code lane's packs). Counts and hashes only: no text.
Writes <out>/results.json.
"""
import argparse, json, sys, time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

REPO = Path.cwd()
DEDUP = REPO / "teams/01-data-a/dedup"
BANDS, ROWS, THRESHOLD, MIN_LINES, MAX_BUCKET = 32, 4, 0.85, 20, 2000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", type=Path, required=True, help="a cleaned sample's train/ (<pack>/part-*.parquet)")
    ap.add_argument("--packs", nargs="*", help="code packs to check (default: every code-* folder under --docs)")
    ap.add_argument("--max-docs", type=int, default=0, help="at most this many documents per pack (0: all)")
    ap.add_argument("--out", type=Path, default=Path("out/code_tokens_eval"))
    a = ap.parse_args()
    if not (DEDUP / "fast_code_tokens.py").exists():
        sys.exit("run this from the root of a checkout that has teams/01-data-a/dedup/fast_code_tokens.py")
    sys.path.insert(0, str(DEDUP))
    import numpy as np
    import pyarrow.parquet as pq
    from fast_code_tokens import code_shingles_fast
    from minhash_overlap import hash_params, signature
    from overlap_rules import CODE_LEXERS, code_shingles
    a_, b_ = hash_params(128, 20261122)

    def jaccard(s, t):
        if not len(s) and not len(t):
            return 0.0
        inter = len(np.intersect1d(s, t, assume_unique=True))
        return inter / (len(s) + len(t) - inter)
    packs = a.packs or sorted(p.name for p in a.docs.iterdir() if p.is_dir() and p.name in CODE_LEXERS)
    report = {"threshold": THRESHOLD, "min_lines": MIN_LINES, "lsh": f"{BANDS}x{ROWS}", "packs": {}}
    print(f"{'pack':22} {'docs':>7} {'pyg ms':>7} {'fast ms':>8} {'speed-up':>8} {'elig. diff':>10} "
          f"{'pairs pyg':>9} {'pairs fast':>10} {'both':>6} {'only pyg':>8} {'only fast':>9} {'docs diff':>9}", flush=True)
    for pack in packs:
        texts = []
        for part in sorted((a.docs / pack).glob("*.parquet")):
            texts += [t for t in pq.read_table(part, columns=["text"]).column("text").to_pylist() if t]
            if a.max_docs and len(texts) >= a.max_docs:
                break
        if a.max_docs:
            texts = texts[:a.max_docs]
        res = {}
        print(f"  {pack}: {len(texts)} documents read", flush=True)
        for name, fn in (("pyg", code_shingles), ("fast", code_shingles_fast)):
            t0 = time.perf_counter()
            out = [fn(t, pack) for t in texts]
            secs = time.perf_counter() - t0
            print(f"  {pack}: {name} tokens in {secs:.0f} s", flush=True)
            # each document's distinct 5-grams as a sorted uint64 array: 8 bytes a 5-gram (a Python set took about 70)
            sets = [np.unique(np.frombuffer(blob, dtype=np.uint64)) for blob, _ in out]
            elig = [lines >= MIN_LINES and bool(blob) for blob, lines in out]
            lines_of = [lines for _, lines in out]
            sigs = {i: signature(np.frombuffer(out[i][0], dtype=np.uint64), a_, b_) for i in range(len(texts)) if elig[i]}
            res[name] = {"secs": secs, "sets": sets, "elig": elig, "sigs": sigs, "lines": lines_of}
        cand, skipped = set(), 0
        for name in res:
            sigs = res[name]["sigs"]
            for band in range(BANDS):
                buckets = defaultdict(list)
                for i, s in sigs.items():
                    buckets[s[band * ROWS:(band + 1) * ROWS].tobytes()].append(i)
                for members in buckets.values():
                    if len(members) > MAX_BUCKET:
                        skipped += 1
                        continue
                    cand.update(combinations(sorted(members), 2))
        def qualifies(name, i, j):
            r = res[name]
            if not (r["elig"][i] and r["elig"][j]):
                return False
            return jaccard(r["sets"][i], r["sets"][j]) >= THRESHOLD
        q = {name: {p for p in cand if qualifies(name, *p)} for name in res}
        # what a lower threshold for the fast tokeniser would keep, against Pygments at 0.85
        sweep = {}
        for t in (0.80, 0.82, 0.83, 0.84, 0.85):
            qt = {p for p in cand if res["fast"]["elig"][p[0]] and res["fast"]["elig"][p[1]]
                  and jaccard(res["fast"]["sets"][p[0]], res["fast"]["sets"][p[1]]) >= t}
            sweep[str(t)] = {"pairs": len(qt), "both": len(qt & q["pyg"]), "only_pyg": len(q["pyg"] - qt), "only_fast": len(qt - q["pyg"])}
        def jac(name, i, j):
            return round(jaccard(res[name]["sets"][i], res[name]["sets"][j]), 3)
        diff_docs = [i for i in range(len(texts)) if res["pyg"]["elig"][i] != res["fast"]["elig"][i]]
        line_gap = [res["fast"]["lines"][i] - res["pyg"]["lines"][i] for i in diff_docs]
        disagree = sorted((q["pyg"] ^ q["fast"]))
        detail = [{"pyg_jaccard": jac("pyg", i, j), "fast_jaccard": jac("fast", i, j),
                   "eligible_pyg": res["pyg"]["elig"][i] and res["pyg"]["elig"][j],
                   "eligible_fast": res["fast"]["elig"][i] and res["fast"]["elig"][j]} for i, j in disagree[:50]]
        docs_in = {name: {i for p in q[name] for i in p} for name in res}
        row = {"docs": len(texts), "ms_per_doc": {n: round(1000 * res[n]["secs"] / max(len(texts), 1), 3) for n in res},
               "eligibility_differs": sum(x != y for x, y in zip(res["pyg"]["elig"], res["fast"]["elig"])),
               "candidates": len(cand), "buckets_over_cap": skipped,
               "pairs": {"pygments": len(q["pyg"]), "fast": len(q["fast"]), "both": len(q["pyg"] & q["fast"]),
                         "only_pygments": len(q["pyg"] - q["fast"]), "only_fast": len(q["fast"] - q["pyg"])},
               "docs_in_pairs": {"pygments": len(docs_in["pyg"]), "fast": len(docs_in["fast"]),
                                 "differ": len(docs_in["pyg"] ^ docs_in["fast"])},
               "eligibility_diff_lines_fast_minus_pyg": line_gap[:200],
               "eligibility_diff_near_20": sum(1 for i in diff_docs if min(res["pyg"]["lines"][i], res["fast"]["lines"][i]) >= 15),
               "disagreeing_pairs": detail, "fast_threshold_sweep": sweep}
        report["packs"][pack] = row
        sp = row["ms_per_doc"]["pyg"] / row["ms_per_doc"]["fast"] if row["ms_per_doc"]["fast"] else 0
        pr = row["pairs"]
        print(f"{pack:22} {len(texts):>7} {row['ms_per_doc']['pyg']:>7} {row['ms_per_doc']['fast']:>8} {sp:>7.1f}x "
              f"{row['eligibility_differs']:>10} {pr['pygments']:>9} {pr['fast']:>10} {pr['both']:>6} {pr['only_pygments']:>8} "
              f"{pr['only_fast']:>9} {row['docs_in_pairs']['differ']:>9}", flush=True)
    print("\nDisagreeing pairs (Jaccard with Pygments / fast; numbers only) and eligibility differences:")
    for pack, row in report["packs"].items():
        if row["disagreeing_pairs"] or row["eligibility_differs"]:
            gaps = row["eligibility_diff_lines_fast_minus_pyg"]
            print(f"  {pack}: {row['eligibility_differs']} documents differ on eligibility "
                  f"({row['eligibility_diff_near_20']} with both counts >= 15 lines; line count fast - pyg: "
                  f"min {min(gaps) if gaps else 0}, max {max(gaps) if gaps else 0})")
            for d in row["disagreeing_pairs"][:10]:
                print(f"    pair: pyg {d['pyg_jaccard']} / fast {d['fast_jaccard']}, eligible pyg {d['eligible_pyg']} / fast {d['eligible_fast']}")
    print("\nFast tokeniser at a lower threshold, against Pygments at 0.85 (pairs / only Pygments / only fast), all packs:")
    for t in ("0.8", "0.82", "0.83", "0.84", "0.85"):
        tot = [sum(r["fast_threshold_sweep"][t][k] for r in report["packs"].values()) for k in ("pairs", "only_pyg", "only_fast")]
        print(f"  {t}: {tot[0]} / {tot[1]} / {tot[2]}")
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(report, indent=1))
    print(f"\nwritten: {out / 'results.json'}")


if __name__ == "__main__":
    main()
