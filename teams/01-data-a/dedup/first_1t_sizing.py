r"""Global dedup sizing for the first 1T tokens: unique documents per lane, and what one global job would need.

Dedup sees each unique document once, however many times training reads it, so the count that sets its size is the unique
supply the run reads: each lane's one-read cap in the G1 first-1T supply-gap analysis (#1433). Tokens become documents
with tokens per document from the supply list. The sizes per document come from r2_scale_plan.md (measured on sample v0).

    python3 -B teams/01-data-a/dedup/first_1t_sizing.py
        [--lanes teams/01-data-a/mix/first_1t_supply_gap/lanes.csv]
        [--sources teams/01-data-a/mix/first_1t_supply_gap/sources.csv]
        [--supply teams/01-data-a/supply/dataset_list.csv] [--workers 16]

A second table gives what the sharded job (global_dedup_sharded.py, R2b) needs per lane: signature files, scratch disk,
the largest job's memory, the dedup step's memory, and hours with one worker and with --workers workers.

Tokens per document of a lane: the token-weighted mean over the lane's inventory packs (sources.csv inventory_b) that have
a tokens_per_doc in the supply list; a lane with none (real code: restricted packs; code-adjacent: TSAI's 1.4B has no
pack breakdown; the synthetic lanes) uses the supply list's packs of the matching part. Estimates are raw p1536, before
cleaning.
"""
import sys
sys.dont_write_bytecode = True

import argparse, csv, hashlib  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

TEAM = Path(__file__).resolve().parents[1]
LANES = TEAM / "mix/first_1t_supply_gap/lanes.csv"
SOURCES = TEAM / "mix/first_1t_supply_gap/sources.csv"
SUPPLY = TEAM / "supply/dataset_list.csv"

# measured in r2_scale_plan.md (sections 1 and 2)
SIG_KB = (5.9, 7.2)        # signature files, KB per document
RSS_KB = 1.26              # peak memory per document at 21x6 (full sample)
READ_MB_S = 43             # reading the signature files, cold
ONE_WORKER = (20e6, 40e6)  # documents: now, and after the Linux full-sample check
# R2b (global_dedup_sharded.py) at 21x6 (TSAI, 5 Dec), per document, from the same measurements (r2_scale_plan.md
# sections 2 and 3) and the Linux full-sample run without the duplicated part (85 parts, 1,409,779 documents, #1487)
US_PER_DOC = 19            # load, H1, LSH and dedup, per document
US_PER_CANDIDATE = 12      # exact Jaccard and rules, per candidate pair
C21 = 9.4                  # 32x4 -> 21x6 divides candidates by 9.4 to 14 (two measurements): the smaller, for headroom
CANDIDATES = (0.035, round(2.2 / C21, 2))   # candidate pairs per document at 21x6: all 38 packs (49,566, #1487);
                                            # the code-heavy subset (2.2 at 32x4, not measured at 21x6)
BAND_PAIRS = round(2.9 / C21, 2)            # band pairs per document before dedup at 21x6, upper end: the code-heavy
                                            # subset's 2.9 at 32x4 (all 38 packs measure 0.06 at 21x6, 0.68 at 32x4)
IN_PAIRS = 0.0017          # share of documents in a qualifying pair: 2,420 of 1,409,779 (#1487). #1339's 3.4% counted a
                           # byte copy of one part (train/ind-gu-fw2/part-00000_part1, 22,773 documents) twice
DEDUP_KB = 3.0             # the last step's memory per document in a pair, the pairs included: 3,018 B measured at 1.1
                           # pairs per document (jobs/logs/2026-12-05-r2b-21x6-sizing/measure_dedup_memory.py)
H1_BYTES, KEY_BYTES = 44, 16   # step 1: (sha, row, lane) per document; step 2: (band key, row) per document of one band
DOCS_PER_BUCKET = 20e6     # global_dedup_sharded.py's default: buckets = documents / 20 M
# a lane without inventory packs that have a tokens-per-document size takes the supply list's packs of this part
FALLBACK_PART = {"real code": "code", "synthetic code": "code", "code-adjacent": "code-adjacent",
                 "synthetic text": "English real", "real web text": "English real", "math": "math",
                 "science": "science", "Indic": "Indic"}


def _num(s):
    try:
        return float(str(s).replace(",", ""))
    except ValueError:
        return None


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def tokens_per_doc(sources, supply):
    """{(lane, language): (tokens per document, basis)} and {part: (tokens per document, basis)}."""
    tpd = {r["pack_id"]: _num(r["tokens_per_doc"]) for r in supply if _num(r["tokens_per_doc"])}
    tok, docs, packs = defaultdict(float), defaultdict(float), defaultdict(list)
    for r in sources:
        b = _num(r.get("inventory_b", ""))
        if not b or r["pack_id"] not in tpd:
            continue
        key = (r["lane"], r["language"] if r["lane"] == "Indic" else "")
        tok[key] += b
        docs[key] += b / tpd[r["pack_id"]]
        packs[key].append(r["pack_id"])
    by_lane = {k: (tok[k] / docs[k], "inventory packs: " + ", ".join(sorted(packs[k]))) for k in tok}
    ptok, pdocs = defaultdict(float), defaultdict(float)
    for r in supply:
        t, d = _num(r["tokens_p1536"] or ""), tpd.get(r["pack_id"])
        if t and d:
            ptok[r["part"]] += t
            pdocs[r["part"]] += t / d
    by_part = {p: (ptok[p] / pdocs[p], f"supply list part '{p}'") for p in ptok}
    return by_lane, by_part


def sizing(lanes, sources, supply):
    by_lane, by_part = tokens_per_doc(sources, supply)
    rows = []
    for r in lanes:
        lane, lang = r["lane"], r["language"]
        if lane == "Indic" and not lang:
            continue  # the Indic total row: its languages are rows of their own
        unique_b, demand_b = _num(r["one_read_cap_b"]) or 0.0, _num(r["demand_b"]) or 0.0
        t, basis = by_lane.get((lane, lang)) or by_part[FALLBACK_PART[lane]]
        rows.append({"lane": lane, "language": lang, "unique_tokens_b": unique_b, "demand_b": demand_b,
                     "tokens_per_doc": t, "basis": basis, "docs": unique_b * 1e9 / t,
                     "docs_if_all_unique": demand_b * 1e9 / t})
    return rows


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def report(rows, inputs):
    out = [f"input {p}  sha256 {sha(p)}" for p in inputs] + [""]
    out.append(f"{'lane':16s} {'lang':4s} {'unique B':>9s} {'tok/doc':>8s} {'docs M':>8s} {'fits 1 worker':>14s}  basis")
    total = all_unique = 0.0
    for r in rows:
        d = r["docs"]
        total += d
        all_unique += r["docs_if_all_unique"]
        fits = "yes" if d <= ONE_WORKER[0] else "after Linux" if d <= ONE_WORKER[1] else "no"
        out.append(f"{r['lane']:16s} {r['language']:4s} {r['unique_tokens_b']:9.2f} {r['tokens_per_doc']:8.0f} "
                   f"{d / 1e6:8.1f} {fits:>14s}  {r['basis']}")
    unique_b = sum(r["unique_tokens_b"] for r in rows)
    out += ["", f"unique tokens {unique_b:.1f} B -> documents {total / 1e6:.0f} M "
                f"(if all {sum(r['demand_b'] for r in rows):.0f} B of demand were unique: {all_unique / 1e6:.0f} M)"]
    for label, n in (("one global job, one-read supply", total), ("one global job, all demand unique", all_unique)):
        lo, hi = (n * kb * 1e3 / 1e12 for kb in SIG_KB)
        out.append(f"{label}: signature files {lo:.1f} to {hi:.1f} TB; memory {n * RSS_KB * 1e3 / 1e9:.0f} GB "
                   f"(21x6); reading {n * SIG_KB[0] * 1e3 / (READ_MB_S * 1e6) / 3600:.0f} to "
                   f"{n * SIG_KB[1] * 1e3 / (READ_MB_S * 1e6) / 3600:.0f} h at {READ_MB_S} MB/s; "
                   f"one worker holds {ONE_WORKER[0] / 1e6:.0f} M ({ONE_WORKER[1] / 1e6:.0f} M after the Linux check)")
    return "\n".join(out)


def r2b(rows, workers=16):
    """Per lane (each Indic language its own), what R2b needs for the first 1T: signature files, scratch disk, the largest
    job's memory, its share of the dedup step's memory, and the time with one worker and with `workers` workers."""
    total = sum(r["docs"] for r in rows)
    buckets = max(1, -(-total // DOCS_PER_BUCKET))
    out = [f"R2b (global_dedup_sharded.py): {total / 1e6:.0f} M documents, {buckets:.0f} buckets "
           f"(one per {DOCS_PER_BUCKET / 1e6:.0f} M documents); time = reading every signature file once at "
           f"{READ_MB_S} MB/s a worker + {US_PER_DOC} us a document + {US_PER_CANDIDATE} us a candidate pair",
           f"{'lane':16s} {'lang':4s} {'docs M':>7s} {'signatures GB':>15s} {'scratch GB':>10s} {'job RAM GB':>10s} "
           f"{'dedup RAM GB':>12s} {'hours, 1 worker':>16s} {f'hours, {workers} workers':>17s}"]
    sums = defaultdict(float)
    for r in rows:
        n = r["docs"]
        if n <= 0:
            continue
        sig = [n * kb * 1e3 for kb in SIG_KB]
        scratch = n * (KEY_BYTES + BAND_PAIRS * 16)
        job = max(n / buckets * KEY_BYTES * 3, n / buckets * BAND_PAIRS * 16 * 2) + 0.3e9
        ded = n * IN_PAIRS * DEDUP_KB * 1e3
        hours = [(s / (READ_MB_S * 1e6) + n * (US_PER_DOC + c * US_PER_CANDIDATE) / 1e6) / 3600
                 for s, c in zip(sig, CANDIDATES)]
        for k, v in (("docs", n), ("sig0", sig[0]), ("sig1", sig[1]), ("scratch", scratch), ("ded", ded),
                     ("h0", hours[0]), ("h1", hours[1])):
            sums[k] += v
        sums["job"] = max(sums["job"], job)
        out.append(f"{r['lane']:16s} {r['language']:4s} {n / 1e6:7.1f} {sig[0] / 1e9:7.0f} to {sig[1] / 1e9:5.0f} "
                   f"{scratch / 1e9:10.1f} {job / 1e9:10.1f} {ded / 1e9:12.1f} {hours[0]:7.1f} to {hours[1]:6.1f} "
                   f"{hours[0] / workers:8.2f} to {hours[1] / workers:6.2f}")
    h1 = total * H1_BYTES
    out.append(f"{'all lanes':21s} {sums['docs'] / 1e6:7.1f} {sums['sig0'] / 1e9:7.0f} to {sums['sig1'] / 1e9:5.0f} "
               f"{(sums['scratch'] + h1) / 1e9:10.1f} {max(sums['job'], total / buckets * H1_BYTES * 2 + 0.3e9) / 1e9:10.1f} "
               f"{sums['ded'] / 1e9:12.1f} {sums['h0']:7.1f} to {sums['h1']:6.1f} "
               f"{sums['h0'] / workers:8.2f} to {sums['h1'] / workers:6.2f}")
    out += ["scratch: one band's keys and every band's candidate pairs per lane; all lanes adds step 1's (sha, row, lane) "
            f"of every document ({h1 / 1e9:.1f} GB). job RAM: the largest step 1 to 3 job at these buckets (more buckets, "
            "less). dedup RAM: step 4 runs once over the documents in pairs of every lane (H1 joins lanes), "
            f"{IN_PAIRS:.2%} of documents at {DEDUP_KB:.0f} KB each. Time with workers assumes the store's read rate grows "
            "with them. 21x6. Estimates from the rates measured on sample v0 (the Linux full-sample run, #1487), not "
            "measured at scale, before cleaning; a larger corpus usually holds more copies."]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lanes", default=str(LANES))
    ap.add_argument("--sources", default=str(SOURCES))
    ap.add_argument("--supply", default=str(SUPPLY))
    ap.add_argument("--workers", type=int, default=16, help="workers for R2b's time column")
    a = ap.parse_args(argv)
    rows = sizing(read_csv(a.lanes), read_csv(a.sources), read_csv(a.supply))
    print(report(rows, [a.lanes, a.sources, a.supply]))
    print()
    print(r2b(rows, a.workers))
    return 0


if __name__ == "__main__":
    sys.exit(main())
