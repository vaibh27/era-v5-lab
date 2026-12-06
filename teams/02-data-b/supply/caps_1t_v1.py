"""TSAI closure list for 02 Data B, item 2 (Fri 4 Dec 19:20 IST): "Per-source caps for the first 1T tokens, added to
the source list for every lane (tokens or bytes per source)."

Reads the merged source list (`source_list_v1.csv`), TSAI's lane shares of the first 1T (`lane_shares_1t_v1.csv`),
Data B's per-language Indic split (`../mix/indic_share_v2.csv`) and Team 1's token counts (`../../01-data-a/supply/
dataset_list.csv`, `new_sources_preliminary.csv`). Writes `source_list_v1_caps_1t.csv`: one row per row of the source
list, in the same order, keyed by `pack_id`, with the `lane` and `lane_cap_b` that make-queue copies into every queue
entry (Team 1's R2b, #1456, reads them). Prints the tables of `caps_1t_v1.md`, with Team 1's #1433 `lanes.csv` next to
them. Nothing is downloaded.

1. Lane. TSAI's eight lanes (review on #1406, 4 Dec). An Indic source belongs to its language (`indic-<lang>`), which
   gets its `indic_share_v2.csv` share of the 8%. A row whose text a model wrote is in a synthetic lane (SYNTHETIC);
   every other row keeps the lane of the source list, with "english" called "web".
2. Demand. Inside a lane, a queued source gets the lane's tokens times its share of the lane's supply. So every source
   in a lane is read the same number of times.
3. Cap = min(demand, 3 x supply). TSAI to G6 on 28 Nov: "3 repeats" means the data is read 3 times in total. The
   tokens the cap cuts off are the source's shortfall. They are reported here, not moved to another source; that is
   TSAI's call. Two exceptions, both TSAI's: a lane with cap rule "zero, open" (synthetic text) gets cap 0; a
   TSAI-only restricted source (worker tsai-only) shows its pack code only: TSAI sets its cap, and its counts and caps
   are blank (TSAI on #1433, 4 Dec). Its supply still counts in its lane, so a public row keeps its share; the rest of
   the lane is left for TSAI.
4. Unique tokens to shard = min(cap, supply). Stored GB to read = those tokens / the row's tokens per stored GB.
5. Rows that #1223 proposes or holds are not queued (cap 0): TSAI has not approved their download.
6. lane_cap_b = the lane's share of the first 1T in billions (0 for a "zero, open" lane, and for a language with no
   share). It is the same on every row of a lane, as R2b requires. It is not cut by the shortfall: the caps are.

Supply (p1536 tokens) per row, first rule that applies:
  (a) Team 1's `dataset_list.csv`, column `tokens_p1536` (the 38 packs);
  (b) Team 1's `new_sources_preliminary.csv` rows with the same hub_id: their tokens per stored GB x this row's GB;
  (c) the card's token count, when the row has no size (another tokenizer);
  (d) the group's tokens per stored GB over the rows of (a) and (b), x this row's GB (an estimate, marked).
"""
import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAMS = HERE.parent.parent
TOTAL_B = 1000.0  # the first 1T tokens, in billions
MAX_READS = 3  # TSAI to G6, 28 Nov: "3 repeats" = read 3 times in total
RATE_FAMILY = {"code-adjacent": "code"}  # rule (d): code-adjacent rows count in the code rate, as before
LANE_OF_SOURCE_LANE = {"english": "web"}  # TSAI's "real web text"
# Rows whose text a model wrote. #1433's sources.csv puts the first five in these lanes; it leaves the last two open.
SYNTHETIC = {
    "en-nemotroncc-synth": "synthetic-text",
    "en-finephrase": "synthetic-text",
    "en-smollm-cosmopedia-v2": "synthetic-text",
    "code-nemotron-code-v2": "synthetic-code",
    "code-ling-coder-sqa": "synthetic-code",
    "code-swallow-code-v2": "synthetic-code",  # code rewritten by a model (its card); lane for TSAI to confirm
    "code-opc-annealing": "synthetic-code",  # 5.5 B of ~6.4 B synthetic; its 0.9 B algorithmic part is real code
}
RESTRICTED = "a TSAI-only restricted source"  # TSAI on #1433, 4 Dec: pack code only, no counts or caps in public files
NOT_QUEUED = ("proposed", "on hold")  # #1223 rows: download not approved
COUNT_FIELDS = ["supply_tokens_b", "tokens_per_gb", "demand_tokens_b", "proportional_cap_b", "cap_tokens_b",
                "reads_in_first_1t", "unique_tokens_to_shard_b", "share_of_source_pct", "stored_gb_to_read",
                "shortfall_tokens_b"]  # blank on a TSAI-only row
OUT_FIELDS = ["lane", "lane_cap_b", "pack_id", "source_lane", "status", "worker", "queued", "lane_share_pct",
              "supply_tokens_b", "supply_basis", "tokens_per_gb", "demand_tokens_b", "proportional_cap_b",
              "cap_tokens_b", "reads_in_first_1t", "unique_tokens_to_shard_b", "share_of_source_pct",
              "stored_gb_to_read", "shortfall_tokens_b", "note"]
G1_LANE = {"code": "real code", "synthetic-code": "synthetic code", "web": "real web text",
           "synthetic-text": "synthetic text", "indic": "Indic"}  # Team 1's lane names in #1433's lanes.csv
INPUTS = {
    "source list": HERE / "source_list_v1.csv",
    "lane shares": HERE / "lane_shares_1t_v1.csv",
    "Indic split": HERE.parent / "mix" / "indic_share_v2.csv",
    "Team 1 dataset list": TEAMS / "01-data-a" / "supply" / "dataset_list.csv",
    "Team 1 new sources": TEAMS / "01-data-a" / "supply" / "new_sources_preliminary.csv",
    "Team 1 #1433 lanes": TEAMS / "01-data-a" / "mix" / "first_1t_supply_gap" / "lanes.csv",
}


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def num(s):
    s = (s or "").replace(",", "").strip()
    return float(s) if s else 0.0


def card_b(s):
    """'2T' -> 2000.0, '133B (...)' -> 133.0; 0.0 if no count."""
    m = re.match(r"\s*([\d.]+)\s*([TB])", s or "")
    return float(m.group(1)) * (1000.0 if m.group(2) == "T" else 1.0) if m else 0.0


def lane_of(row):
    """The row's lane of the first 1T: indic-<lang>, a synthetic lane, or the source list's lane."""
    if row["lane"] == "indic":
        return "indic-" + row["pack_id"].split("-")[1]
    return SYNTHETIC.get(row["pack_id"], LANE_OF_SOURCE_LANE.get(row["lane"], row["lane"]))


def family_of(lane):
    """indic-hi -> indic; web -> web."""
    return lane.split("-")[0] if lane.startswith("indic-") else lane


def rate_family(row):
    return RATE_FAMILY.get(row["lane"], row["lane"])


def queued(row):
    return not row["status"].startswith(NOT_QUEUED)


def supply(rows, t1_list, t1_new):
    """{pack_id: (tokens_b, basis, tokens_per_gb or None)} for the queued rows."""
    t1 = {r["pack_id"]: r for r in t1_list}
    new = {}
    for r in t1_new:
        if num(r["tokens_p1536_B"]) and num(r["stored_size_GB"]):
            new.setdefault(r["hub_id"], []).append(r)
    out, todo = {}, []
    for r in rows:
        if not queued(r):
            continue
        pid, gb = r["pack_id"], num(r["size_gb"])
        t = t1.get(pid)
        if t and num(t["tokens_p1536"]):
            tok = num(t["tokens_p1536"]) / 1e9
            out[pid] = (tok, "(a) Team 1 dataset_list.csv tokens_p1536", tok / gb if gb else None)
        elif r["hub_id"] in new and gb:
            rate = sum(num(x["tokens_p1536_B"]) for x in new[r["hub_id"]]) / sum(
                num(x["stored_size_GB"]) for x in new[r["hub_id"]])
            out[pid] = (rate * gb, f"(b) Team 1 new_sources_preliminary.csv {r['hub_id']}: {rate:.3f} B/GB x {gb:.3f} GB",
                        rate)
        elif not gb and t and card_b(t["tokens_card"]):
            out[pid] = (card_b(t["tokens_card"]), f"(c) card count {t['tokens_card']}, not p1536 (Team 1: "
                                                  f"{t['card_tokenizer']}); size not read", None)
        else:
            todo.append(r)
    sums = {}
    for r in rows:
        if r["pack_id"] in out and out[r["pack_id"]][2] is not None:
            g = rate_family(r)
            tok, gb = sums.get(g, (0.0, 0.0))
            sums[g] = (tok + out[r["pack_id"]][0], gb + num(r["size_gb"]))
    for r in todo:
        g, gb = rate_family(r), num(r["size_gb"])
        if g not in sums or not gb:
            raise SystemExit(f"{r['pack_id']}: no token count, no size and no {g} rate")
        rate = sums[g][0] / sums[g][1]
        out[r["pack_id"]] = (rate * gb, f"(d) estimate: {g} rate {rate:.3f} B/GB over (a)+(b) rows x {gb:.3f} GB", rate)
    return out


def lane_shares(lane_rows, indic_rows):
    """{lane: (share_pct, cap_rule)}; the Indic languages must add up to the indic lane's share."""
    lanes = {r["lane"]: (num(r["share_pct"]), r.get("cap_rule") or "proportional") for r in lane_rows}
    if abs(sum(v[0] for v in lanes.values()) - 100.0) > 1e-6:
        raise SystemExit(f"lane shares add up to {sum(v[0] for v in lanes.values())}, not 100")
    out = {lane: v for lane, v in lanes.items() if lane != "indic"}
    langs = {r["lang"]: num(r["share_of_batch_pct"]) for r in indic_rows}
    if abs(sum(langs.values()) - lanes["indic"][0]) > 1e-6:
        raise SystemExit(f"indic_share_v2.csv adds up to {sum(langs.values())}, the indic lane is {lanes['indic'][0]}")
    for lang, pct in langs.items():
        out["indic-" + lang] = (pct, lanes["indic"][1])
    return out


def f3(x):
    return f"{x:.3f}"


def build(rows, shares, sup):
    lanes = {}
    for r in rows:
        if queued(r):
            lanes.setdefault(lane_of(r), []).append(r["pack_id"])
    missing = sorted(set(shares) - set(lanes))
    unknown = sorted(set(lanes) - set(shares))
    if missing or unknown:
        raise SystemExit(f"lanes with a share but no queued source: {missing}; sources with no share: {unknown}")
    out = []
    for r in rows:
        lane = lane_of(r)
        pct, rule = shares.get(lane, (0.0, "proportional"))  # a #1223 language has no share
        row = {"lane": lane, "lane_cap_b": f3(0 if rule != "proportional" else pct / 100 * TOTAL_B),
               "pack_id": r["pack_id"], "source_lane": r["lane"], "status": r["status"], "worker": r["worker"]}
        if not queued(r):
            out.append(dict(row, queued="no", lane_share_pct="", supply_tokens_b="", supply_basis="", tokens_per_gb="",
                            demand_tokens_b=f3(0), proportional_cap_b=f3(0), cap_tokens_b=f3(0), reads_in_first_1t="",
                            unique_tokens_to_shard_b=f3(0), share_of_source_pct="", stored_gb_to_read=f3(0),
                            shortfall_tokens_b=f3(0), note="not queued: #1223, download not approved by TSAI"))
            continue
        row.update(queued="yes", lane_share_pct=f"{pct:.2f}")
        if r["worker"] == "tsai-only":
            out.append(dict(row, **dict.fromkeys(COUNT_FIELDS, ""), supply_basis=RESTRICTED,
                            note=RESTRICTED + ": TSAI sets the cap"))
            continue
        tok, basis, rate = sup[r["pack_id"]]
        demand = pct / 100 * TOTAL_B * tok / sum(sup[p][0] for p in lanes[lane])
        prop = min(demand, MAX_READS * tok)
        row.update(supply_tokens_b=f3(tok), supply_basis=basis, tokens_per_gb=f3(rate) if rate else "",
                   demand_tokens_b=f3(demand), proportional_cap_b=f3(prop))
        cap = prop if rule == "proportional" else 0.0
        unique = min(cap, tok)
        note = ("lane open: zero cap until TSAI names its supply (TSAI on #1406, 4 Dec)" if rule != "proportional" else
                f"over {MAX_READS} reads: capped, the rest is the shortfall" if cap < demand else "")
        out.append(dict(row, cap_tokens_b=f3(cap), reads_in_first_1t=f3(cap / tok), unique_tokens_to_shard_b=f3(unique),
                        share_of_source_pct=f"{100 * unique / tok:.2f}",
                        stored_gb_to_read=f3(unique / rate) if rate else "", shortfall_tokens_b=f3(demand - cap),
                        note=note))
    return out


def lane_sums(cs, demand, rule="proportional"):
    """Totals of one lane's public rows (a TSAI-only row's counts are blank). What the lane leaves for its TSAI-only
    rows = demand - public caps - shortfall; a "zero, open" lane leaves nothing: all of its demand is short."""
    s = lambda k: sum(num(c[k]) for c in cs)  # noqa: E731
    cap, shortfall = s("cap_tokens_b"), s("shortfall_tokens_b")
    if rule != "proportional":
        shortfall = demand - cap
    return dict(demand=demand, public_demand=s("demand_tokens_b"), supply=s("supply_tokens_b"), cap=cap,
                left=round(demand - cap - shortfall, 2) + 0.0, shortfall=shortfall,  # + 0.0: no "-0.00"
                estimate=sum(num(c["supply_tokens_b"]) for c in cs if c["supply_basis"].startswith("(d)")), n=len(cs))


def summary(caps, shares, lane_rows, g1_lanes):
    """Markdown tables: per lane, per Indic language, next to #1433's lanes.csv, then the input files' sha256."""
    q = [c for c in caps if c["queued"] == "yes"]
    rule = {r["lane"]: r["cap_rule"] for r in lane_rows}
    pct = {lane: sum(v[0] for k, v in shares.items() if family_of(k) == lane) for lane in rule}
    per = {lane: lane_sums([c for c in q if family_of(c["lane"]) == lane], pct[lane] / 100 * TOTAL_B, rule[lane])
           for lane in rule}
    lines = ["| Lane | Share | Cap rule | Demand (B) | Public supply (B) | of it estimates (d) | Reads needed | "
             "Public caps (B) | Left for TSAI-only restricted sources, TSAI sets (B) | Shortfall (B) | "
             "Queued sources |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for lane, t in per.items():
        reads = "see languages" if lane == "indic" else f"{t['public_demand'] / t['supply']:.2f}"
        lines.append(f"| {lane} | {pct[lane]:.2f}% | {rule[lane]} | {t['demand']:,.2f} | {t['supply']:,.2f} | "
                     f"{t['estimate']:,.2f} | {reads} | {t['cap']:,.2f} | {t['left']:,.2f} | "
                     f"{t['shortfall']:,.2f} | {t['n']} |")
    a = {k: sum(t[k] for t in per.values()) for k in ("demand", "supply", "estimate", "cap", "left", "shortfall", "n")}
    lines.append(f"| **all** | 100.00% | | {a['demand']:,.2f} | {a['supply']:,.2f} | {a['estimate']:,.2f} | | "
                 f"**{a['cap']:,.2f}** | {a['left']:,.2f} | **{a['shortfall']:,.2f}** | "
                 f"{a['n']} (+{len(caps) - len(q)} not queued) |")
    lines += ["", "| Indic lane | Share | Demand (B) | Supply (B) | Reads needed | Cap (B) | Shortfall (B) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for g in sorted((g for g in shares if g.startswith("indic-")), key=lambda g: -shares[g][0]):
        t = lane_sums([c for c in q if c["lane"] == g], shares[g][0] / 100 * TOTAL_B)
        lines.append(f"| {g} | {shares[g][0]:.2f}% | {t['demand']:.2f} | {t['supply']:.2f} | "
                     f"{t['public_demand'] / t['supply']:.2f} | {t['cap']:.2f} | {t['shortfall']:.2f} |")
    g1 = {r["lane"]: r for r in g1_lanes if not r["language"]}
    lines += ["", "| Lane | Demand (B) | Cap here (public + left for TSAI) | #1433 3-read upper | Shortfall here | "
              "#1433 3-read gap |", "|---|---:|---:|---:|---:|---:|"]
    for lane, t in per.items():
        r = g1[G1_LANE.get(lane, lane)]
        lines.append(f"| {lane} | {t['demand']:,.2f} | {t['cap'] + t['left']:,.2f} | "
                     f"{num(r['three_read_upper_b']):,.2f} | {t['shortfall']:,.2f} | "
                     f"{num(r['three_read_gap_b']):,.2f} |")
    lines += ["", "| Input | File | sha256 |", "|---|---|---|"]
    for name, path in INPUTS.items():
        lines.append(f"| {name} | `{path.relative_to(TEAMS.parent)}` | `{hashlib.sha256(path.read_bytes()).hexdigest()}` |")
    return "\n".join(lines)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OUT_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "source_list_v1_caps_1t.csv"))
    args = ap.parse_args(argv)
    rows = read_csv(INPUTS["source list"])
    lane_rows = read_csv(INPUTS["lane shares"])
    shares = lane_shares(lane_rows, read_csv(INPUTS["Indic split"]))
    sup = supply(rows, read_csv(INPUTS["Team 1 dataset list"]), read_csv(INPUTS["Team 1 new sources"]))
    caps = build(rows, shares, sup)
    write_csv(args.out, caps)
    print(summary(caps, shares, lane_rows, read_csv(INPUTS["Team 1 #1433 lanes"])))
    return caps


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
