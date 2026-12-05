"""Mark which rows count toward supply (no double counting of overlaps), total supply per part, check the Indic
8% per language, cost the fixes for each gap, and check the 38 rows against TSAI's pack table.

Usage:
  python supply.py dataset_list.csv supply_by_part.md [--new new_sources_preliminary.csv]
      [--indic-split ../../02-data-b/mix/indic_share_v2.csv] [--pack-table ../shards/pack_table.json]
      [--staged ../jobs/2026-11-19-first-training/staged_packs_33.json] [--corpus-v1 corpus_v1_tokens.csv]
      [--fertility ../../03-tokenizer/results/fertility_domains.json] [--b2-out b2_candidates.csv]
The output starts with the sha256 of every input, so a reviewer can check the same files were used.
Rows not counted keep their reason in count_reason, so the team can change the choice in one place (COUNT below).
Supply uses tokens_p1536 where measured, else the card count (other tokenizer, flagged). A gated row we have not
measured (no p1536 figure) is never in any total: its card count is the owner's number, not ours (TSAI, 1 Dec).
"""
import argparse, csv, hashlib, json, math, os, re

# dataset -> (counted?, reason). Rows not listed: counted.
COUNT = {
    "fineweb-edu": (False, "same Common Crawl as dclm, which is counted"),
    "Nemotron-CC v1 (real)": (False, "same Common Crawl as dclm; paper count only"),
}
# Share of documents kept by sample-v0 cleaning (#244) and dedup v1, applied to tokens.
# Replace with per-part token rates once they are measured.
CLEAN_KEEP = (1 - 0.0197) * (1 - 1345 / 1414996)
STAGE1 = 20e12
PARTS = ["code", "synthetic code", "code-adjacent", "math", "English real", "English synthetic", "science", "Indic"]
INDIC_SHARE = 0.08  # fixed by TSAI: 8% of every batch, translated sangraha-s packs included
LANG = {"bn": "Bengali", "gu": "Gujarati", "hi": "Hindi", "kn": "Kannada", "ml": "Malayalam", "mr": "Marathi",
        "or": "Odia", "sa": "Sanskrit", "ta": "Tamil", "te": "Telugu"}
# Lane of each part, as in TSAI's pack table (pack_table.py LANES) and D6's mixes.
LANE = {"code": "code", "synthetic code": "code", "code-adjacent": "code-adjacent", "math": "math",
        "English real": "english", "English synthetic": "english", "science": "science", "Indic": "indic"}
# D6's predicted best proxy mix W1 (#1046, d6_mix_v1.md section 6). A proxy result, not a production mix;
# used here only as one example of shares to check supply against.
W1 = {"english": 0.335, "code": 0.292, "code-adjacent": 0.100, "math": 0.148, "science": 0.045, "indic": 0.080}
# Value of repeated tokens (Muennighoff et al. 2023, "Scaling Data-Constrained Language Models", arXiv 2305.16264):
# U unique tokens read k times are worth U * (1 + R* * (1 - exp(-(k - 1) / R*))) fresh tokens, fitted R* = 15.4.
R_STAR = 15.4
# Translation estimate (order of magnitude, not measured): IndicTrans2 en-indic 1B (~1.1B parameters), about
# 2 x parameters FLOPs per token for source plus target (taken as equal in count), reference GPU dense bf16 989 TFLOPS,
# utilisation 10-30% for batched generation.
MT_PARAMS, GPU_FLOPS, MFU = 1.1e9, 989e12, (0.30, 0.10)


def tokens(s):
    if not s:
        return 0.0
    s = s.split()[0].upper()
    mult = {"T": 1e12, "B": 1e9, "M": 1e6}.get(s[-1], 1)
    return float(s.rstrip("TBM")) * (mult if s[-1] in "TBM" else 1)


def gated_unmeasured(r):
    """A gated row with no p1536 figure of ours (works for both lists): its card count must not reach a total."""
    return r.get("access", "").startswith("gated") and not (r.get("tokens_p1536") or r.get("tokens_p1536_B"))


def tok(r):
    """Tokens of a dataset_list row: p1536 where measured, else the card count; 0 for a gated row we have not measured."""
    if r["tokens_p1536"]:
        return float(r["tokens_p1536"])
    return 0.0 if gated_unmeasured(r) else tokens(r["tokens_card"])


def mark_counted(rows):
    """Set counted / count_reason: COUNT choices, and gated rows we have not measured are never counted."""
    for r in rows:
        ok, why = COUNT.get(r["dataset"], (True, ""))
        if ok and gated_unmeasured(r):
            ok, why = False, "gated and not measured by us: the card count is the owner's number, kept out of every total"
        r["counted"], r["count_reason"] = ("yes" if ok else "no"), why


def lang_of(pack):
    return pack.split("-")[1]


def repeat_value(k):
    """Fresh-token value of one token read k times, as a share of a fresh token."""
    return (1 + R_STAR * (1 - math.exp(-(k - 1) / R_STAR))) / k


def net_new(r, in38):
    """Billions this new row adds: its tokens minus any in-38 row it contains ("X (in the 38, ...)" in overlaps_with)."""
    t = float(r["tokens_p1536_B"])
    sub = re.match(r"(\S+) \(in the 38", r["overlaps_with"])
    return t - in38[sub.group(1)] if sub and sub.group(1) in in38 else t


def kind_of(r):
    """yes = new supply; partly = may overlap counted text (upper bound); held = post-training set TSAI reserves."""
    return "held" if r.get("pretraining_use", "").startswith("held") else r["adds_new_supply"]


def new_tokens(new_rows, rows):
    """(part or Indic language, kind) -> billions of new supply."""
    in38 = {r["dataset"]: tok(r) / 1e9 for r in rows}
    out = {}
    for r in new_rows:
        if not r["tokens_p1536_B"] or r["adds_new_supply"] not in ("yes", "partly"):
            continue
        key = (lang_of(r["rate_pack"]) if r["part"] == "Indic" and r.get("rate_pack") else r["part"], kind_of(r))
        out[key] = out.get(key, 0.0) + net_new(r, in38)
    return out


def lang_gaps(supply, split, new, reads):
    """Per Indic language: (unique needed, gap now, gap with every new source) at `reads` reads, in billions."""
    out = {}
    for lang, share in split.items():
        need = share / 100 * STAGE1 / 1e9 / reads
        have = supply.get(lang, 0.0)
        extra = new.get((lang, "yes"), 0.0) + new.get((lang, "partly"), 0.0)
        out[lang] = (need, max(0.0, need - have), max(0.0, need - have - extra))
    return out


def mt_hours(gap_b):
    """reference GPU-hours (at 30% and 10% utilisation) to translate gap_b billion tokens with IndicTrans2 1B."""
    flops = 2 * MT_PARAMS * 2 * gap_b * 1e9
    return flops, [flops / (GPU_FLOPS * m) / 3600 for m in MFU]


def sha256_of(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def supply_table(rows, staged):
    out = [f"Cleaned = raw x {CLEAN_KEEP:.4f} (sample-v0: cleaning dropped 1.97% of docs, dedup 1,345 of 1,414,996).",
           "Staged = rows whose pack is in the 33 packs staged for the corpus-v1 job; English there is fineweb-edu only.", "",
           "| Part | Measured p1536 (B) | Card-only, other tokenizer (B) | Counted rows | Rows with no number | Raw max share of 20T, 4 passes | 3 passes | Cleaned, 4 passes | 3 passes | Staged packs only (B) |",
           "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    for part in PARTS:
        rs = [r for r in rows if r["part"] == part and r["counted"] == "yes"]
        meas = sum(float(r["tokens_p1536"]) for r in rs if r["tokens_p1536"]) / 1e9
        card = sum(tok(r) for r in rs if not r["tokens_p1536"]) / 1e9
        none = [r["dataset"] for r in rs if not r["tokens_p1536"] and not r["tokens_card"]]
        st = sum(tok(r) for r in rows if r["part"] == part and r["pack_id"] in staged) / 1e9
        tot = (meas + card) * 1e9
        out.append(f"| {part} | {meas:,.1f} | {card:,.1f} | {len(rs)} | {'; '.join(none) or '-'} | "
                   f"{tot * 4 / STAGE1:.2%} | {tot * 3 / STAGE1:.2%} | "
                   f"{tot * CLEAN_KEEP * 4 / STAGE1:.2%} | {tot * CLEAN_KEEP * 3 / STAGE1:.2%} | {st:,.1f} |")
    return out


def indic_tables(rows, split, new, staged):
    """Unique tokens per Indic language (native vs translated), the 8% check, and the per-language check against
    the approved split of the 8% (indic_share_v2)."""
    tot = {}
    for r in rows:
        if r["part"] == "Indic" and r["counted"] == "yes" and r["tokens_p1536"]:
            lang, kind = lang_of(r["pack_id"]), "translated" if r["pack_id"].endswith("sangraha-s") else "native"
            t = tot.setdefault(lang, {"native": 0.0, "translated": 0.0, "staged": 0.0, "packs": []})
            t[kind] += float(r["tokens_p1536"]) / 1e9
            t["staged"] += float(r["tokens_p1536"]) / 1e9 if r["pack_id"] in staged else 0.0
            t["packs"].append(r["pack_id"].split("-", 2)[2])
    out = ["", "## Indic: unique tokens per language (p1536, B)", "",
           "| Language | Native | Translated (sangraha-s) | Total | Packs | Share of Indic supply | Total x 4 passes |",
           "|---|---:|---:|---:|---|---:|---:|"]
    need = INDIC_SHARE * STAGE1 / 1e9
    all_s = sum(t["native"] + t["translated"] for t in tot.values())
    order = sorted(tot, key=lambda k: -(tot[k]["native"] + tot[k]["translated"]))
    for lang in order:
        t = tot[lang]
        s = t["native"] + t["translated"]
        out.append(f"| {LANG[lang]} ({lang}) | {t['native']:,.1f} | {t['translated']:,.1f} | {s:,.1f} | {', '.join(t['packs'])} | {s / all_s:.1%} | {s * 4:,.1f} |")
    n = sum(t["native"] for t in tot.values())
    tr = sum(t["translated"] for t in tot.values())
    s = n + tr
    st = sum(t["staged"] for t in tot.values())
    out += [f"| **All Indic** | **{n:,.1f}** | **{tr:,.1f}** | **{s:,.1f}** | 22 packs | 100% | **{s * 4:,.1f}** |", "",
            f"8% check: the share needs {need:,.0f}B tokens of the 20T. Supply is {s:,.1f}B unique ({tr / s:.0%} translated).",
            f"- At 4 passes it fills {s * 4 / STAGE1 * 1e9:.2%} of 20T (cleaned: {s * 4 * CLEAN_KEEP / STAGE1 * 1e9:.2%}); 3 passes: {s * 3 / STAGE1 * 1e9:.2%}.",
            f"- To fill 8% from this supply, each Indic token is read {need / s:.1f} times on average (rule: at most 4).",
            f"- Gap at 4 passes: 8% needs {need / 4:,.0f}B unique tokens ({need:,.0f}B / 4); supply is {s:,.1f}B, so {need / 4 - s:,.1f}B short.",
            f"- Gap at 3 reads (TSAI to G6, 28 Nov): 8% needs {need / 3:,.1f}B unique; supply is {s:,.1f}B, so {need / 3 - s:,.1f}B short.",
            f"- Staged packs only (no ind-hi-hplt, {st:,.1f}B): {need / 4 - st:,.1f}B short at 4 reads, {need / 3 - st:,.1f}B short at 3 reads."]
    if not split:
        return out, {}
    supply = {l: t["native"] + t["translated"] for l, t in tot.items()}
    g4, g3 = lang_gaps(supply, split, new, 4), lang_gaps(supply, split, new, 3)
    out += ["", "## Indic: each language against its share of the 8% (Data B's indic_share_v2.csv)", "",
            "Need = share of every batch x 20T / reads. New = Indic sources outside the 38 in `new_sources_preliminary.csv` "
            "(\"yes\" rows, then \"partly\" rows that may overlap web text already counted, so the \"with all new\" gaps are lower bounds).", "",
            "| Language | Share of every batch | Unique needed, 4 reads (B) | 3 reads (B) | Supply in the 38 (B) | of it staged (B) | Reads needed now | + new, yes (B) | + new, partly (B) | Gap now, 4 reads (B) | with all new, 4 reads (B) | Gap now, 3 reads (B) | with all new, 3 reads (B) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    sums = [0.0] * 10
    for lang in sorted(split, key=lambda k: -split[k]):
        t = tot.get(lang, {"staged": 0.0})
        sup, y, p = supply.get(lang, 0.0), new.get((lang, "yes"), 0.0), new.get((lang, "partly"), 0.0)
        vals = [g4[lang][0], g3[lang][0], sup, t["staged"], y, p, g4[lang][1], g4[lang][2], g3[lang][1], g3[lang][2]]
        sums = [a + b for a, b in zip(sums, vals)]
        reads = g4[lang][0] * 4 / sup if sup else float("inf")
        out.append(f"| {LANG[lang]} ({lang}) | {split[lang]:.2f}% | " + " | ".join(f"{v:,.1f}" for v in vals[:4])
                   + f" | {reads:,.1f} | " + " | ".join(f"{v:,.1f}" for v in vals[4:]) + " |")
    out += [f"| **All** | **{sum(split.values()):.2f}%** | " + " | ".join(f"**{v:,.1f}**" for v in sums[:4])
            + f" | **{sums[0] * 4 / sums[2]:,.1f}** | " + " | ".join(f"**{v:,.1f}**" for v in sums[4:]) + " |", "",
            f"- Languages that meet their share at 4 reads now: {', '.join(LANG[l] for l in split if not g4[l][1]) or 'none'}; at 3 reads: {', '.join(LANG[l] for l in split if not g3[l][1]) or 'none'}.",
            "- The gap per language adds up to more than the 8% gap above, because the split gives small languages more "
            "than their share of supply (0.3-point floor) and Hindi's surplus cannot fill another language."]
    return out, {"4": sums[7], "3": sums[9]}


def fix_tables(rows, new_rows, indic_gap):
    out = []
    now = {p: sum(tok(r) for r in rows if r["part"] == p and r["counted"] == "yes") / 1e9 for p in PARTS}
    new = new_tokens(new_rows, rows)
    by_part = {}
    for (k, kind), t in new.items():
        part = "Indic" if k in LANG else k
        by_part[(part, kind)] = by_part.get((part, kind), 0.0) + t
    blank = {}
    for r in new_rows:
        if not r["tokens_p1536_B"]:
            blank.setdefault(r["part"], []).append(r["dataset"])
    share = lambda b: f"{b * 4e9 / STAGE1:.2%} / {b * 3e9 / STAGE1:.2%}"
    out += ["", "## Fix 1: another source (new sources outside the 38, from new_sources_preliminary.csv)", "",
            "\"yes\" = adds supply not already counted; \"partly\" = may overlap text already counted, so it is an upper bound; "
            "\"held\" = a post-training set TSAI reserves (Team 10's licence table), kept out of pre-training supply. "
            "Rows that overlap a counted row (adds_new_supply = no) are left out. Supersets lose the in-38 subset they contain. "
            "Shares are given as 4 reads / 3 reads.", "",
            "| Part | Unique now (B) | Max share now | + new, yes (B) | + new, partly (B) | Held: TSAI reserves (B) | Max share with yes | with yes + partly | New rows with no count yet |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for p in PARTS:
        y, pt, h = (by_part.get((p, k), 0.0) for k in ("yes", "partly", "held"))
        out.append(f"| {p} | {now[p]:,.1f} | {share(now[p])} | {y:,.1f} | {pt:,.1f} | {h:,.1f} | "
                   f"{share(now[p] + y)} | {share(now[p] + y + pt)} | {'; '.join(blank.get(p, [])) or '-'} |")

    out += ["", "## Fix 2: more repeats (value of a token read k times)", "",
            f"From the data-constrained scaling fit (arXiv 2305.16264, R* = {R_STAR}): k reads of U unique tokens are worth "
            "U x (1 + R* (1 - e^(-(k-1)/R*))) fresh tokens. The lab rule stops at 3 reads (TSAI to G6) or 4 (the brief's 4 epochs).", "",
            "| Reads k | Worth of the k x U tokens read, in fresh tokens | Value per token read |", "|---:|---:|---:|"]
    for k in (1, 2, 3, 4, 6, 8, 11, 16, 25, 50):
        out.append(f"| {k} | {repeat_value(k) * k:.2f} x U | {repeat_value(k):.0%} |")

    out += ["", "## Fix 3: a smaller share", "",
            "A part gets at most unique tokens x reads / 20T (the max shares above, 4 reads / 3 reads). Lowering a short part's "
            "share to that cap keeps the rule; the freed share goes to English real or science, which have room. The cost is "
            "less of that part in the model, which only an experiment can price (D6)."]

    lanes = {}
    for p in PARTS:
        l = lanes.setdefault(LANE[p], [0.0, 0.0])
        l[0] += now[p]
        l[1] += now[p] + by_part.get((p, "yes"), 0.0) + by_part.get((p, "partly"), 0.0)
    out += ["", "## Example: D6's predicted proxy mix W1 (#1046) against supply", "",
            "W1 is the mix D6's 16 proxy runs prefer; D6 says it is not a production mix. Lanes: code = code + synthetic code, "
            "english = English real + synthetic. Reads = share x 20T / supply. All new = yes + partly (held sets left out).", "",
            "| Lane | W1 share | Supply now (B) | with all new (B) | Reads now | Reads with all new | Still needed now, 4 reads (B) | 3 reads (B) | Still needed with all new, 4 reads (B) | 3 reads (B) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for lane, sh in W1.items():
        a, b = lanes[lane]
        need = sh * STAGE1 / 1e9
        out.append(f"| {lane} | {sh:.1%} | {a:,.1f} | {b:,.1f} | {need / a:,.1f} | {need / b:,.1f} | "
                   f"{max(0, need / 4 - a):,.0f} | {max(0, need / 3 - a):,.0f} | {max(0, need / 4 - b):,.0f} | {max(0, need / 3 - b):,.0f} |")

    out += ["", "## Fix 1b for Indic: translation (estimate, not measured)", ""]
    for reads in ("4", "3"):
        gap = indic_gap.get(reads)
        if gap is None:
            continue
        flops, hrs = mt_hours(gap)
        out.append(f"- At {reads} reads: the per-language gaps left after every new Indic source add up to {gap:,.1f}B tokens. "
                   f"Translating that much English with IndicTrans2 en-indic 1B is about {flops:.1e} FLOPs: "
                   f"{hrs[0]:,.0f} to {hrs[1]:,.0f} reference GPU-hours (989 TFLOPS dense bf16) at 30% to 10% utilisation.")
    out += [f"- Method: 2 x {MT_PARAMS / 1e9:.1f}B parameters x (source + target tokens, taken as equal). English source text is not short "
            "(English real can fill 73% of 20T at 4 reads).",
            "- The per-language sum is used, not the 8% total, because each language must be filled in its own language.",
            "- Translated text counts inside the 8% (TSAI); how much of a language's share may be translated is not decided "
            "(Data B's proposal: at most 9% of it). Under such a cap translation cannot close the gap."]
    return out


def b2_candidates(new_rows, rows, out_path):
    """Non-Indic new sources ranked for B2: rows that add supply to a short part, sure before partly, largest first."""
    in38 = {r["dataset"]: tok(r) / 1e9 for r in rows}
    short = ("code", "synthetic code", "code-adjacent", "math")
    pick = [r for r in new_rows if r["part"] in short and r["adds_new_supply"] in ("yes", "partly") and kind_of(r) != "held"]
    counted = sorted((r for r in pick if r["tokens_p1536_B"]), key=lambda r: (r["adds_new_supply"] != "yes", -net_new(r, in38)))
    waiting = [r for r in pick if not r["tokens_p1536_B"]]
    cols = ["rank", "part", "dataset", "hub_id", "subset", "net_new_tokens_B", "adds_new_supply", "access", "lab_rule_1",
            "pretraining_use", "in_b2_pin", "overlaps_with"]
    table = [dict({c: r.get(c, "") for c in cols}, rank=str(i + 1), net_new_tokens_B=f"{net_new(r, in38):.3f}")
             for i, r in enumerate(counted)]
    table += [dict({c: r.get(c, "") for c in cols}, rank="after access", net_new_tokens_B="") for r in waiting]
    w = csv.DictWriter(open(out_path, "w", newline="", encoding="utf-8"), fieldnames=cols)
    w.writeheader()
    w.writerows(table)
    out = ["", f"## Ranked candidates for B2 (#974): non-Indic sources that add supply to a short part ({out_path})", "",
           "Sure (\"yes\") rows first, then \"partly\"; largest net new tokens first. Held post-training sets are left out. "
           "`in_b2_pin` = already in B2's pinned 35-row list (#959 at 43854e40).", "",
           "| Rank | Part | Dataset | Net new (B) | Adds | Access | In B2's pin |", "|---:|---|---|---:|---|---|---|"]
    out += [f"| {t['rank']} | {t['part']} | {t['dataset']} | {t['net_new_tokens_B'] or '-'} | {t['adds_new_supply']} | {t['access']} | {t['in_b2_pin']} |"
            for t in table]
    return out


def pack_table_check(rows, pack_table):
    pt = json.load(open(pack_table, encoding="utf-8"))["packs"]
    ours = {r["pack_id"]: r for r in rows}
    key = lambda s: re.split(r"[(+;]", s or "")[0].strip().lower()
    lane_diff = [p for p in pt if LANE.get(ours.get(p, {}).get("part")) != pt[p]["lane"]]
    lic_diff = [p for p in pt if "license" in pt[p] and key(pt[p]["license"]) != key(ours.get(p, {}).get("licence"))]
    has_lic = sum("license" in v for v in pt.values())
    out = ["", "## Check against TSAI's pack table (shards/pack_table.json)", "",
           f"- Packs: {len(pt)} in TSAI's table, {len(ours)} in dataset_list.csv; missing from ours: {', '.join(sorted(set(pt) - set(ours))) or 'none'}; "
           f"not in TSAI's: {', '.join(sorted(set(ours) - set(pt))) or 'none'}.",
           f"- Lane: {len(pt) - len(lane_diff)} of {len(pt)} match our part."
           + (f" Differ: {', '.join(lane_diff)}." if lane_diff else ""),
           f"- Licence (name before any note in brackets): {has_lic - len(lic_diff)} of {has_lic} match."
           + (f" Differ: {', '.join(lic_diff)}." if lic_diff else ""),
           "- TSAI's table has no Hub IDs, sizes or token counts, so supply cannot be compared with it."]
    for p in lic_diff:
        out.append(f"  - {p}: TSAI `{pt[p]['license']}`; ours `{ours[p]['licence']}`")
    return out


def corpus_v1_check(rows, path):
    """TSAI's corpus-v1 (the production run's shards) per part, against the full-source supply of the same packs."""
    cv = {r["pack_id"]: int(r["train_tokens"]) + int(r["validation_tokens"]) for r in csv.DictReader(open(path, encoding="utf-8"))}
    out = ["", "## Check against TSAI's corpus-v1 (run first-training-v1, shards_summary.json; corpus_v1_tokens.csv)", "",
           f"corpus-v1 holds {sum(cv.values()) / 1e9:.2f}B p1536 tokens from {len(cv)} packs (train + validation shards). "
           "It is built from the sample-v0 slices of the staged packs, so it is a small part of what the same sources hold.", "",
           "| Part | Packs in corpus-v1 | corpus-v1 tokens (B) | Full-source tokens of the same packs (B) | corpus-v1 / full source | Packs in the 38 but not in corpus-v1 |",
           "|---|---:|---:|---:|---:|---|"]
    for p in PARTS:
        rs = [r for r in rows if r["part"] == p]
        inn = [r for r in rs if r["pack_id"] in cv]
        c = sum(cv[r["pack_id"]] for r in inn) / 1e9
        full = sum(tok(r) for r in inn) / 1e9
        out.append(f"| {p} | {len(inn)} | {c:,.2f} | {full:,.1f} | {c / full if full else 0:.2%} | {', '.join(r['pack_id'] for r in rs if r['pack_id'] not in cv) or '-'} |")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path")
    ap.add_argument("out_path")
    ap.add_argument("--new", default="new_sources_preliminary.csv")
    ap.add_argument("--indic-split", default="../../02-data-b/mix/indic_share_v2.csv")
    ap.add_argument("--pack-table", default="../shards/pack_table.json")
    ap.add_argument("--staged", default="../jobs/2026-11-19-first-training/staged_packs_33.json")
    ap.add_argument("--corpus-v1", default="corpus_v1_tokens.csv")
    ap.add_argument("--fertility", default="../../03-tokenizer/results/fertility_domains.json")
    ap.add_argument("--b2-out", default="b2_candidates.csv")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv_path, encoding="utf-8")))
    cols = list(rows[0].keys())
    cv = ({r["pack_id"]: int(r["train_tokens"]) + int(r["validation_tokens"]) for r in csv.DictReader(open(a.corpus_v1, encoding="utf-8"))}
          if os.path.exists(a.corpus_v1) else None)
    for c in ["counted", "count_reason"] + (["in_corpus_v1", "corpus_v1_tokens"] if cv is not None else []):
        if c not in cols:
            cols.insert(cols.index("notes"), c)
    mark_counted(rows)
    for r in rows:
        if cv is not None:
            r["in_corpus_v1"], r["corpus_v1_tokens"] = ("yes", str(cv[r["pack_id"]])) if r["pack_id"] in cv else ("no", "0")
    with open(a.csv_path, "w", newline="", encoding="utf-8") as f:  # closed before it is hashed below
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    staged = set(json.load(open(a.staged, encoding="utf-8"))) if os.path.exists(a.staged) else set()
    new_rows = list(csv.DictReader(open(a.new, encoding="utf-8"))) if os.path.exists(a.new) else []
    split = ({r["lang"]: float(r["share_of_batch_pct_unrounded"]) for r in csv.DictReader(open(a.indic_split, encoding="utf-8"))}
             if os.path.exists(a.indic_split) else {})
    # Pin every input this output was made from (dataset_list.csv after the write above).
    inputs = [("dataset list", a.csv_path), ("new sources", a.new), ("Indic split", a.indic_split),
              ("TSAI pack table", a.pack_table), ("staged packs", a.staged), ("corpus-v1 tokens", a.corpus_v1),
              ("p1536 rates (used by the token scripts)", a.fertility)]
    out = ["## Inputs (sha256 of the files this output was made from)", "",
           "| Input | File | sha256 |", "|---|---|---|"]
    out += [f"| {name} | `{os.path.basename(p)}` | `{sha256_of(p)}` |" if os.path.exists(p) else f"| {name} | `{p}` | not found |"
            for name, p in inputs]
    out += [""] + supply_table(rows, staged)
    tables, indic_gap = indic_tables(rows, split, new_tokens(new_rows, rows), staged)
    out += tables
    out += fix_tables(rows, new_rows, indic_gap)
    out += b2_candidates(new_rows, rows, a.b2_out)
    if os.path.exists(a.pack_table):
        out += pack_table_check(rows, a.pack_table)
    if os.path.exists(a.corpus_v1):
        out += corpus_v1_check(rows, a.corpus_v1)
    open(a.out_path, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
