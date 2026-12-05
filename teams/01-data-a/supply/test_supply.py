"""Checks for supply.py's arithmetic and overlap handling. Run: python test_supply.py"""
import csv, hashlib, os, re, tempfile
from supply import (STAGE1, b2_candidates, gated_unmeasured, kind_of, lang_gaps, mark_counted, mt_hours,
                    net_new, new_tokens, repeat_value, sha256_of, supply_table, tok)

# Repeats: a token read once is worth one fresh token; 3 and 4 reads are worth 96% and 93% (arXiv 2305.16264, R* = 15.4).
assert repeat_value(1) == 1
assert round(repeat_value(3), 2) == 0.96 and round(repeat_value(4), 2) == 0.93
assert repeat_value(50) < repeat_value(11) < repeat_value(4)

# Overlap: a superset row loses the in-38 subset named in overlaps_with ("X (in the 38, ...)").
in38 = {"commitpackft": 0.35}
assert round(net_new({"tokens_p1536_B": "942.2", "overlaps_with": "commitpackft (in the 38, 0.35B): subset"}, in38), 2) == 941.85
assert net_new({"tokens_p1536_B": "5", "overlaps_with": "peS2o: papers in both"}, in38) == 5.0

# Kinds: TSAI-reserved post-training sets are held out of supply; everything else keeps its adds_new_supply flag.
assert kind_of({"adds_new_supply": "yes", "pretraining_use": "held: post-training set, TSAI reserves"}) == "held"
assert kind_of({"adds_new_supply": "partly", "pretraining_use": "eligible"}) == "partly"

rows = [{"dataset": "commitpackft", "tokens_p1536": "350000000", "tokens_card": ""}]
new = [
    {"part": "code-adjacent", "tokens_p1536_B": "942.2", "adds_new_supply": "partly", "overlaps_with": "commitpackft (in the 38, 0.35B): subset"},
    {"part": "code-adjacent", "tokens_p1536_B": "15.6", "adds_new_supply": "no", "overlaps_with": ""},
    {"part": "math", "tokens_p1536_B": "", "adds_new_supply": "yes", "overlaps_with": ""},
    {"part": "math", "tokens_p1536_B": "29.3", "adds_new_supply": "yes", "overlaps_with": "", "pretraining_use": "held: TSAI reserves"},
    {"part": "Indic", "tokens_p1536_B": "2.0", "adds_new_supply": "partly", "overlaps_with": "", "rate_pack": "ind-gu-fw2"},
]
got = new_tokens(new, rows)
assert round(got[("code-adjacent", "partly")], 2) == 941.85, got
assert got[("math", "held")] == 29.3 and ("math", "yes") not in got, got
assert got[("gu", "partly")] == 2.0 and len(got) == 3, got

# Per-language gaps: 1.00% of 20T = 200B tokens; 50B unique at 4 reads, 66.7B at 3.
g4 = lang_gaps({"gu": 20.0}, {"gu": 1.0}, {("gu", "yes"): 5.0, ("gu", "partly"): 10.0}, 4)
assert g4["gu"] == (50.0, 30.0, 15.0), g4
g3 = lang_gaps({"gu": 20.0}, {"gu": 1.0}, {}, 3)
assert round(g3["gu"][0], 1) == 66.7 and round(g3["gu"][1], 1) == 46.7
assert lang_gaps({"hi": 90.0}, {"hi": 1.0}, {}, 4)["hi"][1:] == (0.0, 0.0)  # a surplus is not a negative gap
# Language gaps never sum to less than the pooled gap (one language's surplus cannot fill another).
split, have = {"hi": 4.0, "sa": 4.0}, {"hi": 300.0, "sa": 1.0}
pooled = max(0.0, sum(split.values()) / 100 * STAGE1 / 1e9 / 4 - sum(have.values()))
assert sum(v[1] for v in lang_gaps(have, split, {}, 4).values()) >= pooled

# Translation: 1B tokens = 2 x 1.1B params x 2B tokens = 4.4e18 FLOPs; ~4.1 reference GPU-hours at 30%, ~12.4 at 10%.
flops, hrs = mt_hours(1.0)
assert flops == 4.4e18 and round(hrs[0], 1) == 4.1 and round(hrs[1], 1) == 12.4

# B2 ranking: sure rows before partly, larger first; held sets left out; rows with no count go last.
cand = [
    {"part": "code", "dataset": "small-sure", "tokens_p1536_B": "1.0", "adds_new_supply": "yes", "overlaps_with": ""},
    {"part": "code", "dataset": "big-partly", "tokens_p1536_B": "90.0", "adds_new_supply": "partly", "overlaps_with": ""},
    {"part": "math", "dataset": "big-sure", "tokens_p1536_B": "50.0", "adds_new_supply": "yes", "overlaps_with": ""},
    {"part": "math", "dataset": "held", "tokens_p1536_B": "99.0", "adds_new_supply": "yes", "overlaps_with": "", "pretraining_use": "held"},
    {"part": "code", "dataset": "gated", "tokens_p1536_B": "", "adds_new_supply": "yes", "overlaps_with": ""},
    {"part": "science", "dataset": "not-short", "tokens_p1536_B": "60.0", "adds_new_supply": "yes", "overlaps_with": ""},
]
path = os.path.join(tempfile.mkdtemp(), "b2.csv")
b2_candidates(cand, [], path)
order = [(r["rank"], r["dataset"]) for r in csv.DictReader(open(path, encoding="utf-8"))]
assert order == [("1", "big-sure"), ("2", "small-sure"), ("3", "big-partly"), ("after access", "gated")], order

# Input pinning hashes the file bytes.
assert sha256_of(path) == hashlib.sha256(open(path, "rb").read()).hexdigest()
# Gated rows (TSAI, 1 Dec): a gated row with no p1536 figure of ours must never reach a total, even with a card count.
# A gated row we did measure (terms accepted, sampled) is ours and counts.
gated38 = {"dataset": "gated-card-only", "part": "code", "pack_id": "x-gated", "access": "gated-manual",
           "tokens_p1536": "", "tokens_card": "174.9B"}
measured38 = {"dataset": "measured", "part": "code", "pack_id": "x-meas", "access": "gated-auto",
              "tokens_p1536": "10000000000", "tokens_card": ""}
open38 = {"dataset": "open-card-only", "part": "English synthetic", "pack_id": "x-open", "access": "open",
          "tokens_p1536": "", "tokens_card": "1.9T"}
rows38 = [gated38, measured38, open38]
mark_counted(rows38)
assert [r["counted"] for r in rows38] == ["no", "yes", "yes"], rows38
assert tok(gated38) == 0.0 and tok(measured38) == 10e9 and tok(open38) == 1.9e12
code_line = next(l for l in supply_table(rows38, set()) if l.startswith("| code |"))
assert code_line.startswith("| code | 10.0 | 0.0 | 1 |"), code_line  # measured 10B, card-only 0, one counted row
gated_new = {"part": "synthetic code", "dataset": "gated-new", "access": "gated-manual", "tokens_p1536_B": "",
             "tokens_card": "336.6B (card)", "adds_new_supply": "yes", "overlaps_with": ""}
assert new_tokens([gated_new], rows38) == {}  # fix_tables and the Indic tables total through tok() and new_tokens()
b2_candidates([gated_new], rows38, path)
assert [r["rank"] for r in csv.DictReader(open(path, encoding="utf-8"))] == ["after access"]

# The same rule on the real inputs: no unmeasured gated row is counted or adds tokens.
here = os.path.dirname(os.path.abspath(__file__))
real38 = list(csv.DictReader(open(os.path.join(here, "dataset_list.csv"), encoding="utf-8")))
mark_counted(real38)
assert not [r["dataset"] for r in real38 if gated_unmeasured(r) and (r["counted"] == "yes" or tok(r))]
real_new = list(csv.DictReader(open(os.path.join(here, "new_sources_preliminary.csv"), encoding="utf-8")))
gated_real = [r for r in real_new if gated_unmeasured(r)]
assert gated_real and new_tokens(gated_real, real38) == {}
# The report's pinned hashes match the input files kept in this folder.
pins = re.findall(r"\| `([^`]+)` \| `([0-9a-f]{64})` \|", open(os.path.join(here, "supply_by_part.md"), encoding="utf-8").read())
local = [(f, h) for f, h in pins if os.path.exists(os.path.join(here, f))]
assert len(local) >= 3 and all(sha256_of(os.path.join(here, f)) == h for f, h in local), local
print("ok")
