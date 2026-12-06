# Per-source caps for the first 1T tokens (TSAI closure item 2, 4 Dec)

TSAI's closure list for 02 Data B (G2, Fri 4 Dec 19:20 IST), item 2: "Per-source caps for the first 1T tokens, added
to the source list for every lane (tokens or bytes per source)." TSAI's review on #1406 (4 Dec) set the lane shares.

`source_list_v1_caps_1t.csv` has one row per row of `source_list_v1.csv` (79), in the same order, keyed by
`pack_id`. It gives each source's lane (`lane`, `lane_cap_b`), its cap in tokens (`cap_tokens_b`) and the bytes to read
(`stored_gb_to_read`), with `unique_tokens_to_shard_b`, `reads_in_first_1t` and `shortfall_tokens_b`. It is a separate
file because `source_list_v1.csv` is written by `source_list_v1.py` from the Hub; the caps come from other inputs.

```
python -I teams/02-data-b/supply/caps_1t_v1.py         # writes the CSV, prints the tables below
python -I -m pytest teams/02-data-b/supply/test_caps_1t_v1.py -q -p no:cacheprovider   # 16 passed
```

## Lane shares of the first 1T (TSAI, review on #1406, 4 Dec)

| Lane | Share | Cap rule | From |
|---|---:|---|---|
| code | 35 | proportional | "code 42 (code 35 and synthetic code 7)". Restricted rows: TSAI sets the cap (Admin, G6 4 Dec 21:19 IST). |
| synthetic-code | 7 | proportional | As code. |
| code-adjacent | 8 | proportional | "Code-adjacent has only 1.4 B in the list: say that this lane is short and show the gap against 80 B." |
| math | 10 | proportional | "English, math and science are no longer placeholders." |
| web | 22 | proportional | "real web text 22" |
| synthetic-text | 5 | zero, open | "Synthetic text has no supply yet: leave the lane with a zero cap and mark it open." |
| science | 5 | proportional | |
| indic | 8 | proportional | Decided (Lab 5 brief, 28 Nov). One lane per language, `indic-<lang>`, by `mix/indic_share_v2.csv` (#1094). |

## Rules

1. **Lane.** An Indic source is in its language's lane. A row whose text a model wrote is in a synthetic lane
   (`SYNTHETIC` in the script: a TSAI-only restricted source (`en-nemotroncc-synth`), finephrase and cosmopedia-v2 in
   synthetic text; a TSAI-only restricted source (`code-nemotron-code-v2`), Ling-Coder SQA, swallow-code-v2 and
   opc-annealing in synthetic code). Every other row keeps its lane, with "english"
   called "web". #1433's `sources.csv` puts the first five in the same lanes. It leaves swallow-code-v2 and opc-annealing
   open. This file puts both in synthetic code: swallow-code-v2 is code rewritten by a model, and 5.5 B of opc-annealing's
   ~6.4 B is synthetic. Its 0.9 B algorithmic part is real code; one pack has one lane.
2. **Demand.** Inside a lane, a queued source gets the lane's tokens times its share of the lane's supply, so every
   source in a lane is read the same number of times.
3. **Cap = min(demand, 3 x supply).** TSAI to G6, 28 Nov: "3 repeats" means read 3 times in total. What the cap cuts
   off is the shortfall. It is reported, not moved to another source. Two exceptions, both TSAI's:
   - synthetic text gets cap 0 (lane open);
   - a TSAI-only restricted source (12 rows, worker `tsai-only`) shows its pack code only. TSAI sets its cap; its
     counts and caps are blank (TSAI on #1433, 4 Dec). Its supply still counts in its lane, so the public rows keep
     their share and the rest of the lane is left for TSAI.
4. **Unique tokens to shard = min(cap, supply).** Stored GB = those tokens / the row's tokens per stored GB.
5. **Not queued (cap 0):** the 29 rows that #1223 proposes or holds. TSAI has not approved their download.
6. **`lane` and `lane_cap_b`** are for make-queue to copy into every queue entry; Team 1's R2b (#1456) refuses a
   queue without `lane`. `lane_cap_b` is the lane's share of the first 1T in billions, the same on every row of a lane
   as R2b requires: 350 for code, 12.4 for indic-hi, 0 for synthetic text and for a #1223 language. It is the planned
   share, not cut by the shortfall. R2b only reports it; the per-source caps are in `cap_tokens_b`.
7. **Supply (p1536 tokens)**, first rule that applies:
   - (a) Team 1's `dataset_list.csv`, `tokens_p1536`: the 38 packs.
   - (b) Team 1's `new_sources_preliminary.csv` (#959, #1263) rows of the same hub_id, at their tokens per stored GB.
   - (c) The card's count when the row has no size (not p1536). Only TSAI-only restricted sources use it.
   - (d) **Estimate:** the family's tokens per stored GB over the (a) and (b) rows (code 0.622 B/GB, math 0.355,
     English 0.434). Each is marked in `supply_basis`.

## Result

| Lane | Share | Cap rule | Demand (B) | Public supply (B) | of it estimates (d) | Reads needed | Public caps (B) | Left for TSAI-only restricted sources, TSAI sets (B) | Shortfall (B) | Queued sources |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 35.00% | proportional | 350.00 | 2,203.63 | 2,203.63 | 0.13 | 292.37 | 57.63 | 0.00 | 8 |
| synthetic-code | 7.00% | proportional | 70.00 | 614.07 | 607.67 | 0.06 | 36.90 | 33.10 | 0.00 | 4 |
| code-adjacent | 8.00% | proportional | 80.00 | 10.96 | 0.00 | 7.30 | 32.89 | 0.00 | 47.11 | 3 |
| math | 10.00% | proportional | 100.00 | 271.36 | 38.84 | 0.22 | 58.77 | 41.23 | 0.00 | 5 |
| web | 22.00% | proportional | 220.00 | 1,542.98 | 0.00 | 0.02 | 35.33 | 184.67 | 0.00 | 3 |
| synthetic-text | 5.00% | zero, open | 50.00 | 2,269.67 | 2,240.28 | 0.01 | 0.00 | 0.00 | 50.00 | 3 |
| science | 5.00% | proportional | 50.00 | 1,269.17 | 0.00 | 0.04 | 50.00 | 0.00 | 0.00 | 2 |
| indic | 8.00% | proportional | 80.00 | 144.07 | 0.00 | see languages | 63.48 | 0.00 | 16.52 | 22 |
| **all** | 100.00% | | 1,000.00 | 8,325.92 | 5,090.42 | | **569.75** | 316.63 | **113.63** | 50 (+29 not queued) |

| Indic lane | Share | Demand (B) | Supply (B) | Reads needed | Cap (B) | Shortfall (B) |
|---|---:|---:|---:|---:|---:|---:|
| indic-hi | 1.24% | 12.40 | 76.91 | 0.16 | 12.40 | 0.00 |
| indic-gu | 0.83% | 8.30 | 1.56 | 5.31 | 4.69 | 3.61 |
| indic-bn | 0.77% | 7.70 | 20.42 | 0.38 | 7.70 | 0.00 |
| indic-mr | 0.76% | 7.60 | 6.10 | 1.25 | 7.60 | 0.00 |
| indic-ml | 0.76% | 7.60 | 2.38 | 3.20 | 7.13 | 0.47 |
| indic-or | 0.76% | 7.60 | 0.60 | 12.73 | 1.79 | 5.81 |
| indic-kn | 0.74% | 7.40 | 9.40 | 0.79 | 7.40 | 0.00 |
| indic-te | 0.73% | 7.30 | 12.08 | 0.60 | 7.30 | 0.00 |
| indic-ta | 0.73% | 7.30 | 14.56 | 0.50 | 7.30 | 0.00 |
| indic-sa | 0.68% | 6.80 | 0.06 | 115.25 | 0.18 | 6.62 |

**Code-adjacent is short: 47.11 B of its 80 B.**
- Its three packs (commits 0.346 B, notebooks 1.396 B, stackexchange 9.220 B; Team 1's `tokens_p1536`) hold
  10.96 B. Three reads give 32.89 B. They would need 7.30 reads for 80 B.
- TSAI's "1.4 B" is the code-adjacent cap of this file's first version, not its supply. Code-adjacent was then inside
  the 50% code group, so it got its supply's share of 500 B: 1.437 B. Against 1.4 B of supply, the gap at three reads
  would be 75.8 B (#1433).

**Synthetic text is open with a zero cap.** Its two public rows are listed with cap 0. `proportional_cap_b` shows what
they would get if TSAI counts them; their supply is cosmopedia-v2 29.4 B (b) and finephrase 2,240 B (d). The third row
is a TSAI-only restricted source (`en-nemotroncc-synth`).

**Indic is 16.52 B short, as before.** gu, ml, or and sa need more than 3 reads. TSAI decides between:
- more reads for these four;
- moving the 16.5 B to languages with room inside the 8% (hi 0.16 reads, bn 0.38, ta 0.50, te 0.60, kn 0.79);
- lower shares for them.

This file applies none of them.

**Repeat limits, for later stages.** A source is read at most 3 times in all of pre-training (TSAI to G6, 28 Nov:
"3 repeats" = 3 reads in total), and a dataset at most 4 epochs. In the first 1T they do not bind for web, math,
science, code and synthetic code (0.02 to 0.22 reads, counting the (d) estimates). They do bind for code-adjacent and
for gu, ml, or and sa. Their caps here use all 3 reads, so nothing of them is left for the rest of pre-training. A
later stage's caps must subtract the reads used here (`reads_in_first_1t`).

**The 12 R8 rows** (Stage 1 plan, Admin in G2 4 Dec):
- **(b), Team 1's #959 rates:** opc-annealing, open-web-math, cosmopedia-v2 and peS2o.
- **(d), the family's rate:** stack-v3, swallow-code-v2, Ling-Coder SQA, swallow-math-v2 and finephrase.
- **TSAI-only restricted sources** (`code-nemotron-code-v2`, `code-nemotron-cc-code`, `math-nemotron-cc-math`): pack code only.

A measured p1536 count replaces an estimate in `supply`.

## Next to Team 1's #1433 (`lanes.csv`, merged)

| Lane | Demand (B) | Cap here (public + left for TSAI) | #1433 3-read upper | Shortfall here | #1433 3-read gap |
|---|---:|---:|---:|---:|---:|
| code | 350.00 | 350.00 | 255.61 | 0.00 | 94.39 |
| synthetic-code | 70.00 | 70.00 | 0.00 | 0.00 | 70.00 |
| code-adjacent | 80.00 | 32.89 | 4.20 | 47.11 | 75.80 |
| math | 100.00 | 100.00 | 100.00 | 0.00 | 0.00 |
| web | 220.00 | 220.00 | 220.00 | 0.00 | 0.00 |
| synthetic-text | 50.00 | 0.00 | 0.00 | 50.00 | 50.00 |
| science | 50.00 | 50.00 | 50.00 | 0.00 | 0.00 |
| indic | 80.00 | 63.48 | 63.48 | 16.52 | 16.52 |

The method is the same (three reads in total). The supply here has rows #1433 does not count as known supply:
- **code:** the (d) estimate for stack-v3 (2,203.63 B) and a TSAI-only restricted source (`code-nemotron-cc-code`).
  #1433 counts opc-annealing's 0.9 B algorithmic part in real code; here it is in synthetic code.
- **synthetic code:** #1433 counts none of its four R8 rows: three are (d) estimates, and opc-annealing
  (6.40 B, (b)) has a pending generator check.
- **code-adjacent:** 10.96 B here, 1.40 B (TSAI's figure) there. #1433 has the 10.96 B as "disputed inventory", with
  the same 47.11 B gap.
- **math:** a TSAI-only restricted source (`math-nemotron-cc-math`), swallow-math-v2 (38.84 B, (d)) and open-web-math
  (13.12 B). The cap is the same.
- **web:** two TSAI-only restricted sources (`en-dclm`, `en-nemotroncc`), both staging-blocked. The cap is the same.

So the caps differ only where #1433 leaves R8 rows out. Without them, real code is 94.39 B short and synthetic code
70 B.

## For TSAI to decide

1. Do the R8 (d) estimates count as supply? With them, code and synthetic code are not short. Without them, they are
   94.39 B and 70 B short (#1433).
2. The lane of swallow-code-v2 and opc-annealing (synthetic code here; #1433 leaves both open).
3. Code-adjacent, 47.11 B short at three reads: more reads, another source (#1433 lists CommitPack full as a
   candidate), or a lower share.
4. Synthetic text: which rows count toward it (zero cap until then).
5. Indic, 16.52 B short (above).
6. The caps of the 12 TSAI-only restricted sources (the Result table gives what each lane leaves for them).

## Read before using

- **Overlap.** The web lane's sources share Common Crawl text (fineweb-edu and two TSAI-only restricted sources,
  `en-dclm` and `en-nemotroncc`). With 2% of each source read, this does not move a cap. The global dedup drop list
  removes repeated documents.
- **TSAI-only restricted sources** (12 rows) show their pack code only, with counts and caps blank, as TSAI ruled on
  #1433 (4 Dec). TSAI's worker reads them and TSAI sets their caps.
- **The estimates (d)** are rates, not counts.

| Input | File | sha256 |
|---|---|---|
| source list | `teams/02-data-b/supply/source_list_v1.csv` | `2e0af747658032abae6362bfe892fb459783176a75360677e727f7a568bd37bb` |
| lane shares | `teams/02-data-b/supply/lane_shares_1t_v1.csv` | `5cb585a9cc4333e8deb3580fd35e166fba3b11bd40fdd37b7dc22b802f18f5dd` |
| Indic split | `teams/02-data-b/mix/indic_share_v2.csv` | `1e1ecc1637a75a8191dc8a1817af0b8f717c0a5db8b59d3b188e0bf3477fa504` |
| Team 1 dataset list | `teams/01-data-a/supply/dataset_list.csv` | `f07e101da34152c17e6c548ffd8e43b04d4d7bf051b2d1d8f439b269811023d5` |
| Team 1 new sources | `teams/01-data-a/supply/new_sources_preliminary.csv` | `effbcf6f8442b2ac10efd1eaca41d6a3e938e442299b1851ce6c9b5451f6863f` |
| Team 1 #1433 lanes | `teams/01-data-a/mix/first_1t_supply_gap/lanes.csv` | `60d73386b45d3544390ad972bd3460645f5dc346f5e0bc66f183af0331236a5d` |

Run on upstream main `a6878106`.
