# G1 first-1T supply gap

The 4 December ruling identifies 1.4B code-adjacent tokens against 80B demand and leaves synthetic text open against 50B demand. At three total reads these gaps are **75.8B** and **50B**. The fixed Indic split leaves **16.52B** unfilled even though the combined Indic inventory exceeds 80B. [TSAI review on #1406](https://github.com/theschoolofai/era-v5-lab/pull/1406#pullrequestreview-6192080031) · [Indic split approval](https://github.com/theschoolofai/era-v5-lab/pull/1094#pullrequestreview-6115046360)

## Demand and quantified supply

TSAI permits at most **three repeats per source** and **four epochs per dataset**. In this report the three-read scenario is the first pass plus **two repeats**. Three repeats would mean **four total reads**, the policy ceiling. Against known supply, real code (4.11 reads), code-adjacent (57.14), Gujarati (5.31), Odia (12.74), and Sanskrit (114.83) exceed both limits. Malayalam (3.20) exceeds the scenario and fits the policy ceiling. Synthetic code remains unquantified and synthetic text has a zero cap. [TSAI review on #1433](https://github.com/theschoolofai/era-v5-lab/pull/1433#pullrequestreview-6197964653)

All quantities are billions of tokens. Caps are limited by demand and the stated read count. Gaps are against quantified supply. Full-source estimates use raw p1536 estimates, subject to cleaning, overlap, worker access and final cap approval.

| Lane | Demand | Known supply | 1-read cap | 1-read gap | 3-read upper bound | 3-read gap | Required reads | Read limit |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Real code | 350 | 85.20 | 85.20 | 264.80 | 255.61 | 94.39 | 4.11 | Over policy and scenario |
| Synthetic code | 70 | 0 quantified | 0 | 70 | 0 | 70 | Unknown | Unquantified |
| Code-adjacent | 80 | 1.40 per TSAI | 1.40 | 78.60 | 4.20 | 75.80 | 57.14 | Over policy and scenario |
| Real web text | 220 | 1,542.98 | 220 | 0 | 220 | 0 | 0.14 | Within both |
| Synthetic text | 50 | 0 per TSAI | 0 | 50 | 0 | 50 | Open | Zero cap |
| Math | 100 | 219.40 | 100 | 0 | 100 | 0 | 0.46 | Within both |
| Science | 50 | 1,269.15 | 50 | 0 | 50 | 0 | 0.04 | Within both |
| Indic | 80 | 144.07 | 52.80 | 27.20 | 63.48 | 16.52 | Per language | See language breakdown |
| **Total** | **1,000** | | **509.40** | **490.60** | **693.29** | **306.71** | | |

- **Code-adjacent.** The three B1 and G2 inventory packs match by pin and config. B1 estimates 0.346B for CommitPackFT, 1.396B for Kaggle notebooks and 9.220B for Stack Exchange. Together they would leave 69.04B at one read and 47.11B at three. The ruling gives no pack breakdown for its 1.4B figure. Use that figure for the ruling scenario and ask G2/TSAI to reconcile it against the three packs before assigning source caps.
- **Code.** Six packs for TSAI-only restricted sources account for 84.30B of the 85.20B real-code estimate. The shared estimate comes from the pinned 0.9B OPC algorithmic subset. Its 5.5B synthetic sibling has an unresolved generator check. Swallow's selected auto-format variant needs an origin classification. The queued `code-nemotron-code-v2` pack is a TSAI-only restricted source and needs a usable p1536 estimate.
- **Synthetic text.** B1 estimates 29.4B raw p1536 for the pinned R8 Cosmopedia-v2 config. FinePhrase has mixed topics and no matching p1536 count. The staging-blocked `en-nemotroncc-synth` pack is a TSAI-only restricted source. Ask TSAI which R8 configs can count toward this lane.
- **Web, math and science.** Use staged-source FineWeb-Edu as the full-source web estimate. Two overlapping TSAI-only restricted sources remain alternatives. The math estimate includes 10.0B for FineMath-4plus, which was blocked for Corpus-v1 staging. MegaMath alone covers the modeled demand in one read. OpenWebMath and the TSAI-only restricted source `math-nemotron-cc-math` require overlap and scope reconciliation. Count FinePDFs once and add only the pinned peS2o v2 estimate. The FinePDFs estimate includes broad English PDFs.
- **Indic.** One-read deficits are Marathi, Gujarati, Malayalam, Odia and Sanskrit. Three-read deficits are Gujarati 3.61B (5.31 reads needed), Malayalam 0.47B (3.20), Odia 5.81B (12.74), and Sanskrit 6.62B (114.83). The CSV uses the exact B1 p1536 estimates and approved rounded batch weights. G2's ~115 Sanskrit reads uses rounded token counts. The Hindi HPLT row matches release, file count and bytes, with a map hash available only in G2. Removing its 35.69B from the modeled inventory leaves the cap unchanged because Hindi already meets its own demand. The four translated Sangraha packs stay inside Indic. The 29 proposed or held #1223 rows have zero legacy G2 cap and no allocation here. [#1223 download ruling](https://github.com/theschoolofai/era-v5-lab/pull/1223#pullrequestreview-6147822818)

The staged columns count historical Corpus-v1 **train** shards only (3.61B total, 1.48B shared and 2.14B TSAI-only, rounded separately). Code-adjacent has 0.342B in those shards and Indic 0.713B. These are evidence of materialized sample shards. Production readiness, usable full-source yields, per-source budgets and access are separate requirements. The G1 ruling on streamed dedup applies H1/H2 and leaves out H3 (#1415). Neither the raw source sums nor the staged figures establish source-wide deduplicated capacity for this run.

## B2 scenarios

**Accepted incremental B2 supply is zero.** #974 remains held for a bounded-evidence decision, including three unsampled packs and open scope and gold/harm work. #1259 is open and its current head still requires source-specific acceptance, exact-candidate sampling, gold/harm, production-runner enforcement and TSAI authorization. B1's `eligible` column describes a preliminary rule check. #1263 updates licence evidence and leaves the StarCoder2 extras questions open. [#974 TSAI hold](https://github.com/theschoolofai/era-v5-lab/pull/974#issuecomment-7391297051) · [#1259](https://github.com/theschoolofai/era-v5-lab/pull/1259) · [#1263 review](https://github.com/theschoolofai/era-v5-lab/pull/1263#pullrequestreview-6164063188)

The historical coverage ledger is identical on the two reviewed heads. It contains 167 pack rows, 156 pilot executions, 11 blocked rows and zero accepted or production-ready rows. The authorized input ledger stays outside the release files. The join finds one source with a pin discrepancy: B2 pins Dolma to `7f481405` while the preliminary B1 row has no revision. Its token estimate remains blank. The ledger records historical evidence only; the PR discussions cover later bounded pilots and outstanding gates.

The table below shows separate what-if estimates assuming the stated increment survives screening and is usable. Rows can overlap. The machine-readable inventory retains the rest of the preliminary rows, the B2 ranking and source-specific blockers. Unknown estimates and unsupported gap reductions are blank.

| Candidate | Potential increment (B) | Gap reduction at 1 / 3 reads (B) | Condition |
|---|---:|---:|---|

| StarCoder2 compiler IR | 34.1 | 34.1 / 94.39 real code | Unclear licensing and source-code derivation |
| OpenCodeReasoning-2 | 31.3 | 31.3 / 70 synthetic code | Source/stage approval, cleaner and sample limits, Team 10 overlap |
| OPC synthetic component, R8 | 5.5 | 5.5 / 16.5 synthetic code | Already listed in G2; generator check pending |

| CommitPack full | up to 941.854 net of FT | up to 78.6 / 75.8 code-adjacent | Small-sample extrapolation; B1 subtracts FT only, wider overlap and cleaning unresolved |
| Cosmopedia-v2, R8 | 29.4 | 29.4 / 50 synthetic text | TSAI must reconcile R8 listing with current zero cap; validate against prior Cosmopedia |
| FineMath-3plus | 22.4 net of 4plus | 0 / 0 math | Subset overlap removed in B1 ranking; no gap in this model |

Indic candidates are evaluated within their own language. For example, the preliminary 1.8B Sanskrit verified Sangraha estimate could reduce the three-read gap by up to 5.4B before overlap and cleaning. Proposed languages without a current share receive no demand. #1223's proposals, card counts, post-training holds and alternate derivatives contribute zero to the baseline.

## G2 and D6 comparison

- **#1406 head `1fc7fc0e`.** The published 983.5B cap uses five groups, a combined 50% code group and three W1-based placeholders. The imported CSV retains all 79 pack codes. It gives historical caps and supply provenance for shared packs and leaves the restricted cap cells blank. The original Indic cap is 63.484B when summed from the rounded source rows. No eight-lane rerun was available at verification. The current-cap column is blank except for the zero that TSAI explicitly ordered for synthetic text. The lane CSV sums the available shared-pack legacy caps only. The source CSV retains shared caps for mixed or unassigned inputs. [#1406](https://github.com/theschoolofai/era-v5-lab/pull/1406)
- **D6 #1046, head `fe602aeb`, section 13.** W1 splits a 20T proxy scenario into 33.5% English, 29.2% code, 10% code-adjacent, 14.8% math, 4.5% science and 8% Indic. W1s tests a constrained alternative under four reads, including conditional new inventory and CommitPack dedup. It still needs about 258B **additional unique code** tokens and has a 196.3B **unique Indic** gap summed by language in the broadest tier. This report uses first-1T production weights, three total reads and **delivered-token** shortfalls based on the quantified inventory. TSAI's remaining D6 review item was durable hosting of the run evidence. [D6 supply analysis](https://github.com/sourav-dhar/era-v5-lab/blob/fe602aebe6ad3eca47b45e5d7d4f171010f07425/teams/01-data-a/mix/d6_mix_v1.md#13-supply-constrained-alternative-to-w1-959-as-merged-974) · [TSAI D6 review](https://github.com/theschoolofai/era-v5-lab/pull/1046#pullrequestreview-6152586649)

G1/G2 review items are the three code-adjacent pack counts, the synthetic-text R8 scope, missing usable R8 p1536 counts and generator provenance. TSAI needs to resolve the Indic language-specific deficits under the existing read limit, set restricted source caps and decide which B2 evidence can progress toward source acceptance.

## Offline reproduction

Inputs were verified on 4 December 2026 against upstream main `176a6a22cc003dae181334fabb24f93fde74f73b`. G1 B1 is #959 (`7c142847`) plus #1263 (`c8cfa178`). The G2 source list is pinned by its content on main, last changed at `1675dd2e`. The approved Indic split on main last changed at `3d506002`. B2 review heads were #974 `ec2e7b1d` and #1259 `e444f182`. `inputs.sha256` records the full input paths and hashes, including the frozen tokenizer and a release-safe projection of the cap snapshot from #1406.

The script reads the original B2 coverage ledger from the local #974 commit. The #1259 copy has the same bytes. An authorized offline copy can also be supplied with `--b2-coverage`. Both paths verify the pinned SHA-256 before using the input. The ledger stays outside the release files. The generated source tables publish pack codes for TSAI-only restricted sources. Related candidate rows use codes keyed to their position in the pinned B1 inventory.

The tool joins G1 and G2 by pack and checks source identity, revision, config and path selectors. G1 config-level estimates for FineWeb-2 and FinePDFs are carried as bounds where G2 explicitly selects train. Shared legacy rates and card figures are labeled in the source table. In the lane table, zero known supply with unresolved rows means no quantified supply was admitted to the calculation. Supply is summed by language before read caps are applied, and Indic totals sum those language caps. Three reads means three passes in total. Historical samples do not establish usable full-source yields.

From the repository root:

```sh
sha256sum -c teams/01-data-a/mix/first_1t_supply_gap/inputs.sha256
python3 -I teams/01-data-a/mix/first_1t_supply_gap.py
python3 -m unittest discover -s teams/01-data-a/mix -p test_first_1t_supply_gap.py -v
```
