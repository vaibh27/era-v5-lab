# B2 gold and harm workflow (PRD-3 item 4, part B)

A proposed, Week 1-style workflow for harm-testing B2 cleaning routes, so that each pack can show the readiness gate a
`gold_harm` PASS. Existing gold comes first and new gold last: every route is first rerun on the gold that already
exists; a route that applies pinned rules unchanged then needs only a targeted read of what it changes; only new or
modified cleaning behaviour gets new gold. It uses Data A's gold rules (`tools/build_gold.py`) and harm rule
(`harmtest/harm_test.py`) unchanged. Which tier each pack gets, and the reading it costs, is in `gold_coverage.csv`
(see [README.md](README.md)); the strategy is set out for TSAI in [gold_strategy_proposal.md](gold_strategy_proposal.md).

## Roles

| Role | Who | Rule |
|---|---|---|
| Author | whoever wrote the route's rules or profile: the B2 profiles and experiments (patilvijay23), the ten routes TEJASKUMAR-REDDY-J authored (his review of `218737cf` records the conflict), and each transferred DA rule's medicine author | never reads or reviews a pack on their own route |
| Reader | two per document | reads the whole document, blind: never sees the other reader's labels, the cleaner's output, or whether the document was changed; at most 100 document reviews per person |
| Reviewer | at least two per pack | re-runs the harm test on the final candidate and signs the report; disjoint from the authors (the gate checks this), and preferably not the pack's readers |
| Owner | patilvijay23 and TSAI | approve the strategy, the tiers, the gold target and the readers before volunteers are asked |

## The three tiers

| Tier | For | Reading | Passes when |
|---|---|---|---|
| R: regression | every pack with a route | none: the route runs on its reference packs' existing gold | the route, and each rule alone, change or drop at most max(1, floor(1% of the reference gold)) |
| T: targeted | unchanged transfers (pinned rules applied as they are) | the documents the route changes in a fresh 500-document sample (50 at most), mixed with 20 unchanged controls per source group | after R, at most max(1, floor(1% of n)) of the n documents both readers mark clean are changed by the route |
| N: new gold | new profiles and modified rules | a fresh sample, read in full, pooled per route, to the gold target (Data A: 200) | after R, the usual harm limit on the new gold |

A pack still blocked (no route, incomplete metadata, manual-gated access) waits until the blocker clears.

## Steps

1. **Approval.** TSAI approves the strategy, the tiers and the reviewer plan, through patilvijay23, before any
   volunteer is asked to read.
2. **Freeze the candidate.** Record the final candidate cleaner and route by sha256. Any change to either sends every
   affected pack back to step 3.
3. **R, regression.** Run the candidate cleaner's `clean()`, under the B2 pack's ID, on every reference pack's
   500-document pack and existing gold, in one run: the gate takes one R report per pack. No reading.
4. **Sample.** For T and N, rebuild a fresh sample from the Hub with the catalog the pack's evidence records and a seed
   no pilot used (the recent pilots used 974), and leave out any document ID already in a pilot's evidence: those rows
   shaped the rules. T samples 500 documents per pack; N draws the same number from each pack of the route until the
   set is big enough. The text stays in the ignored `out/`; only IDs and hashes are committed. `gated-auto` sources
   need their terms accepted on the Hub first.
5. **Reading list.** T: `b2_reading_list.py` runs the route over the sample and lists the changed documents (50 at
   most) and the controls, shuffled, by ID only. N: the whole sample.
6. **Read.** Two readers per document, blind, in Data A's label format: `doc_id,read,verdict,diseases,evidence,hex,note`
   (`read` full or partial, `verdict` clean, fix or drop). Only `doc_id`, `read`, `verdict` and `diseases` are
   committed; `evidence` and `note` can quote the text and stay local. Labels go to
   `teams/01-data-a/onboarding/gold/labels/<pack_id>/<handle>.csv`, because pr-guard accepts `diagnosis/submissions/`
   only for its fixed list of in-mix pack IDs. No reader takes more than 100 documents.
7. **Build gold** with `build_gold.py`'s rules through `b2_gold.py`: a document is gold when two different readers
   each read it in full and marked it clean, with no disease label other than D3; any fix or drop vote, or two
   different labels from one reader, leaves it out.
8. **Harm test** with `b2_harm.py --tier T` or `--tier N`, on the pack's own new gold after the R run: the candidate's
   `clean()`, whole, at `harm_test.py`'s limit. The route rebuilt from item 3's record, rule by rule, is reported as a
   diagnostic and decides nothing. Also proposed: a second pass of `clean()` changes no gold document (item 3 part D
   found two production math rules that do).
9. **Report** one JSON per pack and tier, metadata only, in the gate's shape (`contracts/readiness-gate.md`): `result`,
   `gate: gold_harm`, `tier` (R, T or N), `pack_id`, `implementation_revision`, `cleaner_sha256`,
   `execution_request_sha256`, `authors` and `reviewers` (T and N), `mode`, the gold size, the counts, the limit, and the
   sha256 of each gold file and sample. Every report records the overall gold/harm result as PENDING: the gate accepts
   a pack only with one PASS report for each tier of its approved plan, R+T or R+N (`gold_harm_tiers` in the reviewed
   cleaner-adoption decision), and an R report alone never does. The assessment lists each tier report under the
   pack's `gold_harm` evidence by path and sha256.
10. **Independent review.** Two reviewers re-run steps 3 and 8 against the same hashes and confirm the reports; their
    handles go in `reviewers`. The gate then checks the bindings.

## Acceptance criteria, per pack (proposed)

| Criterion | Passes when |
|---|---|
| Regression | R passes on every reference pack's gold, in one report |
| Reading | every read document read in full by two readers, blind, neither an author of the route; no reader over 100 documents |
| Targeted (T) | harmful changes (gold documents the route changes) at most max(1, floor(1% of n)) |
| New gold (N) | gold at least the approved target; the candidate's `clean()` within the limit |
| Second pass | the route changes no gold document a second time (proposed) |
| Binding | each report names the final cleaner sha256, implementation revision and execution request; any change re-runs it |
| Review | at least two reviewers, none an author |
| Privacy | no document text, evidence or note in any committed file |

## Commands

```bash
B2=teams/01-data-a/onboarding
# R: the candidate's clean() for the B2 pack on its reference packs' existing gold; repeat the three
# --reference-pack/--sample/--gold flags for each reference pack of the route
# The reference set must match the pack’s row in prd3-transfers-v1/rule_transfers.csv.
python3 -I -B "$B2/b2_harm.py" --tier R --pack "$PACK" \
  --reference-pack "$REFERENCE" --sample "$REFERENCE_PARQUET" --gold "teams/01-data-a/gold/${REFERENCE}_gold.csv" \
  --implementation-revision "$REV" --execution-request-sha256 "$REQUEST_SHA256" \
  --cleaner "$CANDIDATE" --cleaner-sha256 "$CANDIDATE_SHA256" --out "$REPORTS/$PACK.gold_harm.R.json"
# sample (T and N)
python3 -B "$B2/stratified_sampling.py" --catalog "$CATALOG" --pack "$PACK" --seed "$SEED" \
  --assets "$ASSETS" --groups "$GROUPS" --rows "$ROWS" --asset-mib "$ASSET_MIB" --total-mib "$TOTAL_MIB" \
  --out "out/b2-gold-sample/$PACK" --evidence "out/b2-gold-sample/$PACK.evidence.json"
# T: the targeted reading list
python3 -I -B "$B2/b2_reading_list.py" --pack "$PACK" --sample "out/b2-gold-sample/$PACK" --seed "$SEED" \
  --out "out/b2-gold-sample/$PACK.reading_list.csv"
# gold, then the harm test on it
python3 -I -B "$B2/b2_gold.py" --pack "$PACK" --target "$TARGET"
python3 -I -B "$B2/b2_harm.py" --tier "$TIER" --pack "$PACK" --sample "out/b2-gold-sample/$PACK" \
  --gold "$B2/gold/${PACK}_gold.csv" --implementation-revision "$REV" --execution-request-sha256 "$REQUEST_SHA256" \
  --authors "$AUTHORS" --reviewers "$REVIEWERS" --cleaner "$CANDIDATE" --cleaner-sha256 "$CANDIDATE_SHA256" \
  --out "$REPORTS/$PACK.gold_harm.$TIER.json"   # TIER is T or N, as the pack's approved plan says
# the gate
python3 "$B2/readiness_gate.py" --request "$REQUEST" --assessment "$ASSESSMENT" --decisions "$DECISIONS" \
  --decisions-sha256 "$DECISIONS_SHA256" --evidence-root "$REPORTS" --stage production
```

`b2_harm.py` exits 0 on PASS, 1 on FAIL and 2 when a gold set is empty, `clean()` errors, or the input is wrong. It
refuses a candidate cleaner with no route for the pack (its `clean()` would keep every document), tier R without a
reference pack or T and N with one, and, for T and N, fewer than two reviewers or a reviewer who is also an author.
The rebuilt route's per-rule results are diagnostics; an experiment route (markup or email) is one function, so it has
none. The 500-document reference packs are the Week 1 diagnosis packs; they are not in the
repository.
