# PRD-3: per-pack readiness and blockers

PRD-3's completion criteria ask for explicit per-pack readiness and blockers. `pack_readiness.csv` gives them for every
pack, in the six gates of the readiness tracker (`readiness_tracker.py`, used by `readiness_gate.py`): the 167 packs of
the readiness baseline and the eight addition packs. It draws only on committed files: B2's decisions, coverage and
additions, and PRD-3 items 1 to 4 (`prd3-metadata-v1`, `prd3-terms-v1`, `prd3-transfers-v1`, `prd3-gold-harm-v1`).

```bash
python3 -I -B teams/01-data-a/onboarding/results/prd3-readiness-v1/build_readiness.py
```

Speed and tests: 0.23 s wall time on one laptop, CPU only; onboarding tests 465 passed. The run log, pins and output
hash are in [jobs/logs/2026-12-03-prd3-item4-coverage](../../../jobs/logs/2026-12-03-prd3-item4-coverage/README.md)
(the first build is in `jobs/logs/2026-12-03-prd3-item4`).

| Status | Meaning |
|---|---|
| BLOCKED | the gate cannot move until a named input exists: access, metadata, a route, a sample or a gold set |
| PENDING | work or a decision is outstanding, and nothing stops it from starting |

No gate is PASS, because no pack has current evidence, so all 175 packs are NOT READY. The gate rejects PENDING and
BLOCKED alike; the difference is only what has to happen first. The five approvals (source selection, acquisition,
cleaner adoption, production execution, training admission) belong to their owners and are not tracked here.

## Result

| Gate | BLOCKED | What blocks it |
|---|---:|---|
| `metadata_terms` | 5 | the four packs without a language and translated QA (item 1); every pack's terms review is PENDING (item 2) |
| `representative_sampling` | 14 | no historical sample (gated data, mixed languages, an unresolved notebook kernel) or manual-gated access |
| `cleaner_reliability` | 11 | no cleaning route proposed (item 3) |
| `gold_harm` | 17 | gold tier 3: no route, incomplete metadata or manual-gated access (item 4) |
| `conversion` | 18 | the 11 historical conversions that were blocked, and the seven additions with no route |
| `dispatch_downstream` | 0 | every pack PENDING: none is in the production pack table |

- **18 packs have at least one BLOCKED gate:** the 11 with a blocked historical conversion (`the-stack-v2-dedup`,
  `stack-edu`, Nemotron code, the unresolved algebraic-stack pack, Dolma, and the six NVIDIA Nemotron-CC-v2 packs,
  translated QA among them) and the seven additions with no route. Their first blocked gate is `metadata_terms` for 5,
  `representative_sampling` for 9 and `cleaner_reliability` for 4.
- **157 packs have no BLOCKED gate,** but every gate is PENDING. For a typical pack, such as a starcoderdata language
  pack on the email-only route, that means: terms review; a 64-row pilot, not a representative sample; a transfer that
  carries no phone, address or secret rules and awaits approval; no gold; pilot conversion only; and no production
  dispatch.
- **Every pack's `gold_harm` is at best PENDING:** no B2 pack has gold (item 4). Its blocker names the proposed tier
  from `../prd3-gold-harm-v1/gold_coverage.csv`: R+T for 132 packs (rerun on existing gold, then a targeted read),
  R+N for 26 (new gold for new cleaning behaviour).

## Columns

For each gate, `<gate>_status` and `<gate>_blockers`; `first_blocked_gate` names the first gate in the tracker's order
that is BLOCKED, and `blocked_gates` counts them. `route` and `gold_tier` come from items 3 and 4.

## Not covered

- Items 1 and 2 read B1's list as this branch holds it. Since the merge of `2ff9f929`, that includes the fixes of
  theschoolofai/era-v5-lab#1263, and the readiness reflects them; the rows built against `7c142847` are in the job logs.
- Blockers are the ones recorded in the files above; a reviewer may still find others.
