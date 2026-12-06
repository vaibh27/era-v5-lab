# PRD-3 item 3, part D: the OpenWebMath second-pass changes, explained

The 1,000-row OpenWebMath pilot (`../openwebmath-pilot/`) left an open finding: with the pinned cleaner `b9e78f73…`,
a second cleaning pass changes 1 retained document under the shared profile, 1 under MegaMath and 2 under FineMath.
This reproduces the pilot, finds the rule behind each change, and shows why it happens. Nothing in the cleaner changes;
what follows is information for the cleaner's and the math rules' owners.

## Reproduction

The pilot's own commands (from commit `fb1aefec`), run on one laptop, CPU only, writing only under the ignored `out/`:

```bash
B2=teams/01-data-a/onboarding
python3 -B "$B2/onboarding.py" --registry "$B2/pilot_sources.json" convert \
  --pack math-openwebmath --input out/b2-input/openwebmath.parquet \
  --input-sha256 18d7ef70a6ef61f09c020950626d7e6e61d1300f3f85beddbd3b3c6801071a41 \
  --format parquet --split train --limit 1000 --part-rows 250 \
  --pipeline-schema --allow-candidate-sample --out out/b2-openwebmath-pilot
python3 -B "$B2/cleaning_trial.py" --pilot out/b2-openwebmath-pilot --out out/b2-owm-trial/cleaning_trial.json
python3 -I -B "$B2/results/prd3-owm-idempotence-v1/diagnose_second_pass.py" --pilot out/b2-openwebmath-pilot
```

The input is the pinned asset `data/train-00000-of-00114-5a023365406cb9c4.parquet` of `open-web-math/open-web-math`
at revision `2467608a`, sha256 `18d7ef70…` (verified). The conversion's manifest has sha256 `143a2cb3…`, the pilot's,
so these are the same 1,000 rows. The trial gives the committed second-pass counts (1, 1, 2), actions and alerts.

`diagnose_second_pass.py` replays each profile rule by rule, as `cleaning_trial.run_rules` does, and for each changed
document records the rule acting on the second pass, whether that rule acts again on its own output, which later
first-pass rule created what it matches, and whether a third pass is stable. `second_pass.json` holds rule IDs,
document IDs and character-class counts, never text.

Speed and tests: conversion 3.04 s, trial 30.37 s and diagnostic 19.14 s wall time on one laptop, CPU only;
onboarding tests 449 passed. The run log, pins and output hash are in
[jobs/logs/2026-12-03-prd3-item3](../../../jobs/logs/2026-12-03-prd3-item3/README.md).

## What causes the four changes

| Profile | Document | Second-pass rule | Cause | Third pass |
|---|---|---|---|---|
| shared, megamath, finemath | `2d83133f…` | DA-D3-005 (fix: one line removed, 25 characters) | rule order: the shared F1 runs after DA-D3-005 and creates what it matches | stable |
| finemath | `c9c13064…` | DA-C3-005 (fix: one sentence cut, 51 characters) | the rule is not idempotent on its own output | stable |

**DA-D3-005 and the shared F1.** DA-D3-005 removes a line when foreign-script characters (CJK, Cyrillic, Indic and
others) are more than half of the line's letters. The document has a heading line naming a corresponding author in
Chinese, followed by an email address. On the first pass the address's Latin letters keep the foreign share just
under half, so DA-D3-005 keeps the line; then F1, which runs last, replaces the address with `<EMAIL>`, which has fewer
letters. On the second pass the share is over half and DA-D3-005 removes the line. One pass keeps a mostly Chinese
line with a masked email; two passes remove it.

**DA-C3-005.** The rule treats a text that ends in a word followed by `...` or `…` as a teaser cut, and cuts it back
to the last full stop before the end. In this document the truncated fragment follows a sentence that itself ends in
`etc...`, so the cut leaves a text ending in `c...`, which the rule again reads as a teaser. A second pass removes
that whole sentence, which is real content; a third pass is stable.

## What this means for PRD-3

- **Neither change comes from the OpenWebMath transfer.** Both are properties of rules that already run in production
  on `math-finemath` (both rules) and `math-megamath` (DA-D3-005), triggered by OpenWebMath content.
- **A single cleaning pass is not affected.** The clean job runs each document once (`pipeline/clean_job.py` calls
  `clean.clean` once per row, and `clean()` runs the family's rules, then the shared F1, the same order as here). The
  difference appears only if cleaned text is cleaned again.
- **DA-C3-005's second pass removes real text,** so cleaning output a second time with the FineMath rules would cost
  content; DA-D3-005's second pass removes a line that is mostly foreign script either way.
- **Whether to change either rule, or the order of F1, is the owners' call.** This measurement records the mechanism;
  it proposes no edit to the cleaner.

## Not covered

- One 1,000-row prefix of one asset; how often each pattern occurs across the source is not measured.
- The pilot uses revision `2467608a`; B2's `b2-open-web-math` pack pins `fde8ef8d`, a different revision.
- The excerpts used to read the two cases stayed on this machine (`--local-excerpts` under `out/`) and are not
  committed.
