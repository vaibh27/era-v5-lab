# Held packs: math-finemath and sci-finepdfs held at admission (9 Dec 2026)

TSAI's ruling of 9 Dec 2026: math-finemath and sci-finepdfs stay out of the stage mix until a second reader has
checked the gold documents that cleaner v1.5 changes or drops, and TSAI has decided. The v1.5 preflight records the
failures ([harm.txt](../2026-12-07-v15-preflight/harm.txt)):

| Pack | Gold documents | Changed or dropped | Limit |
|---|---|---|---|
| math-finemath | 86 | 2 | 1 |
| sci-finepdfs | 202 | 5 | 2 |

[`held_packs_v1.csv`](../../../harmtest/held_packs_v1.csv) lists both packs. Team 2's admission gate
(`teams/02-data-b/registry/admission.py`) refuses a held pack, and the registry build applies the same list.

All runs are from the repository root on one laptop, CPU only.

## Registry rebuild

```
cd teams/02-data-b/registry && python3 build_registry.py
```

Wall time 10.6 s ([build_registry.log](build_registry.log)). One row of `source_registry_v1.csv` changes:
`huggingfacetb/finemath` goes from `active=yes` to `active=no`, its `admitted_packs` is empty, and its
`admission_blockers` gives the hold. The FinePDFs row is RESERVE, so the registry build does not compute its
admission columns; the gate still refuses it.

## Tests

```
python3 -m pytest -q -p no:cacheprovider teams/02-data-b/registry/tests teams/02-data-b/pipeline/test_queue_admission_v3.py teams/02-data-b/pipeline/test_queue_limits.py teams/02-data-b/pipeline/test_pilot_cap_v4.py teams/02-data-b/pipeline/test_stream_v1.py teams/01-data-a/spec_v1_5/tests/test_audit_v2_c.py
```

374 passed, 12 subtests passed, wall time 137.1 s ([tests.txt](tests.txt)).

## End to end: a queue for math-finemath is refused

```
python3 teams/02-data-b/pipeline/stream_v1.py make-queue --source-list teams/02-data-b/supply/source_list_v1_files_math.csv --pack math-finemath --registry teams/02-data-b/registry/source_registry_v1.csv --lanes teams/02-data-b/supply/source_list_v1_caps_1t.csv --out <scratch>/q_finemath.json
```

Exit code 2, wall time 0.19 s, no queue file written ([make_queue_finemath.log](make_queue_finemath.log)):

```
refused: admission refused: pack math-finemath: dataset huggingfacetb/finemath is active='no'; held by Data A: gold harm test over the limit: cleaner v1.5 changes or drops 2 of 86 gold documents, the limit is 1 (jobs/logs/2026-12-07-v15-preflight/harm.txt)
```

The refusal comes at the admission precheck, before any download, ledger entry or queue file.

## Lifting a hold

Delete the pack's row from `held_packs_v1.csv`, rebuild the registry, and run the tests above.
