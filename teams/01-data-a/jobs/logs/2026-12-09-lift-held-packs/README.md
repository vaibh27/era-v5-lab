# Held packs lifted: math-finemath and sci-finepdfs (9 Dec 2026)

[#1752](https://github.com/theschoolofai/era-v5-lab/pull/1752) held math-finemath and sci-finepdfs at admission until
a second reader had checked the gold documents that cleaner v1.5 changes or drops, and TSAI had decided. The second
reader's check is on
[#1752](https://github.com/theschoolofai/era-v5-lab/pull/1752#issuecomment-7560149116). No reader labelled a change
as harm:

| Pack | Gold documents | Changed or dropped | Limit | Labelled harm | Unsure |
|---|---|---|---|---|---|
| math-finemath | 86 | 2 | 1 | 0 | 0 |
| sci-finepdfs | 202 | 5 | 2 | 0 | 1 |

[`held_packs_v1.csv`](../../../harmtest/held_packs_v1.csv) now has its header and no rows, so no pack is held. The
file stays: a missing list refuses every admission.

All runs are from the repository root on one laptop, CPU only.

## Registry rebuild

```
cd teams/02-data-b/registry && python3 build_registry.py
```

Wall time 6.9 s ([build_registry.log](build_registry.log)). One row of `source_registry_v1.csv` changes:
`huggingfacetb/finemath` goes back to `active=yes`, with `admitted_packs` `math-finemath` and no admission blocker.
The file is byte for byte the one before #1752. The FinePDFs row does not change: its decision is RESERVE, so the gate
still refuses sci-finepdfs.

## Tests

```
python3 -m pytest -q -p no:cacheprovider teams/02-data-b/registry/tests teams/02-data-b/pipeline/test_queue_admission_v3.py teams/02-data-b/pipeline/test_queue_limits.py teams/02-data-b/pipeline/test_pilot_cap_v4.py teams/02-data-b/pipeline/test_stream_v1.py teams/01-data-a/spec_v1_5/tests/test_audit_v2_c.py
```

382 passed, 1 failed, 12 subtests passed, wall time 142.0 s ([tests.txt](tests.txt)). The failure is
`test_stream_v1.py::WorkerLoss::test_sigkill_of_the_worker_ends_the_stage_and_its_descendant_and_stops_all_writes`,
which this change does not touch. Run alone 10 times, it passed 8 times and failed 2 times
([sigkill_test_x10.txt](sigkill_test_x10.txt)). The test waits for the worker's `.pid` files, not for `child.log`, so
the kill can come before the child has opened its log.

`test_held_packs.py`:

- From this branch, on main's files: 1 failed (`test_the_9_dec_gold_holds_are_lifted`), 7 passed. On this branch:
  8 passed ([test_held_packs_main_vs_branch.txt](test_held_packs_main_vs_branch.txt)).
- With the list emptied and the registry not yet rebuilt, the agreement test fails and names `huggingfacetb/finemath`
  ([tests_before_rebuild.txt](tests_before_rebuild.txt); 7 tests, before the lift test was added).

## End to end: a queue for math-finemath is admitted

```
python3 teams/02-data-b/pipeline/stream_v1.py make-queue --source-list teams/02-data-b/supply/source_list_v1_files_math.csv --pack math-finemath --registry teams/02-data-b/registry/source_registry_v1.csv --lanes teams/02-data-b/supply/source_list_v1_caps_1t.csv --out <scratch>/q_finemath.json
```

Exit code 0, wall time 0.52 s ([make_queue_finemath.log](make_queue_finemath.log)):

```
registry: pack math-finemath: kept 64 file(s), 18,365,184,633 bytes, ceiling none (CORE)
wrote <scratch>/q_finemath.json: 64 parts, 64 files; worker class: shared 64; lanes: math
```

With `--split-bytes` and `--piece-bytes` at 0, make-queue reads no file over the network. Nothing is downloaded.

## Holding a pack again

Add its row to `held_packs_v1.csv`, rebuild the registry, and run the tests above.
