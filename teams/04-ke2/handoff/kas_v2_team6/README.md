# KAS v2 head in Team 6's stack: check against Team 4's fixture (#856)

Lab 5, Team 4 task: "Give Team 6 the KAS v2 head and the model that goes with it (issue #856)."

Team 6 copied Team 5's KAS v2 head (#717) into `teams/06-performance/models/kas_v2.py` (#967). The V4 body in #995
imports the same module. Team 6's tests compare the copy with Team 5's code. This folder adds the check against Team 4's
own reference: the KAS V2 fixture in `teams/04-ke2/fixtures/kas_v2/` (#765). It also runs on all 131,072 p1536 ids.

**Result: PASS on CPU and on CUDA.**

| Check | Tolerance | Largest difference, CPU / CUDA |
|---|---|---|
| F2, F3: byte grid `M_pos` and codes `K`, 48 fixture tokens, float64 | 1e-10 | 0 / 0 |
| F4: logits, float64 | 1e-10 | 2.2e-16 / 2.2e-16 |
| F5: logits, float32, of each row's largest logit | 1e-5 | 8.7e-8 / 9.3e-8 |
| F6: dropout rescaling with the fixture's mask, float64 | 1e-10 | 2.2e-16 / 2.2e-16 |
| F6b: dropped rows with a derived mask (10 of 48 dropped), float64 / float32 | 1e-10 / 1e-5 | 2.2e-16, 7.2e-8 / 2.2e-16, 6.6e-8 |
| F6c: a mask passed with `keep=` (#1123): the fixture's keep vs `logits_dropped`; the F6b mask vs the README equations, float64 / float32 | 1e-10 / 1e-5 | 2.2e-16; 2.2e-16, 7.2e-8 / 2.2e-16; 2.2e-16, 6.6e-8 |
| D1: gradients of `W_out`, `beta`, `unigram`, `tok_u`, `tok_c` and `h`, float64 / float32, of each tensor's largest | 1e-10 / 1e-5 | 4.2e-16, 2.2e-7 / 2.3e-15, 2.5e-7 |
| T1: `load_kas_table(131072)` vs Team 4's `raw_table_P32.npz` | equal | equal |
| T2: codes for all 131,072 ids, fp32 and bf16 sha256 | equal to the fixture JSON | equal |
| T3: head byte path for all 131,072 ids, float64 / float32 | 1e-10 / 1e-5 | 8.5e-16, 3.6e-7 / 8.9e-16, 2.9e-7 |

Also checked: the codec constants `G` and `Phi` equal the fixture (F1); the head draws one dropout mask of shape (V, 1) per
training forward and none in eval (F6). With a mask passed in (F6c), the head draws none, gives the same bits as the same
mask drawn, and ignores the mask in eval.

## What each check compares with

- F1 to F6 and T2 compare with arrays in the fixture: `M_pos`, `K`, `logits`, `logits_dropped`, and the two full-table
  fingerprints. The tolerances are the fixture's own (`kas_v2_fixture.json`).
- F6b, D1 and T3 compare with the fixture README's equations, computed in float64. The fixture has no reference gradients,
  so D1 compares with autograd of those equations. These three are derived checks.
- Every row of the JSON reports starts with a `reference` label that says what the row is compared with. The F6b, D1 and
  T3 rows say `derived: ...`, and the logs mark them `[derived]`. A test keeps the labels in place.
- P (information only): under the 28 Nov shape rule, the head's 2-D parameters `W_out`, `tok_u` and `tok_c` go to Muon,
  and the 1-D `beta` and `unigram` go to AdamW. The state dict holds only these five parameters; the codec constants are
  not in it.

The fault tests in `teams/04-ke2/tests/test_kas_v2_team6_head.py` show the check fails when the head is wrong. These
faults each fail: `beta` forced to ones, `unigram` removed, two bytes swapped, nothing dropped, the mask shifted by
one id, and a head that ignores a passed mask. The pin test shows that a different pin ends `OVERALL STALE` with exit code 2.

## A note on the fixture

The fixture's `keep` mask keeps all 48 rows. That happens about 8% of the time at p = 0.05 (0.95^48). So
`logits_dropped` tests only the 1/0.95 rescaling, not that a dropped row loses its correction term. F6b covers dropped
rows with a fixed mask that drops every fixture index divisible by 5.

## Scope

This check covers numerical agreement only. It does not time anything. The wiring around the head in Team 6's models (the
chunked loss, the head shared with MTP in #995, the optimizer groups) is listed on #856.

Team 6's 1(b) pin (`4c65fc06`) is cross-checked in [`pin_1b/`](pin_1b/README.md): the head check passes on the pin's
files, and the posted hashes, parameter counts, scored bytes, gradient coverage and first losses check out.

## Run

From the repository root:

```bash
python -I teams/04-ke2/handoff/kas_v2_team6/check_team6_kas_head.py --device cpu --table --out teams/04-ke2/handoff/kas_v2_team6/results/team6_kas_head_cpu.json
python -I teams/04-ke2/handoff/kas_v2_team6/check_team6_kas_head.py --device cuda --table --out teams/04-ke2/handoff/kas_v2_team6/results/team6_kas_head_cuda.json
python -m pytest teams/04-ke2/tests/test_kas_v2_team6_head.py -q          # add KE2_KAS_TEAM6_FULL=1 for T1 to T3
```

Each run takes about 11 s. Without `--table`, it skips T1 to T3 and takes under a second.

The run ends with one `OVERALL` line, and the JSON report has the same word in `status`:

| `OVERALL` | Exit code | Meaning |
|---|---|---|
| `PASS` | 0 | every check passes, on the pinned `kas_v2.py` |
| `FAIL` | 1 | a check fails, whether or not `kas_v2.py` is the pinned file |
| `STALE` | 2 | every check passes, but `kas_v2.py` is not the pinned file, so `results/` describes another version |

The JSON's `pass` is true only for `PASS`.

The check does not use `kronecker_embeddings`. The tests run without it: the team's `tests/conftest.py` skips the
tests that need the package, with the install hint as the reason, and these tests are marked `no_kronecker`.

## When Team 6 changes `kas_v2.py`

The reports in `results/` hold for one version of `teams/06-performance/models/kas_v2.py`. The script pins its sha256
(LF) as `PINNED_TEAM6_SHA256`, and the same value is in the provenance table below. The first row of every report, `P0`,
compares the file with the pin.

When Team 6 changes the file, its sha256 changes. The run then ends `OVERALL STALE` with exit code 2 (or `FAIL`, exit
code 1, if a check also fails), and the pytest test fails, so a stale report cannot pass as current:

1. Rerun both commands under "Run" on the new commit, on CPU and CUDA, with `--table`.
2. If every row except `P0` passes, set `PINNED_TEAM6_SHA256` in `check_team6_kas_head.py` and the hash in the provenance
   table to the new value. Rerun both commands, which now end `OVERALL PASS`, commit those reports, and post the new
   commit on #856.
3. If a check fails, post the failing row and its value on #856, for Team 6 and Team 4, before that version of the head is
   used in a run.

A change to Team 4's fixture is caught separately. The script stops if `kas_v2_fixture.npz` does not match the sha256 in
its JSON, and Team 6's `KASCodec` refuses a fixture with any other hash.

## Provenance

| Item | Value |
|---|---|
| Lab commit of the files under test | `e5f2997b` (main, 1 Dec 2026, after #1123) |
| `teams/06-performance/models/kas_v2.py` | sha256 `6a3b1f6cffbc64eb8fb5fb9926ca747102c9244c4cda814c38f2a7f56e128115` (LF) |
| `kas_v2_fixture.npz` | sha256 `1d77a48ed3fc1e2609dcb9eb91a2036f9ca773613f7a4b4be45d4c198b7cd50f`, the `codec_fixture_sha256` in dry run 2's manifest (#869) |
| `raw_table_P32.npz` | sha256 `e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0`, the `table_file_sha256` in dry run 2's manifest |
| Environment | Python 3.13.5, torch 2.14.1+cu130, numpy 2.5.4; one CUDA GPU |

The script hashes text files with LF line endings, as Git stores them, so a CRLF checkout records the same values.

Pin history:
- `4d1ad1ef…` (#967, 29 Nov).
- `6a3b1f6c…` (#1123, 1 Dec). Team 6 added `KASHead.forward(hidden, keep=None)`, the mask passed in that Team 5
  agreed to on 30 Nov.
  - On the new file, every row except P0 passed before the pin moved, and no earlier row's value changed.
  - F6c was added to check the new path.
  - `pin_1b/` keeps `4d1ad1ef…`, because it checks the file at Team 6's 1(b) commit `4c65fc06`.

## Files

| File | What it is |
|---|---|
| `check_team6_kas_head.py` | the check (P0, F1 to F6c, D1, T1 to T3, P); writes a JSON report |
| `results/team6_kas_head_cpu.json`, `.log` | the CPU run, with `--table` |
| `results/team6_kas_head_cuda.json`, `.log` | the CUDA run, with `--table` |
| `../../tests/test_kas_v2_team6_head.py` | the same check in the test suite, plus the fault tests and the pin test |
| `pin_1b/` | the cross-check of Team 6's 1(b) pin, with its reports |
