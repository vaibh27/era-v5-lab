# Vendored: Team 6's KAS head benchmark (`bench_kas_head.py`)

`bench_kas_head.py` here is a byte-identical copy of Team 6's file. Team 4's referee
(`../check_team6_arms.py`) runs Team 6's own arm builders from it. TSAI's review of #1139 asked for the file to be
landed on main or vendored, so that the referee rows and the arms test can be reproduced from main. Team 6 owns the
file; this folder only holds a copy.

| Item | Value |
|---|---|
| Source | `vaibh27/era-v5-lab`, branch `g6/w5-kas-head-speed`, `teams/06-performance/jobs/bench_kas_head.py` |
| Commit | `626d078ee8771b99840bde59b9ca95dc7346d2d7` (Vaibhav Lohar, 30 Nov 2026, "KAS v2 head-alone benchmark harness") |
| sha256 (LF) | `01827205789d1863d40860b885fc01a1d299064daff51bdd78e7c6874d6b34d2` |
| Raj H on the Team 6 channel, 1 Dec | "bench_kas_head.py on g6/w5-kas-head-speed @ 626d078 is the K1 source of truth" |

Checks on the copy:
- `check_team6_arms.py` refuses to run the vendored copy if its sha256 differs from the value above.
- `tests/test_kas_v2_team6_arms.py` checks the same pin.

The copy is not edited, formatted or linted. Its own `sys.path` set-up assumes it sits in `teams/06-performance/jobs/`,
so `check_team6_arms.load_bench()` puts `teams/06-performance` and Team 4's fold folder on `sys.path` before loading it.
Its imports then resolve to main's `models/`, `perfkit/` and `kernels/`.

When Team 6 lands `bench_kas_head.py` on main, run the referee with `--bench teams/06-performance/jobs/bench_kas_head.py`
and remove this folder. Arms Team 6 adds later, such as the MTP arms, `fold_bf16`, `fold_chunk_v` and fused kernels,
are checked from Team 6's file at its new commit, or from a new vendored copy with its own pin.
