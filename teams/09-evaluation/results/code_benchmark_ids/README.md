# Code benchmark problem IDs, for excluding eval problems from a training pool

Team 10's `build_code_topup.py --exclude-problem-ids` takes a whitespace-separated list of keys and drops a
`code_contests` task when any of its keys match (`screen_reason`, reason `excluded_benchmark_id`). A task's keys are
`_problem_keys()`: the task id plus `"<cf_contest_id><cf_index>"`, `"<cf_contest_id>/<cf_index>"`,
`"<cf_contest_id>_<cf_index>"`.

These files are generated from the fingerprint set itself, so they cannot drift from what F2 checks.

`tanmays369`, 30 Nov 2026. Revisions read from `teams/09-evaluation/decontam/benchmarks.toml` (v3).

## Files

| File | What | sha256 |
|---|---|---|
| `codeforces_exclude_ids.txt` | **The file to pass to `--exclude-problem-ids`** for Codeforces. 1,431 keys over 477 ids in all three accepted key forms. | `8c915f6e34c65ee7ffbd7e5770547790996d128f2edf2a7c11b1ae52697e7d31` |
| `codeforces_problem_ids.tsv` | The same 477 as bare `<contest><index>`. **sha256 is identical to Rahul's `cf_benchmark_ids.txt`.** | `e2c5720b75ebfce85e1ac1dbe2e22265189eda5bc15e55130cc609f5603c3881` |
| `livecodebench_atcoder_contests.txt` | **602 AtCoder items → 114 distinct contest ids** (`abc301`, `arc181`, …). These need excluding too; see below. | `1847d88c8139c557acc3f3d35975ac3591d0d0860a5c8bc8a6047f21fbeda98e` |
| `livecodebench_platforms.tsv` | Per-platform counts and what each means for a `code_contests` exclusion. | `219d3ce0321433af080f70390984dc477ade575b142997972e8c9e44df1358ad` |

## The two code benchmarks in our eval plan

### `open-r1/codeforces` — 468 problems, 64 contests

Pinned `fbe3f6e903ee854eec2e69e9d96d0306cde59baf`, split `test`. Refs are `codeforces:test:<contest>/<problem>`,
e.g. `codeforces:test:2009/D`; **468 of 468 parse, 0 off-grammar.** Contests run **1993–2067**.

### `livecodebench/code_generation_lite` — 1,055 items on three platforms

LiveCodeBench carries a `platform` field. Read on **all six published files** (`test.jsonl`, `test2`–`test6`):

| Platform | Items in our set | ID shape | In `code_contests`? |
|---|---:|---|---|
| **AtCoder** | **602** | `abc<contest>_<letter>`, `arc<contest>_<letter>` | **yes** — `source=5` |
| **LeetCode** | **444** | bare number, e.g. `3708` | no |
| **Codeforces** | **9** | `<contest>_<LETTER>`, e.g. `1873_A` | **yes** — `source=2` |

**Verified from the `platform` field, not by pattern-matching ids:**

| File | Rows | atcoder | codeforces | leetcode |
|---|---:|---:|---:|---:|
| `test.jsonl` | 283 | 93 | **9** | 181 |
| `test2.jsonl` | 30 | 30 | 0 | 0 |
| `test3.jsonl` | 33 | 33 | 0 | 0 |
| `test4.jsonl` | 8 | 8 | 0 | 0 |
| `test5.jsonl` | 20 | 20 | 0 | 0 |
| `test6.jsonl` | 175 | 112 | 0 | 63 |

> **This table was wrong in three earlier revisions.** It said `447 codeforces / 0 atcoder`, then `453 codeforces`,
> then `0 codeforces` — the last because I had read only `test2`–`test6` and not `test.jsonl`, which is where all
> **9** Codeforces items live. TSAI and Rahul each caught a version of this. **The lesson: the `platform` field is
> authoritative and `test.jsonl` is not optional** — it holds 283 of the rows.

## What `code_contests` actually contains

From its dataset card, the `source` field is `CODECHEF` 1, `CODEFORCES` 2, `HACKEREARTH` 3, `CODEJAM` 4,
**`ATCODER` 5**, `AIZU` 6. Counted across 6 of the 39 train parquets (2,052 rows):

| Source | Rows | Share |
|---|---:|---:|
| CODEFORCES (2) | 1,225 | 59.7 % |
| AIZU (6) | 320 | 15.6 % |
| **ATCODER (5)** | **199** | **9.7 %** |
| HACKEREARTH (3) | 188 | 9.2 % |
| CODECHEF (1) | 120 | 5.8 % |

**So `code_contests` is 60 % Codeforces and 10 % AtCoder.** That means **LiveCodeBench's 602 AtCoder items are a real
exposure** and belong in the exclusion — an earlier revision of this file said AtCoder was "not in `code_contests`",
which was wrong and would have left 57 % of LiveCodeBench unchecked.

## What to pass — and one file that cannot be passed

**Pass this one:**

```
--exclude-problem-ids  codeforces_exclude_ids.txt
```

`codeforces_exclude_ids.txt` covers `open-r1/codeforces` (468) plus the 9 LiveCodeBench Codeforces ids, in all three
key forms `_problem_keys()` builds.

**`livecodebench_atcoder_contests.txt` cannot be used with `--exclude-problem-ids`, and this is checked, not assumed.**

`_problem_keys()` in `build_code_topup.py:212-220` builds only the task id and, when both are present,
`{cf_contest_id}{cf_index}`, `{cf_contest_id}/{cf_index}`, `{cf_contest_id}_{cf_index}`. **Every AtCoder row in
`code_contests` has `cf_contest_id = 0` and `cf_index = ''`** (verified: 137 of 137 AtCoder rows in 4 of the 39 train
parquets), so those three forms collapse to nothing and the only key left is the task id. An id of the form
`abc301` can therefore never match, and passing the file would remove **0 rows while looking like coverage**.

Measured overlap, so the number is on record rather than predicted:

| Check | Result |
|---|---:|
| AtCoder rows in `code_contests` (4 of 39 train parquets) | 137 |
| Of those, whose task name matches one of LiveCodeBench's 114 contests | **0** |

**So AtCoder is covered by the fingerprint check, not by an id exclusion.** That is the honest position: F2's
`livecodebench` set holds hashes for all 602 AtCoder items and finds them in text; the id list cannot, because
`code_contests` does not carry an AtCoder problem id in a form the builder can match.

**The 444 LeetCode ids need no exclusion at all** — `code_contests` contains no LeetCode problem, so no row can match.

## Reproduction

```bash
# platform counts, all six files
for i in "" 2 3 4 5 6; do
  curl -sL "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test${i}.jsonl"
done
# then count the `platform` field per file (no id pattern-matching)

# AtCoder contest ids from the fingerprint set
cd teams/09-evaluation/decontam
python - <<'PY'
import glob, re
contests = set()
for f in glob.glob('../fingerprints/v3/livecodebench/*.tsv'):
    for line in open(f, errors='replace'):
        if not line.strip():
            continue
        t = line.split('\t')[0].split(':', 2)[2]
        m = re.match(r'^(abc|arc)(\d+)_[a-z]$', t)
        if m:
            contests.add(f'{m.group(1)}{m.group(2)}')
print(len(contests), 'contests')
PY
```

## What this does not claim

- **The AtCoder exclusion is coarse.** Excluding a whole contest removes every problem from it, including ones
  LiveCodeBench does not use. That over-excludes by design; the alternative is matching on problem `cf_index`, which
  AtCoder rows do not carry in the same form.
- **No count is predicted for how many `code_contests` rows the AtCoder list removes.** It has not been run against
  the pool. The Codeforces list was measured and removes 0 because `code_contests`' contest ids stop at 1550 while
  `open-r1/codeforces` starts at 1993.
- **The 9 Codeforces LiveCodeBench ids are real Codeforces problems**, not LeetCode lookalikes. `test.jsonl` says so
  in the `platform` field.
