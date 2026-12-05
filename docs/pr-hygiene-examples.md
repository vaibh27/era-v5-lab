# PR hygiene examples

Checked against commits on `theschoolofai/era-v5-lab` `main` from 24 Nov 2026 through 30 Nov 2026. The notes name the file and the rule. They do not repeat the personal path or machine id from the file. The sample output uses dummy values of the same shape.

## 1. Personal path and temp path in a result JSON

- PR: [#995](https://github.com/theschoolofai/era-v5-lab/pull/995), commit `33bacff5` (30 Nov 2026)
- Category: personal path and temporary path
- Location: `teams/06-performance/results/v4_1b/pin_dense_s1234.json` line 168, the `command` string
- Rules: `PERSONAL_PATH` for the `/home/` interpreter path, `TEMP_PATH` for the `/tmp/` output path

```
[FAIL] result.json:1 | PERSONAL_PATH | /home/***
[FAIL] result.json:1 | TEMP_PATH | /tmp/***
```

## 2. Temp path and home path in a job note

- PR: [#973](https://github.com/theschoolofai/era-v5-lab/pull/973), commit `00172bb9` (29 Nov 2026)
- Category: temporary path and personal path
- Location: `teams/01-data-a/jobs/logs/2026-11-28-corpus-v1-validation-policy/README.md` lines 14 and 17
- Rules: `TEMP_PATH` on line 14, `PERSONAL_PATH` on line 17

```
[FAIL] README.md:1 | TEMP_PATH | /tmp/***
[FAIL] README.md:2 | PERSONAL_PATH | /home/***
```

## 3. macOS home path in review evidence

- PR: [#996](https://github.com/theschoolofai/era-v5-lab/pull/996), commit `db0ae974` (29 Nov 2026)
- Category: personal path
- Location: `teams/06-performance/docs/g6_w5_review_evidence/proofs.json` line 214, `shard_root`
- Rule: `PERSONAL_PATH` for a `/Users/` path

```
[FAIL] proofs.json:1 | PERSONAL_PATH | /Users/***
```

## Added checks, from the same week

WSL and Colab paths are personal paths. These two files match. The values below are the dummy shape, not the text in the file.

- PR [#767](https://github.com/theschoolofai/era-v5-lab/pull/767), commit `fb46161e` (24 Nov 2026). `teams/01-data-a/spec_v1_1/results/cleaner/harm_2026_11_23/summary.json` line 8. Rule `PERSONAL_PATH`, a `/mnt/c/Users/` path.
- PR [#891](https://github.com/theschoolofai/era-v5-lab/pull/891), commit `0b24f3b8` (30 Nov 2026). `teams/05-architecture/jobs/evidence/2026-11-30-seq-length-speed/colab-switch/phase1/manifest.json` line 675. Rule `PERSONAL_PATH`, a `/content/` path.

`/private/tmp`, `C:\tmp`, and the secret patterns (AWS key, private key, GitHub token, `sk-` API key, Hugging Face `hf_` token, Google `AIza` key, Slack token) had no match in commits from 24 Nov 2026 through 30 Nov 2026. Those rules are covered by `tests/test_pr_hygiene_check.py` with dummy values. The log prints the kind of secret and a masked email or path. A line that only lists scrub prefixes, such as `"/Users/", "/home/", "/content/"`, is not a finding.

The workflow step is advisory. It edits `.github/workflows/pr-guard.yml`, which the existing path rule blocks for students. TSAI decides whether a finding fails the job before this check is required.
