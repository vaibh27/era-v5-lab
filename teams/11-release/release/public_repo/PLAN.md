# Release plan for the combined public repository

**Date:** 9 Dec 2026
**Owner of this file:** Release

This plan says what the public repository holds: its layout, its licence, its README, and what each team folder becomes. The tool `public_repo.py` checks the plan against main and builds the repository. The list of paths is `layout.json`.

## Source

The public repository is built from the lab repository, `era-v5-lab`, branch `main`. Main is the one code base that TSAI maintains and that students see (TSAI, 5 Dec 2026).

- No file comes from another repository.
- TSAI names the commit of main. The tool takes every file from that commit only: `public_repo.py --commit <sha> --out <folder>`.
- The tool takes files only from `teams/`, plus the README in `root_files`. A path outside `teams/` never goes in by accident.

## What is taken and what is left out

The counts are from main `6ed977c8`.

| Group | Files | Where the reason is |
|---|---:|---|
| Taken: the paths in `layout.json` | 4,007 | What each team folder becomes, below |
| Left out: a hardware name | 40 | `left_out` in `layout.json`, and What stays out for now, below |
| Left out: held back until TSAI decides | 89 | The same |
| Left out: a person's name | 35 | The same |
| Left out: not needed, as the owner team says | 45 | The same |
| Not on the take list | the rest of the 10,994 files in `teams/` | They stay in the lab repository |

The paths outside `teams/` stay in the lab repository:

| Path on main | Why it stays out |
|---|---|
| `README.md` | It tells students how to work in the lab. `combined_readme_v0.md` becomes the public `README.md` |
| `diagnosis/` | The data diagnosis of the students. Its folder names are their accounts |
| `.github/`, `tools/`, `tests/`, `docs/` | The GitHub settings and pull request checks of the lab, with their tests and examples |
| `JOB_REQUEST.md`, `notebooks/` | How a team asks TSAI for a run, and a smoke test of the lab |
| `.gitignore` | A file of the lab repository |

## Layout

- The public repository has `README.md` and `SHA256SUMS` at the top, and the team folders under `teams/`. It gets `LICENSE` and `NOTICE` when TSAI decides.
- Folder names do not change. Code files on main name their paths as `teams/<NN>-<name>/...`, so a new name would break them.
- Only the listed paths go in. Every other path stays in the lab repository. A new file on main outside the list never becomes public by accident.
- The public repository starts from a fresh export, without the git history of the lab repository ([TSAI review](https://github.com/theschoolofai/era-v5-lab/pull/1285)).

## What each team folder becomes

| Team folder | Becomes | What goes in |
|---|---|---|
| `01-data-a` | Cleaning, duplicate removal and the shard writer | `pipeline`, `spec_v1`, `spec_v1_1`, `spec_v1_3`, `spec_v1_4`, `spec_v1_5`, `dedup`, `shards`, `tests`, `mix`, `supply`, `quality`, `harmtest`, `rules`, `data_kinds`, and five tools |
| `02-data-b` | Indian-language rules and the share of each language | `indic_rules`, `mix`, `romanised`, `filters`, `audit`, `supply`, `quality`, `waste`, `pipeline`, `registry` |
| `03-tokenizer` | The frozen tokenizer and its checks | `release`, `harness`, `train`, `v0`, `v1`, `jobs`, `results`, `counts`, `COMPARE.md` |
| `04-ke2` | The output head with its tests, and the converter of .txt sources | `src`, `tests`, `fixtures`, `handoff/kas_v2_fold`, `txt_pieces` |
| `05-architecture` | The model configuration and the training code | `configs`, `harness`, `tests` |
| `06-performance` | The loader and the fast training parts with their tests | `dataio`, `models`, `kernels`, `correctness`, and one job script |
| `07-infrastructure` | Checkpoints, job queue and health checks | `ckpt`, `common`, `queue`, `health`, `launch`, `slurm`, `metrics`, `adr`, `jobs/restore_test` |
| `08-monitoring` | Dashboards and alarms | `alarms`, `clickhouse`, `grafana`, `metrics_logger`, `metrics` |
| `09-evaluation` | The benchmark check of the training text and the checkpoint scorer | `decontam`, `fingerprints`, `harness_lab`, `harness`, `val_bpb` |
| `10-post-training` | Tuning code (SFT, RL, Deletion Tuning), the RL verifiers, the chat format, the post-training benchmark and the licence table | `sft`, `rl-loop`, `rl`, `rl-data`, `dt`, `capstone`, `eval`, `chat-format`, `special-tokens`, `licences`, `tests`. `rl-loop` has no trainer until the held-back files return |
| `11-release` | Style checker and the public texts | `style`, `checks`, `model_card`, `release` |
| `12-quantization` | Quantization, export and the Ollama path | `scripts`, `ollama`, `tokenizer`, `quantize` |

`layout.json` also takes seven single files that the README names, and names the five tools and the job script of Performance. Each team lead confirms the row of the team, or sends a change. Main is the code base that TSAI maintains, so these rows are the build.

## What stays out for now

The checker fails, and builds nothing, when a file that goes in breaks one of these two rules ([TSAI review](https://github.com/theschoolofai/era-v5-lab/pull/1285#pullrequestreview-6171124889)):

| Rule | What the checker looks for | Files left out | They come back when |
|---|---|---|---|
| No hardware names | GPU and CPU model names, laptop names and cloud machine types, in every file | 40 | The owner team writes the hardware type only |
| The KAS head code is held back | The name in a path, and code that defines or uses the parts of the head | 88 | TSAI decides |

The checker also finds a short GPU name without a word such as GPU next to it. 15 files use the same short word for a test or a task. `layout.json` lists them under `short_words`, and the checker still looks for every other hardware name in them.

Two files of KE2 came back on 9 Dec 2026, because KE2 now writes the hardware type only ([#1734](https://github.com/theschoolofai/era-v5-lab/pull/1734)). The third, `src/arch/screen_arch.py`, gives details of the model design, so it is held back until TSAI decides ([TSAI review](https://github.com/theschoolofai/era-v5-lab/pull/1754#issuecomment-7556150607)). The head rule does not catch it, so 89 files are held back in all.

`layout.json` lists each file. A new file that breaks a rule makes the checker fail until it is fixed or listed. The second rule also holds back code that only uses the head, such as `train_week2.py`. So the public repository does not train a model before the decision. TSAI may narrow the rule in `layout.json`.

35 more files stay out because they name a person. Public text names teams only. Release found them by hand, so a new one does not make the checker fail.

The checker also fails on an access key, a private key, a signed link or an e-mail address.

45 pilot and evidence files of Post-training stay out, as the team asked.

Compiled Python files never go in.

A file over 5 MB also makes the checker fail. One file is allowed by name: `teams/03-tokenizer/release/tokenizer.json`. The checker compares its sha256 with the one in `layout.json`, which is the frozen p1536 ([TSAI comment](https://github.com/theschoolofai/era-v5-lab/pull/1285#issuecomment-7381852156)).

## Licence

TSAI decides the licence of the code. Main has no `LICENSE` file today. Four files hold code of others, and their notices must stay:

| File | Notice in the file |
|---|---|
| `teams/06-performance/kernels/triton_cce.py` | Apple, with its own licence text |
| `teams/06-performance/kernels/triton_liger.py` | LinkedIn, BSD 2-Clause |
| `teams/06-performance/models/optim.py` | nanochat, MIT |
| `teams/10-post-training/dt/mask.py` | agentic learning ai lab, MIT. The licence text is in `dt/LICENSE.upstream` |

Release found these by a search for licence words. Each team confirms that its folder has no other code of others. `NOTICE` then lists them. The licences of the data are in `teams/10-post-training/licences/licence_table.md`, and those of the model are TSAI's decision.

## README

`combined_readme_v0.md` becomes `README.md`. The tool checks that every path it names is in the public repository.

## Before TSAI publishes

| What is left | Owner |
|---|---|
| The licence of the code, and where the repository is published | TSAI |
| Confirm the row of the team folder. Data B ([comment](https://github.com/theschoolofai/era-v5-lab/pull/1285#issuecomment-7382599146)) and Data A ([comment](https://github.com/theschoolofai/era-v5-lab/pull/1285#issuecomment-7383779609)) confirmed theirs. So did Tokenizer, Post-training ([comment](https://github.com/theschoolofai/era-v5-lab/pull/1285#issuecomment-7385581815)) and Evaluation ([comment](https://github.com/theschoolofai/era-v5-lab/pull/1285#issuecomment-7404736115)) | Each other team lead |
| Names of people: remove them, or leave the files out | The owner teams in `layout.json` |
| Hardware names: write the type only | The owner teams in `layout.json` |
| The held-back head: which files come in | TSAI, KE2 |
| Data A's data card, when it is approved, and `onboarding`, after #974 | Data A, Release |
| Tests that fail in the built folder: see below | Data B, Monitoring, Evaluation, Post-training, Release |
| Paths that kept code names and the list leaves out: take them in, or say that they are not needed | Each owner team |
| Kept code that imports a module that stays out: bring the module in, or leave the file out. See below | Each owner team |
| The placeholders of the README | The teams that the README names |

Run `public_repo.py --list` for the file names. The tool does not judge the text of a file.

The scrub list, `teams/11-release/records/public_repo_scrub_list.md`, names each file to clean, what to clean, its line and its owner team. It covers hardware names, names of people, machine names, account ids and ARNs, IST time stamps and home folder names. It gives a rule and a count for run results. `public_repo.py --scrub <file>` writes it, with the patterns in `scrub_patterns.json`. Both stay in the lab repository, because they name people and machines.

## How it is built and tested

- Every file comes from one commit, so a change that is not committed never goes in. `SOURCE_COMMIT` records the commit and the sha256 of the list.
- `public_repo.py --list` checks main and writes nothing. It fails unless these are 0: layout problems, hardware names, held-back files, large files, and keys, signed links and e-mail addresses.
- `--list` also lists each kept Python file that imports a module that stays out. Such a file stops with an import error in the public repository. This list does not make the checker fail, because the owner team decides each file.
- `--out` builds only when the check passes. Otherwise it prints "not built".
- `--smoke` runs on a copy of the built folder. Every Python file must compile, and the commands in `layout.json` must pass.
- Release also ran tests of four other folders in the built folder on 3 Dec 2026. Some fail there:

| Tests in the built folder | Passed | Failed |
|---|---|---|
| `02-data-b/quality` | 102 | 1 |
| `08-monitoring/alarms` | 258 | 4 |
| `09-evaluation/decontam` | 188 | 4 |
| `10-post-training/tests`, two files | 10 | 5 |

The first three pass in full on main, so they need files that stay out. They join the smoke tests when those files come in.

On main `6ed977c8`, 205 kept Python files import a module that stays out:

| Team folder | Files |
|---|---:|
| `05-architecture` | 67 |
| `10-post-training` | 66 |
| `06-performance` | 30 |
| `04-ke2` | 22 |
| `09-evaluation` | 8 |
| `12-quantization` | 4 |
| `02-data-b` | 3 |
| `01-data-a` | 2 |
| `07-infrastructure` | 2 |
| `08-monitoring` | 1 |

Most of them import held-back code, such as `train_week2.py`, `week2/model.py` or Performance's `models/gpt.py`. Others import a folder that the take list leaves out, such as most of Performance's `perfkit`. The check matches the names of modules, so the owner team confirms each file. It skips an import in a try block that goes on without the module.

When a kept package is there, the check also looks for each module under it that the import names, such as `models.gpt`. Before 9 Dec 2026 it looked only at the package, so the old count of 159 left out such files.

Performance keeps three files of `perfkit`: `__init__.py`, `regions.py` and `timer.py`. Nine runtime files in `models` and `kernels` import `perfkit`. The eight that go in need only these ([#1700](https://github.com/theschoolofai/era-v5-lab/pull/1700#issuecomment-7544146852)). The ninth, `models/gpt.py`, is held back until TSAI decides. TSAI decides whether the rest of `perfkit`, the benchmark harness, goes in.
