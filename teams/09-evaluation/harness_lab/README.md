# harness_lab: score a lab checkpoint, write eval-mini v1

`run_lab_ckpt.py` takes the folder of a run in the checkpoint store and writes one eval-mini v1 file
(`../results/eval_mini_v1_schema.md`, section 6).

Steps it does: read `latest.json` (or the `commits.jsonl` line of `--step`) -> read `MANIFEST.json` ->
`export_safetensors()` (Team 7; checks sha256 of every file and the probe-loss bits) -> score -> build the v1 records ->
`check(doc, 0)` from `results/convert_v0_to_v1.py` -> write the file (byte-identical on a rerun).

```bash
python teams/07-infrastructure/jobs/restore_test/restore_test.py          # makes the CPU test store
python teams/09-evaluation/harness_lab/run_lab_ckpt.py \
    --run-dir teams/07-infrastructure/jobs/restore_test/out/ckpt_store/b
```

CPU log: `logs/cpu_test.log`. Needs torch >= 2.14.1, safetensors, and the pinned `kronecker-embeddings`
(`teams/04-ke2/src/requirements.txt`).

## Scorers

`--scorer smoke` scores Team 5's tiny MoE (a pipeline test, not an eval-mini task). `--scorer <module>:<function>`
loads a real scorer; the arguments `run_lab_ckpt.py` does not know go to it. The contract is in the docstring of
`run_lab_ckpt.py`: the scorer builds the model, gives the probe for the export check, and returns the record fields.

`lm_eval_lab:team5` (`lm_eval_lab.py`) is eval-mini on a Team 5 `LanguageModel` (`week2/model.py`), the model class
dry run 1 trains. The task list, items and seeds are `eval_lab_v1.yaml`:

| Tier | `--tier` | Tasks | Items | Requests | Use |
|---|---|---|---|---|---|
| A | `A` | `mmlu` 0-shot, first 10 per subject; `milu_Hindi`, `milu_Telugu`, `milu_Tamil`, `milu_Bengali` 5-shot, eval-mini spec items | 970 | 3,880 | the freeze set, every checkpoint (`results/config_freeze_proposal.md` section 6.2) |
| B | `B` | `arc_challenge` 0-shot first 500; `hellaswag` 0-shot first 400; `leaderboard_mmlu_pro` 5-shot, 300 spec items; `belebele_hin_Deva`, `belebele_tel_Telu`, `belebele_tam_Taml` 5-shot, 100 spec items each | 1,500 | 7,617 | diagnostics, every 10th checkpoint (TSAI on #357); each number labelled "diagnostic, not cleared for contamination" |

```bash
python teams/09-evaluation/harness_lab/run_lab_ckpt.py --run-dir <remote_root>/<run_id> --step <N> --device cuda \
    --scorer lm_eval_lab:team5 --model-config <arm.yaml | run manifest.json | model.json> \
    --tokenizer <tokenizer.json> --tokenizer-sha256 <sha256> --byte-table <raw table .npz> \
    --tier A --max-batch-tokens 16384 --hf-home <HF cache> --offline
```

- **Model:** built by Team 5's own code from `--model-config`; Team 7's export checks every file's sha256 and the
  strict key list against it, so a config with other shapes stops at the export. A setting that changes no shape (for
  example `rope_theta`) loads cleanly, so it is checked against the run's `manifest.json` (below). The probe is
  `probe_loss` (next-token loss on a fixed seeded batch); the export compares it only with bits saved on the same device
  class (a GPU-trained checkpoint exported on CPU is checked by file sha256 and keys).
- **Byte table:** `--byte-table` is Team 4's raw `.npz` (p1536) or a folder with a dictionary's plain byte table (the
  final dictionary, #1510), which Team 5's Artifacts reads since #1528. A folder needs `--duplicate-rows <its
  duplicate_rows.tsv>` and `--pos-dim <the model's ke_max_pos>`; an `.npz` takes neither; neither has a default (TSAI's
  rule of 6 Dec). The flags are in `table_args.py`; `minibench_lab.py` (and `minibench_gguf.py`), `rollout_scorer.py`
  (it passes them to `minibench_lab.py`) and `verify_bpb_scorer.py` take them too. A folder is named by Team 5's
  `table_file_sha256` (the sha256 of its `byte_table.sha256` text) and `duplicate_rows_sha256`; the run manifest's pins
  are compared with both, and a run that records no `duplicate_rows_sha256` gets a "not checked" note. Tests:
  `tests/test_scorers_plain_folder.py` (16, CPU, about 15 s), `tests/test_table_args.py`; log
  `../val_bpb/logs/scorers_plain_folder_cpu.log`.
- **The run's manifest.json:** checked before the export.
  - With `--team5-run`, it is the folder's own `manifest.json`. The model map from `--model-config` must equal its
    `config.model`.
  - With `--run-dir`, give the run's `manifest.json` as `--model-config`. The model map is read from it, and its
    `team7_checkpoint.run_id` must be the store's `run_id`. Some stores hold weights made from another run, such as
    Team 10's post-training folders. For those, add `--derived-from <that run_id>`: the manifest must then name that
    run. Supply the original run manifest. A copy with `rope_theta` changed to 500000 and the same run ID still scores,
    as case 2 of the Windows CPU log shows. The store has no independent copy of that setting to compare against.
  - In both cases, recorded fields shared with Team 5's local `Artifacts` identity (tokenizer, table, vocabulary) must
    match. Run-only fields such as a training-data hash are listed as unchecked. Every Team 5
    file the scorer loaded (`week2/*.py`, `train_week2.py`) must have the sha256 recorded in its `sources`. Files the
    scorer never runs, such as `data.py`, are not compared.
  - If anything differs, nothing is scored, and the error lists each difference. If the code differs, score from the
    commit the run trained with.
  - With an arm YAML or a model map there is no run manifest. The scores are still written, and every record carries
    the note "model settings and Team 5 code not checked".
- **Tokenizer:** `--tokenizer-sha256` must match the file (Team 5's `Artifacts` checks it) and the tokenizer the
  checkpoint was trained with: `env.tokenizer_sha` in a Team 7 `MANIFEST.json`, `artifacts.tokenizer_sha256` in a Team 5
  `manifest.json`. New work uses the frozen **p1536** (`e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`,
  TSAI Gate 3 notice of 15 Nov; dry run 1 was trained with it) and Team 4's p1536 raw table on main,
  `teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz` (file sha256 `e19a6cae…39b0`; content sha256 `21072027…168a`). C3 work stays valid as a
  record. Other tables: `teams/04-ke2/src/build_tables.py`. C3's normalizer changes some Indic text, so a few prompts do not rebuild their
  exact bytes; the scorer counts them ("encode fallbacks") and uses the tokenizer's ids, as #387 did.
- **Speed** (course rule of 13 Nov): every distinct text is tokenized once in one batched call;
  requests with the same input tokens (the answer letters of one item) share one forward row; rows are length-sorted
  and batched under `--max-batch-tokens`; the output head runs only on the continuation positions, in chunks; one
  device-to-host copy per batch. lm-eval indexes only the task folders in `eval_lab_v1.yaml` (`lm_eval_task_dirs`),
  not its 14,000 default task files, and its per-call environment report (pip list, OS queries, git: 5 to 16 s a
  call) is skipped. The numbers equal #387's code (`tests/test_lm_eval_lab.py` keeps #387's loop as the reference);
  the timings are in `logs/watcher_cpu_test.log` and `logs/watcher_gpu_test.log`. At the dry run 1 shape (T2, 237M
  parameters) on a 16 GB GPU in fp32: through a Team 7 store, Tier A 95.6 s and Tier B 133.5 s per checkpoint (export
  plus scoring); through `--team5-run` (dry run 1's path), Tier A 53.6 s and Tier B 81.4 s (the checkpoint.pt load
  is 4.7 s). `--max-batch-tokens` has no default (a stage value, TSAI's rule of 6 Dec); 16384 was the fastest of
  16384, 32768 and 65536, with identical scores.
  On an 8 GB laptop GPU (bf16, one 8 x 2048 batch): Team 5's MoE layers (`week2/model.py`, a Python loop over the 16
  experts with one `nonzero()` sync each, 128 per forward) take 48% of the forward time. That is Team 5's model, as dry
  run 1 trained it, and `week2/config.py` allows only that dispatch; the scorer uses it unchanged. The scorer's own
  per-batch uploads (4 small arrays, about 0.24 ms) are 0.04% of that forward.
- **lm-eval version:** pinned to 0.4.13 in `eval_lab_v1.yaml` (`lm_eval_version`), the version of the lm-eval records
  in `../results/eval_mini_v1.json`; the scorer stops on another one, because prompts and default seeds can change.
- **Firewall** (`../firewall/eval_firewall.md` section 3): with `--offline` no network; no `log_samples`; no item text
  in the output or the log. The spec file's sha256 is taken with LF line endings, so a Windows checkout with
  `core.autocrlf=true` gives the same `item_set` as Linux.

## eval_watcher.py: score every new checkpoint, load it into ClickHouse

`eval_watcher.py` follows one run in the checkpoint store. For each new line in the run's `commits.jsonl` it runs
`run_lab_ckpt.py --step <N>` in its own process and loads the eval-mini v1 file into Team 8's `eval_mini` table
with `teams/08-monitoring/clickhouse/load_jsonl.py`. The watcher itself needs only the Python standard library.

```bash
# CPU test on Team 7's tiny store; --no-load parses the rows exactly as the load would, without ClickHouse
python teams/07-infrastructure/jobs/restore_test/restore_test.py
python teams/09-evaluation/harness_lab/eval_watcher.py \
    --run-dir teams/07-infrastructure/jobs/restore_test/out/ckpt_store/b --once --no-load

# dry run 1, on the eval slot: Tier A on every commit, Tier B on every 10th; both share one GPU slot lock and end
# by themselves after the run's final checkpoint (--until-final)
python teams/09-evaluation/harness_lab/eval_watcher.py --run-dir <remote_root>/<run_id> --label tier-a --until-final \
    --scorer lm_eval_lab:team5 --clickhouse-url http://<host>:8123 -- --device cuda --tier A <scorer inputs>
python teams/09-evaluation/harness_lab/eval_watcher.py --run-dir <remote_root>/<run_id> --label tier-b --every 10 \
    --until-final --scorer lm_eval_lab:team5 --clickhouse-url http://<host>:8123 -- --device cuda --tier B <scorer inputs>

# a Team 5 LanguageModel store in Team 7's layout, for a test before dry run 1 checkpoints exist
python teams/09-evaluation/harness_lab/tests/make_lab_store.py --arm teams/05-architecture/configs/arms/t2.yaml \
    --tokenizer <tokenizer.json> --tokenizer-sha256 <sha256> --byte-table <raw table .npz> --out <dir>

# tests (no GPU, no ClickHouse server, no network)
python -m pytest teams/09-evaluation/harness_lab/tests -q
```

| Point | How |
|---|---|
| Which checkpoints | Lines of `commits.jsonl` (written after MANIFEST.json and latest.json), never a directory listing. A line without its newline is an append in flight and waits for the next poll. A complete line that is not a commit stops the watcher (exit 78). |
| Tier B | `--every N` scores commit N, 2N, ...: the count Team 7's retention uses for `--protect-every`. Dry run 1 retention is `--keep 9 --protect-every 15` at a 600 s interval (`teams/07-infrastructure/docs/checkpoint_interval.md`), so an unprotected checkpoint stays about 90 minutes; one deleted before it is scored is recorded as `gone`. |
| Labels | `--label` names the out folder (`out/watcher/<run>.<label>.every<N>/`), the state and the ClickHouse run_ids. The default is the scorer plus a hash of the arguments after `--`, so Tier A and Tier B never share a state. |
| ClickHouse `run_id` | `<run>:<commit path>:<label>:<model_revision[:12]>`. `load_jsonl.py` deletes all rows of a run_id before it inserts, so the run_id is unique per checkpoint, tier and run (two runs with one name differ in `model_revision`, the sha256 of MANIFEST.json). |
| One GPU slot | Every watcher takes `--slot-lock` (default `out/watcher/gpu_slot.lock`) around a scorer run, so two tiers never load two models at once. The scorer inherits the lock, so it stays held while the scorer lives, also after its watcher is killed: a restarted watcher or the other tier waits for that scorer. On Linux the scorer is started with `PR_SET_PDEATHSIG`, so the kernel ends it when its watcher dies (SIGKILL, out of memory) and frees its GPU memory at once. |
| Isolation | One process per checkpoint. On Linux it gets its own process group, and `--timeout` (default 1,800 s, for a hung scorer) or a stop ends the whole group. Logs go to `<out folder>/logs/`. |
| Time per checkpoint | Each scored checkpoint prints and keeps the scorer's wall time, the wait for the slot and the lag from its commit; the last lines give the mean and the max. A checkpoint must score within the save interval (600 s in dry run 1) for the watcher to keep up. |
| End of the run | `--until-final`: the watcher exits by itself once the newest commit is the run's final checkpoint (Team 7's trainer commits it with reason `final`) and every owned commit is done. Without it, or if the run never commits a final checkpoint, SIGTERM saves the state and exits 75. |
| Rollback (#847) | `--resume-committed --from-step N` restarts training from the commit of step N under a new epoch, so the steps after N are committed again (on a new branch if the deferred `--branch` comes back). Each commit is keyed by its path (`<branch>/step_<N>-e<epoch>`), so each attempt and branch has its own state entries and run_ids, and its `eval_mini` rows keep `checkpoint_epoch`, `checkpoint_branch` and `checkpoint_path`. A commit scored before the rollback keeps its rows. One not yet scored when its step is committed again is `superseded`, checked again just before scoring, so a long catch-up pass does not score a stale line. `--every N` counts every line, as retention does. `--until-final` waits for the new final commit. |
| Restarts | State in `state.json` (written atomically), one watcher per state file (OS lock). A scoring failure is retried once more (`--max-attempts 2`, JOB_REQUEST.md rule 5), and the checkpoint's log keeps both attempts; a ClickHouse failure keeps the scored file and retries only the load. A commit superseded by a later commit of the same step, or deleted by retention, is recorded and skipped. If `commits.jsonl` cannot be read (a store or mount that dropped out), nothing is marked and the exit is 75. Before a scorer starts, the state saves `in_flight` (a hash of the scorer's command line). A watcher killed after its scorer wrote the result keeps that file on the next start instead of scoring again, but only with the same command, and only if the file parses, scores this commit and names its `model_revision`. A file found without `in_flight` (for example after `state.json` was deleted to score everything again) is never kept. After it takes the slot, the watcher checks once more that the step was not committed again while it waited. `watcher_restart_test.py` kills the watchers at these points (next section). |
| Events | `eval.scored`, `eval.loaded`, `eval.failed`, `eval.load_failed`, `eval.skipped`, `eval.store_unavailable` through Team 7's `common/events.py` when `V5_EVENTS_DIR` is set. |
| Exit codes | 0 done, 1 a checkpoint failed `--max-attempts` times, 75 stopped, store unreadable or work left for a rerun, 78 fatal. |

## Restart test (`watcher_restart_test.py`)

The test replays a real `commits.jsonl` (default: the dry run 2 record, `teams/05-architecture/results/dryrun2-1234/`,
#869) faster than real time, while two real `eval_watcher.py` processes follow it (Tier A every commit, Tier B every
3rd, one slot lock). It kills the watchers at fixed moments: SIGKILL while a scorer runs, SIGKILL after the scorer
wrote its result, one SIGTERM, and with `--clickhouse-url` SIGKILL right after `load_jsonl.py`'s DELETE or INSERT
(a proxy in front of ClickHouse sends it). `--random-kills N` adds seeded random SIGKILLs. A supervisor loop restarts
each watcher after exit 75 or a death by signal, as a job loop or systemd should (never after 0, 1 or 78).

Two kinds of store and scorer:

- Default (macOS or Linux, no torch): a fake `run_lab_ckpt.py` that keeps its contract (reads the pointer first,
  writes the result last) and takes `--score-s` seconds. `--restore-after K` adds a restore that commits a step again.
- `--real` (Linux, the packages of `teams/04-ke2/src/requirements.txt` and safetensors): `tests/replay_trainer.py`
  trains Team 5's tiny MoE and saves it with Team 7's Checkpointer at the recorded steps, reasons and times, and the
  watchers run the real `run_lab_ckpt.py --scorer smoke` (export with the probe-loss check). Scorers are found in
  `/proc`.

```bash
python teams/09-evaluation/harness_lab/watcher_restart_test.py --random-kills 0           # planned kills, about 30 s
python teams/09-evaluation/harness_lab/watcher_restart_test.py --random-kills 12 --restore-after 4
python teams/09-evaluation/harness_lab/watcher_restart_test.py --clickhouse-url http://127.0.0.1:8123   # real loads
python teams/09-evaluation/harness_lab/watcher_restart_test.py --real --speed 40           # Linux, about 2 minutes
python teams/09-evaluation/harness_lab/watcher_restart_test.py --watcher <other eval_watcher.py>         # compare
```

It passes only if each watcher ends by itself with exit 0; every owned commit is done once (scored and loaded with a
file that names it, or superseded); no commit is missing or extra; two scorers never ran at the same time (each
scorer checks for a live earlier one when it starts, also one a kill cut off); no scorer is left running; with
ClickHouse each run_id holds one result in `eval_mini` and one `ingest_manifest` row; and with `--random-kills 0`
every planned kill hit a live watcher and the SIGTERM gave exit 75. It prints the scorer runs the kills cost, the
results a restarted watcher kept, and the largest lag from commit to score in run time.

`logs/watcher_restart_test.log` has 9 runs. The watcher without this change fails (fake and real scorer): a killed
watcher's scorer kept running, and the restarted watcher started a second scorer on the same slot. This version
passes on macOS and Linux, with ClickHouse loads, with a restore, with random kills, and on the real store and
scorer.

What a kill costs now: SIGKILL while a scorer runs costs that score on Linux (the kernel ends the scorer at once and
the next start scores the commit again) and nothing on macOS (the scorer finishes, its result is kept). SIGKILL after
the result is written costs nothing. SIGTERM stops the scorer on purpose (the slot must be free when the watcher
stops) and the next start scores that commit again. A kill during a load costs a reload (`load_jsonl.py` deletes the
run_id's rows before it inserts).

## rollout_scorer.py: score Team 10's rollout exports (Lab 5 design 6)

Team 10's RL trainer (`teams/10-post-training/rl-loop/rollout_check.py`, #960) exports the learner and the rollout copy
every N updates and waits for Team 9 to score them. `rollout_scorer.py` is that job: for each `step_<N>/request.json` it
checks each weights file against the request's sha256, runs Team 10's documented command (`minibench_lab.py --profile
quick --weights-safetensors ... --out <step folder>/<role>.score.json`) and leaves the verdict to the trainer or to
`rollout_check.py judge`.

Run on a real checkpoint: the Team 9 lead's short-run proof
([#1008 comment](https://github.com/theschoolofai/era-v5-lab/pull/1008#issuecomment-7271941770); Team 5's trainer,
40 steps, `kas_v2_smoke.yaml`, `--profile full --device cpu`, 688 s) matches the trainer's step-40 held-out bpb
exactly, pooled, per group and on all 15 slices.

The model's `block_size` must fit the minibench items. Team 10's models (2048) do; a 16-token smoke config fails in the
task stage ("context and continuation exceed the model context window"), and the job logs `failed` and exits 1.

```bash
# a run and its bf16 control run in one job, so every score file comes from the same device, dtype and hardware
python teams/09-evaluation/harness_lab/rollout_scorer.py --check-dir <run>/checks --check-dir <control run>/checks \
    --watch --profile quick --device cuda --tokenizer <tokenizer.json> --tokenizer-sha256 <sha256> \
    --byte-table <raw table .npz> --cache <eval cache> --max-batch-tokens <tokens, at least the model's block_size>

# after the run, Team 10 (or anyone) reads the verdicts
python teams/10-post-training/rl-loop/rollout_check.py judge --check-dir <run>/checks

# tests (no GPU, no benchmark data: a stand-in writes the score files, Team 10's and Team 9's code judge them)
python -m pytest teams/09-evaluation/harness_lab/tests/test_rollout_scorer.py -q
```

| Point | How |
|---|---|
| Order | Oldest step first across all `--check-dir` folders, learner before rollout. The trainer exports nothing new while `max_pending` (3) steps still hold weights, so the oldest step frees disk first. |
| Same scorer | One job, one `--device`: rollout_check.py refuses two score files that differ in device, dtype or hardware. |
| Rule | `--rule production\|lab` is passed to `minibench_lab.py` (default production, as `minibench_lab.py`; T09 R2b). **The default changed:** a step or a control run scored before it is on the lab rule, so the job scores it again on production, and `rollout_check.py` never sees two files on different rules (`minibench_compare` refuses them). To keep an old run on the lab rule, pass `--rule lab` for the whole run, learner, rollout and control. A score file without `rule` counts as lab. |
| GPU slot | Each score takes eval_watcher.py's GPU slot lock (same default path), so it never runs beside a checkpoint score on the eval GPU. |
| Isolation | eval_watcher.py's `run_scorer`: own process (own process group on Linux), `--timeout` (default 1,800 s), log per file in `<check dir>/team9_scorer_logs/`. |
| Restarts | A score file counts as done when its `model_revision`, `step` and `rule` match the request and the job, so a restart skips it. A redone step has new weights and is scored again. `--max-attempts 2` per weights sha256, counted across restarts from the log. One job per check folder (OS lock, released when the process dies). |
| Log | One row per file in `<check dir>/team9_scorer.jsonl`: `scored` (seconds, slot wait, queue left), `refused` (sha256 differs), `failed`, `gave_up`, `no_weights` (removed before it was scored). |
| N | The job keeps up when the files of one step score faster than N updates take. A step without a control run has two files; quick takes about 7 s per file on a laptop GPU and 129 s on a laptop CPU, without loading (minibench_v1 card). |
| Exit codes | 0 all scored or skipped, 1 a file failed, was refused or was given up, 2 another job holds a folder, 75 stopped. |

## Dry run 1: a Team 5 run folder (`--team5-run`)

TSAI on #475 (16 Nov): dry run 1 is finished, trained with p1536, and saved **one** checkpoint at the end
(`train_week2.py`: `checkpoint.pt`, `manifest.json`, `summary.json`; about 2.2 GB, kept by TSAI). There is no Team 7
store for it, so `--team5-run <folder>` scores that folder in place of `--run-dir`:

- It is scored only when `summary.json` says `COMPLETED` (Team 5: anything else is not a result).
- `checkpoint.pt` is opened with `mmap=True` and only `state["model"]` is loaded (strict). The optimizer state in the
  same file is never read into memory.
- The weights hash (Team 5's own `train_week2.model_hash`) must equal `summary.json` `final_model_sha256`, which becomes
  `model_revision`: the check that the weights scored are the ones the run reported, as the probe-loss check is for a
  Team 7 export. `checkpoint`: `run` = the folder name (or `--run-name`), `branch` "main", `step` = the completed steps,
  `epoch` and `tokens_seen` null, `path` = `<folder>/checkpoint.pt`.
- The watcher treats the folder as one commit with reason "final": it waits for `summary.json`, scores once per label
  (same slot lock, state, retries and exit codes), loads under run_id `<run>:checkpoint.pt:<label>:<rev[:12]>`, and
  exits (`--team5-run` implies `--until-final`; `--every` must be 1).
- Speed: the model's MoE uses Team 5's `dispatch: loop` (the only dispatch `week2/config.py` allows); the scorer uses
  Team 5's model unchanged. Measured: Tier A 53.6 s and Tier B 81.4 s per checkpoint on a 16 GB GPU in fp32
  (`logs/watcher_gpu_test.log`, section 6).

## One strip per commit (`strip_ckpt.py`, `run_lab_ckpt.py --weights`)

`strip_ckpt.py` writes the weights of one Team 7 store commit to a safetensors file, once, for every scorer that reads
it. It reads the commit in place and loads only the `model.*` tensors: no copy of the optimizer state, no model class,
no second build, no CPU probe. It checks the files' sha256 (`--verify files`) or each weight against MANIFEST.json
fingerprints when the commit has them (`--verify fingerprints`; `auto` picks), and writes a record beside the file
(`<file>.json`, written last). `run_lab_ckpt.py --weights <file>` then scores with no export. It checks the record
against the commit, the file's sha256, and the `model.*` keys, shapes and dtypes of the file and of the scorer's model
against MANIFEST.json, as the export does. It refuses a strip made with `--verify none` and a strip whose floats were
converted (`--dtype bfloat16` on an fp32 run): such scores would share the v1 key of the saved weights. A bf16 strip is
for Team 12's quantize stages only. The strip runs on Linux, macOS and Windows; the eval node is Linux.

```bash
python teams/09-evaluation/harness_lab/strip_ckpt.py --run-dir <store>/<run> --step 1221 --out <dir>/s1221.safetensors
python teams/09-evaluation/harness_lab/run_lab_ckpt.py --run-dir <store>/<run> --step 1221 \
    --weights <dir>/s1221.safetensors --scorer lm_eval_lab:team5 <scorer inputs>
python teams/09-evaluation/harness_lab/tests/bench_strip.py --work <empty dir> --scale 1   # the measurement
```

Measured on a commit with dry run 2's parameter split (`logs/strip_bench.log`, Linux, 4 CPUs): the strip writes the
same tensors as `export_safetensors()`, bit for bit, in 0.94 s against 3.31 s, with 649 MB peak memory against
2,691 MB and 706 MB written against 2,118 MB (an ARM VM: the ratios are what to read). The scorer's load of the file
adds no anonymous memory (safetensors maps it), so `--weights` needs CPU memory for the scorer's model only. It streams in groups (`--group-mb`, default 256), so its peak memory
stays at about 650 MB when the model doubles, where the export's doubles. On the real Team 5 model (`dryrun2.yaml`
and `t2.yaml`, `tests/check_strip_team5.py`, `logs/check_strip_team5.log`) the strip equals the export bit for bit,
loads strictly and gives the saved probe bits; a commit sharded by FSDP2 over 2 ranks strips to exactly the full
tensors. The design and the numbers per 1B parameters are in `../eval_server_design.md`, sections 4 and 6.

## What is and is not done

| | State |
|---|---|
| Pointer, manifest, `model_revision`, `checkpoint` block, export, `check(doc, 0)` | Done, tested on the tiny MoE and on a Team 5 `LanguageModel` on CPU |
| `--scorer smoke` (next-token accuracy on Team 5's seeded stream) | Done. It tests the pipeline. It is not an eval-mini task and says nothing about quality. Output byte-identical to before the scorer contract |
| lm-eval tasks on a Team 5 `LanguageModel` in Team 7's layout (`lm_eval_lab:team5`) | Done, CPU end to end in `logs/watcher_cpu_test.log` |
| `eval_watcher.py`: each new commit scored and loaded, restarts, retries, tiers, slot lock | Done; tests without GPU or ClickHouse. The store must be a local or mounted path, as for `run_lab_ckpt.py` |
| The watcher survives SIGKILL and SIGTERM at any point of a run (task 3) | Done: `watcher_restart_test.py` on the dry run 2 commit log, `logs/watcher_restart_test.log`. The scorer is a fake: the GPU scoring of the dry run 2 commits waits for the step 1,221 weights from TSAI |
| Team 5 `checkpoint.pt` + `manifest.json` layout (section 6, last paragraph): dry run 1 | Done: `--team5-run <folder>` in `run_lab_ckpt.py` and `eval_watcher.py` (below). Tested on a stub model; the real run is the job request `../jobs/2026-11-15-eval-watcher-dry-run-1.md` |
| `--run-name` for queue jobs (`<job_run_id>/<arm>`) | Done, not tested on a real queue job |
| `strip_ckpt.py` and `run_lab_ckpt.py --weights` (one strip per commit) | Done, 24 tests (one on a 2-rank FSDP2 commit, one that the export and `--weights` write the same v1 record) and the real Team 5 model check, measured on a commit of dry run 2's split (`logs/strip_bench.log`). The watcher does not call it yet (after #896 and #902) |

## Schema point to confirm

Section 6 says `checkpoint.epoch` is the `<E>` in the folder name, and also that it comes from `latest.json`. After a restore,
`latest.json` holds epoch + 1 (the restore claims it) while the folder is still `-e1`. The script takes the folder name.
