# Run report: Evaluation (first draft)

**Date:** 10 Dec 2026
**Owner of this section:** Evaluation
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## Evaluation

The Evaluation team tests the model on public benchmarks. A benchmark is a public set of test questions with known answers.
The team also checks the training text for copies of these questions.
A model that saw a test question during training gets a score that does not show what it learned.

This section describes the work that the team has finished.
It covers the benchmark sets, the checks of the training text, the scorers, Gate A and the evaluation during training.

### The benchmark sets

The Evaluation team keeps one list of the benchmarks that the lab uses ([#15](https://github.com/theschoolofai/era-v5-lab/pull/15), [#174](https://github.com/theschoolofai/era-v5-lab/pull/174)).
For each benchmark, the list gives its source, its licence, its number of questions and its use.
The list covers code and agent tasks, Indian languages, reasoning and mathematics, general knowledge and long documents.
A later plan groups the benchmarks by area and marks which ones the benchmark check covers ([#931](https://github.com/theschoolofai/era-v5-lab/pull/931), [#1144](https://github.com/theschoolofai/era-v5-lab/pull/1144)).

Each benchmark has one of these uses:

- **Evaluation:** the lab tests its model on it. A score is published only after TSAI approves it.
- **Internal only:** the lab tests on it, but never publishes its questions. Its licence is unclear, or not on the accepted list.
- **Check only** (the list calls it "Decontamination only"): the lab uses it only to look for its questions in training text.
- **Harness check:** the lab runs it on public models, to check its own test code against their published scores.
- **Not available:** the lab cannot run it, because its questions are private.

The team uses a benchmark for evaluation only when its licence is on the team's list of accepted licences.

The benchmark questions stay apart from the rest of the lab's work ([#269](https://github.com/theschoolofai/era-v5-lab/pull/269)).
Only the Evaluation team and TSAI read the text of the questions, and no training job reads it.
The text of a question never goes into Git, a pull request or a chat. A report names a question only by its benchmark and number.
Under the team's rule, a new script that writes questions to a file adds a fixed lab string, called a canary.
A search for the canary shows where such text went.

During training, the team scores saved checkpoints on a small set of questions from MMLU and MILU ([#662](https://github.com/theschoolofai/era-v5-lab/pull/662), [#722](https://github.com/theschoolofai/era-v5-lab/pull/722)).
A checkpoint is a saved copy of the model at one training step.
MMLU has questions on school and professional subjects, in English.
MILU has questions from Indian exams. The team uses its questions in Hindi, Telugu, Tamil and Bengali.
Both benchmarks are in the fingerprint set of the benchmark check, which the next part describes.

The team also built a mini-benchmark, a fixed set of short tasks for checkpoints ([#929](https://github.com/theschoolofai/era-v5-lab/pull/929), [#984](https://github.com/theschoolofai/era-v5-lab/pull/984)).
Some of its tasks are simple arithmetic, made by a program from a fixed seed, so they hold no benchmark text.
Some other tasks run only as diagnostics.
Each diagnostic score carries the label "diagnostic, not cleared for contamination". It never picks or blocks a checkpoint or a setting.
A second version added LaTeX tasks made in the same way. LaTeX is the text format of mathematics ([#1413](https://github.com/theschoolofai/era-v5-lab/pull/1413)).
It also added science questions and generation tasks from IndicGenBench in Hindi, Bengali, Tamil and Telugu ([#1413](https://github.com/theschoolofai/era-v5-lab/pull/1413), [#1432](https://github.com/theschoolofai/era-v5-lab/pull/1432)).
The IndicGenBench tasks also wait for TSAI's approval for use on lab checkpoints.

### Checks of the training text against the benchmarks

#### How the check works

The team cuts each benchmark question into runs of words, and stores a hash of each run.
A hash is a short code that a program computes from a piece of text.
The check cuts each training document in the same way, and looks up each hash.
It flags a document that shares one run with a question, or that holds a canary.
A run is [number: waiting for TSAI] words of prose, or [number: waiting for TSAI] tokens of code. A short question is stored whole.
The stored hashes of all the benchmarks form a fingerprint set.

#### The fingerprint set

The team pins each fingerprint set by a sha256 hash of its files. This hash changes when any byte of the set changes.
A pinned set never changes. A fix goes into a new version, with a new hash.
The team pinned v3.2 as its current fingerprint set ([#1194](https://github.com/theschoolofai/era-v5-lab/pull/1194), [#1307](https://github.com/theschoolofai/era-v5-lab/pull/1307)).
It covers [number: waiting for TSAI] benchmarks.
Given the pin, the team's checkers refuse a set with another hash before they read a document.
Since 9 Dec 2026, the shard check also reads shards that the writer makes in dictionary mode ([#1762](https://github.com/theschoolofai/era-v5-lab/pull/1762)).

The team also measured how a fingerprint set can miss a copy of a question ([#1017](https://github.com/theschoolofai/era-v5-lab/pull/1017)).
A benchmark with no fingerprints in the set can hide a copy, because the check never looks for its questions.
Set v2 had no fingerprints for [number: waiting for TSAI] of the [number: waiting for TSAI] benchmarks that the team marks for checking.
Set v3 has fingerprints for all of them.

#### What the check cannot find

The check finds copies only. It does not find a reworded or a translated question.
It does not find a question of fewer than [number: waiting for TSAI] words.

#### The checks that ran

- The team checked the 41 first training shards of the sample corpus, with set v2. It found no benchmark question and no canary ([#641](https://github.com/theschoolofai/era-v5-lab/pull/641)).
  A shard is one file of training text, cut into tokens. A second check of each shard followed ([#754](https://github.com/theschoolofai/era-v5-lab/pull/754), [#705](https://github.com/theschoolofai/era-v5-lab/pull/705)).
- The team checked the [number: waiting for TSAI] validation shards of corpus-v1, with set v2 ([#1172](https://github.com/theschoolofai/era-v5-lab/pull/1172)).
  Validation text is text that training never reads. The check found no benchmark question and no canary.
  A second run, on another computer with its own download, gave the same table, row for row.
- In a copy of one shard, the team planted text from [number: waiting for TSAI] benchmark questions and the canary ([#1172](https://github.com/theschoolofai/era-v5-lab/pull/1172)).
  The check flagged the canary and every planted question but one, and nothing else.
  The one it missed was a question planted without its answer choices.
  More than one item of its benchmark holds this short text, so the set leaves it out by design. With its choices, the check flagged it.
- On the same validation shards, set v3 flagged [number: waiting for TSAI] documents ([#1172](https://github.com/theschoolofai/era-v5-lab/pull/1172)).
  In each one, the match was a plain loop in program code. The same loop is in the drawing code of some mathematics questions.
  The team judged these matches false and kept the documents.
- The Post-training team checked its fine-tuning sets with the Evaluation team's tools and set v3.2 ([#1437](https://github.com/theschoolofai/era-v5-lab/pull/1437)).
  Under a rule that TSAI set, a document is removed when it holds a canary, or a large enough share of one question ([#1148](https://github.com/theschoolofai/era-v5-lab/pull/1148)).

#### The main run

TSAI decided on 4 Dec 2026 that the data stream of the main run runs no benchmark check ([#1392](https://github.com/theschoolofai/era-v5-lab/pull/1392), [#1721](https://github.com/theschoolofai/era-v5-lab/pull/1721)).
No check covers the shards of the main run yet, so their overlap with the benchmarks is not measured ([comment on #1721](https://github.com/theschoolofai/era-v5-lab/pull/1721#issuecomment-7558696184)).
The second dry run trained on one shard of English web text. The check in #641 covered the sample shards, not this shard.
So that shard was not checked against the benchmark questions ([#641](https://github.com/theschoolofai/era-v5-lab/pull/641), [comment on #921](https://github.com/theschoolofai/era-v5-lab/pull/921#issuecomment-7243631618)).
[text: waiting for Evaluation and TSAI. Any later check of the main-run shards, and what it covers]

### The scorers

#### Bits per byte

The team's main measure is bits per byte on held-out text, which training never reads ([#971](https://github.com/theschoolofai/era-v5-lab/pull/971)).
It counts how many bits the model needs, on average, to predict one byte of that text. A lower number is better.
A tokenizer cuts text into the pieces, called tokens, that the model reads.
The measure counts bytes, not tokens, so the scores of models with different tokenizers compare.
The scorer adds up the bits of every scored token, and divides the total once by the bytes of the text.
The bytes are the UTF-8 bytes of the text as stored, before the tokenizer changes it. UTF-8 is the usual way to store text as bytes.
No context crosses from one document to the next.
TSAI accepted this as the lab's definition of bits per byte, in the review of #971.

#### The start and end of a document

The scorers follow one of these rules for the start and the end of each document.
Under the production rule, which TSAI set on 3 Dec 2026, an end-of-document marker starts each document, as in training.
The production rule also scores the marker at the end of each document.
The lab rule matches the trainer's own log of held-out scores. The team uses it only to compare its scorer with the trainer.
Every score records the rule that it used ([#1379](https://github.com/theschoolofai/era-v5-lab/pull/1379), [#1458](https://github.com/theschoolofai/era-v5-lab/pull/1458)).

#### The scores per source and per group

The validation shard scorer reports bits per byte for each data source and each group ([#1051](https://github.com/theschoolofai/era-v5-lab/pull/1051)).
The groups include English, code and the Indian languages.
Every score comes with its bits, its bytes, its scored tokens and the hashes of its input files.
With these counts, a reader can check a score, or pool several scores.
The scorer runs the evaluation code of the Architecture team. It only feeds that code the text and adds up the totals.
Since 9 Dec 2026, the scorers read only a committed or pinned list of shards ([shard contract test](../../09-evaluation/val_bpb/tests/test_shard_contract_v6.py)).
Each shard must match the tokenizer files and the end-of-document marker that the model trained with.

#### Other scorers

Another scorer scores the checkpoints of the Post-training team's reinforcement learning runs ([#1008](https://github.com/theschoolofai/era-v5-lab/pull/1008)).
In the mini-benchmark, the model picks the answer option that it rates most likely, per byte of the option ([#929](https://github.com/theschoolofai/era-v5-lab/pull/929)).
A test checks that every scorer encodes special markers in text in the same way as the shard writer ([#1483](https://github.com/theschoolofai/era-v5-lab/pull/1483)).

### Gate A

TSAI checks the work of the lab at fixed review points, called gates.
The lab set go and no-go checks for the start of the main run ([#951](https://github.com/theschoolofai/era-v5-lab/pull/951)).
Gate A asks one question: does the Evaluation team's scorer give the same held-out score as the trainer, on the same checkpoint?
The pooled score must agree within [number: waiting for TSAI], and each group within [number: waiting for TSAI].
The counts of tokens and bytes must be equal ([#1171](https://github.com/theschoolofai/era-v5-lab/pull/1171)).

The team first tested Gate A on a short training run on an ordinary processor.
Its validation shard scorer and its Post-training scorer each gave the trainer's numbers on the pooled score, every group and the counts ([#1171](https://github.com/theschoolofai/era-v5-lab/pull/1171)).
A third scorer, written apart from the trainer's code, agreed with the trainer on another checkpoint ([#1078](https://github.com/theschoolofai/era-v5-lab/pull/1078)).
On this evidence, Gate A was go.
The team then rechecked Gate A on the last checkpoint of the second dry run, and it passed ([#1280](https://github.com/theschoolofai/era-v5-lab/pull/1280)).
An independent scorer gave the same result ([#1282](https://github.com/theschoolofai/era-v5-lab/pull/1282)).

Gate A shows that the scorer measures what the trainer measures. It does not show that the model is good.
The team's verdict covers Gate A and the delay in scoring checkpoints ([#1171](https://github.com/theschoolofai/era-v5-lab/pull/1171)).
Another gate, Gate B, is not measured ([#1066](https://github.com/theschoolofai/era-v5-lab/pull/1066)).

### Evaluation during training

During training, the team scores the model with the in-run evaluation and with the watcher.

#### The in-run evaluation

The trainer calls the in-run evaluation after a fixed number of steps ([#1370](https://github.com/theschoolofai/era-v5-lab/pull/1370)).
It scores bits per byte on part of the validation text, and adds one row to the metrics file of the run.
Every evaluation scores the same documents, so the scores of different steps compare.
After a time-out, later evaluations can score fewer documents.
It has a time budget of [number: waiting for TSAI] seconds. When time runs out, it stops and writes a row that marks the failure.
An error never stops the trainer. The script writes a row that marks the failure, and training goes on.
It never writes a value that is not a number, because such a value stops the run through an alarm of the Monitoring team.
After a restart, it skips a step that already has a scored row, so it never scores a step twice.

To test the script on a real checkpoint, the team added a loader for the model of the second dry run ([#1460](https://github.com/theschoolofai/era-v5-lab/pull/1460)).
On that checkpoint, the evaluation took [number: waiting for TSAI] seconds of its budget, on one consumer graphics card.
Its score matched the validation shard scorer on the same documents, within [number: waiting for TSAI] ([comment on #1370](https://github.com/theschoolofai/era-v5-lab/pull/1370#issuecomment-7419266546)).

#### The watcher

A separate job, the watcher, scores each saved checkpoint on the MMLU and MILU questions ([#549](https://github.com/theschoolofai/era-v5-lab/pull/549), [#662](https://github.com/theschoolofai/era-v5-lab/pull/662), [#722](https://github.com/theschoolofai/era-v5-lab/pull/722)).
It never runs on a training node.
The team tested how the watcher handles restarts ([#902](https://github.com/theschoolofai/era-v5-lab/pull/902)).
It replayed the checkpoints of the second dry run, and stopped the watcher at planned and at random times.
The watcher scored each checkpoint once, and it never ran more than one scorer at a time.
With the Monitoring team, the Evaluation team built an alarm that warns when checkpoint scoring falls behind training ([#769](https://github.com/theschoolofai/era-v5-lab/pull/769), [#822](https://github.com/theschoolofai/era-v5-lab/pull/822)).
[text: waiting for TSAI. How the main run used the in-run evaluation and the watcher]

### What this work cannot show

- The scores during training come from a small set of questions, not from the full benchmarks.
  Early scores can be above a random guess with no learning.
  A model that prefers one answer letter scores that letter's share of the questions ([#662](https://github.com/theschoolofai/era-v5-lab/pull/662)).
- The benchmark check finds copies only. It does not find reworded or translated questions.
- No check covers the training text of the main run yet. A score of the main run can include questions that the model saw in training.
- Gate A checks the scorer, not the model.

---

## Review record (remove this section before publishing)

This record is public, like the rest of the pull request. Put only public facts in it: yes or no, and links to
public pull requests. Never link to the CAP chat.

How to fill it:

1. Evaluation writes the section, or sends the text to Release.
2. Release edits for style only, and sends the edit back.
3. The Evaluation lead gives an OK in a pull request comment.
4. Write `[number: waiting for TSAI]` for any number that TSAI has not approved.
5. Run `python teams/11-release/style/check_style.py <this file> --numbers` and clear every error.
6. TSAI approves and merges this pull request.

| Part | Owner team | Source | Lead OK |
|---|---|---|---|
| The benchmark sets | Evaluation | [#15](https://github.com/theschoolofai/era-v5-lab/pull/15), [#174](https://github.com/theschoolofai/era-v5-lab/pull/174), [#269](https://github.com/theschoolofai/era-v5-lab/pull/269), [#662](https://github.com/theschoolofai/era-v5-lab/pull/662), [#722](https://github.com/theschoolofai/era-v5-lab/pull/722), [#929](https://github.com/theschoolofai/era-v5-lab/pull/929), [#931](https://github.com/theschoolofai/era-v5-lab/pull/931), [#984](https://github.com/theschoolofai/era-v5-lab/pull/984), [#1144](https://github.com/theschoolofai/era-v5-lab/pull/1144), [#1413](https://github.com/theschoolofai/era-v5-lab/pull/1413), [#1432](https://github.com/theschoolofai/era-v5-lab/pull/1432) | Evaluation: pending |
| Checks of the training text | Evaluation | [#641](https://github.com/theschoolofai/era-v5-lab/pull/641), [#754](https://github.com/theschoolofai/era-v5-lab/pull/754), [#1017](https://github.com/theschoolofai/era-v5-lab/pull/1017), [#1148](https://github.com/theschoolofai/era-v5-lab/pull/1148), [#1172](https://github.com/theschoolofai/era-v5-lab/pull/1172), [#1194](https://github.com/theschoolofai/era-v5-lab/pull/1194), [#1307](https://github.com/theschoolofai/era-v5-lab/pull/1307), [#1437](https://github.com/theschoolofai/era-v5-lab/pull/1437), [#1762](https://github.com/theschoolofai/era-v5-lab/pull/1762), [#705](https://github.com/theschoolofai/era-v5-lab/pull/705), [comment on #921](https://github.com/theschoolofai/era-v5-lab/pull/921#issuecomment-7243631618); the main run: [#1392](https://github.com/theschoolofai/era-v5-lab/pull/1392), [#1721](https://github.com/theschoolofai/era-v5-lab/pull/1721) | Evaluation: pending |
| The scorers | Evaluation | [#971](https://github.com/theschoolofai/era-v5-lab/pull/971), [#1008](https://github.com/theschoolofai/era-v5-lab/pull/1008), [#1051](https://github.com/theschoolofai/era-v5-lab/pull/1051), [#1379](https://github.com/theschoolofai/era-v5-lab/pull/1379), [#1458](https://github.com/theschoolofai/era-v5-lab/pull/1458), [#1483](https://github.com/theschoolofai/era-v5-lab/pull/1483), [shard contract test](../../09-evaluation/val_bpb/tests/test_shard_contract_v6.py) | Evaluation: pending |
| Gate A | Evaluation | [#951](https://github.com/theschoolofai/era-v5-lab/pull/951), [#1066](https://github.com/theschoolofai/era-v5-lab/pull/1066), [#1078](https://github.com/theschoolofai/era-v5-lab/pull/1078), [#1171](https://github.com/theschoolofai/era-v5-lab/pull/1171), [#1280](https://github.com/theschoolofai/era-v5-lab/pull/1280), [#1282](https://github.com/theschoolofai/era-v5-lab/pull/1282) | Evaluation: pending |
| Evaluation during training | Evaluation, with Monitoring for the alarm | [#549](https://github.com/theschoolofai/era-v5-lab/pull/549), [#662](https://github.com/theschoolofai/era-v5-lab/pull/662), [#722](https://github.com/theschoolofai/era-v5-lab/pull/722), [#769](https://github.com/theschoolofai/era-v5-lab/pull/769), [#822](https://github.com/theschoolofai/era-v5-lab/pull/822), [#902](https://github.com/theschoolofai/era-v5-lab/pull/902), [#1370](https://github.com/theschoolofai/era-v5-lab/pull/1370), [#1460](https://github.com/theschoolofai/era-v5-lab/pull/1460) | Evaluation: pending. Monitoring: pending |

The main-run lines follow the Evaluation lead's OK on the model card ([comment on #1721](https://github.com/theschoolofai/era-v5-lab/pull/1721#issuecomment-7558696184)).

`--numbers` also lists names that hold digits: UTF-8 and Gate 4. They name things and count nothing.
The number 41 comes from the Gate 4 update, which TSAI merged ([#705](https://github.com/theschoolofai/era-v5-lab/pull/705)).

- [ ] The text names teams only, and no person
- [ ] The text states no model design detail
- [ ] Every number is approved by TSAI, or reads `[number: waiting for TSAI]`
- [ ] A team member commented on this pull request
- [ ] TSAI approved this pull request
