# Run report: Training Speed and Correctness (first draft of the Performance and KE2 parts)

**Date:** 10 Dec 2026
**Owner of this section:** Performance, with KE2
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## Training Speed and Correctness

This section asks how fast training ran, and whether the faster code still computed the right thing.
The Performance and KE2 teams answer here.
Performance is the lab team that measures training speed and makes training faster.
It also wrote the data loader, the code that feeds each training step its batch.
KE2 is the lab team that tests its embedding method, and it checked the output head.

Both teams worked to one rule.
A faster version counts only after a check shows that it computes the same thing as the code it replaces.
Every time in this section names the command that measured it and the commit of the code that ran.
Times measured on different GPUs are not compared.

### What Performance checked

#### How the lab measures speed

The Performance team wrote the benchmark that times a training step, and the rules for reading its output.
The main measure is MFU (model FLOPs utilisation).
A FLOP is one arithmetic operation, such as one multiplication.
MFU is the work the model needs per second, divided by the most work the GPU can do per second.
It shows how much of the GPU the training run turns into useful work.
The benchmark divides by the GPU maker's dense peak for the number format of the run.
It reports MFU for one GPU, not for the whole cluster.

The benchmark also reports HFU (hardware FLOPs utilisation).
HFU counts the work that the GPU really does, including parts it computes again to save memory.
So HFU is never lower than MFU.

The data loader fills the end of some rows with padding.
The GPU still computes those positions, but the loss does not score them.
So the benchmark also reports MFU on scored tokens, which leaves the padding out ([#1735](https://github.com/theschoolofai/era-v5-lab/pull/1735)).
It is never higher than MFU, and it equals MFU when a batch has no padding.
The first MFU keeps its meaning, so earlier results can still be compared with new ones.

Each result records its run, its machine and the commit of the code.
It also records whether the code had changes that were not committed.

The MFU of the main run is [number: waiting for TSAI].

#### The data loader

The Performance team wrote the lab's data loader ([#991](https://github.com/theschoolofai/era-v5-lab/pull/991), [#1265](https://github.com/theschoolofai/era-v5-lab/pull/1265)).
It reads the token files that the data teams write, called shards.
It packs whole documents into the rows of each batch.
It holds native Indic text at a set share of every batch.
The share is [number: waiting for TSAI].

A run that stops must restart on exactly the data it would have read.
The loader keeps its place in a small state that the checkpoint saves.
From that state it rebuilds the same batches, bit for bit.
This holds when the restarted run uses a different number of GPUs ([#1435](https://github.com/theschoolofai/era-v5-lab/pull/1435), [#1662](https://github.com/theschoolofai/era-v5-lab/pull/1662)).
It also checks that every GPU in the run takes the same number of steps.

The loader refuses input that does not match the run.
It refuses a shard made with another dictionary of tokens ([#1547](https://github.com/theschoolofai/era-v5-lab/pull/1547)).
It counts the bytes of each token from a table tied to that dictionary ([#1549](https://github.com/theschoolofai/era-v5-lab/pull/1549), [#1559](https://github.com/theschoolofai/era-v5-lab/pull/1559), [#1568](https://github.com/theschoolofai/era-v5-lab/pull/1568)).
Those byte counts let the lab score text in bits per byte, which stays comparable when the tokenizer changes.
It reads only files that a finished write has listed ([#1649](https://github.com/theschoolofai/era-v5-lab/pull/1649), [#1709](https://github.com/theschoolofai/era-v5-lab/pull/1709)).

The run can cap how many times the loader reads each source.
When a cap is reached, the default is to stop the run.
The loader does not quietly change the mixture of the data ([#1620](https://github.com/theschoolofai/era-v5-lab/pull/1620), [#1672](https://github.com/theschoolofai/era-v5-lab/pull/1672), [#1740](https://github.com/theschoolofai/era-v5-lab/pull/1740)).
A run that wants another rule has to name it in its settings.

The team also tried reading the next batch in the background.
It hid the read, but slowed the work right after it, so the net gain was small.
So the loader reads the next batch in the foreground ([#1455](https://github.com/theschoolofai/era-v5-lab/pull/1455)).
The wait for data per step was [number: waiting for TSAI].

#### The optimiser step

The optimiser updates the weights after each step.
The main run uses [text: waiting for TSAI, the optimiser].
Its update for each matrix of weights runs a short chain of matrix products.
The Performance team ran the matrices of one shape together, in one batch ([#1302](https://github.com/theschoolofai/era-v5-lab/pull/1302)).

The first timing counted one matrix that the main run updates with another optimiser.
The team timed the step again at a shape closer to production, and corrected the result ([#1516](https://github.com/theschoolofai/era-v5-lab/pull/1516), [#1731](https://github.com/theschoolofai/era-v5-lab/pull/1731)).
The corrected speed-up of the training step is [number: waiting for TSAI].
A later check compares the update at each matrix shape with the same maths in float64, which has very small rounding error ([#1732](https://github.com/theschoolofai/era-v5-lab/pull/1732)).

The team also tested the optimiser state.
Its saved state loads back exactly, so a restart continues the same update ([#1319](https://github.com/theschoolofai/era-v5-lab/pull/1319)).
When a matrix gets an all-zero gradient in a step, the optimiser skips it, on every code path ([#1569](https://github.com/theschoolofai/era-v5-lab/pull/1569)).

#### Number formats

Most of the training step runs in bf16 (bfloat16, a half-size number format).
Some operations must stay in float32, the full-size format, to keep their accuracy.
The Performance team listed every operation in the step that runs in float32, with its share of the step time ([#1317](https://github.com/theschoolofai/era-v5-lab/pull/1317), [#1348](https://github.com/theschoolofai/era-v5-lab/pull/1348)).
The list shows where a change of format could save time, and what each change would risk.
The share of the step in float32 is [number: waiting for TSAI].

#### What these checks cannot tell

The timings ran at the shapes and on the GPUs that the lab had at the time.
The main run's shapes are [text: waiting for TSAI, the shapes of the main run].
The loader proofs ran on synthetic shards and on a sample of the data, not on the full data.
The stage values of the loader, such as its weights and caps, are [text: waiting for TSAI, the stage values of the main run].

### What KE2 checked

KE2 is the lab team that tests its embedding method on the lab's tokenizer.
The model uses the KE2 output head, which TSAI chose at Gate 3.
The output head is the last part of the model, which scores each token as the next token.
Faster code helps only if it computes the same thing as the code it replaces.
The KE2 team checked this, and it timed parts of the model one at a time.

#### A time counts only after the referee passes

The Performance team wrote faster versions of the KE2 output head and timed them.
The KE2 team checked each version before its time could count.
The teams called this check the referee.

First, the referee compares the loss and every gradient with a slow reference.
The reference does the same maths in float64 (double precision), so its rounding error is very small.
A version passes when its differences stay within the tolerance that TSAI set.

Second, the referee runs the version again on the same inputs and compares the results bit for bit.
It does this under the default algorithms of PyTorch, the library the lab trains with, and under its deterministic algorithms.
Training must resume from a checkpoint and repeat each step exactly.
A version that does not repeat its own bits cannot do that.

A time counted only when a version passed both checks.
When the Performance team changed its code, the KE2 team ran the referee again at the new commit.
The versions that failed had gradients outside the tolerance, or gave different bits on a second run.
Their times did not count.

The timed runs had dropout switched off, but training uses dropout.
So the KE2 team also ran the referee with dropout on, against a reference with the same dropout.
For the version that the training step used at the time, the errors with dropout on were the same size as without it.

The evidence is in [#1130](https://github.com/theschoolofai/era-v5-lab/pull/1130), [#1139](https://github.com/theschoolofai/era-v5-lab/pull/1139), [#1163](https://github.com/theschoolofai/era-v5-lab/pull/1163), [#1174](https://github.com/theschoolofai/era-v5-lab/pull/1174), [#1191](https://github.com/theschoolofai/era-v5-lab/pull/1191), [#1210](https://github.com/theschoolofai/era-v5-lab/pull/1210) and [#1266](https://github.com/theschoolofai/era-v5-lab/pull/1266).

#### Every token ID

The KE2 team tested [text: waiting for TSAI, the input side of the model] on every token ID of the frozen tokenizer p1536.
The test compared the output for every ID, and the gradient, with a float64 reference, within the tolerances of the Performance team ([#499](https://github.com/theschoolofai/era-v5-lab/pull/499)).

Later, this test failed on a CPU with several threads, although the maths was right.
Runs on the same input gave slightly different gradients, because a sum ran in thread order.
The test now runs under the deterministic algorithms of PyTorch, as the trainer does ([#1115](https://github.com/theschoolofai/era-v5-lab/pull/1115)).

#### A restart gives the same run

The Infrastructure team wrote a restart test.
It stops training at once with SIGKILL (the signal that ends a process with no warning), as a crash would.
Then it restarts training from the last complete checkpoint.
The KE2 team ran this test on a small model with the KE2 output head, on a CPU.
The loss at every step was bit-equal to a run that was never stopped.
After the restore, every parameter, buffer and optimiser state was equal too ([#1197](https://github.com/theschoolofai/era-v5-lab/pull/1197)).

#### Timing one part at a time

The KE2 team built timers for [text: waiting for TSAI, the parts of the model that KE2 timed].
Each timer measures the forward and backward pass of one part.
It does not measure a full training step ([#1303](https://github.com/theschoolofai/era-v5-lab/pull/1303), [#1304](https://github.com/theschoolofai/era-v5-lab/pull/1304), [#1321](https://github.com/theschoolofai/era-v5-lab/pull/1321)).

The first runs on a GPU led to these rules ([#1329](https://github.com/theschoolofai/era-v5-lab/pull/1329), [#1526](https://github.com/theschoolofai/era-v5-lab/pull/1526)):

- Each timer runs in its own process, so a timer that runs out of memory stops only itself.
- Each timer runs under a memory cap below the size of the card.
  Without the cap, a shape that did not fit ran from shared system memory.
  It ran many times slower, and nothing in the output said so.
  With the cap, that shape stops and is recorded as out of memory.
- Each timer warms up before it measures.
  With a short warm-up, the times read high while the clock of the GPU rose.

Times in float32 and in bf16 (bfloat16, a half-size number format) are reported apart and never added.
The runner that starts the timers, and each timer, take the shape as an input, with no default in the code ([#1531](https://github.com/theschoolofai/era-v5-lab/pull/1531), [#1743](https://github.com/theschoolofai/era-v5-lab/pull/1743)).
This follows TSAI's rule for all teams: the run passes in every stage value, and every report names the values it used.
Every log names the commit of the code that wrote it ([#1526](https://github.com/theschoolofai/era-v5-lab/pull/1526), [#1531](https://github.com/theschoolofai/era-v5-lab/pull/1531)).
The times are [number: waiting for TSAI].

#### Where the memory goes

A block is one layer of the model.
For [text: waiting for TSAI, a part of the model], the KE2 team counted the bytes that each block keeps for the backward pass.
PyTorch's hooks for saved tensors make this count.
On a GPU, the count equalled the bytes that the memory allocator was asked for, to the byte.
The team then compared other ways to compute the same block.
Recomputing the part in the backward pass gave bit-identical results and kept much less memory ([#1439](https://github.com/theschoolofai/era-v5-lab/pull/1439), [#1442](https://github.com/theschoolofai/era-v5-lab/pull/1442)).
The saving is [number: waiting for TSAI].

#### Computing a part in pieces of the sequence

The memory of [text: waiting for TSAI, a part of the model] grows with the length of the sequence.
The KE2 team computed this part on pieces of the sequence, one piece at a time ([#1627](https://github.com/theschoolofai/era-v5-lab/pull/1627), [#1637](https://github.com/theschoolofai/era-v5-lab/pull/1637)).
At the shapes tested, the output and every gradient were bit-equal to those of the whole sequence.
This held with and without recomputing each piece in the backward pass.
A later check ran the part again in separate processes, under the default and the deterministic algorithms of PyTorch ([#1760](https://github.com/theschoolofai/era-v5-lab/pull/1760)).
On a CPU, the output and every gradient were bit-equal across the processes.
This held for the whole sequence, for the pieces, and for the pieces with recomputing.
A restart runs in a new process, so a restart needs this kind of repeat.
Bit-equality is what these shapes gave.
A different shape can change the last bits, so the check reports the largest difference.
Computing in pieces lowered the peak memory by [number: waiting for TSAI].
The time changed by [number: waiting for TSAI].
At the longest sequence tested, the part fitted in memory only when it was computed in pieces.
Recomputing each piece lowered the peak memory further, and it added [number: waiting for TSAI] to the time.
The size of a piece and the choice to recompute are values that the run passes in with each stage.
This follows TSAI's rule for every stage value.
[text: waiting for TSAI, the values that the main run uses]

#### A fused kernel

A kernel is a program that runs on the GPU.
A fused kernel does several steps in one pass, so it keeps fewer tensors in memory between the steps.
The KE2 team wrote a fused kernel for the same part, as a prototype ([#1655](https://github.com/theschoolofai/era-v5-lab/pull/1655), [#1684](https://github.com/theschoolofai/era-v5-lab/pull/1684), [#1692](https://github.com/theschoolofai/era-v5-lab/pull/1692)).
On a CPU, the team checked a float64 version of the kernel's maths and gradients against the reference.
On a GPU, its bf16 output and every gradient matched the reference in bf16 within the tolerance, at every shape tested.
A second run in the same process gave the same bits.
The check across separate processes needs a GPU for this kernel, and it has not run yet ([#1760](https://github.com/theschoolofai/era-v5-lab/pull/1760)).
Against a float32 reference, its largest errors were no larger than those of the reference in bf16.
For this part alone, it was faster than the version in pieces by [number: waiting for TSAI].
Its peak memory was lower by [number: waiting for TSAI].
Recomputing in the backward pass made it slower and did not lower the peak memory.
So the team kept recomputation only as a control.
The timing used synthetic inputs, not training text.
[text: waiting for TSAI, whether the main run uses this kernel]

#### Tests on a stack shaped like production

The Architecture team wrote tests for [text: waiting for TSAI, a part of the model] ([#1327](https://github.com/theschoolofai/era-v5-lab/pull/1327)).
The KE2 team ran the same test file, unchanged, on a stack built from the production files that are public.
Stand-ins, marked as temporary, took the place of the files that are not released yet.
All but [number: waiting for TSAI] of the tests passed.
A finite-difference check estimates a gradient by moving each weight by a small step.
The KE2 team showed that the failures came from the resolution of that check, not from the backward pass ([#1525](https://github.com/theschoolofai/era-v5-lab/pull/1525)).

#### A faster input path

The KE2 team wrote a faster input path in the code of the Performance team.
It applies to [text: waiting for TSAI, one setting of the input side of the model].
In every tested case, its outputs and the gradients of its weights were bit-equal to those of the earlier path.
It was faster by [number: waiting for TSAI] for that part alone, not for a full training step ([#1551](https://github.com/theschoolofai/era-v5-lab/pull/1551), [#1560](https://github.com/theschoolofai/era-v5-lab/pull/1560)).

#### What these checks cannot tell

The checks ran at the shapes and on the hardware that the lab had at the time.
A timer measures one part of the model, not a full training step.
A test with stand-ins says nothing about the files that the stand-ins replace.
The referee checked the head code at the commits that it names. A later change to that code needs its own run.
The fused kernel is a prototype. Its times are for one part on synthetic inputs, not for a training step.
The check across separate processes ran on a CPU at small shapes. It has not run on a GPU yet.
Every process ran on the same machine, with the same thread count and PyTorch version. A restart on another machine is not covered.
[text: waiting for TSAI. The shapes of the main run, and the checks at those shapes, go here]

---

## Review record (remove this section before publishing)

This record is public, like the rest of the pull request. Put only public facts in it: yes or no, and links to
public pull requests. Never link to the CAP chat.

How to fill it:

1. Each owner team writes its part in place of its `[text: ...]` line, or sends the text to Release.
2. Release edits each part for style only, and sends the edit back to the writer.
3. The lead of each owner team gives an OK on its part in a pull request comment.
4. Write `[number: waiting for TSAI]` for any number that TSAI has not approved.
5. Run `python teams/11-release/style/check_style.py <this file> --numbers` and clear every error.
6. TSAI approves and merges this pull request.

| Part | Owner team | Source | Lead OK |
|---|---|---|---|
| Opening | Performance | this section's rule, shared with KE2 | Performance: no; KE2: no |
| How the lab measures speed | Performance | `teams/06-performance/docs/METRICS.md`, [#1735](https://github.com/theschoolofai/era-v5-lab/pull/1735) | Performance: no |
| The data loader | Performance | `teams/06-performance/docs/MIXTURE_LOADER.md`, [#991](https://github.com/theschoolofai/era-v5-lab/pull/991), [#1265](https://github.com/theschoolofai/era-v5-lab/pull/1265), [#1435](https://github.com/theschoolofai/era-v5-lab/pull/1435), [#1662](https://github.com/theschoolofai/era-v5-lab/pull/1662), [#1547](https://github.com/theschoolofai/era-v5-lab/pull/1547), [#1549](https://github.com/theschoolofai/era-v5-lab/pull/1549), [#1559](https://github.com/theschoolofai/era-v5-lab/pull/1559), [#1568](https://github.com/theschoolofai/era-v5-lab/pull/1568), [#1649](https://github.com/theschoolofai/era-v5-lab/pull/1649), [#1709](https://github.com/theschoolofai/era-v5-lab/pull/1709), [#1620](https://github.com/theschoolofai/era-v5-lab/pull/1620), [#1672](https://github.com/theschoolofai/era-v5-lab/pull/1672), [#1740](https://github.com/theschoolofai/era-v5-lab/pull/1740), [#1455](https://github.com/theschoolofai/era-v5-lab/pull/1455) | Performance: no |
| The optimiser step | Performance | `teams/06-performance/results/r5_muon_step_speed.md`, [#1302](https://github.com/theschoolofai/era-v5-lab/pull/1302), [#1516](https://github.com/theschoolofai/era-v5-lab/pull/1516), [#1731](https://github.com/theschoolofai/era-v5-lab/pull/1731), [#1732](https://github.com/theschoolofai/era-v5-lab/pull/1732), [#1319](https://github.com/theschoolofai/era-v5-lab/pull/1319), [#1569](https://github.com/theschoolofai/era-v5-lab/pull/1569) | Performance: no |
| Number formats | Performance | `teams/06-performance/results/dtype_audit/README.md`, [#1317](https://github.com/theschoolofai/era-v5-lab/pull/1317), [#1348](https://github.com/theschoolofai/era-v5-lab/pull/1348) | Performance: no |
| What KE2 checked (the opening, from the approved Gate 3 and Gate 4 updates) | KE2 | `updates/gate3.md`, `updates/gate4.md` | KE2: no |
| A time counts only after the referee passes | KE2, with Performance | [#1130](https://github.com/theschoolofai/era-v5-lab/pull/1130), [#1139](https://github.com/theschoolofai/era-v5-lab/pull/1139), [#1163](https://github.com/theschoolofai/era-v5-lab/pull/1163), [#1174](https://github.com/theschoolofai/era-v5-lab/pull/1174), [#1191](https://github.com/theschoolofai/era-v5-lab/pull/1191), [#1210](https://github.com/theschoolofai/era-v5-lab/pull/1210), [#1266](https://github.com/theschoolofai/era-v5-lab/pull/1266) | KE2: no; Performance: no |
| Every token ID | KE2 | [#499](https://github.com/theschoolofai/era-v5-lab/pull/499), [#1115](https://github.com/theschoolofai/era-v5-lab/pull/1115) | KE2: no |
| A restart gives the same run | KE2, with Infrastructure | [#1197](https://github.com/theschoolofai/era-v5-lab/pull/1197) | KE2: no; Infrastructure: no |
| Timing one part at a time | KE2 | [#1303](https://github.com/theschoolofai/era-v5-lab/pull/1303), [#1304](https://github.com/theschoolofai/era-v5-lab/pull/1304), [#1321](https://github.com/theschoolofai/era-v5-lab/pull/1321), [#1329](https://github.com/theschoolofai/era-v5-lab/pull/1329), [#1526](https://github.com/theschoolofai/era-v5-lab/pull/1526), [#1531](https://github.com/theschoolofai/era-v5-lab/pull/1531), [#1743](https://github.com/theschoolofai/era-v5-lab/pull/1743) | KE2: no |
| Where the memory goes | KE2 | [#1439](https://github.com/theschoolofai/era-v5-lab/pull/1439), [#1442](https://github.com/theschoolofai/era-v5-lab/pull/1442) | KE2: no |
| Computing a part in pieces of the sequence | KE2 | `teams/04-ke2/results/timing/r1_lattn_chunked/README.md`, [#1627](https://github.com/theschoolofai/era-v5-lab/pull/1627), [#1637](https://github.com/theschoolofai/era-v5-lab/pull/1637), `teams/04-ke2/results/timing/lattn_two_process/README.md`, [#1760](https://github.com/theschoolofai/era-v5-lab/pull/1760) | KE2: no |
| A fused kernel | KE2 | `teams/04-ke2/results/timing/fused_lattn_mix/README.md`, [#1655](https://github.com/theschoolofai/era-v5-lab/pull/1655), [#1684](https://github.com/theschoolofai/era-v5-lab/pull/1684), [#1692](https://github.com/theschoolofai/era-v5-lab/pull/1692), [#1760](https://github.com/theschoolofai/era-v5-lab/pull/1760) | KE2: no |
| Tests on a stack shaped like production | KE2, with Architecture | [#1327](https://github.com/theschoolofai/era-v5-lab/pull/1327), [#1525](https://github.com/theschoolofai/era-v5-lab/pull/1525) | KE2: no; Architecture: no |
| A faster input path | KE2, with Performance | [#1551](https://github.com/theschoolofai/era-v5-lab/pull/1551), [#1560](https://github.com/theschoolofai/era-v5-lab/pull/1560) | KE2: no; Performance: no |

- [ ] The text names teams only, and no person
- [ ] The text states no model design detail
- [ ] Every number is approved by TSAI, or reads `[number: waiting for TSAI]`
- [ ] A team member commented on this pull request
- [ ] TSAI approved this pull request
