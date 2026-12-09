# Run report: Training Speed and Correctness (first draft of KE2's part)

**Date:** 9 Dec 2026
**Owner of this section:** Performance, with KE2
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## Training Speed and Correctness

[text: Performance writes the opening and its own part. Performance leads this section]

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
The runner that starts the timers takes the shape as an input, with no default in the code.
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
| Opening and Performance's part | Performance | [text: waiting for Performance] | Performance: no |
| What KE2 checked (the opening, from the approved Gate 3 and Gate 4 updates) | KE2 | `updates/gate3.md`, `updates/gate4.md` | KE2: no |
| A time counts only after the referee passes | KE2, with Performance | [#1130](https://github.com/theschoolofai/era-v5-lab/pull/1130), [#1139](https://github.com/theschoolofai/era-v5-lab/pull/1139), [#1163](https://github.com/theschoolofai/era-v5-lab/pull/1163), [#1174](https://github.com/theschoolofai/era-v5-lab/pull/1174), [#1191](https://github.com/theschoolofai/era-v5-lab/pull/1191), [#1210](https://github.com/theschoolofai/era-v5-lab/pull/1210), [#1266](https://github.com/theschoolofai/era-v5-lab/pull/1266) | KE2: no; Performance: no |
| Every token ID | KE2 | [#499](https://github.com/theschoolofai/era-v5-lab/pull/499), [#1115](https://github.com/theschoolofai/era-v5-lab/pull/1115) | KE2: no |
| A restart gives the same run | KE2, with Infrastructure | [#1197](https://github.com/theschoolofai/era-v5-lab/pull/1197) | KE2: no; Infrastructure: no |
| Timing one part at a time | KE2 | [#1303](https://github.com/theschoolofai/era-v5-lab/pull/1303), [#1304](https://github.com/theschoolofai/era-v5-lab/pull/1304), [#1321](https://github.com/theschoolofai/era-v5-lab/pull/1321), [#1329](https://github.com/theschoolofai/era-v5-lab/pull/1329), [#1526](https://github.com/theschoolofai/era-v5-lab/pull/1526), [#1531](https://github.com/theschoolofai/era-v5-lab/pull/1531) | KE2: no |
| Where the memory goes | KE2 | [#1439](https://github.com/theschoolofai/era-v5-lab/pull/1439), [#1442](https://github.com/theschoolofai/era-v5-lab/pull/1442) | KE2: no |
| Computing a part in pieces of the sequence | KE2 | `teams/04-ke2/results/timing/r1_lattn_chunked/README.md`, [#1627](https://github.com/theschoolofai/era-v5-lab/pull/1627), [#1637](https://github.com/theschoolofai/era-v5-lab/pull/1637) | KE2: no |
| A fused kernel | KE2 | `teams/04-ke2/results/timing/fused_lattn_mix/README.md`, [#1655](https://github.com/theschoolofai/era-v5-lab/pull/1655), [#1684](https://github.com/theschoolofai/era-v5-lab/pull/1684), [#1692](https://github.com/theschoolofai/era-v5-lab/pull/1692) | KE2: no |
| Tests on a stack shaped like production | KE2, with Architecture | [#1327](https://github.com/theschoolofai/era-v5-lab/pull/1327), [#1525](https://github.com/theschoolofai/era-v5-lab/pull/1525) | KE2: no; Architecture: no |
| A faster input path | KE2, with Performance | [#1551](https://github.com/theschoolofai/era-v5-lab/pull/1551), [#1560](https://github.com/theschoolofai/era-v5-lab/pull/1560) | KE2: no; Performance: no |

- [ ] The text names teams only, and no person
- [ ] The text states no model design detail
- [ ] Every number is approved by TSAI, or reads `[number: waiting for TSAI]`
- [ ] A team member commented on this pull request
- [ ] TSAI approved this pull request
