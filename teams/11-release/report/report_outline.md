# ERA V5 Lab: run report outline

**Date:** 9 Dec 2026
**Owner of this outline:** Release

The run report is the long public document that explains how the lab built and trained the model.
The V4 run report (https://lightninglm.theschoolofai.in/) is the model for its shape.
This file lists the sections of the run report.
Each section has an owner team, a status and a lead confirmation.

## How to use this outline

- The owner team writes the text of its section.
- Release edits the text for style and runs `check_style.py` on it.
- TSAI approves the text before it goes into the run report.
- A section can have more than one owner team. The first team named leads the section.

**Status** is one of these:

- **empty:** nobody has written the text yet.
- **in progress:** the owner team is writing the text.
- **approved:** TSAI approved the text.

**Lead OK** tracks whether the lead of each owner team confirmed the section and its scope.
Write `pending` until they confirm. Then write `lead OK`. The table names the team, not the lead.
For a shared section, name each owner team, for example `Data A lead OK; Data B pending`.
This confirms the outline only. TSAI still approves the final text.

**First draft due** is a date that Release proposes and TSAI confirms. Sections on work that is done before the main
run have a fixed date, one week after the class of 5 Dec 2026. Sections that need the main run are due 7 days after
it ends.

## Sections

| Section | Owner team | Status | Lead OK | First draft due (proposed) |
|---|---|---|---|---|
| [Abstract](abstract.md) | Release | in progress | Release lead OK | 7 days after the main run |
| [Introduction](introduction.md) | Release, Data B, Evaluation | in progress | Release lead OK; Data B lead OK; Evaluation lead OK | 7 days after the main run |
| Background and Related Work | Release, Data A, Tokenizer, KE2, Architecture, Post-training | in progress | Release lead OK; Data A lead OK; Tokenizer lead OK; KE2 pending; Architecture lead OK; Post-training pending | 12 Dec 2026 |
| Training Data: General Text and Code | Data A, Evaluation | empty | Data A pending; Evaluation lead OK | 12 Dec 2026 |
| Training Data: Indian-language and Code-adjacent Text | Data B, Evaluation | empty | Data B pending; Evaluation lead OK | 12 Dec 2026 |
| Tokenizer | Tokenizer | empty | Tokenizer lead OK | 12 Dec 2026 |
| KE2 | KE2 | empty | pending | 12 Dec 2026 |
| [Model Design](model_design.md) | Architecture | in progress | Architecture lead OK | 12 Dec 2026 |
| [Growth](growth.md) | Architecture | in progress | Architecture lead OK | 12 Dec 2026 |
| Training Speed and Correctness | Performance, KE2 | empty | Performance lead OK; KE2 pending | 12 Dec 2026 |
| Training Infrastructure | Infrastructure | empty | pending | 12 Dec 2026 |
| Monitoring the Training Run | Monitoring | empty | Monitoring lead OK | 12 Dec 2026 |
| Evaluation | Evaluation | empty | Evaluation lead OK | 12 Dec 2026 |
| The Training Run | Infrastructure, Data A, Architecture, Monitoring | empty | Infrastructure pending; Data A lead OK; Architecture lead OK; Monitoring lead OK | 7 days after the main run |
| What Went Wrong and How We Fixed It | Monitoring, Infrastructure | empty | Monitoring lead OK; Infrastructure pending | 7 days after the main run |
| Post-training | Post-training | empty | pending | 7 days after the main run |
| Quantization and Serving | Quantization | empty | Quantization lead OK | 7 days after the main run |
| Results | Evaluation, Quantization | empty | Evaluation lead OK; Quantization lead OK | 7 days after the main run |
| [Limitations](limitations.md) | Evaluation, Release | in progress | Evaluation lead OK; Release lead OK | 7 days after the main run |
| [Reproducibility](reproducibility.md) | Release, Architecture, Infrastructure | in progress | Release lead OK; Architecture lead OK; Infrastructure pending | 7 days after the main run |
| [Licence and Attribution](licence_and_attribution.md) | Post-training, Data A, Data B | in progress | Post-training pending; Data A lead OK; Data B lead OK | 12 Dec 2026 |
| [Conclusion](conclusion.md) | Release | in progress | Release lead OK | 7 days after the main run |
| [Contributors and Acknowledgments](contributors_and_acknowledgments.md) | Release | in progress | Release lead OK | 12 Dec 2026 |
| [Resources and Citation](resources_and_citation.md) | Release | in progress | Release lead OK | 7 days after the main run |

## Claim table

Each claim in the run report has a row here, with the file that proves it. A claim with no evidence file stays out
of the report. The owner team of the section adds its claims. Release checks each evidence file.

| Claim | Section | Evidence | Status |
|---|---|---|---|
| The lab froze the tokenizer p1536 for training. | Tokenizer | `updates/gate3.md`, [#504](https://github.com/theschoolofai/era-v5-lab/pull/504) | Approved at Gate 3 |
| Indian-language text in its own script is 8% of every training batch. | Training Data: Indian-language and Code-adjacent Text | `updates/gate3.md`, [#400](https://github.com/theschoolofai/era-v5-lab/pull/400), [#522](https://github.com/theschoolofai/era-v5-lab/pull/522) | Approved at Gate 3 |
| [text: waiting for TSAI, a claim on the model design] | Model Design | `updates/gate2.md`, `updates/gate3.md`, [#447](https://github.com/theschoolofai/era-v5-lab/pull/447) | Approved at Gate 3 |
| [text: waiting for TSAI, an experiment on the model design] | Model Design | [#659](https://github.com/theschoolofai/era-v5-lab/pull/659), [#668](https://github.com/theschoolofai/era-v5-lab/pull/668), `teams/05-architecture/experiments/rotation_rahulni.md` | The decision is approved at Gate 3. Architecture's words ([comment on #921](https://github.com/theschoolofai/era-v5-lab/pull/921#issuecomment-7243715823)) wait until TSAI publishes the model design |
| [text: waiting for TSAI, a claim on the model design] | KE2 | `teams/04-ke2/gate3.md`, [#694](https://github.com/theschoolofai/era-v5-lab/pull/694), [#702](https://github.com/theschoolofai/era-v5-lab/pull/702) | Approved at Gate 3 |
| The first dry run finished, and a restore from its checkpoint matched bit for bit. | Training Infrastructure | `updates/gate3.md`, [#620](https://github.com/theschoolofai/era-v5-lab/pull/620), [#573](https://github.com/theschoolofai/era-v5-lab/pull/573), [#633](https://github.com/theschoolofai/era-v5-lab/pull/633) | Approved at Gate 3 |
| Every file of training text for the main run is checked against the benchmark questions before training reads it. | Evaluation | `model_card/model_card_v0.md`, [#784](https://github.com/theschoolofai/era-v5-lab/pull/784) | Approved in the model card |
| The one English web shard of the second dry run was not checked against the benchmark questions. The check in #641 covered the 41 shards of sample v0, not this shard. | Evaluation | [#641](https://github.com/theschoolofai/era-v5-lab/pull/641); [comment on #921](https://github.com/theschoolofai/era-v5-lab/pull/921#issuecomment-7243631618) | From the Evaluation lead. It changes only if TSAI shows a check |
| The second dry run finished all its planned steps. | The Training Run | `updates/gate4.md` ([#705](https://github.com/theschoolofai/era-v5-lab/pull/705)), [#869](https://github.com/theschoolofai/era-v5-lab/pull/869) | Approved: TSAI merged the Gate 4 update on 28 Nov 2026 |
| Architecture tested inherited computation, layer maps and role-aware strict conversion. | Growth | [Study](../../05-architecture/lab5/growth/GROWTH_STUDY.md), [delivery record](../../05-architecture/lab5/growth/DT3_DELIVERY.md), [#897](https://github.com/theschoolofai/era-v5-lab/pull/897), [#1137](https://github.com/theschoolofai/era-v5-lab/pull/1137) | Draft text; report approval pending |
| The small growth tests found mixed depth preferences and no consistent benefit from informed shared-channel selection alone. | Growth | [Results](../../05-architecture/lab5/growth/RESULTS.md), [#897](https://github.com/theschoolofai/era-v5-lab/pull/897) | Draft text; report approval pending |
| Temporary family protection prevented sibling co-selection during its window, but did not establish lasting load balance. | Growth | [Results](../../05-architecture/lab5/growth/RESULTS.md), [#897](https://github.com/theschoolofai/era-v5-lab/pull/897) | Draft text; report approval pending |
| The warm-up comparison used a cold optimizer reset and found conflicting rankings across seeds. | Growth | [Warm-up results](../../05-architecture/lab5/growth/RUN3_LR_RESULTS.md), [#897](https://github.com/theschoolofai/era-v5-lab/pull/897) | Draft text; report approval pending |
| The loss checker and controlled recovery reruns supplied accepted evidence, with the growth row kept PARTIAL. | Growth | [Recovery record](../../05-architecture/lab5/readiness_r2/README.md), [evidence](../../05-architecture/lab5/readiness_r2/cpu_report.json), [#1299](https://github.com/theschoolofai/era-v5-lab/pull/1299) | Evidence accepted; report text pending |
| Both small carried-expansion arms passed signed-increase and recovery gates; the recovery numbers are indicative. | Growth | [Carry record](../../05-architecture/lab5/readiness_r2/EXPERT_96_384.md), [evidence](../../05-architecture/lab5/readiness_r2/expert_96_384_cpu.json), [#1396](https://github.com/theschoolofai/era-v5-lab/pull/1396) | Evidence accepted as PARTIAL; report text pending |
| Identical copies changed the routed mixture; the grown loss matched a frozen parent restricted to its highest-scoring expert. | Growth | [Carry evidence](../../05-architecture/lab5/readiness_r2/expert_96_384_cpu.json), [#1396](https://github.com/theschoolofai/era-v5-lab/pull/1396) | Evidence accepted as PARTIAL; report text pending |
| Separate small tests of a fixed-size router did not test a growth transition or establish a remedy for the frozen growth lineage. | Growth | [Router comparison](../../05-architecture/lab5/router_adamw/README.md), [growth boundary](../../05-architecture/lab5/growth/DT3_DELIVERY.md), [#1093](https://github.com/theschoolofai/era-v5-lab/pull/1093) | Draft text; report approval pending |
| Sequence-length comparisons measured their own configuration, not combined growth and context extension. | Growth | [Sequence study](../../05-architecture/lab5/sequence_length/README.md), [#891](https://github.com/theschoolofai/era-v5-lab/pull/891) | Draft text; report approval pending |
| A position-free toy retained retrieval beyond lengths where the rotary baseline degraded; neither result establishes language-model context extension. | Growth | [Study record](../../05-architecture/lab5/long_context/README.md), [position-free results](../../05-architecture/lab5/long_context/results/needle_toy_posfree_seed1234.json), [rotary results](../../05-architecture/lab5/long_context/results/needle_toy_rope_seed1234.json), [#1003](https://github.com/theschoolofai/era-v5-lab/pull/1003) | Toy mechanism evidence; report text pending |
| The tested DroPE switch and config reader do not establish a completed recalibration run. | Growth | [Config reader](../../05-architecture/lab5/long_context/recalibration.py), [tests](../../05-architecture/tests/test_lab5_recalibration.py), [#1438](https://github.com/theschoolofai/era-v5-lab/pull/1438) | Code and tests; report text pending |
| The separate context-extension check used fixed pretrained weights and identical scored targets; it did not demonstrate a benefit from the extra prefix. | Growth | [Experiment record](../../05-architecture/docs/long_context_plan.md), [measurements](../../05-architecture/results/context_extension/approved_document_results.csv), [#825](https://github.com/theschoolofai/era-v5-lab/pull/825) | Inference-only evidence; report text pending |
| Native checkpoint interruption checks matched resumed and uninterrupted runs in their tested configurations. | Growth | [Qualification record](../../05-architecture/lab5/growth/RECOVERY_EVIDENCE.md), [receipts](../../05-architecture/lab5/growth/evidence/current-runtime-gpu/verification.json), [#897](https://github.com/theschoolofai/era-v5-lab/pull/897) | Bounded qualification; report text pending |

## A second, shorter paper

Capstone Lab 5 asks for a second, shorter paper on any new result that a team found. TSAI keeps the list of these
results, because unpublished work stays internal (`public_internal.md`). Release writes the outline of the short
paper, with an owner and a date for each section, once TSAI names the result.

## Changes to this outline

- 28 Nov 2026: Capstone Lab 5 asks for a section per team, an owner and a date for each section, and a claim table.
  Training Data is now two sections, one for Data A and one for Data B. Growth and Evaluation are new sections, for
  Architecture and Evaluation. Their leads confirm the new scopes. Each section has a proposed date for its first draft.
- 29 Nov 2026: the claims on the model design wait until TSAI publishes it. A rule for every section now says so
  ([TSAI review on #1023](https://github.com/theschoolofai/era-v5-lab/pull/1023#pullrequestreview-6103258935)).

## Rules for every section

- Write only about work that is done. Do not promise dates, sizes or results.
- Write `[number: waiting for TSAI]` in place of any number that TSAI has not approved.
- State no model design detail before TSAI publishes it. Write `[text: waiting for TSAI]` in its place ([TSAI review on #1023](https://github.com/theschoolofai/era-v5-lab/pull/1023#pullrequestreview-6103258935)).
- Name teams only. Do not name any person. Contributors and Acknowledgments lists the teams.
- Follow `teams/11-release/style/style_guide.md`.
