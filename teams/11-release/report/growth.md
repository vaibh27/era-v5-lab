# Run report: Growth (first draft)

**Date:** 7 Dec 2026
**Owner of this section:** Architecture
**Outline:** [report_outline.md](report_outline.md)

The text between the horizontal lines is the section. The review record is for the pull request only.

---

## Growth

The Architecture team tested how a trained model could become larger while retaining learned computation and recoverable training state.
The work covered dense-to-expert conversion, copied layers and expert expansion.
The experiments established bounded findings, not a completed production training lineage.

[text: waiting for TSAI. The published growth stages and their model-design details belong here]

### Inheriting trained computation

The team used the [run report of the ERA V4 lab](https://lightninglm.theschoolofai.in/) as prior work.
Its growth and failure-mode sections describe preserving learned interfaces and checking each transformation.
Our experiments tested those principles in the lab code; they did not reproduce the earlier project's full training run.

A mixture of experts uses a router to select specialist networks for each token.
A shared expert supplies computation for every token.
The team inherited trained feed-forward channels instead of replacing expert weights with random initialisations.

The experiments used distinct inheritance recipes.
The small shared-channel test copied selected channels into its shared expert.
The later loss rehearsal used a different copy recipe, recorded in [#1299](https://github.com/theschoolofai/era-v5-lab/pull/1299).
These recipes do not preserve the same computation and require separate checks.

Conversion followed architectural roles rather than tensor shapes alone.
The converter constructed the target model's expected keys and required strict loading.
This prevents missing or misnamed tensors from silently retaining random initialisations.
It checks transfer integrity, not equal predictions or balanced routing.
The [study](../../05-architecture/lab5/growth/GROWTH_STUDY.md) and [implementation](../../05-architecture/harness/GROWTH_IMPLEMENTATION.md) are recorded in [#897](https://github.com/theschoolofai/era-v5-lab/pull/897) and [#1137](https://github.com/theschoolofai/era-v5-lab/pull/1137).

### Depth mappings and early findings

The team compared explicit orders of copied layers.
A terminal-ending map finishes on the source layer whose representation the prediction head learned to read.
An interior-ending map changes that interface, although the head remains trainable during continuation.

The first small test favoured terminal-ending depth.
The later small test produced mixed preferences across branches and seeds.
It retained the terminal-ending parent declared before the comparison, rather than selecting a different parent after seeing results.
The proposed repair for an interior-ending candidate remains untested.

The shared-channel and expert-expansion comparisons also produced mixed findings.
Calibration-informed shared-channel selection alone did not consistently improve the final result.
Temporary family protection prevented selecting sibling experts together during its window, but concentration returned afterward.
Sibling experts descend from the same trained parent.
The [results](../../05-architecture/lab5/growth/RESULTS.md) retain these findings and the routing failures.

Comparisons matched parents, data order and exposure within each tested pair.
Conditions differed between runs, so absolute scores cannot isolate a change's benefit across runs.
The small tests used less training than the prescribed protocol and did not establish a production recipe or statistical significance.

### Loss change and recovery

Correctly copied tensors do not always preserve a model's function.
Added layers change computation, and routing can change which inherited functions contribute.
The team therefore separated parity checks from measurements of initial loss change and subsequent recovery.
The checker scores the parent and grown model on identical frozen evaluation batches.

The dense-conversion rehearsal preserved measured loss when the added routed contribution was disabled.
Enabling that contribution produced recovery failures in the initial short rehearsal.
A follow-up changed several conditions together and could not explain its outcome causally.
The team then completed comparisons that changed one condition at a time.
Those tests did not establish consistent recovery across seeds.
TSAI accepted [#1299](https://github.com/theschoolofai/era-v5-lab/pull/1299) as evidence and retained PARTIAL status.
The [recovery record](../../05-architecture/lab5/readiness_r2/README.md) preserves the failures; the later expert-expansion pass does not replace them.

### Expert expansion with optimizer carry

Architecture and KE2 checked expert expansion in a small proxy.
Each child inherited its parent's expert weights, router row and optimizer momentum.
The gate required populated, independent momentum for every expert and left the parent model and optimizer unchanged.
KE2 supplied the expansion and child-router perturbation in [#1423](https://github.com/theschoolofai/era-v5-lab/pull/1423) and [#1431](https://github.com/theschoolofai/era-v5-lab/pull/1431).
Architecture bound these functions to the gate in [#1396](https://github.com/theschoolofai/era-v5-lab/pull/1396).

The matched arms used exact copies or seeded perturbation of new router rows, controlled by epsilon.
The settings below identify the proxy comparison, not a published production plan.
Both used identical parents, training order and evaluation inputs from a synthetic learnable token process.
Loss is mean negative log likelihood, abbreviated NLL; lower is better.

| Arm | Parent NLL | Initial grown NLL | Signed increase | Allowed increase | First recovery update |
| --- | ---: | ---: | ---: | ---: | ---: |
| epsilon 0 | 3.223684 | 3.220424 | -0.003260 | 0.001 | 0 |
| epsilon 0.01 | 3.223684 | 3.220424 | -0.003260 | 0.01 | 0 |

TSAI defined the initial-loss bound as a signed increase, so a decrease passes.
Both arms passed this check and optimizer carry.
Recovery required loss no greater than the parent's loss plus 0.005 within 200 updates.
Both met that threshold immediately and completed the continuation.
This is threshold satisfaction at initialisation, not observed recovery from a loss spike.

Exact copies changed loss because duplicated router rows changed selection.
The proxy normalises only its selected expert scores.
After duplication, both selected slots can contain identical copies of one parent instead of different parents.
The grown loss matched a frozen parent restricted to its highest-scoring expert on the evaluation slice.
There was no capacity dropping or normalisation over every grown expert.

| Arm | Same-parent selections before perturbation | After continuation | Families with distinct sibling selections after continuation |
| --- | ---: | ---: | ---: |
| epsilon 0 | 100% | 100% | 0 of 9 reached families |
| epsilon 0.01 | 100% | 18.75% | 2 of 12 reached families |

Perturbation broke some routing symmetry, without establishing useful specialisation of every expert or a quality advantage.
[text: waiting for TSAI. The published production growth settings belong here]
The [evidence](../../05-architecture/lab5/readiness_r2/expert_96_384_cpu.json) records configuration, seeds, data hashes, full loss traces and routing observations.

### Stage state and restart checks

Growth starts a new structural stage; ordinary resume restores an existing stage.
A learning-rate reset is not the same as clearing optimizer state.
The [warm-up comparison](../../05-architecture/lab5/growth/RUN3_LR_RESULTS.md) found conflicting rankings across seeds under a cold optimizer reset.
It does not establish the best warm-up with carried momentum.

Resume restores schedule progress, data position, randomness and the routing window without repeating conversion or restarting warm-up.
The team interrupted small stage runs after saving native checkpoints.
Resumed runs matched uninterrupted references for the recorded state and continuation checks.
This covered dense training, inherited shared-expert conversion, copied depth and expert expansion in the tested configuration.
The [qualification record](../../05-architecture/lab5/growth/RECOVERY_EVIDENCE.md) states the coverage and audit limits.
It does not certify every arm, arbitrary crash timing or distributed checkpoint publication.

### Routing and context at growth transitions

Separate [small router tests](../../05-architecture/lab5/router_adamw/README.md) compared ways to keep a fixed-size mixture of experts balanced and its experts active.
These small tests were not run at a growth transition and do not establish a remedy for the frozen growth runs.
The [sequence study](../../05-architecture/lab5/sequence_length/README.md) measured its own configuration, not combined growth and context extension.
An [inference-only context check](../../05-architecture/docs/long_context_plan.md) reduced unscaled extrapolation failure but did not demonstrate benefit from the extra prefix.
The [long-context toy study](../../05-architecture/lab5/long_context/README.md) found stronger retrieval with positions disabled at lengths where its rotary baseline degraded.
That toy was a synthetic retrieval task at toy size, trained directly on retrieval from scratch.
It did not test DroPE recalibration and does not show context extension in a language model.
DroPE removes rotary position information before recalibration.
Its [tested switch and config reader](../../05-architecture/lab5/long_context/recalibration.py) do not establish a completed recalibration run.
These studies remain separate from the structural-growth experiments reported here.

### Evidence limits

The expert-carry proxy scored only 12 evaluation targets, so recovery numbers are indicative.
Routing covered all 16 input positions, including ignored loss targets.
Attention, the shared expert and production scale are not covered by that gate.
TSAI accepted its evidence with the wording PARTIAL.

The small tests and carry gate use different configurations and optimizer policies; they are not one continuous production run.
They establish neither production memory fit nor distributed placement or production throughput.
Reversible computation, quantised expert training and changing data curricula appear in the ERA V4 run report.
They were outside these recorded small growth tests.

[text: waiting for TSAI. Evidence from the published production growth lineage belongs here]

---

## Review record (remove before publishing)

The section names teams only. Architecture, Release and TSAI approval of this text remain pending.
The numerical tables cite the public evidence and explicit TSAI rulings on [#1396](https://github.com/theschoolofai/era-v5-lab/pull/1396).
Other study scores are not republished.

| Part | Owner team | Evidence | Review state |
| --- | --- | --- | --- |
| Transfer, depth and early findings | Architecture | [Study](../../05-architecture/lab5/growth/GROWTH_STUDY.md); [delivery record](../../05-architecture/lab5/growth/DT3_DELIVERY.md); [#897](https://github.com/theschoolofai/era-v5-lab/pull/897); [#1137](https://github.com/theschoolofai/era-v5-lab/pull/1137) | Draft |
| Loss and recovery checks | Architecture | [Recovery record](../../05-architecture/lab5/readiness_r2/README.md); [evidence](../../05-architecture/lab5/readiness_r2/cpu_report.json); [#1299](https://github.com/theschoolofai/era-v5-lab/pull/1299) | Draft |
| Carried expert expansion | Architecture, KE2 | [Carry record](../../05-architecture/lab5/readiness_r2/EXPERT_96_384.md); [evidence](../../05-architecture/lab5/readiness_r2/expert_96_384_cpu.json); [#1396](https://github.com/theschoolofai/era-v5-lab/pull/1396); [#1423](https://github.com/theschoolofai/era-v5-lab/pull/1423); [#1431](https://github.com/theschoolofai/era-v5-lab/pull/1431) | Draft |
| Learning-rate reset, warm-up and native restart | Architecture | [Reset handoff](../../05-architecture/lab5/growth/LR_RESET_HANDOFF.md); [warm-up results](../../05-architecture/lab5/growth/RUN3_LR_RESULTS.md); [qualification](../../05-architecture/lab5/growth/RECOVERY_EVIDENCE.md); [#897](https://github.com/theschoolofai/era-v5-lab/pull/897) | Draft |
| Supporting router and context evidence | Architecture | [Router comparison](../../05-architecture/lab5/router_adamw/README.md); [sequence study](../../05-architecture/lab5/sequence_length/README.md); [context tests](../../05-architecture/lab5/long_context/README.md) | Draft; separate scope |
| Production stages and execution | Architecture | [text: waiting for TSAI] | Placeholder |

- [ ] Architecture lead OK on this report text
- [ ] Release style and evidence review
- [ ] TSAI approval of this report text and numerical reuse
