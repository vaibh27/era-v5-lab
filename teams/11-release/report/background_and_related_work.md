# Run report: Background and Related Work (first draft)

**Date:** 7 Dec 2026
**Owner of this section:** Release, with Data A, Tokenizer, KE2, Architecture and Post-training
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## Background and Related Work

The ERA V5 lab of The School of AI (TSAI) builds on published work and on the lab before it. This section names that
work and describes each method in general terms. It keeps a clear line between what others published and what this
lab adds. It does not describe the design of the model. TSAI publishes the design with the release.

### The previous lab

The ERA V4 lab of TSAI trained a model and published its run report at https://lightninglm.theschoolofai.in/. This
report follows the shape of that report. [text: Release writes what the V5 lab keeps from the V4 lab, and what it does
differently, after TSAI approves the comparison]

### Training data

[text: Data A writes this. The published methods behind the cleaning, the duplicate removal and the shard writer, in
general terms, with the papers or tools they come from]

The public data sources and their licences are in Training Data and in Licence and Attribution.

### Tokenizer

The Tokenizer team froze the tokenizer p1536 for training. [text: Tokenizer writes this. The published tokenizer
methods that the frozen tokenizer builds on, in general terms, with the papers they come from]

### The model

[text: waiting for TSAI. Architecture and KE2 write this part after TSAI publishes the model design, because the
related work points to the design]

### Post-training

The Post-training team's code covers supervised fine-tuning (SFT), reinforcement learning (RL) and Deletion Tuning.
Others published each of these methods before this lab began.

Supervised fine-tuning adapts a base language model to follow instructions and structured chat formats by training on prompt and response examples.
Published instruction-tuning work established this stage as the standard bridge from pre-training to assistant behaviour: [FLAN](https://arxiv.org/abs/2109.01652) and [InstructGPT](https://arxiv.org/abs/2203.02155).
In this lab, SFT also tests forgetting on held-out pre-training slices alongside chat turn closure.

Reinforcement learning with verifiable rewards (RLVR) updates a model using automated checks, such as unit tests for code or exact graders for maths.
Group-relative policy optimisation scores multiple completions per prompt without a separate critic network.
The lab's loop implements [GRPO](https://arxiv.org/abs/2402.03300), [Dr. GRPO](https://arxiv.org/abs/2503.20783), [RLOO](https://arxiv.org/abs/2402.14740) and [GSPO](https://arxiv.org/abs/2507.18071).
Each method normalises rewards across completions from the same prompt and updates the policy toward higher-scoring responses.
Published RL reports also study stability controls, such as keeping routing parameters fixed or replaying rollout paths during policy updates.

Deletion Tuning ([The Surprising Effectiveness of Deleting Weights in LLM Post-Training](https://arxiv.org/abs/2611.10866)) adapts a pretrained model by learning binary weight masks over linear layers.
During training, continuous gate logits modulate weights smoothly, and at evaluation time the hard mask bakes directly into standard linear layers.
This lab ports the official code repository ([agentic-learning-ai-lab/deleting-weights](https://github.com/agentic-learning-ai-lab/deleting-weights), pinned commit `94f0340e`) alongside full-parameter fine-tuning so both methods can be compared directly.

### Position of this work

[text: Release writes this last, after each team's part is in and TSAI publishes the model design. It says what is
prior work and what is new to this lab]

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
| Opening and the previous lab | Release | `report/report_outline.md` (the V4 run report as the model for the shape) | Release: yes |
| Training data | Data A | [text: waiting for Data A] | Data A: no |
| Tokenizer | Tokenizer | `report/report_outline.md` (claim table: the frozen tokenizer p1536, approved at Gate 3) | Tokenizer: no |
| The model | Architecture, KE2 | Waits until TSAI publishes the model design ([TSAI review on #1023](https://github.com/theschoolofai/era-v5-lab/pull/1023#pullrequestreview-6103258935)) | Architecture: yes (placeholder only); KE2: no |
| Post-training | Post-training | `teams/10-post-training/README.md`, `teams/10-post-training/rl-loop/README.md`, `teams/10-post-training/dt/README.md` | Post-training: no |
| Position of this work | Release | Written last | Release: no |

- [ ] The text names teams only, and no person
- [ ] The text states no model design detail
- [ ] Every number is approved by TSAI, or reads `[number: waiting for TSAI]`
- [ ] A team member commented on this pull request
- [ ] TSAI approved this pull request
