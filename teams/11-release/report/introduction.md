# Run report: Introduction (first draft)

**Date:** 9 Dec 2026
**Owner of this section:** Release, with Data B and Evaluation
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## Introduction

The ERA V5 lab of The School of AI (TSAI) builds and trains its own language model. Students of the lab work in
teams, and each team owns one part of the work. The work is in a public repository, so anyone can follow it.

The lab trains this model to learn how a language model is built, and to share each step in public. It is a research
model. The base model, from the main run, continues the text that it is given. Post-training turns the base model into
a chat model.

[text: waiting for TSAI. The design and the size of the model, once TSAI publishes them]

### Indian languages

[text: waiting for Data B. Why the lab trains on Indian-language text, and what makes that text hard to clean]

Text in Indian languages, in their own scripts, is 8% of every training batch.

### How the lab tests the model

[text: waiting for Evaluation. How the lab tests the model, in plain words]

During training, Evaluation scores each checkpoint on a small set of questions from the benchmarks MMLU and MILU.

### What this report covers

Each section of this report has an owner team. The sections follow the work in order:

- Background and Related Work: the published work that the lab builds on.
- Training Data, Tokenizer, KE2, Model Design and Growth: how the lab built its inputs and its model.
- Training Speed and Correctness, Training Infrastructure, and Monitoring the Training Run: how the lab ran training.
- Evaluation, The Training Run, and What Went Wrong and How We Fixed It: what happened during the main run.
- Post-training, Quantization and Serving, and Results: the chat model, the smaller versions and the scores.
- Limitations, Reproducibility and Conclusion: what the results do not show, and how to run the code again.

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
| Opening | Release | The model card, Overview and Intended use (`model_card/model_card_v0.md`) | Release: yes |
| Indian languages | Data B | The 8%: `updates/gate3.md` and the claim table of `report/report_outline.md`. The rest: [text: waiting for Data B] | Data B: no |
| How the lab tests the model | Evaluation | The model card, Evaluation. The rest: [text: waiting for Evaluation] | Evaluation: no |
| What this report covers | Release | `report/report_outline.md` | Release: yes |

- [ ] The text names teams only, and no person
- [ ] The text states no model design detail
- [ ] Every number is approved by TSAI, or reads `[number: waiting for TSAI]`
- [ ] A team member commented on this pull request
- [ ] TSAI approved this pull request
