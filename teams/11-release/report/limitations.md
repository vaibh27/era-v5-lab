# Run report: Limitations (first draft)

**Date:** 9 Dec 2026
**Owner of this section:** Evaluation, with Release
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## Limitations

### What the model gets wrong

[text: waiting for Evaluation. What the model gets wrong, from the evaluation of the main run]

### What the training data cannot rule out

- The model learns from public web text and code. Such text holds errors, bias and unsafe content. Cleaning removes
  some of it, not all of it.
- The cleaner cannot find every personal detail or secret.
- The main run skips duplicate removal and the benchmark check. Copies and benchmark items can stay in its training
  text.
- Part of the Indian-language text is machine-translated, from the synthetic part of Sangraha.

### What the results cannot show

- The scores during training come from a small set of questions, not from the full benchmarks. Early scores can be
  above a random guess with no learning.
- Each language has a small set of questions, so a small gap between the scores of two languages can come from chance.
- Each dry run was one short run with one seed. The dry runs show no result for the full model.
- The base model has no safety test. The safety tests run on the chat model, after post-training.
- The quantized versions lose some quality, and leave out some parts of the model.

[text: waiting for Evaluation. Any other limit of the evaluation of the main run]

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
| What the model gets wrong | Evaluation | [text: waiting for Evaluation] | Evaluation: no |
| What the training data cannot rule out | Release, from Data A and Data B | The model card: Limitations and risks, Personal data, Training data. The main-run item: [#1392](https://github.com/theschoolofai/era-v5-lab/pull/1392), [#1582](https://github.com/theschoolofai/era-v5-lab/pull/1582) | Release: yes. Data A: no. Data B: no |
| What the results cannot show | Release, from Evaluation | The model card: Evaluation, Safety evaluation, What this card does not claim, Quantized versions | Release: yes. Evaluation: no |

- [ ] The text names teams only, and no person
- [ ] The text states no model design detail
- [ ] Every number is approved by TSAI, or reads `[number: waiting for TSAI]`
- [ ] A team member commented on this pull request
- [ ] TSAI approved this pull request
