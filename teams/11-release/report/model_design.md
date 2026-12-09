# Run report: Model Design (first draft)

**Date:** 7 Dec 2026
**Owner of this section:** Architecture
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## Model Design

[text: waiting for TSAI. The design and the size of the model go here once TSAI publishes them]

### How the Architecture team tested design changes

The Architecture team designs the model and writes the settings that the training run uses.
Before the main run, the team tested design changes on small models.
Each test changed one setting and kept every other setting the same.
A seed fixes the random choices of a run, such as the starting weights.
The team ran tests with several seeds, to see how much a score moves by chance.
The difference between the highest and the lowest score across the seeds is the seed spread.

The team scored every test on the same held-out text, which training never reads.
The score is bits per byte: how many bits the model needs, on average, to predict one byte of that text.
A lower score is better.
The score is the mean of the scores for English, for code and for the Indian languages.
A change won only when its score was lower than the baseline's by more than the larger of the two seed spreads.
It also could not be worse than the runner-up on code, or on the Indian languages, by more than the seed spread.
Otherwise the earlier setting stayed.
[#180](https://github.com/theschoolofai/era-v5-lab/pull/180) and [#197](https://github.com/theschoolofai/era-v5-lab/pull/197) record this rule.
The team also wrote down the tests in which no change won.

### What the tests decided

TSAI reviews the work of the lab at fixed review points, called gates.
TSAI took the design decisions.
At Gate 2 and Gate 3, the proposals and test results of the team were part of the evidence.
[text: waiting for TSAI. The decisions on the model design go here once TSAI publishes the design]

The evidence is in the public repository:

- the rule for scoring the tests ([#180](https://github.com/theschoolofai/era-v5-lab/pull/180) and [#197](https://github.com/theschoolofai/era-v5-lab/pull/197))
- the proposal for Gate 2, which named no winner ([#374](https://github.com/theschoolofai/era-v5-lab/pull/374))
- the settings signed at Gate 2 ([#447](https://github.com/theschoolofai/era-v5-lab/pull/447))
- a re-run of one test with a new seed, by a student from another team ([#659](https://github.com/theschoolofai/era-v5-lab/pull/659) and [#668](https://github.com/theschoolofai/era-v5-lab/pull/668))

### What the small tests cannot tell

A small test uses a much smaller model and much less text than the main run.
It cannot show how the full-size model learns from the full training text.
The team marked every comparison that it did not run as not measured.
[text: waiting for TSAI. The limits that apply to the published design go here]

---

## Review record (remove this section before publishing)

This record is public, like the rest of the pull request. Put only public facts in it: yes or no, and links to
public pull requests. Never link to the CAP chat.

How to fill it:

1. Architecture writes the section, or sends the text to Release.
2. Release edits for style only, and sends the edit back.
3. The Architecture lead gives an OK in a pull request comment.
4. Write `[number: waiting for TSAI]` for any number that TSAI has not approved.
5. Run `python teams/11-release/style/check_style.py <this file> --numbers` and clear every error.
6. TSAI approves and merges this pull request.

| Part | Owner team | Source | Lead OK |
|---|---|---|---|
| Model Design | Architecture | Gate 2 and Gate 3 evidence ([#197](https://github.com/theschoolofai/era-v5-lab/pull/197), [#374](https://github.com/theschoolofai/era-v5-lab/pull/374), [#447](https://github.com/theschoolofai/era-v5-lab/pull/447), [#659](https://github.com/theschoolofai/era-v5-lab/pull/659), [#668](https://github.com/theschoolofai/era-v5-lab/pull/668)); model design detail waits for TSAI ([TSAI review on #1023](https://github.com/theschoolofai/era-v5-lab/pull/1023#pullrequestreview-6103258935)) | Architecture: yes |

- [ ] The text names teams only, and no person
- [ ] The text states no model design detail
- [ ] Every number is approved by TSAI, or reads `[number: waiting for TSAI]`
- [ ] A team member commented on this pull request
- [ ] TSAI approved this pull request
