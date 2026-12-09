# Run report: Abstract (first draft)

**Date:** 9 Dec 2026
**Owner of this section:** Release
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## Abstract

The ERA V5 lab of The School of AI (TSAI) built and trained its own language model in public. Students worked in
teams, and each team owned one part of the work, from the training data to the quantized files.

[text: waiting for TSAI. The design and the size of the model, once TSAI publishes them]

[text: waiting for the record of the main run. What the main run trained on, and how long it ran]

[text: waiting for Evaluation and TSAI. The main results, with the scores that TSAI approved]

This report describes each step, what went wrong and how the teams fixed it. The code and the records of every team
are in the public lab repository.

---

## Review record (remove this section before publishing)

This record is public, like the rest of the pull request. Put only public facts in it: yes or no, and links to
public pull requests. Never link to the CAP chat.

How to fill it:

1. Release writes the Abstract last, from the sections of the report. It gives no fact that the sections do not give.
2. Each owner team checks the sentence on its work, and its lead gives an OK in a pull request comment.
3. Write `[number: waiting for TSAI]` for any number that TSAI has not approved.
4. Run `python teams/11-release/style/check_style.py <this file> --numbers` and clear every error.
5. TSAI approves and merges this pull request.

| Part | Owner team | Source | Lead OK |
|---|---|---|---|
| The lab and its teams | Release | The model card, Overview (`model_card/model_card_v0.md`) | Release: yes |
| The model | TSAI | Waits until TSAI publishes the model design | TSAI: no |
| The main run | Infrastructure, Data A | The record of the main run | no |
| The results | Evaluation | The Evaluation and Results sections | Evaluation: no |

- [ ] The text names teams only, and no person
- [ ] The text states no model design detail
- [ ] Every number is approved by TSAI, or reads `[number: waiting for TSAI]`
- [ ] A team member commented on this pull request
- [ ] TSAI approved this pull request
