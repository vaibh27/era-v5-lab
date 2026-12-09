# Run report: Reproducibility (first draft)

**Date:** 9 Dec 2026
**Owner of this section:** Release, with Architecture and Infrastructure
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## Reproducibility

The combined repository holds the final code of every stage, from the data to the quantized files. Its README runs
each stage on a small sample. For each stage, it gives what the stage does and the command that runs it. It also gives
the check that the output passes, and where the output goes next.

| Stage | Owner team |
|---|---|
| Clean the text and write shards | Data A |
| Indian-language rules, share and romanised cap | Data B |
| Benchmark check of the training text | Evaluation |
| Tokenizer | Tokenizer |
| Output head | KE2 |
| Model and training | Architecture |
| Loader | Performance |
| Checkpoints and restart | Infrastructure |
| Dashboard and alarms | Monitoring |
| Evaluation of checkpoints | Evaluation |
| Post-training | Post-training |
| Quantization and export | Quantization |
| Checks of public text | Release |

The runs on a small sample show that the code runs from start to end. They do not repeat the main run.

[text: waiting for Architecture and Infrastructure. What a reader needs to repeat the main run: the configuration, the
data and the compute, as TSAI approves them]

[text: waiting for TSAI. Where the combined repository is published, and the licence of the code]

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
| The combined repository and its stages | Release | `release/combined_readme_v0.md`, `release/combined_repository.md` | Release: yes |
| How to repeat the main run | Architecture, Infrastructure | [text: waiting for Architecture and Infrastructure] | Architecture: no. Infrastructure: no |
| Where the code is published, and its licence | TSAI | Waits for TSAI | TSAI: no |

- [ ] The text names teams only, and no person
- [ ] The text states no model design detail
- [ ] Every number is approved by TSAI, or reads `[number: waiting for TSAI]`
- [ ] The text names no machine and no hardware
- [ ] A team member commented on this pull request
- [ ] TSAI approved this pull request
