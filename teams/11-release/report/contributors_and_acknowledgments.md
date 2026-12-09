# Run report: Contributors and Acknowledgments (first draft)

**Date:** 7 Dec 2026
**Owner of this section:** Release
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## Contributors and Acknowledgments

### Contributors

TSAI ran the ERA V5 lab. Students of the lab worked in teams, and each team owned one part of the work. The work is
in the public lab repository: https://github.com/theschoolofai/era-v5-lab

| Team | Contributed |
|---|---|
| Data A | Source inventory and onboarding trials, cleaning and deduplication tools, shard writing, and verification for general text and code |
| Data B | The cleaning rules, reader audits and language checks for the Indian-language and code-adjacent text, and the share of each language |
| Tokenizer | The frozen tokenizer and its checks |
| KE2 | [text: waiting for KE2 and TSAI. The line can describe the model only after TSAI publishes its design] |
| Architecture | The model configuration, the training code and the settings of the dry runs |
| Performance | Faster training steps with correctness tests, and the loader |
| Infrastructure | The job queue, the checkpoints, the restart tests and the health checks |
| Monitoring | The dashboards and the alarms |
| Evaluation | The benchmarks, the benchmark check of the training text and the watcher that scores checkpoints |
| Post-training | The tuning code, the licence table and the chat format |
| Quantization | The quantization flow, the export and the Ollama path |
| Release | The public text, the style checker, the model card, the run report and the decision log |

[text: waiting for TSAI. Whether the report also lists the students of each team. Public text names teams only
today]

### Acknowledgments

TSAI set the goal of the lab and approved each decision before the lab acted on it.
[text: waiting for TSAI. Who provided the training compute]

The ERA V4 lab published the run report that this report follows in shape.

The lab's code includes code that others wrote. Each file keeps the notice of its authors:

- a training kernel from Apple, under Apple's licence
- a training kernel from LinkedIn's Liger Kernel, under the BSD 2-Clause licence
- optimizer code from nanochat, under the MIT licence
- Deletion Tuning code from the agentic learning ai lab, under the MIT licence

[text: waiting for TSAI]

Licence and Attribution records the confirmed training sources and their licences.
[text: waiting for TSAI. How the report credits the data sources, including the gated and restricted ones]

The Evaluation section names the public benchmarks and the papers they come from.

---

## Review record (remove this section before publishing)

This record is public, like the rest of the pull request. Put only public facts in it: yes or no, and links to
public pull requests. Never link to the CAP chat.

How to fill it:

1. Each team lead gives an OK on the row of the team in a pull request comment, or sends a new row.
2. Each team reports its checks for code from other projects. Release adds any required notice.
3. TSAI fills each `[text: waiting for TSAI]` line, or says what to write.
4. Run `python teams/11-release/style/check_style.py <this file> --numbers` and clear every error.
5. TSAI approves and merges this pull request.

| Part | Source | Lead OK |
|---|---|---|
| The team rows | `release/combined_repository.md` (What each team contributed). The KE2 row waits, as in `launch/launch_announcement_v0.md` | Each team: no |
| Whether the report lists the students | `public_internal.md` (Rule 3) and `report/report_outline.md` (Rules for every section) | TSAI: no |
| TSAI and the training compute | [text: waiting for TSAI] | TSAI: no |
| Code of others | `release/public_repo/PLAN.md` (Licence): the notices in `06-performance/kernels/triton_cce.py`, `06-performance/kernels/triton_liger.py`, `06-performance/models/optim.py` and `10-post-training/dt/mask.py` | Performance: no; Post-training: no |
| Data A code notices | The review found no third-party code requiring a notice in the files checked. It searched `teams/01-data-a` for licence and notice words, links to other code projects, names of known data pipelines and bundled files. It cannot rule out adaptations copied without any mark. [rules/registry.html](../../01-data-a/rules/registry.html) embeds historical submissions whose source files are not in this checkout. Release makes the final notice decision ([Release plan](../release/public_repo/PLAN.md), Licence) | Data A: no |
| Data sources | `release/release_checklist.md` (Licences): TSAI decides how the release credits them | TSAI: no |

- [ ] The text names teams only, and no person
- [ ] The text states no model design detail
- [ ] Every number is approved by TSAI, or reads `[number: waiting for TSAI]`
- [ ] A team member commented on this pull request
- [ ] TSAI approved this pull request
