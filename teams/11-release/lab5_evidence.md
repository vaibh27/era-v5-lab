# Team 11 (Release): Capstone Lab 5 evidence list

**Date:** 1 Dec 2026
**Owner of this file:** Release

This file lists each task of the Release brief for Capstone Lab 5, with its evidence. It is due on Wed 2 Dec 2026,
7:00 AM IST. The Release lead was named as its owner in the G11 channel on 28 Nov.

The evidence is a file on main and the pull request that merged it, with the merge commit. Every Release pull request
of Lab 5 is merged.

## Tasks

| # | Task from the brief | Evidence | Status |
|---|---|---|---|
| Objective | The launch announcement, approved | `launch/launch_announcement_v0.md`, merged in [#600](https://github.com/theschoolofai/era-v5-lab/pull/600) (`afa244b8`), [#603](https://github.com/theschoolofai/era-v5-lab/pull/603) (`88b5b233`), [#753](https://github.com/theschoolofai/era-v5-lab/pull/753) (`f74bce4d`) and [#796](https://github.com/theschoolofai/era-v5-lab/pull/796) (`c8021de3`). Its line on the model design is a placeholder, in [#1023](https://github.com/theschoolofai/era-v5-lab/pull/1023) (`ad7e2ebb`) | Done. TSAI approves the final text, with the date and the dashboard link |
| Build | The model card, with an owner team for each section | `model_card/model_card_outline.md`, merged in [#878](https://github.com/theschoolofai/era-v5-lab/pull/878) (`00544974`). `model_card/model_card_v0.md`, merged in [#922](https://github.com/theschoolofai/era-v5-lab/pull/922) (`9dc00292`) | Done. Post-training's text and OK are on main, merged in [#1097](https://github.com/theschoolofai/era-v5-lab/pull/1097) (`b95bfffa`). Training infrastructure and Monitoring are drafted, merged in [#1135](https://github.com/theschoolofai/era-v5-lab/pull/1135) (`e5f2997b`) and [#1149](https://github.com/theschoolofai/era-v5-lab/pull/1149) (`e114904a`). The Data B lead gave the OK on the line on translated text ([comment on #1024](https://github.com/theschoolofai/era-v5-lab/pull/1024#issuecomment-7310528050)) |
| Build | The release checklist: what the release needs from each team, and by when | `release/release_checklist.md`, merged in [#878](https://github.com/theschoolofai/era-v5-lab/pull/878) (`00544974`) and [#1023](https://github.com/theschoolofai/era-v5-lab/pull/1023) (`ad7e2ebb`) | Done |
| 1 | The decision log: decisions, experiments and jobs | `records/decision_log.md`, merged in [#877](https://github.com/theschoolofai/era-v5-lab/pull/877) (`1d0c4509`), [#921](https://github.com/theschoolofai/era-v5-lab/pull/921) (`896a1845`), [#1023](https://github.com/theschoolofai/era-v5-lab/pull/1023) (`ad7e2ebb`) and [#1120](https://github.com/theschoolofai/era-v5-lab/pull/1120) (`76ae64cc`) | Done. The tokenizer decision is dated 16 Nov, as the Tokenizer lead asked ([comment on #877](https://github.com/theschoolofai/era-v5-lab/pull/877#issuecomment-7237386748)). The experiments and jobs of 28 to 30 Nov are in #1120 |
| 2 | The combined repository: one README that runs each stage on a sample, and what each team contributed | `release/combined_repository.md`, merged in [#879](https://github.com/theschoolofai/era-v5-lab/pull/879) (`a981f618`). `release/combined_readme_v0.md`, merged in [#943](https://github.com/theschoolofai/era-v5-lab/pull/943) (`280000c1`) | Done as draft v0. Release ran each stage on main except stage 1, which waits for Data A's command on a public sample. On 1 Dec, Release also ran one more command each for Data B, KE2, Architecture, Performance and Quantization, from their own files, merged in [#1129](https://github.com/theschoolofai/era-v5-lab/pull/1129) (`29191601`). Two parts still wait: training on the small sample, after Data A's public slice, and the llama.cpp step of Quantization |
| 3 | The papers: the run report, with a section for each team, an owner and a date for each section, and a claim table | `report/report_outline.md`, merged in [#880](https://github.com/theschoolofai/era-v5-lab/pull/880) (`fd4da0f9`), [#921](https://github.com/theschoolofai/era-v5-lab/pull/921) (`896a1845`) and [#1023](https://github.com/theschoolofai/era-v5-lab/pull/1023) (`ad7e2ebb`) | Done. The second, shorter paper waits for TSAI to name its result |
| 4 | Publish: the site plan, the Hugging Face upload checklist and the laptop run | `release/publish_plan.md`, merged in [#881](https://github.com/theschoolofai/era-v5-lab/pull/881) (`37f5d892`), [#921](https://github.com/theschoolofai/era-v5-lab/pull/921) (`896a1845`) and [#1023](https://github.com/theschoolofai/era-v5-lab/pull/1023) (`ad7e2ebb`). The site home page, `release/site_home_v1.md`, merged in [#993](https://github.com/theschoolofai/era-v5-lab/pull/993) (`a7ae5539`) | Done. The packager takes the approved card, merged in [#1014](https://github.com/theschoolofai/era-v5-lab/pull/1014) (`29531d8a`) |
| 4 | Publish: the dataset card | `release/dataset_card_v0.md`, merged in [#1024](https://github.com/theschoolofai/era-v5-lab/pull/1024) (`0ff20d30`). It links Data A's data card, `teams/01-data-a/data_card_v1.md`, merged in [#975](https://github.com/theschoolofai/era-v5-lab/pull/975) (`da838fa0`) | Done as a draft. Every lead OK is in, except the Post-training lead's on Sources and licences |
| 5 | The delivery table: what each team delivers, when, and what is blocked | `release/release_checklist.md`, merged in [#878](https://github.com/theschoolofai/era-v5-lab/pull/878) (`00544974`) | Done |
| 6 | The licence and safety section of the model card | `model_card/model_card_v0.md`, merged in [#922](https://github.com/theschoolofai/era-v5-lab/pull/922) (`9dc00292`): Licence and attribution, Personal data, Intended use, Limitations and risks, Safety evaluation | Done. Post-training's new licence paragraph, under the rule of 28 Nov, is on main, merged in [#1097](https://github.com/theschoolofai/era-v5-lab/pull/1097) (`b95bfffa`). Post-training then narrowed it to the wording of the rule, merged in [#1102](https://github.com/theschoolofai/era-v5-lab/pull/1102) (`ab492d50`) |
| 7 | The weekly public progress post | `release/publish_plan.md` (The weekly progress post), merged in [#881](https://github.com/theschoolofai/era-v5-lab/pull/881) (`37f5d892`) and [#1023](https://github.com/theschoolofai/era-v5-lab/pull/1023) (`ad7e2ebb`) | Done. The posts for week 4 and week 5 are drafted. They wait for the dashboard link from Monitoring, and for TSAI to approve the numbers and say where they go |
| Every team | Reply in the team channel within 2 hours, and name one owner of the evidence list | The G11 channel, 28 Nov. The chat is internal, so this file does not link it | Done |

## Checks

- Each file above is on main at the merge commit given.
- `checks/check_evidence_hashes.py` resolves every commit hash in this file to a commit on main.
- `check_style.py` gives 0 errors on each Release file above that is on main.
- This file names teams and GitHub handles only, and nothing from the internal list in `public_internal.md`.

## Reference check

The brief passes the model card from Release and Quantization to the public model pages. The check for it is
Quantization's packager, `teams/12-quantization/ollama/package_ollama.py`, in [#1014](https://github.com/theschoolofai/era-v5-lab/pull/1014). It refuses a card
with no metadata header or with a placeholder left. In draft mode it only warns.

The command, run from the repository root on main (both pull requests are merged):

```
python -c "import sys; sys.path.insert(0, 'teams/12-quantization/ollama'); from pathlib import Path; from package_ollama import load_card; c = load_card(Path('teams/11-release/model_card/model_card_v0.md'), draft=True); print(c['placeholders'], c['review_record_removed'])"
```

| Card | Draft mode | Final mode | Difference from the check |
|---|---|---|---|
| #922 at `96a6d493` | Loads, with warnings | Refused | No metadata header. 57 placeholders |
| #922 at `a096abcc` | Loads, with one warning | Refused | 63 placeholders. The header is fixed in `b62ac973` |
| main at `0ff20d30` | Loads, with one warning | Refused | 62 placeholders. Data A's licence paragraph filled one |
| main at `b95bfffa`, after [#1097](https://github.com/theschoolofai/era-v5-lab/pull/1097) | Loads, with one warning | Refused | 58 placeholders. Post-training's text filled five, and one sentence is a placeholder for TSAI |
| main at `e114904a`, after [#1135](https://github.com/theschoolofai/era-v5-lab/pull/1135) and [#1149](https://github.com/theschoolofai/era-v5-lab/pull/1149) | Loads, with one warning | Refused | 57 placeholders. Training infrastructure filled one. Monitoring's text filled one, and its dashboard link is a new placeholder |

Each placeholder waits for its owner team or for TSAI. The count rose with the three values of the header. It rose again when
the lines on the model design became placeholders, as TSAI ruled on [#922](https://github.com/theschoolofai/era-v5-lab/pull/922). The final run, without `--draft-card`, is on the release checklist
([#1023](https://github.com/theschoolofai/era-v5-lab/pull/1023)).

## Changes to this file

- 29 Nov 2026: first version.
- 29 Nov 2026: rows for the objective of the brief and for the tasks of every team, after a check against the brief.
- 29 Nov 2026: the dataset card is in #1024, and the week 5 post and the launch announcement change are in #1023.
- 29 Nov 2026: row 6 says which licence parts are on main and which card paragraphs are still to come.
- 29 Nov 2026: the reference check of the model card against the packager, with each difference.
- 30 Nov 2026: the dataset card row, after TSAI's approval of #1024 and the merge of #975.
- 30 Nov 2026: every row cites its merge commit, after TSAI merged #922, #993, #1011, #1014, #1023 and #1024.
- 30 Nov 2026: Post-training's text for the model card is in #1097, after the lead's comment on this pull request.
- 30 Nov 2026: #1097 merged. The hash check from TSAI's review of #1053 passes on this file.
- 1 Dec 2026: row 1 cites #1120 and the tokenizer date; row 2 lists the commands added to the combined README; row 6 cites #1102.
- 1 Dec 2026: row 2 cites the merge of #1129.
- 1 Dec 2026: row 6 cites the merge of #1102.
- 1 Dec 2026: the model card row cites #1135 and #1149, and the Data B lead's OK on the line on translated text. The
  reference check has a row for main after #1149.
- 1 Dec 2026: the dataset card row says that the Post-training lead's OK is still open. Row 1 has its missing comma.
  Both are from the team member review on #1011.
