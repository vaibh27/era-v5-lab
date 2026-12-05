# Kannada RL templates: Team 2 reader review, v1 (3 Dec 2026)

Team 10's ask T2-3 (G10, 2 Dec): a Team 2 Kannada reader for the drafts in
`teams/10-post-training/rl/indic/templates/drafts/kn_templates_draft.yaml` (wording by RaviNaik).

- **Reader:** keshavamurali (Team 2, native Kannada reader).
- **What was read:** the 5 templates and 5 items per template (25 items), made by Team 10's `generate.py` at
  seed 1234, the same items Team 10 uses for its review files. Checks as in `mr_review_v1.md`: the prompt reads as
  natural Kannada, the accepted answer is right, every wrong answer is wrong.
- **Version read:** main at `73a1e4bb`. Items file sha256 `523bac5959eaf32e0e24edcd48b578e189299ebe7e2ba2a48cb619bb11ad9bd8`.
- **Then rechecked on main at `6419e51b`.** #1278 (merged 3 Dec) changed only the last line of `kn_f1_change`,
  `kn_f6_minutes` and `kn_f4_add`. At seed 1234 the 25 items have the same ids, accepted and wrong answers; only
  that line differs (items sha256 `2aa571704bafe4e88d78b50e1efe28b725eaa39b52029e34b1270454cc6cc93a`). The reader
  read the three new last lines and agrees with them. `generate.py --check` passes for all 5 templates.

## Result

| template | first read | finding | fixed in | reply on `6419e51b` |
|---|---|---|---|---|
| `kn_f1_change` | fix | the last line asked for the answer in words; the verifier scores words 0 | #1278 | **OK** |
| `kn_f6_minutes` | fix | same as `kn_f1_change` | #1278 | **OK** |
| `kn_f4_compare_choice` | OK | | | **OK** |
| `kn_f4_add` | fix | the answer tag asked for the number in words | #1278 | **OK** |
| `kn_f5_passage_who` | fix | ಅನ್ನು is pasted after each noun; each noun needs its own joined form | | **fix** |

Accepted answers: right on all 25 items. Wrong answers: wrong on all 25 items.

## The fix for `kn_f5_passage_who` (Ravi's question 1 on his PR #241)

The template writes `{item1} ಅನ್ನು` and `{item2} ಅನ್ನು`. The case ending cannot be added as a separate word; it
joins the noun and changes its form. The reader's forms for every value in the two lists (from
`kn_rl_review_v1_templates.csv` and `kn_rl_review_v1_items.csv`, written by the reader):

| list value | form with the ending |
|---|---|
| ಬಟ್ಟೆಗಳು | ಬಟ್ಟೆಗಳನ್ನು |
| ತರಕಾರಿಗಳು | ತರಕಾರಿಗಳನ್ನು |
| ಹಾಲು | ಹಾಲನ್ನು |
| ಹಣ್ಣುಗಳು | ಹಣ್ಣುಗಳನ್ನು |
| ಪುಸ್ತಕ | ಪುಸ್ತಕವನ್ನು |
| ದಿನಪತ್ರಿಕೆ | ದಿನಪತ್ರಿಕೆಯನ್ನು |
| ಲೇಖನ | ಲೇಖನವನ್ನು |
| ಕಾದಂಬರಿ | ಕಾದಂಬರಿಯನ್ನು |

One way to apply it: put the joined form in each list value and drop the separate ಅನ್ನು from the template. The
question line (`{item2} ಅನ್ನು ಓದಿದವರು ಯಾರು?`) uses item2 the same way. The template change is Team 10's (the
author's); after it, the reader reads the 5 new items once more.

## Second read of `kn_f5_passage_who` (4 Dec 2026)

#1326 (merged) put the reader's 8 joined forms in the two item lists and dropped the separate ಅನ್ನು, also in the
question line. The reader read the 5 new items on main at `e0c45b43`, made with the same command (seed 1234;
items file sha256 `4c44344d875d7c4808454141c6d939258be241810baecd964e5ead2084402052`). `generate.py --check` passes.

- 5 of 5 items read naturally; accepted answers right on 5 of 5; wrong answers wrong on 5 of 5.
- **Reply: OK `kn_f5_passage_who`.** All 5 Kannada templates are now OK; `team2_reviewer: keshavamurali` can go on
  all five.

## Files

- `kn_rl_review_v1_templates.csv`: one row per template: first read, finding, fixed in, reply now, reader notes.
- `kn_rl_review_v1_items.csv`: one row per item id: the three checks and reader notes. No prompt text: the items
  are rebuilt with `generate.py --templates <draft> --per-template 5 --seed 1234 --include-review-items`.
- `kn_rl_review_v1_f5_second_read.csv`: the second read of the 5 new `kn_f5_passage_who` items, same columns as
  `kn_rl_review_v1_items.csv`.
