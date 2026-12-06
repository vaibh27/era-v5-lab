# DA-C8-002 exception for Nemotron-SFT-Math-v4 (PRD-3 item 3, part C)

**Request:** approve the `nemotron-sft-math-v4-v1` profile's exclusion of DA-C8-002, for `b2-nemotron-sft-math-v4`
only. Approver: Kunal (approved rules). Nothing here changes the production cleaner or its scopes.

**Ruling (kunal2016, 3 Dec, on patilvijay23/era-v5-lab#98):** not agreed for now. The rule stays on for this pack,
`math-shared-v1` as is, until the evidence below is in: "One false drop in 24 is cheaper than removing the check on
the web-sourced `problem` with no evidence." He agrees the proposed evidence, with two additions, fixed before any
counting:
- **Sample:** at least 1,000 seeded rows across all 12 assets.
- **Decision rule:** option A if no `problem` trigger is real lost layout; option B if any is.

Item 3's `rule_transfers.csv` and item 4's records now give this pack `math-shared-v1`; the exclusion stays a request.

## The rule

DA-C8-002 (`specv1_1.md`, medicine 69) runs on `math-finemath` and `math-megamath` and drops a document when any line
has 20 or more whitespace-separated tokens, at least 80% of them numbers of up to four digits (with an optional decimal
or `%`) or arithmetic operators. The disease it targets is layout lost in web extraction, such as a table flattened
onto one line. Its comment in the pinned cleaner (`b9e78f73…`) records that no gold document of the two math packs has
a numeric line longer than 15 tokens.

## What happened on this source

- **Sample:** 24 rows, seed 974, eight from one row group in each of three assets, at revision `84d42ad0`, with the
  messages mapping (`problem` and `messages`).
- **With the rule** (`math-shared-v1`): 23 kept, 1 dropped by DA-C8-002 (asset `data/train-00002-of-00012.parquet`,
  document `69e06708…`).
- **Without it** (`nemotron-sft-math-v4-v1`): 24 kept. The other 23 are unchanged, the restored document is unchanged,
  and a second pass changes nothing. The profile refuses any other pack, and its source is fixed to the hub ID,
  revision and mapping above (`nemotron_layout_rule_disposition` in `integration-proposal-v1/validation.json`).
- **Reviewers, fresh review of `218737cf`:** aneeshads (N3) called the drop a false positive on chain of thought and
  asked for the rule to be scoped out of this pack. TEJASKUMAR-REDDY-J called it a false positive on a long arithmetic
  sum in model reasoning: exempt the source, or apply the rule only to `problem`.
- **Author disposition** (patilvijay23, 2 Dec): exclude the rule from this profile. `validation.json` records it as
  "not an independent reviewer vote", with gold harm not performed.

## Two ways to scope it

| Option | Keeps | Loses |
|---|---|---|
| A. Exclude for the whole document (implemented) | every long arithmetic line in the reasoning | the check on `problem`, which comes from AoPS and Math StackExchange (the card's per-sample licences), both web sources where layout can be lost |
| B. Run on `problem` only (Tejaskumar's alternative) | the check on the web-sourced part | nothing measured yet; the adapter joins `problem` and the messages into one text, so B needs the field boundary kept for this one rule; not built |

## What the approval rests on, and what is missing

- **Rests on:** one trigger in 24 rows, which the author and both reviewers name a false positive.
- **Missing:** how often DA-C8-002 fires on this source; whether any firing is real lost layout, in `problem` or in
  the reasoning; gold harm.
- **Votes:** both reviewers' votes are on `218737cf`, before the change. aneeshads' vote on this pack stays BLOCKED (N1
  to N4, plus TSAI's scope and terms); the author records fixes for N1 to N3 separately, and no vote is upgraded.

## Proposed evidence for the vote

1. Sample the pinned source across all twelve assets with a fixed seed, at least 1,000 rows (the rule owner's
   minimum). Run DA-C8-002 alone on the whole rendered text and on `problem` alone, and record the trigger counts and
   document IDs, never the text.
2. Two readers label each trigger independently: lost layout, or legitimate arithmetic.
3. Choose A or B by the rule fixed in advance: A if no `problem` trigger is real lost layout, B if any is. The vote,
   on the final candidate hash, comes from a reviewer who neither wrote the profile nor asked for the exclusion (for
   example smitasasindran); then Kunal's approval.

## Outside this exception

- TSAI: pretraining use of this post-training set and its chain of thought, and the CC BY-SA ShareAlike terms. G10's
  licence table records it as an SFT set: "allowed (CC-BY-SA, attribution needed)".
- N1, N2 and N4 (tool turns, follow-up user turns, one refused row blocking an asset) are adapter questions, not rule
  transfers.
