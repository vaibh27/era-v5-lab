# Isolated actual-ID integration proposal

Latest verification after prioritized fresh-review fixes: **431 onboarding
tests passed, zero skipped** ([test log](../tests.txt)). Both Parquet acquisition
paths retain available author metadata in local sidecars, outside rendered text.
A fresh Nemotron-SFT-Math-v4 pilot preserves all 16 nonempty upstream author names
and profile URLs among 24 sampled rows; eight have neither upstream. The Nemotron
reasoning profile excludes the web-extraction `DA-C8-002` rule. The latest
network-disabled replay retains 24/24 and renders user instructions, follow-up
questions, tool calls and outputs. Historical omission-based runs remain intact.
`fresh_review_reconciliation` records fixed and remaining `CHANGES_NEEDED` findings,
without upgrading reviewer votes. The new cleaner hash below supersedes the reviewed
`e5268c3e...` candidate.
The previous
374-test execution at `218737cf` remains historical evidence. The current experimental candidate
`7d46f0bb6a120658f4bb9bb770ed938d69961d80365d339ed5002174bd367883`
replayed all 124 verified original markup-cache documents unchanged, with zero
second-pass changes and zero network reads. `deadline_verification` in
[validation.json](validation.json) records the original artifact hashes and
canonical document-row hashes for the earlier run. The fresh-review node records
the new candidate replay. This verifies the original-cache path; the separate
Windows regeneration's Parquet hash discrepancy remains unresolved. Earlier counts
below describe their respective historical runs. Gold/harm has not been performed
and no gold/harm work is scheduled for this deadline.

**Update 3 Dec (PRD-1).** Later changes to `candidate_privacy.py` and the generated
cleaner template gave the experimental cleaner new hashes: `c27323c5dc3c3f7b...` and, after
the drop-reason hook for `pipeline/clean_job.py`, `0170541687cbc9f4b2988184bd90f9cfe9ce59d449e0ecb44ab0feae3980dd62`.
The hashes and counts above record runs made at their own hashes and are kept as written.
The `prd1_cleaner_revalidation` node (at `c27323c5...`, 52 selected parts) is kept; the
`prd1_drop_reasons_revalidation` node in [validation.json](validation.json) re-runs the real-job
experiment at the latest hash (26 packs, 58 selected parts, 211 parts in all, no failures), the
124-row markup replay and the 168-row notebook/issues/web-code replay: all rows kept unchanged,
zero second-pass changes. The six cached Kaggle/FineMath pilot parts were re-acquired from
Hugging Face at their pinned revisions (45 MB of range reads, the byte counts of the original
pilots) and are part of those 58. Test log: [tests-drop-reasons.txt](../privacy-cleaner-performance/tests-drop-reasons.txt)
(532 passed). Performance and control evidence: [privacy-cleaner-performance](../privacy-cleaner-performance/README.md).

`integration_proposal.py` builds a standalone experimental cleaner from a verified
copy of production cleaner `b9e78f73` plus an explicit extension. Production
`spec_v1_1/clean.py`, `pipeline/clean.json` and `shards/pack_table.json` are unchanged.
The generated cleaner stays in ignored local `out/`; it is not an adopted pin.

The default selects **26 packs** with matching review subjects, two unanimous
proceed votes and executed pilots. The other **141 packs are withheld**. This is
a test subset, not a final decision on their profiles or source readiness.
The [proposal](proposal.json) records every selection and route.

| Selected route | Packs |
|---|---:|
| Explicit code parser | 7 |
| Explicit prose F1 (six math, two science) | 8 |
| Shared English rules | 11 |

The extension uses actual candidate IDs throughout. It adds only each selected
profile's rule scopes and an explicit internal F1 route. Code routes supply the
declared parser label internally without changing output metadata. Prose calls
the pinned prose rule; email-only experiments use individually listed IDs. There
is no blanket `cadj-*` rule and no reference-ID substitution. Unlisted IDs retain
the original entry point and behavior.

The proposed `B2-PROPOSAL-BLANK-001` drops blank documents only for selected IDs.
Converter NFC is assumed; no normalization rule is added to the cleaner. Both
blank handling and F1 routing still require cleaner-owner review. This extension
does not add secret rules or settle disputed notebook/prose/LaTeX policies.

## Validation

The real production entry point checked **211 parts**, including the six cached
pilot parts. [Selected verification](validation.json) passes for **29 parts**:
26 synthetic candidate parts plus three cached FineMath parts. All 38 original
controls retain their existing 32 cleaned / six passthrough behavior. Selected
parts match the independent profile expectations, required rule IDs and output
text-hash/metadata checks.

The [whole-inventory result](validation.json) correctly remains **FAIL**:
141 withheld synthetic candidates plus three withheld Kaggle cache parts remain
passthrough. The [part checks](validation.json) preserve this distinction.
No full-inventory success, source acceptance or cleaner approval is claimed.

[Actual-ID probes](validation.json) for the selected subset report 15
matching shared-F1 paths and 11 non-applicable English paths. These checks are
additional to the real clean-job comparison, not a replacement for it or gold.

An opt-in [email-only hypothesis](validation.json) for
`b2-commitpack-full` passes one synthetic candidate part and 38 controls through
the real job. The reviewers disagree on that pack. This proves the proposed
exact-ID route is executable; it does not resolve phone/address or secret-rule
coverage, gold/harm, source terms or their final disposition. It is excluded from
the default subset.

Tejaskumar's complete review at `ad554735` now provides concrete login
false-positive findings for email-only F1. A passing dispatch experiment does
not establish preservation safety: SSH, SCP, database logins and URL userinfo
can be masked. This remains a blocker for email-only adoption and is not
resolved by the complete reviewer coverage. The default 26-pack subset has no
email-only routes and remains unchanged.

[Tests](https://github.com/patilvijay23/era-v5-lab/blob/4d21a5124b6a66b85e23b737d89a1ee3dbc9a42f/teams/01-data-a/onboarding/results/integration-proposal-v1/tests.txt): **227 passed, zero skipped**. Tests cover immutable import,
review conflicts and drift, feedback preservation during CSV/JSON regeneration,
actual-ID routing, explicit hypothesis limits, metadata refusal and the real
production job with all existing controls. [Verification](validation.json)
records code/data hashes, deterministic regeneration and unchanged production
pins for the pre-cleanup run. The [cleanup checks](../cleanup_verification.json)
and [current test log](../tests.txt) verify the consolidated layout. Test/profile matching is not human gold or an independent approval.

## Reproduce

```bash
B2=teams/01-data-a/onboarding
python "$B2/cleaning_decisions.py" --out out/b2-reviewed-decisions-next
python "$B2/integration_proposal.py" --out out/b2-integration-proposal-next
python "$B2/production_dispatch_bundle.py" prepare \
  --decisions out/b2-reviewed-decisions-next/pack_cleaning_decisions.json \
  --out out/b2-integration-dispatch-next --cached-pilots out
# Set B2_CANDIDATE_SHA256 to candidate_sha256 in the generated proposal.json.
python "$B2/production_dispatch_bundle.py" run \
  --bundle out/b2-integration-dispatch-next \
  --candidate-cleaner out/b2-integration-proposal-next/candidate_clean.py \
  --candidate-sha256 "$B2_CANDIDATE_SHA256" \
  --evidence out/b2-integration-dispatch-next-evidence
```

The whole-inventory CLI run exits unsuccessfully because the withheld rows are
still blocked. Inspect selected and withheld rows separately. For a disputed
route experiment, build into another fresh directory with
`--hypothesis-pack <pack-id>`; unknown identities and unresolved metadata cannot
be overridden. Access, attribution, source/model terms, representative gold/harm,
review reconciliation and cleaner-owner adoption remain required. No new data
acquisition or training admission occurs here.


## Login preservation and eight markup packs

The opt-in `--login-markup-experiments` proposal adds eight shell/build packs
and eight prose/markup packs to the default 26. It preserves recognized
SSH/SCP/database targets and URL userinfo, masks explicit URL passwords, and
applies prose F1 outside recognized code/math regions. Supported fenced code
uses the pinned parser; other embedded code and math receive email-only privacy.
These changed profiles require fresh review: the original votes remain intact
in the ledger but are inapplicable to the experimental review subjects.

The `login_markup_experiments` node in [validation.json](validation.json) records
232 passing semantic controls, 45 selected parts through the real job, and
unchanged behavior for all 38 existing controls. The whole-inventory gate stays
FAIL for withheld packs. The candidate remains local and isolated. The historical refreshed candidate SHA-256 was
`b669729feb7a71b053c6a3f533c9c4701eea434c4d1bc557de74e3820aceb8cc`; all 323 onboarding tests pass.
Controls include SSH `-J`/`ProxyJump`, multiple-source SCP and contact emails
in remote commands and copy paths.

Seed 974 source pilots cover 124 rows across 16 files for HTML, Markdown,
reStructuredText, TeX, RMarkdown, literate Agda, literate CoffeeScript and
literate Haskell. They read 95,245,944 bytes under 12 MiB per asset / 32 MiB per
pack caps. Literate Agda explicitly samples random rows from its sole file and
sole group; other files use two seeded group strata. All 124 rows were retained
unchanged with zero diagnostic second-pass changes. The refresh replays the
verified local caches without new remote reads; 95,245,944 bytes describes the
original acquisition. All 16 converted manifests and attribution sidecars pass
hash/count/document-identity checks. Available attribution contains IDs and
repository name/path; licence and URL completeness remain unproven.
This is bounded sampling,
not proof of privacy coverage or preservation safety. Raw source stays ignored.

Open work: independent two-reader source gold/harm, uncommon command syntax,
phone/address privacy inside math and unsupported code, HTML entity/attribute
handling, inherited address-label gaps, and cleaner-owner approval. Final
choices and training admission remain pending/blocked.

## OPC web code, notebooks and GitHub issues

The same opt-in flag now also covers the ten packs both reviewers marked
CHANGES_NEEDED: `b2-opc-fineweb-code-corpus` (row 88) takes the markup/prose
route, and five notebook plus four GitHub-issues packs (rows 111-115, 117-120)
take the login-safe email-only route. Upstream already masked emails, IPs and
keys in the notebooks and issues, so phone/address F1 is not added there. As
before, the original votes stay in the ledger but no longer apply to the changed
profiles.

Focused checks found five more false positives, now fixed in `candidate_privacy.py`:
IPython escapes (`!ssh`, `%sx`), pasted prompts (`user@host:~$`, `[user@host dir]$`),
driver URLs (`mysql+pymysql://`, `mongodb+srv://`), subprocess argv lists, and
SCP-style git remotes. The last one is masked by the pinned prose rule, while
email-only already kept it. Unfenced code (hosts, ports, IPs, dates) and upstream
`<EMAIL>`/`<IP_ADDRESS>`/`<KEY>` placeholders survive the prose path unchanged.

Real rows were then read in memory from the pinned revisions with `sample_reader`
and `RangeFile`. Nothing was written to disk or committed. Two passes:

- **Seeded sample:** seed 974, three assets, two groups and four rows per group,
  12/32 MiB caps. 216 rows: zero changes, zero second-pass changes.
- **Group scan:** every row of those same groups, 47,939 rows. Each new-route
  output was compared with the old email-only route, and every difference was
  reviewed. Zero second-pass changes.

The scan found three more problems, now fixed:

- Tokens used as the URL user (`https://<token>@github.com`, Sentry DSN keys)
  would have survived as preserved logins. They are now masked as `<SECRET>`.
- Template passwords (`{DB_PASS}`, `$VAR`, `<password>`) were masked, which broke
  code. They are now kept.
- The pinned prose rule masks file names like `Default@2x` (a `.png` file). They are now
  kept, mirroring email-only's file-name exemption.

After these fixes, every remaining difference is one of three kinds:

- a kept login (`ssh ubuntu@ec2-...`, `rsync user@host:`, `ssh://...`);
- a newly masked URL password or token;
- an OPC prose mask of a mailing-list `name at domain` address.

The `notebook_issue_web_code_experiments` node in [validation.json](validation.json)
records these counts. It also records 26 experiment packs and 52 selected parts
through the real job, with zero semantic failures and unchanged existing controls.
355 onboarding tests pass. Julia/R notebooks are rare: 60 and 46 rows in the scan,
none in the seeded rows. The 124-row markup replay was rerun against this candidate
on 2 Dec (`markup_replay_refresh` in [validation.json](validation.json)): all 124 rows
kept unchanged, zero second-pass changes. The same documents were drawn (all 16
attribution sidecar hashes match), but the converted manifest and Parquet part hashes
differ from the original run for a cause not yet investigated.

Seven of the ten OPC web-code, notebook and issues packs now also have seeded Parquet
samples (`opc_notebook_issues_sampling` in [validation.json](validation.json)): seed 974,
3 assets x 2 row groups x 4 rows, 24 rows each, 168 in total, 103,187,032 bytes read
under the 12 MiB per asset / 32 MiB per pack caps. All 168 rows were kept unchanged
by this candidate with zero second-pass changes; each pack has unique `doc_id`s. The Kaggle notebook pack
reproduces the committed broader pilot's byte count and asset selection. The three
`jupyter-scripts-dedup-filtered` Julia, Python and R packs are not sampled: they are
split per record by `lang`, which `stratified_sampling.py` does not support, and a
random sample would hold almost no Julia or R rows. They need a sampling design decision.

Open items:

- logins passed as keyword arguments, and argv lists with nested quotes;
- choosing one of the four overlapping issues packs (dedup);
- secret rules, gold/harm and cleaner-owner approval.

Reproduce isolated controls with `privacy_experiments.py --out
out/b2-login-markup-next --cached-pilots out --discovery
out/b2-discovery/bigcode--starcoderdata--9fc30b57.json`. The generated sampling
catalog/plan can be passed to `stratified_sampling.py`, seed 974, four rows per
group, two groups per file, three assets for multi-file packs and one for
sole-file packs. Use `--groups 1 --single-group-source` only for literate Agda.
Set `--asset-mib 12 --total-mib 32`; no prefix fallback is allowed. Replay
converted samples with `privacy_experiments.evaluate_samples(samples, evidence,
candidate, candidate_sha256)`; only metadata is returned.
