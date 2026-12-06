# Fresh review of the changed experimental profiles at 218737cf (aneeshads)

This reviews the 26 changed experimental profiles and the Nemotron messages adapter at
[`218737cf`](https://github.com/patilvijay23/era-v5-lab/tree/218737cf7bd240b46d661ce55621b4873c100d63/teams/01-data-a/onboarding).

- **Candidate cleaner:** SHA-256 `e5268c3e3ce2ed6b9abcb492f1882c932cfecb01ec7d2c826a9d0495042e1c50`, as `validation.json` records it (`notebook_issue_web_code_experiments`, `markup_replay_refresh`). It was not rebuilt.
- **Votes:** [`aneeshads.csv`](aneeshads.csv), one row per pack.
- **Blind:** the other reviewers' updated findings were not read.
- **Method:** reading `integration_proposal.py`, `candidate_privacy.py`, `adapters.py`, `batch_onboarding.py`, `pipeline/clean_job.py`, the pinned `spec_v1_1/clean.py` F1 helpers, the integration README and `validation.json`. No tests were run. The only code run was the group scan rerun, below.
- **Gold/harm:** not performed.

A proceed vote means only that the proposal can advance to an integration candidate. It is not production or training
approval.

| Packs | Count | Vote |
|---|---:|---|
| Shell/build: awk, batchfile, cmake, dockerfile, makefile, powershell, shell, tcsh | 8 | CHANGES_NEEDED (A1–A4) |
| Markup: html, markdown, restructuredtext, tex, rmarkdown, literate agda/coffeescript/haskell | 8 | CHANGES_NEEDED (B1–B7) |
| `b2-opc-fineweb-code-corpus` | 1 | CHANGES_NEEDED (B1, B3, B4, B5) |
| Notebooks: structured-clean-dedup, kaggle notebooks, jupyter-scripts python | 3 | PROCEED_TO_INTEGRATION_CANDIDATE, with exceptions X |
| Notebook scripts: jupyter-scripts julia, r | 2 | CHANGES_NEEDED |
| GitHub issues: four packs | 4 | PROCEED_TO_INTEGRATION_CANDIDATE, with exceptions X and a TSAI dedup/volume decision |
| `b2-nemotron-sft-math-v4` | 1 | BLOCKED (N1–N4, TSAI scope and terms) |

**X** applies to every proceed vote above:
- logins in keyword arguments (`host=`, `username=`) stay email-only;
- there is no phone/address F1;
- secret rules are pending.

The python jupyter-scripts pack has no converted Parquet sample until the per-`lang` sampling design is decided. Its real
rows were read in memory: 24 seeded rows and 5,833 scan rows, with 0 second-pass changes.

## Shell/build

- **A1. No real-row sample on the new route.** These 8 packs appear in `validation.json` only as `candidate_synthetic`
  parts. `source_sampling` covers the markup packs, and the in-memory scan covers the notebook, issues and OPC packs.
- **A2. These languages' own template passwords become `<SECRET>` in a URL with a literal host.**
  [`_B2_PASSWORD_PLACEHOLDER`](https://github.com/patilvijay23/era-v5-lab/blob/218737cf/teams/01-data-a/onboarding/candidate_privacy.py#L73)
  keeps only `{x}`, `${x}`, `$x`, `%(x)s`, `%s`, `<x>` and `***`. It masks:
  - make `$(DB_PASS)`;
  - batch `%DB_PASS%`;
  - PowerShell `$env:DB_PASS`;
  - Jinja `{{password}}`.

  For example, `postgres://app:$(DB_PASS)@db.internal:5432/app` becomes `postgres://app:<SECRET>@db.internal:5432/app`,
  which breaks the build file. `{{ password }}` written with spaces is left alone, because the space ends the URL.
- **A3. Some logins are missed.**
  [`_B2_COMMAND`](https://github.com/patilvijay23/era-v5-lab/blob/218737cf/teams/01-data-a/onboarding/candidate_privacy.py#L31)
  needs the command at the start of a line, or right after `;`, `&` or `|`. It misses:
  - Dockerfile `RUN ssh/scp/rsync …`;
  - CMake `COMMAND ssh …`;
  - `then`/`do`/`exec`/`env`/`time ssh …` and `$(ssh …)`;
  - `plink`, `pscp` and `mosh`.

  The email rule then masks the target, if it is a non-role user at a domain whose top-level label is letters only.
  Role names, IP hosts and example domains are kept anyway.
- **A4. A real password survives when the host is templated.** In `postgres://u:realpass@$HOST/db` the host fails
  [`_B2_HOST`](https://github.com/patilvijay23/era-v5-lab/blob/218737cf/teams/01-data-a/onboarding/candidate_privacy.py#L21),
  so the password is not masked.

Exceptions: the Dockerfile exec form `["ssh", "u@h"]` and quoted `system("ssh …")` calls are covered.

## Markup (B1–B7) and OPC web code (B1, B3, B4, B5)

- **B1. The inline-math regex is too broad.** The
  [`$…$` regex](https://github.com/patilvijay23/era-v5-lab/blob/218737cf/teams/01-data-a/onboarding/candidate_privacy.py#L267)
  runs on every syntax and crosses newlines. In `$5 … $10` or `$HOME … $PATH`, all the text between the two `$` becomes
  "math" and gets email-only privacy, so phones and addresses in it skip prose F1. Suggestion: limit `$…$` to
  TeX/RMarkdown (and Markdown math), within one paragraph.
- **B2. reStructuredText code is missed.** Literal blocks (`::` plus an indent) and `.. sourcecode::` are not recognised.
  [Only the `code`, `code-block` and `math` directives are](https://github.com/patilvijay23/era-v5-lab/blob/218737cf/teams/01-data-a/onboarding/candidate_privacy.py#L264),
  so prose F1 runs on that code.
- **B3. The commonest fences get email-only privacy.** `bash`, `sh`, `console`, `sql`, `yaml` and `json` are not in
  [`_B2_PARSERS`](https://github.com/patilvijay23/era-v5-lab/blob/218737cf/teams/01-data-a/onboarding/candidate_privacy.py#L56),
  so phones and addresses in those blocks stay unmasked (documented).
- **B4. The prose path newly keeps some real emails.**
  [`_B2_FILE_NAME`](https://github.com/patilvijay23/era-v5-lab/blob/218737cf/teams/01-data-a/onboarding/candidate_privacy.py#L80)
  keeps addresses whose domain ends in `.md`, `.py` or `.rs`. Those are real Moldovan, Paraguayan and Serbian domains,
  and pinned `_f1_prose` masked them. On the email-only routes the same gap is inherited from
  [`_F1_FILE_END`](https://github.com/patilvijay23/era-v5-lab/blob/218737cf/teams/01-data-a/spec_v1_1/clean.py#L13436).
- **B5. `_b2_protect` slows down as markup grows, and can fail.** For every span it scans the whole text
  ([L223](https://github.com/patilvijay23/era-v5-lab/blob/218737cf/teams/01-data-a/onboarding/candidate_privacy.py#L223),
  [L240](https://github.com/patilvijay23/era-v5-lab/blob/218737cf/teams/01-data-a/onboarding/candidate_privacy.py#L240)),
  so time grows with spans × length, and HTML makes every tag a span. It uses one private-use character per span, so a
  document with more than 65,534 spans raises `ValueError`
  ([L226](https://github.com/patilvijay23/era-v5-lab/blob/218737cf/teams/01-data-a/onboarding/candidate_privacy.py#L226)).
  That one document then stops the clean job. For any cleaner exception,
  [`clean_job.py`](https://github.com/patilvijay23/era-v5-lab/blob/218737cf/teams/01-data-a/pipeline/clean_job.py#L387)
  writes `failure.json` and raises `JobError`
  ([L392–L395](https://github.com/patilvijay23/era-v5-lab/blob/218737cf/teams/01-data-a/pipeline/clean_job.py#L392-L395)),
  and on resume the same document fails again. Time the largest HTML documents, and give this case a per-document
  outcome (kept or dropped, and counted) instead of a job failure.
- **B6. The sample evidence is weak.** 124 rows (about 15 per pack) with zero changes shows no false positives on those
  rows, but it exercises no masking on real rows. The converted manifest and Parquet hashes differ between runs, and the
  cause has not been investigated.
- **B7. HTML entities (`&#64;`) and attributes (`tel:`) are open** (documented).

OPC web code: masking mailing-list `name at domain` addresses is the intended change. A rerun of the group scan
(details below) found more than the three kinds of difference the validation note lists:
- **3 rows keep an email that the old email-only route masked:**
  - 2 placeholder-style addresses: a `JaneDoe`-type local part at a university domain, and a `YOURNAME`-type local part
    at the poster's own domain;
  - 1 newsgroup address derived from a person's name, at a large company's discussion domain.

  The likely cause is the prose rule's organisation and example exemptions, which the email-only rule does not have.
- 1 phone, 1 street address, and 1 personal address at a `.gov`-exempt domain are newly masked.

Exceptions:
- Fenced python/js/ts/cpp/java/go/rust code goes to the pinned parser.
- Logins on prose lines are kept.

## Julia and R notebook scripts

- There are no seeded rows and no Parquet sample. The scan saw only 60 Julia rows and 46 R rows.
- Julia's `$(pw)` interpolation in a URL is not a recognised placeholder, so it becomes `<SECRET>` and breaks the code.

## Nemotron messages adapter

- **N1. Leaving out tool calls and outputs: CHANGES_NEEDED.**
  [`render_messages`](https://github.com/patilvijay23/era-v5-lab/blob/218737cf/teams/01-data-a/onboarding/adapters.py#L211)
  skips `tool` turns and never reads `tool_calls`, so the reasoning refers to results the text does not show. Drop
  tool-using rows whole, or render them in full. Measure their share of the source first: 2 of 24 sampled, all in one
  row group.
- **N2. Every `user` turn is skipped, not only the first, which `problem` stands for.** A row with a follow-up user turn
  would lose that question silently. Refuse such rows, or count them.
- **N3. The `DA-C8-002` drop: CHANGES_NEEDED.** The rule is built for web-extracted math, and its 1-in-24 drop is a false
  positive on chain of thought. Scope it out of this pack.
- **N4. One refused row blocks the whole asset.**
  [`batch_onboarding.py`](https://github.com/patilvijay23/era-v5-lab/blob/218737cf/teams/01-data-a/onboarding/batch_onboarding.py#L195)
  renders every row in one list comprehension. The first `AdapterError` (an unknown role, a blank `problem`, or no
  assistant text) therefore ends that asset's conversion, and
  [`failure_result`](https://github.com/patilvijay23/era-v5-lab/blob/218737cf/teams/01-data-a/onboarding/batch_onboarding.py#L292)
  marks it `blocked`. Failing closed is safe, but at full-source scale one odd row would block a whole asset. Count
  refused rows per asset, or state the policy.

## Decisions that depend on TSAI's unanswered scope, volume and adoption questions

- **Scope:** pretraining on Nemotron chain of thought; CC BY-SA ShareAlike and attribution terms.
- **Volume:** which of the four overlapping GitHub-issues packs to admit.
- **Adoption:** the experimental profiles, the blank drop, and the login/URL-password policy. The last is the cleaner
  owner's call.

## Group scan rerun (open sources)

The candidate was rebuilt at `218737cf`, and its SHA-256 matched `e5268c3e…`. The open sources' row groups recorded in
`validation.json` were then read again.
- It covered OPC, kaggle issues, kaggle notebooks and issues-kaggle-notebooks: 24,000 rows.
- Rows, changed, differs, second-pass counts and bytes read all matched the record.
- All 105 differing rows were read. 91 are `name at domain` masks, 5 are masked URL passwords and 3 are kept logins.
  The other 6 are described under OPC above.
- The masked URL passwords include literal placeholders (`password`, `[REDACTED]`, `xxxxxxxx`).

## Not covered

- **Not read:** the 34 differing rows in the gated sources (starcoderdata github-issues, jupyter-scripts, jupyter-structured,
  the-stack-github-issues). The reviewer's Hugging Face account has no access to them.
- These labels are a first pass. A blind second read has not been done.
- The integration README's login-markup section still names `b669729f` as the refreshed candidate.
