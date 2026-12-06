# PRD-3 item 3, part B: phone and address privacy on the B2 routes

What each B2 cleaning route does to emails, phone numbers and street addresses, measured on synthetic strings, and a
proposed policy for each source group. The policy is a proposal for TEJASKUMAR-REDDY-J (policy), Kunal (rules) and
smitasasindran (quality and performance); nothing is decided, and no cleaner, scope or profile changes here.

```bash
python3 -I -B teams/01-data-a/onboarding/results/prd3-privacy-v1/probe_phone_address.py
```

`probe_phone_address.py` builds one representative pack of each route as B2 builds it (`source_profiles.Profile`,
`candidate_privacy.ExperimentalProfile`) with the pinned cleaner `b9e78f73…`, loaded in memory, and runs 488 cases:
twelve synthetic values in five contexts on eight routes, plus a filler-only control per route. `probe_results.csv`
holds one outcome per case (masked, kept or dropped) and no text.

Speed and tests: 0.41 s wall time on one laptop, CPU only; onboarding tests 449 passed. The run log, pins and output
hash are in [jobs/logs/2026-12-03-prd3-item3](../../../jobs/logs/2026-12-03-prd3-item3/README.md).

- **Values:** one email at a made-up domain, built at run time; four phones (US, US international, UK domestic, Indian
  mobile; the US and UK numbers are from ranges reserved for fiction); three made-up street addresses (US, UK, India);
  four values that are not contact data (an IP address, a part number, a timestamp, coordinates).
- **Contexts:** a private label ("Home phone: …"), a contact card (a name line, then the value alone), a first-person
  sentence ("My mobile number is …"), a plain label ("Phone: …") and a comment in a small function.
- **Two things the probe has to avoid:** the F1 rules exempt reserved and example domains (`.invalid`, `.test`,
  `example.*`) by design, and DA-F1-005 keeps every contact detail within six lines of an organisation word. The email
  domain and the filler are chosen so neither applies.

## What each route masks

| Route (packs) | Email | Phones | Addresses | Not contact data |
|---|---|---|---|---|
| email-only via `cadj-commits` (92), email experiment (17) | 5 of 5 | 0 of 20 | 0 of 15 | none masked |
| code parser (15) | 1 of 5: in the comment only | 3 of 20: in the comment only | 2 of 15: in the comment only | none masked |
| prose F1: science (5), math (7), Nemotron (1), markup experiment (9) | 5 of 5 | 3 of 20: with a private label only | 0 of 15 | none masked |
| `english-shared-v1`, which runs DA-F1-005 (18) | 5 of 5 | 15 of 20: all but the Indian mobile | 10 of 15: US and UK, not India | none masked |

Every control document was kept unchanged, and no case was dropped.

## Why, in the pinned cleaner

- **Email-only:** `cadj-commits` masks emails only, never a phone or address and never a drop. The cleaner records why:
  on its sample the phone and address patterns hit IP addresses, part numbers, colour values and pixel arrays.
- **Code parser:** a value is masked only inside a comment or a string, found with tree-sitter.
- **Prose F1:** a phone is masked when a private label sits on it ("Home:", "Cell", "Mobile", "Personal" and similar),
  or when it stands alone on its line below at least two personal fields (a name plus an address, email or handle); a
  name with a phone alone is not enough, because directories of organisations look the same, and "Phone:" alone is
  not private evidence. An address is masked only after "Home:" or with a masked phone or email close behind it. The
  UK domestic form (`020 7946 0018`) fits neither phone pattern.
- **DA-F1-005 (the English F1):** masks any phone, and any street address of the "number, name, street word" form on a
  line of up to 120 characters, unless an organisation word is within six lines or the whole page speaks as an
  organisation ("call us", "our office"). Indian mobiles and Indian addresses fit neither of its patterns. The Indic
  path (`ind-*` packs only) has its own mobile rule.

## Proposed policy, by source group

| Source group | Route today | Proposal | Evidence still needed |
|---|---|---|---|
| English web and prose (18) | DA-F1-005 | keep as is | none beyond item 4's gold |
| Markup and OPC web code (9) | prose F1 outside markup | test: DA-F1-005 on the prose spans the markup route already separates, in place of prose F1; code and math spans stay as they are; through `candidate_privacy` only | synthetic controls: done, [below](#markup-test-da-f1-005-on-markup-prose); real-row counts of phone and address matches on the markup sample, prose F1 vs DA-F1-005; two people read the extra DA-F1-005 matches, in place of gold: no B2 pack has gold (every pack records `gold_harm_status` NOT_TESTABLE) |
| Code, compiler IR, shell and build (email-only and code parser) | email-only, or the parser's comments and strings | keep: the false-positive risk the cleaner records applies here | none |
| Notebooks and GitHub issues (part of the 17 on the email experiment) | email-only | count first: if two readers confirm private contacts, issue text and markdown cells go through the prose rule chosen for markup; code cells stay email-only; if the matches are mostly IPs, versions and numbers from code, email-only stays | real-row counts of candidate matches on the issue and notebook samples, read by two people |
| Science (5), math (7) and Nemotron (1) | prose F1 | keep: author contacts in papers are mostly public roles; addresses stay unmasked | none beyond item 4's gold |
| Any English route with Indian numbers or addresses | not matched (prose F1: only with a private label) | open: whether the Indic mobile rule should also run on English text | real-row counts of Indian mobiles (`+91`, or ten digits starting 6–9) and Indian address forms on the issue, notebook, English and markup samples |

TEJASKUMAR-REDDY-J agreed the three "keep" rows on patilvijay23/era-v5-lab#98 (3 Dec) and asked for the tests and
counts in the other three. Only counts are committed, never matched text. The real-row counts are
[below](#real-rows).

**Email policy** (TEJASKUMAR-REDDY-J, 3 Dec): emails stay masked on every route.
- Any switch to DA-F1-005 on markup prose, or on issue and notebook prose, must keep the email rule running on those
  spans, whatever the organisation words say. In the markup test, DA-F1-005 alone keeps an email within six lines of
  "branch", "suite" or "service" that today's prose F1 masks.
- How to build that is the rule owner's call.
- A switch that loses email masks does not pass.

The markup proposal is Smita's point 3 on `218737cf`, now measured: prose F1 keeps a US or UK phone unless a private
label sits on it, and every street address, where DA-F1-005 masks both. Running DA-F1-005 on more packs is a scope change
in the production cleaner, which is its owner's call; here it is listed as the option to test, not made.

## Markup test: DA-F1-005 on markup prose

```bash
python3 -I -B teams/01-data-a/onboarding/results/prd3-privacy-v1/probe_markup_da_f1_005.py
```

`probe_markup_da_f1_005.py` calls `candidate_privacy`'s own markup splitter with DA-F1-005 as the prose rule, in place
of the prose F1. Code and math spans keep the code parser or email-only treatment, as on today's markup route, and no
file is changed. It runs on all nine markup packs, next to today's markup route and, for reference, DA-F1-005 as it
runs on the English packs (`b2-fineweb`).

The values are part B's twelve plus eleven that are not contact data and are common in prose about code:
- six version strings: `10.0.19045.3693`, `v2.31.0`, `1.1.1f-1ubuntu2.20`, `17.0.9+9`, `4.15.0-213-generic`,
  `2024.10.1`;
- four host and port forms: `localhost:8080`, `port 5432`, `127.0.0.1:6379`, `-p 8080:80`;
- a list of sizes: `1024 2048 4096`.

Seven contexts are added to the five:
- **prose about code:** a markdown section with the value in a sentence, then a fenced shell block;
- **fenced code:** the value inside a fenced block with no parser;
- **math span:** the value inside a `\[ … \]` formula, which every markup syntax reads as math;
- **near a code word:** the contact card two lines below "Merge the branch once the test suite passes.";
- **markup list, markup table, HTML:** the labelled value as a bullet, as a pipe-table row, and inside a paragraph
  after a `<br>` tag.

There are 5,263 cases: 19 route and pack pairs, each with one control plus 23 values in 12 contexts.
`probe_markup_results.csv` holds one outcome per case and no text. Every control was kept unchanged, and no case was
dropped or failed.

| Context | Markup prose F1, today (9 packs) | Markup DA-F1-005, test (9 packs) | DA-F1-005 on `b2-fineweb` |
|---|---|---|---|
| private label, contact card, first person, plain label, prose about code, markup list, markup table, HTML | emails all; phones only with a private label (US, US international, India); no address | emails all; US, US international and UK phones and US and UK addresses in every context | the same as the test |
| comment in a small function | emails all; no phone or address | emails all; phones and addresses as above in the five syntaxes that read the function as prose (html, literate-agda, literate-haskell, restructuredtext, tex); none in the four that read its indented lines as code (markdown twice, rmarkdown, literate-coffeescript) | as above |
| fenced code, no parser; math span | emails all; no phone or address | the same | as above (no span split) |
| two lines below "branch" and "suite" | emails all; no phone or address | **nothing: no email, phone or address** | nothing |
| not contact data: IP address, part number, timestamp, coordinates, six versions, four ports | none masked | none masked | none masked |
| not contact data: the list of sizes `1024 2048 4096` | not masked | **masked as a phone** in every prose context; not in code, math or near a code word | masked in every context but near a code word |

**Byte check:** for every case with a code, math or tag span (736 on the test route), the spans in the DA-F1-005
output equal those in today's output. None differs. The mask placeholders (`<PHONE>`, `<EMAIL>`, `<ADDRESS>`) read as
tags in HTML, so they are left out of this comparison.

What it shows:
- **Prose spans:** DA-F1-005 does on markup prose what it does on the English packs. It masks no version string, port,
  IP address, part number, timestamp or coordinates in prose about code, a list or a table.
- **Size lists:** DA-F1-005's phone pattern matches three space-separated numbers of two to four, three to four and
  three to four digits. It masks `1024 2048 4096` in prose, where today's prose F1 keeps it. Such lists (sizes, counts,
  dimensions) are common in prose about code. The real-row counts should report how many DA-F1-005 phone matches are
  digit groups with no phone context.
- **Code and math spans:** they are left as they are, byte for byte, as on today's route. A fenced block or a formula
  keeps email-only treatment on both markup routes.
- **Organisation words:** DA-F1-005 keeps every contact within six lines of an organisation word, emails included. Its
  list includes words common in prose about code ("branch", "suite", "service", "storage", "board"). So on markup packs
  the switch can leave an email unmasked that the prose F1 masks today. The real-row counts should report how many
  matches sit within six lines of such a word.
- **Rule owner's call, not built here:** whether those emails should stay masked (for example, with the email-only rule
  also on the prose spans).
- **Indian forms:** DA-F1-005 matches no Indian mobile or address, and the prose F1 masks an Indian mobile only behind
  a private label. These are counted in the real-row pass.

Run time: 1.55 s on one laptop, CPU only. The run, hash, static speed audit and tests are in
[jobs/logs/2026-12-03-prd3-item3](../../../jobs/logs/2026-12-03-prd3-item3/README.md).

## Real rows

```bash
python3 -I -B teams/01-data-a/onboarding/results/prd3-privacy-v1/price_real_reads.py --out out/prd3-real-reads-price-r4
python3 -I -B teams/01-data-a/onboarding/results/prd3-privacy-v1/count_real_rows.py --out out/prd3-real-rows
python3 -I -B teams/01-data-a/onboarding/results/prd3-privacy-v1/count_real_rows.py --out out/prd3-real-rows-gated --include-gated bigcode/starcoderdata bigcode/the-stack-github-issues --reuse-rows out/prd3-real-rows
python3 -I -B teams/01-data-a/onboarding/results/prd3-privacy-v1/scan_jupyter_languages.py --out out/prd3-jupyter-lang-scan
python3 -I -B teams/01-data-a/onboarding/results/prd3-privacy-v1/read_jupyter_languages.py --scan out/prd3-jupyter-lang-scan/scan.json --out out/prd3-real-rows-jupyter-all --all
python3 -I -B teams/01-data-a/onboarding/results/prd3-privacy-v1/count_real_rows.py --out out/prd3-real-rows-all --from-rows out/prd3-real-rows-gated out/prd3-real-rows-jupyter-all
```

The scripts:
- **`price_real_reads.py`** reads only Parquet footers. It prices each pack's read and checks the picks against B2's
  record.
- **`count_real_rows.py`** reads the rows with B2's own `RangeFile` and `sample_reader`:
  - `--include-gated` reads the named gated sources with the saved Hub login, once their terms have been accepted on
    the Hub;
  - `--reuse-rows` takes the packs an earlier read already holds from its saved rows;
  - `--from-rows` recounts saved rows, from one or more earlier reads, with no network read.
- **`scan_jupyter_languages.py`** reads only the `lang` column of the one file B2 pins for `jupyter-scripts`, and counts
  each language's rows per row group.
- **`read_jupyter_languages.py`** reads B2's three `jupyter-scripts` packs by language.

How the read was drawn:
- **Picks:** seed 974, three assets and two row groups per pack (or six row groups from a pack's one file), up to 500 rows
  per group.
- **Match with B2:** the seven packs whose picks B2 recorded matched them.
- **`jupyter-scripts`** (agreed on #98, 3 Dec): Python takes 500 seeded rows from each of the same six row groups.
  Julia and R take every row of their language in B2's pinned file (1,536 and 915), which needs all 115 row groups.
- **Size:** 77,697 rows from 29 packs, in three reads:
  - the open packs, 233.7 MB;
  - the gated bigcode packs, after access was granted, 170.3 MB;
  - the whole pinned `jupyter-scripts` file, 437.8 MB.
- **Caps:** 32 MiB per asset and per pack, because two one-file packs (literate-haskell, rmarkdown) read six groups from
  one asset; 448 MiB for the one `jupyter-scripts` file.

**Not read (7 of the 36 packs):**
- the six Nemotron-CC-v2 packs: gated, and waiting on NVIDIA's manual approval. Whether they stay in B2 without a read
  is TSAI's decision.
- Dolma, whose Hub repo holds no document text.

**Pack count:** the 36 packs are B2's: 9 markup, 9 issue and notebook, and 18 English. B2 splits `jupyter-scripts`
into three packs by each record's `lang`, but its source catalog lists the source once. So `price_real_reads.py`, which
works from the catalog, counts 34 and priced `jupyter-scripts` as one pack.

The rows stay in the ignored `out/` and are never committed. `real_row_counts.csv` holds the counts and
`real_rows_evidence.json` the picks, row groups and bytes; neither holds text.

**What is counted.** Only the prose each route gives its prose rule is counted:
- **Blanked first:** code, math and tag spans, as `candidate_privacy` separates them with each markup pack's own route
  syntax (`integration_proposal.EXPERIMENT_PACKS`) and with Markdown for issue text and notebooks; the login spans
  those routes protect (URL authorities, commands, git remotes, file names, prompts); and the placeholders the upstream
  data already holds (`<EMAIL>`, `<NAME>`, `<KEY>` and so on). English packs are prose throughout.
- **Notebooks:** only markdown cells count as prose, which is point 3's scope.
  - **Structured notebooks:** the text cells StarCoder marks with `<jupyter_text>`.
  - **Scripts:** the comment lines of jupytext `[markdown]` cells. That covers the three `jupyter-scripts` packs and
    the `<jupyter_script>` part of Kaggle notebooks.
  - **Upper bound:** each notebook pack is also counted with every script comment line as prose. In an unmarked script,
    a markdown cell and a code comment look the same.
- **Rules run on the prose:** the prose F1, DA-F1-005, and the Indic mobile rule (`_f1_indic`), all from the pinned
  cleaner. Masked spans are found by aligning each output with its input, and every row aligned.
- **Phone-pattern matches:** "phone-pattern matches" are what DA-F1-005's own phone pattern finds before its context
  checks, with the pattern read from the cleaner.

In the tables, "redacted upstream" counts rows that already hold the source's own placeholders. "Digit groups" are
DA-F1-005 phone masks that are digits and spaces only, with no phone word on their line. "Kept near an organisation
word" counts phone-pattern matches DA-F1-005 keeps with one of its organisation words within six lines.

**Point 2, markup prose** (all nine markup packs):

| Pack | Rows | With code spans | Redacted upstream | Phone-pattern matches | Prose F1 phones | DA-F1-005 extra phones (digit groups) | DA-F1-005 addresses | Kept near an organisation word |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `b2-opc-fineweb-code-corpus` | 3,000 | 33 | 0 | 66 | 1 | 21 (2) | 0 | 45 |
| `…-other-languages-html` | 3,000 | 2,964 | 914 | 149 | 1 | 39 (1) | 12 | 71 |
| `…-literate-agda` | 500 | 485 | 60 | 0 | 0 | 0 | 0 | 0 |
| `…-literate-coffeescript` | 633 | 622 | 49 | 0 | 0 | 0 | 0 | 0 |
| `…-literate-haskell` | 2,604 | 2,546 | 611 | 16 | 0 | 8 (8) | 4 | 6 |
| `…-markdown` | 3,000 | 1,531 | 575 | 23 | 0 | 18 (1) | 2 | 5 |
| `…-restructuredtext` | 3,000 | 1,959 | 427 | 44 | 0 | 35 (4) | 1 | 6 |
| `…-rmarkdown` | 2,886 | 2,738 | 1,599 | 138 | 0 | 120 (104) | 0 | 16 |
| `…-tex` | 3,000 | 1,287 | 1,275 | 234 | 0 | 138 (89) | 9 | 63 |
| **total** | 21,623 | | | 670 | 2 | **379 (209)** | 28 | 212 |

The 379 extra phones and 28 addresses are the 407 items for the two readers.

**Correction (3 Dec, patilvijay23's finding 3):** the counts above first split every markup pack as Markdown
(`count_real_rows.fixed_spans()`), not with the syntax its route uses. On its own route, the HTML pack's tags, with
their attributes, are not prose, nor are literate Haskell's `>` code lines. But only Markdown, R Markdown and literate
CoffeeScript treat indented lines as code, so indented text in TeX, reStructuredText and HTML is prose on their routes;
the Markdown split had hidden it. Against the first count, phone-pattern matches rise from 410 to 670, DA-F1-005's
extra phones from 223 (130 digit groups) to 379 (209), and its addresses from 15 to 28. Most of the rise is TeX (29 to
138 phones, 89 of them digit groups), HTML (12 to 39 phones, 1 to 12 addresses) and reStructuredText (9 to 35);
literate Haskell falls from 14 to 8. The login spans the routes protect are now left out too: on the packs whose
syntax did not change (Markdown, R Markdown, the OPC pack) and on issue and notebook text, that changes only email
counts. `tests/test_prd3_count_real_rows.py` holds the fixtures.

**Point 3, issue text and notebook markdown cells** (notebooks: markdown cells only):

| Pack | Rows | Redacted upstream | Phone-pattern matches | Prose F1 phones | DA-F1-005 phones (digit groups) | DA-F1-005 addresses | Kept near an organisation word |
|---|---:|---:|---:|---:|---:|---:|---:|
| `b2-starcoderdata-github-issues` | 3,000 | 128 | 40 | 0 | 32 (0) | 0 | 8 |
| `b2-starcoder2data-extras-issues-kaggle-issues` | 3,000 | 179 | 66 | 0 | 41 (4) | 0 | 25 |
| `b2-issues-kaggle-notebooks-issues` | 3,000 | 211 | 13 | 1 | 9 (1) | 0 | 4 |
| `b2-the-stack-github-issues` | 3,000 | 1 | 29 | 0 | 17 (0) | 1 | 12 |
| `b2-starcoderdata-jupyter-jupyter-structured-clean-dedup` | 3,000 | 551 | 8 | 0 | 6 (5) | 0 | 2 |
| `b2-starcoder2data-extras-issues-kaggle-kaggle` (notebooks) | 3,000 | 554 | 4 | 0 | 0 | 0 | 4 |
| `…-jupyter-scripts-dedup-filtered-python` | 3,000 | 630 | 0 | 0 | 0 | 2 | 0 |
| `…-jupyter-scripts-dedup-filtered-julia` | 1,536 | 294 | 0 | 0 | 0 | 0 | 0 |
| `…-jupyter-scripts-dedup-filtered-r` | 915 | 222 | 1 | 0 | 0 | 0 | 0 |
| **total** | 23,451 | | 161 | 1 | **105 (10)** | 3 | 55 |

With every script comment line counted as prose (the upper bound), DA-F1-005 masks 12 more phones:
- the Python scripts: 8 phones (none of them digit groups) plus the same 2 addresses;
- Julia: 2 (1 a digit group);
- R and Kaggle notebooks: 1 each.

The phone-pattern matches rise from 161 to 185.

The 183 phone and address candidates on markdown cells and issue text (the union of both rules, the phone pattern and
the Indic pattern) are the items for the two readers.

**Correction (3 Dec):** the first count, in `50d5d9bb`, took everything outside markdown code fences as prose in the two
notebook packs, so it counted their code and output cells. Counting markdown cells only cuts the structured Jupyter
pack from 301 phone-pattern matches to 8, from 188 DA-F1-005 phones (120 digit groups) to 6 (5), and from 57 Indian
mobile matches to 1. The issue packs, markup and English counts do not change.

**Indian numbers** (prose only; the `_F1I_MOBILE` pattern's matches, and what `_f1_indic` would mask, which includes
private landlines):

| Pack | Mobile-pattern matches | Indic rule masks |
|---|---:|---:|
| `b2-fineweb` | 93 | 23 |
| `…-other-languages-html` | 18 | 18 |
| `b2-starcoderdata-github-issues` | 18 | 14 |
| `b2-opc-fineweb-code-corpus` | 12 | 7 |
| `…-tex` | 10 | 4 |
| `b2-cosmopedia-data-web-samples-v2` | 6 | 3 |
| `…-rmarkdown` | 5 | 4 |
| `b2-cosmopedia-data-web-samples-v1` | 4 | 0 |
| `…-markdown` | 2 | 3 |
| `b2-starcoder2data-extras-wikipedia` | 2 | 2 |
| `b2-starcoderdata-jupyter-jupyter-structured-clean-dedup` | 1 | 1 |
| `…-literate-haskell` | 1 | 1 |
| `…-restructuredtext` | 1 | 0 |
| the other 16 packs read | 0 | 0 |
| **total** | 173 | 80 |

(The Indic rule masks also cover private landlines, so a pack can have more masks than mobile-pattern matches.) The
upper bound adds the Kaggle notebooks (1 / 1) and the Python scripts (3 / 2).

**Indian addresses** (`count_indian_addresses.py`, on the saved rows; counts only, nothing masked):
- **Pattern:** TEJASKUMAR-REDDY-J's PIN, `[1-9]\d{2}\s?\d{3}`, not inside a longer run of digits.
- **Place words:** Nagar, Layout, Cross, Main Road, Sector, Colony and Marg, plus 48 Indian cities. All are listed in
  the script and match case-sensitively, so "cross-validation" does not count.
- **Prose only:** the counts use the same prose as above.

```bash
python3 -I -B teams/01-data-a/onboarding/results/prd3-privacy-v1/count_indian_addresses.py --rows out/prd3-real-rows-gated out/prd3-real-rows-jupyter-all
```

| Pack | PIN matches | With a place word or city on the line |
|---|---:|---:|
| `…-tex` | 35,363 | 3 |
| `…-literate-haskell` | 2,374 | 1 |
| `…-other-languages-html` | 1,754 | 2 |
| `…-markdown` | 1,372 | 1 |
| `b2-starcoder2data-extras-issues-kaggle-issues` | 917 | 0 |
| `…-rmarkdown` | 810 | 0 |
| `b2-starcoderdata-github-issues` | 752 | 0 |
| `b2-issues-kaggle-notebooks-issues` | 682 | 0 |
| `b2-the-stack-github-issues` | 654 | 0 |
| `…-restructuredtext` | 533 | 0 |
| `b2-opc-fineweb-code-corpus` | 242 | 1 |
| `b2-starcoder2data-extras-issues-kaggle-kaggle` (markdown cells) | 212 | 0 |
| `b2-starcoderdata-jupyter-jupyter-structured-clean-dedup` (markdown cells) | 201 | 13 |
| `b2-fineweb` | 109 | 3 |
| `b2-cosmopedia-data-web-samples-v1` | 20 | 1 |
| the other 14 packs | 400 | 0 |
| **total** | 46,395 (in 3,028 rows) | 25 |

The upper bound, counting every script comment line, gives the Kaggle notebooks 494 PIN matches (1 with a place word).
It gives the Python, Julia and R scripts 340, 122 and 122, none with a place word.

**English packs (11 of 18), DA-F1-005 as it runs today:**
- **Masks:** 27 phones and 11 addresses across the 11 packs. FineWeb has 13 phones and 9 addresses, OpenStax 9 phones,
  wikiHow 3, the two Cosmopedia web-sample packs 1 each, and Wikipedia 2 addresses.
- **Size lists:** in OpenStax, 6 of the 9 phone masks are digits and spaces only, with no phone word on the line. The
  synthetic probe's size-list case occurs in real textbook text.
- **Organisation words:** in FineWeb, DA-F1-005 keeps 299 of 319 phone-pattern matches because an organisation word is
  within six lines.

What it shows, before anyone reads the items:
- **Point 2:** on markup prose, DA-F1-005 masks 379 phones and 28 addresses that today's prose F1 keeps; the prose F1
  masks 2 phones. 209 of the 379 phones are digit groups, 104 of them in rmarkdown and 89 in tex. The readers' labels
  decide how many of the rest are private contacts.
- **Point 3:** issue text and notebook markdown cells hold 161 phone-pattern matches, and today's email-only route
  masks none of them. The prose F1 would mask 1 phone. DA-F1-005 would mask 105 phones and 3 addresses, and 10 of the
  phones are digit groups.
  - **Issue text:** 99 of the 105 phones are in the four issue packs.
  - **Notebook markdown cells:** 6, all in the structured Jupyter pack.
  - **Scripts:** none in their marked markdown cells; up to 12 more if every comment line counts.
- **Organisation words:** DA-F1-005 keeps 212 phone-pattern matches on markup prose and 55 on issue and notebook prose
  because one of its organisation words is within six lines.
- **Indian numbers:** the mobile pattern matches 173 times, and the Indic rule would mask 80, mostly in FineWeb, the
  HTML pack and starcoderdata GitHub issues.
- **Indian addresses:** a PIN alone does not mark an address: 46,395 numbers fit it, three quarters of them in the tex
  pack. Only 25 have a place word or city on the same line, 13 of them in the structured Jupyter pack's markdown
  cells.
- **Digit groups:** they make up 55% of DA-F1-005's extra phone masks on markup prose (the probe's size-list case, at
  scale), and 10% on issue text and notebook markdown cells.

Routing stays undecided until the readers' labels are in. Digit groups are 55% of DA-F1-005's extra phone masks on markup
prose. If the readers confirm they are size lists, DA-F1-005 as it is overmasks markup prose, and tightening the bare
digit-group case before any switch is the rule owner's call.

**Reading** (agreed with TEJASKUMAR-REDDY-J on 3 Dec). Two readers read the same items, and the README records their
agreement. Not all of the 590 items (407 markup, 183 issue and notebook) are read:
- **Markup:** all items that are not digit groups: 198 (170 phones, 28 addresses), up from 108 before the syntax fix.
  The most in one pack is 58 (tex), then 50 (HTML).
- **Issues and notebooks:** a seeded sample (seed 974) of up to 40 items per pack, or all of a pack's items if it has
  fewer. The sample is drawn from items that are not digit groups.
- **Digit groups:** a seeded 20 per route group, one for markup and one for issues and notebooks. If both readers find
  no phone among them, the rest count as size lists without being read.

A digit group here is a phone-shaped item that is digits and spaces only, with no phone word on its line. With the
three `jupyter-scripts` packs, the issue and notebook sample is at most 9 × 40 = 360 items.

Run time on one laptop, CPU only:
- footer read: 161 s, network-bound;
- gated read and count: 348 s, network-bound, of which 122 s is CPU;
- `jupyter-scripts` language scan: 100 s, network-bound (0.49 MB);
- `jupyter-scripts` read: 550 s, network-bound, of which 12 s is CPU;
- recount of all 77,697 saved rows, with each pack's route syntax and login spans: 241 s (241 s on a second run, same
  hashes);
- Indian-address count of the same rows: 122 s (125 s on a second run, same hash).

The onboarding tests pass (476 at `975364ea`, with item 4's and the 10 fixture tests of finding 3; 484 on 4 Dec). The
runs, hashes, speed audit and
tests are in
[jobs/logs/2026-12-03-prd3-item3](../../../jobs/logs/2026-12-03-prd3-item3/README.md).

## Not covered

- The probes use synthetic strings. The real-row counts cover 29 of the 36 packs, in stratified samples of a few row
  groups each (all of B2's Julia and R rows), and nobody has read their items yet, so nothing here measures harm.
- B2's three `jupyter-scripts` packs come from one pinned file of the source's eight. That file's 1,163 rows in 25 other
  languages (Scala, Bash, q and others) fit none of the three packs; information for the B2 owner.
- In scripts, markdown cells are found only where jupytext marks them; the upper bound counts every comment line.
- One pack per route; the route, not the pack, decides the outcome for these strings. The markup test runs all nine
  markup packs, and they differ only where a syntax reads indented lines as code.
- The markup test's math span is `\[ … \]` only; `$ … $` is math in tex, markdown and rmarkdown alone. It does not
  exercise DA-F1-005's whole-page check for an organisation's voice ("call us", "our office").
- Secret rules (keys and tokens) are part A's finding, not tested here.
- Side note for the B2 owner: the OpenWebMath trial's synthetic F1 check (`cleaning_trial.py`) uses an `example.net`
  address, which the prose F1 exempts, so its "email not masked" result does not show whether F1 runs.
