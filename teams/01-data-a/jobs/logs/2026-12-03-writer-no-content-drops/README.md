# Shard writer: keys only, no drops for what a document says about e-mail (evidence)

Branch `g1-w5-writer-no-content-drops`, merged with upstream main `59770483` (4 Dec 2026). That main holds the merged cleaner v1.3 (#1342):
`teams/01-data-a/spec_v1_3/clean.py`, SHA-256 `5136c82d1fdd663fcbe40dea96f7fa641acde2c9b45df4e9107fc5ed22d9a45a`, pinned in `pipeline/clean.json`.
Counts and document IDs only, no text, no address, no key.

## Why

`shards/shard_writer.py` left a document out as `secret` when its text matched an e-mail or a key pattern. The e-mail half is a decision about
content, and content is the cleaner's. It dropped whole documents for addresses the cleaner kept on purpose (role mailboxes, example domains, ssh and
git logins, an organisation's contact address): on sample v0, 3,247 of the 1.41 M documents cleaner v1.2 keeps. Cleaner v1.3 now masks every address
as `<EMAIL>` and every key as `<SECRET>` on every pack, so the e-mail check has nothing left to do.

What this PR does to the writer: the e-mail pattern is gone, and `SECRET` is replaced by `KEY_PATTERN`, built from `KEY_FORMS`: the five key patterns of the old
check (AWS, PEM private key header, GitHub token, `sk-`, Slack; matched without regard to case, as before) and five more, hardened at TSAI's suggestion: Google `AIza`
keys, GitHub fine-grained `github_pat_` tokens, Stripe live keys (`sk_live_`, `rk_live_`), Slack webhook URLs and JWTs (matched exactly, like the cleaner's own patterns). A document that
matches one is still left out as `secret`, as a backstop in case a key gets past the cleaner (Vijay Patil's backstop, made after TSAI put the PR on hold). The other
drops are unchanged: `empty`, `special`, `roundtrip`, `oversize`, `not_in_slice`.

## Input

Four real parts of sample v0 (`week-2/train/`), cleaned by `spec_v1_3/clean.py`, then written by both writers with the real p1536 tokenizer and the
frozen writer arguments (`--vocab-size 131072 --eos-id 130822 --special-start 130725 --tokenizer-sha256 e6b93a93...`):

| Part | Rows | Kept by the cleaner |
|---|---:|---:|
| `math-megamath/part-00000` | 17,647 | 15,099 |
| `en-nemotroncc/part-00001` | 23,043 | 22,195 |
| `code-js-ts/part-00001` | 31,978 | 30,957 |
| `code-python/part-00000` | 55,143 | 53,419 |

The base writer is the one of upstream main `59770483` (e-mail and the five old key patterns), the branch writer is this branch's (ten key formats, no e-mail).

## Commands (from the repository root)

```
git worktree add ../writer-base 59770483
python teams/01-data-a/jobs/logs/2026-12-03-writer-no-content-drops/real_part_check.py --base-repo ../writer-base \
    --tokenizer week-3/tokenizer.json --work <an empty folder> --workers 6 \
    --out teams/01-data-a/jobs/logs/2026-12-03-writer-no-content-drops/real_part_check.json \
    week-2/train/math-megamath/part-00000.parquet week-2/train/en-nemotroncc/part-00001.parquet \
    week-2/train/code-js-ts/part-00001.parquet week-2/train/code-python/part-00000.parquet
python -m pytest teams/01-data-a/shards/tests teams/01-data-a/pipeline/tests/test_reconcile_shards.py -q   # tests.txt
python -I teams/01-data-a/jobs/logs/2026-12-03-writer-no-content-drops/backstop_forms_audit.py \
    teams/01-data-a/spec_v1_3/clean.py teams/01-data-a/shards/shard_writer.py \
    teams/01-data-a/jobs/logs/2026-12-03-writer-no-content-drops/backstop_forms_audit.json 8 \
    week-2/train/*/*.parquet week-2/heldout/*/*.parquet                                                  # the backstop's formats, per pack
python -I teams/01-data-a/jobs/logs/2026-12-03-writer-no-content-drops/writer_left_out_audit.py \
    teams/01-data-a/spec_v1_3/clean.py ../writer-base/teams/01-data-a/shards/shard_writer.py week-3/tokenizer.json \
    teams/01-data-a/jobs/logs/2026-12-03-writer-no-content-drops/writer_left_out_by_pack.json 8 \
    week-2/train/*/*.parquet week-2/heldout/*/*.parquet                                                  # the audit table
```

For each part `real_part_check.py` cleans every document, builds a finished synthetic pipeline run over the kept documents (the shard tests'
`make_run`; dedup and F2 remove nothing), runs the base writer and this branch's writer on it, and compares them.

`writer_left_out_audit.py` cleans every row of sample v0, takes the old writer's `SECRET` pattern from the base writer, and counts (per pack) the kept
documents it would have left out, split into e-mail only, key only and both. The documents that hold a special-token string and the documents that encode
to no tokens come from the same pass.

`backstop_forms_audit.py` cleans every row of sample v0 the same way, and counts, per pack, the kept documents that each format of this branch's `KEY_FORMS` matches and
the documents the whole backstop would leave out (counts and doc_ids).

## Environment

| Item | Value |
|---|---|
| Python | 3.12.15 (`era5` conda env); tokenizers 0.23.3, pyarrow 23.0.1, numpy 2.4.3 |
| Tokenizer | `week-3/tokenizer.json`, sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b` (the frozen p1536) |
| `spec_v1_3/clean.py` | `5136c82d1fdd663fcbe40dea96f7fa641acde2c9b45df4e9107fc5ed22d9a45a` |
| Base writer (`59770483`) | `03fa5e02bfe756485ef7964e33dd321bee95f04e237eed4c43e8d93ded4c4532` |
| This branch's writer | `b6b68cb383b82d5077fc883456523666ab9099b171e22850b70d4739d30c1fff` |
| `real_part_check.py` | `f22f00f2f1ad33340397b53b41d1d988eee8c9ed12977f99afdec9a849da51ff` |
| `backstop_forms_audit.py` | `a843017a7873c768991b92393fa47632d3c72fe76bf4dc67798674d2a497933f` |
| `writer_left_out_audit.py` | `1c9bd3a5e04d0297a3319e0dd4752370f36ecb74377eb1e1f937cf240fdd7a55` |

## Results on four real parts (`real_part_check.json`)

| Part | Docs in shards, base | Docs in shards, branch | Base `secret` | Branch `secret` | Base `special` | Branch `special` |
|---|---:|---:|---:|---:|---:|---:|
| math-megamath-00000 | 15,099 | 15,099 | 0 | 0 | 0 | 0 |
| en-nemotroncc-00001 | 22,195 | 22,195 | 0 | 0 | 0 | 0 |
| code-js-ts-00001 | 30,957 | 30,957 | 0 | 0 | 0 | 0 |
| code-python-00000 | 53,412 | 53,411 | 0 | 1 | 7 | 7 |
| **Total** | 121,663 | 121,662 | 0 | 1 | 7 | 7 |

- With cleaner v1.3 the two writers write the same documents on three of the four parts. In code-python the branch writer leaves out one more document
  (`271ed767a89fcb1c`): it holds a Slack webhook URL, a format the hardened backstop names, the old check does not, and the cleaner does not mask. The script
  checks that this is the only difference (`docs_missing_from_branch_equal_branch_secret_minus_base_secret`: true in all four parts).
- The token ids of the 121,662 documents both writers write are identical (`common_docs_with_different_tokens`: 0 in all four).
- The old check left out 0 of these documents. With cleaner v1.2 on the same four parts it left out 327 as `secret` (math-megamath 49, en-nemotroncc 265,
  code-js-ts 2, code-python 11), measured earlier. The difference is the cleaner, not the writer: v1.3 masks those addresses and keys.
- The 7 `special` documents in code-python are still left out by both writers: the cleaner has no rule for special-token strings, and the writer's
  `special` drop stays as the intended protection.
- The `empty`, `special`, `roundtrip` and `oversize` lists are the same for both writers (`same_empty_special_roundtrip_oversize_lists`: true).
- The branch's quality report has a `secret` key (`branch_report_has_secret_key`: true). What only the branch writes is what the base left out as `secret` and the
  branch does not (`only_in_branch_equals_base_secret_minus_branch_secret`: true; the lists are empty). `branch_secret_is_a_subset_of_base_secret` is false in code-python,
  for the webhook document above, and true in the other three parts.

## What would reach the writer on all of sample v0 (`writer_left_out_by_pack.json`)

All 86 parts of sample v0 (1,444,766 rows), cleaned by v1.3. The cleaner keeps 1,412,267 documents. How many of them would the old check have left out?

| Packs | Kept docs | Old check dropped, v1.3 | E-mail only | Key only | Both | (v1.2, earlier run) |
|---|---:|---:|---:|---:|---:|---:|
| English (4 packs) | 421,000 | 1 | 1 | 0 | 0 | 2,656 |
| cadj-commits | 75,579 | 4 | 4 | 0 | 0 | 299 |
| cadj-stackexchange | 41,805 | 1 | 1 | 0 | 0 | 48 |
| cadj-notebooks | 15,732 | 0 | 0 | 0 | 0 | 1 |
| code (6 packs) | 469,777 | 0 | 0 | 0 | 0 | 69 |
| math and sci (3 packs) | 47,949 | 0 | 0 | 0 | 0 | 113 |
| Indic (22 packs) | 340,425 | 0 | 0 | 0 | 0 | 61 |
| **Total** | 1,412,267 | **6** | 6 | 0 | 0 | 3,247 |

(The v1.2 column is `writer_left_out_by_pack_cleaner_v1_2.json`, the same pass with cleaner v1.2: 3,222 e-mail only, 24 key only, 1 both.)

- No kept document holds one of the old five key patterns after cleaning with v1.3 (key only 0, both 0).
- The old check would still leave out 6 documents, all e-mail only (cadj-commits 4, cadj-stackexchange 1, en-fineweb-edu 1). The branch writer writes them with
  the address in them. I looked at the shape of the 6 matches (letters and digits only, no text): 5 are an address with a hyphen and a digit or a colon right
  after it, and 1 has an address glued to the Korean word before it. The e-mail card of v1.3 does not match either (it needs a boundary
  before the address and no hyphen or word character after it), so the cleaner leaves them. 6 of 1,412,267 documents.
- Other counts from the same pass: 9 kept documents hold a special-token string (code-python 8, cadj-notebooks 1) and 4 encode to no tokens (code-cpp 1,
  code-java 1, code-js-ts 2). The writer leaves both groups out.

## The hardened backstop on all of sample v0 (`backstop_forms_audit.json`)

The same 86 parts, cleaned by v1.3: 1,412,267 kept documents. The backstop (ten formats) would leave out **2** of them: one in cadj-commits that holds a JWT (`770fdccce46127f0`) and
one in code-python that holds a Slack webhook URL (`271ed767a89fcb1c`). Neither format is masked by cleaner v1.3 on those packs (`DA-E3-005` has no JWT or webhook pattern, and cadj-commits
has no key rule of its own). The other eight formats match no kept document, as the cleaner masks them first. The cost of the extra patterns is one regex search over the text of each
document: about 1.7 s for 28 M characters of code-python, against 0.9 s for the five old patterns (measured on 6,000 documents).

## Tests

`tests.txt`: the shard tests and the reconcile tests (command above), 303 passed. The tests that changed with this PR are in `test_shard_writer.py`
(an empty doc is still left out; `test_key_backstop_leaves_out_credentials_without_matching_email`, which now also writes a document with each of the six hardened formats;
the hardened formats match inside a text and the old five stay case-insensitive; text that only names a format is not left out: a key one character short, a wrong case,
a webhook URL without its secret, a JWT of two parts and the like; a doc with an address is written and decodes back to its text) and in `test_run_shards.py` (a part of empty texts is `all_left_out`; `test_a_part_whose_texts_hold_addresses_is_written_whole`).
Addresses and keys in the tests are built at run time, so no address or key sits in the repository.

## What this does not show

- Four parts for the before-and-after, not the whole sample, and train parts only. A heldout part (sliced or not) is covered by the existing slice tests,
  not here. The audit table covers all 86 parts.
- The backstop leaves out 1 real document in the four parts and 2 on all of sample v0 (see above). The old five formats match no real document after v1.3; their unit test builds the keys at run time.
- The two documents it leaves out are not looked at here (their text is not shown); whether a JWT or a webhook URL in them is live is not known.
- None of the four parts holds a document that encodes to no tokens, so the `empty` drop is checked by its unit test only.
- The run is synthetic around real documents: provenance, dedup and F2 are the shard tests' stand-ins and remove nothing.
- Special-token strings are not handled by the cleaner. They stay a writer drop (`special`), a few documents in a corpus-sized run.

## Files

`README.md`, `tests.txt`, `real_part_check.py`, `real_part_check.json` (doc IDs and counts, 3 KB), `backstop_forms_audit.py`, `backstop_forms_audit.json` (the backstop's formats per pack),
`writer_left_out_audit.py`, `writer_left_out_by_pack.json` (counts per pack, v1.3), `writer_left_out_by_pack_cleaner_v1_2.json` (the same with cleaner v1.2, for comparison).
