# T01 R6 evidence: cleaner v1.3 (keys and e-mail addresses masked on every pack, unknown packs refused, six packs registered)

Cleaner: `spec_v1_3/clean.py`, SHA-256 `5136c82d1fdd663fcbe40dea96f7fa641acde2c9b45df4e9107fc5ed22d9a45a`, built from
`spec_v1_3/sheets/specv1_3.md`. It is pinned in `pipeline/clean.json` and `spec_v1_3/README_clean.md`.
The v1.2 cleaner (`spec_v1_1/clean.py`, `d2fc1ee5…`) is the baseline and is not changed. IDs and counts only; no text, no key.

| File | What it is |
|---|---|
| [`tests.txt`](tests.txt) | Full verbose test output of the four suites, with tree-sitter 0.26.0 and tree-sitter-language-pack 1.22.1 |
| [`harm.txt`](harm.txt) | Gold harm of v1.3 on the 38 sample packs, against v1.2 |
| [`compare_v1_2_v1_3.txt`](compare_v1_2_v1_3.txt) | v1.2 and v1.3 on every document of the 38 sample packs |
| [`real_part_keys.txt`](real_part_keys.txt) | v1.2 and v1.3 on four real parts |

## Tests (`tests.txt`)

Run on the branch rebased onto main `640dc179` (#1340), with #4 merged in, on the cleaner above. Each suite on its own, because `spec_v1_1/tests` and `tests/spec_v1` have files with the same names.

| Suite | Result |
|---|---|
| `spec_v1_3/tests` | 2176 passed, 17 subtests passed |
| `spec_v1_1/tests` | 2050 passed, 26 subtests passed |
| `pipeline/tests` | 1002 passed, 2 skipped (Windows-only) |
| `ke2/tests` | 141 passed |

`spec_v1_1/tests` ran without `test_speed_equivalence_round4_f1.py` and `..._indic.py`: they are two untracked local files, not in the
repository. clean.py raises when a rule hits code and `tree_sitter_language_pack` is missing, so the code-rule tests run the parser.

## Gold harm (`harm.txt`)

```bash
python -I teams/01-data-a/spec_v1_3/scripts/run_current_harm.py --packs <the 38 sample pack Parquets> --out <folder>
```

The script is `spec_v1_1/scripts/run_current_harm.py` with the paths of v1.3, and it also runs the shared cards.

- 33 packs have a gold set (4,768 gold documents). `DA-E3-005` (keys) alone changes 0 and drops 0 of them, with 0 errors.
- `DA-F1-007` (e-mail) alone changes 4 and drops 0: cadj-commits 1 of 413 (`47bb35e905ade74d`), en-nemotroncc 2 of 129 (`45b126bd3b538779`,
  `48cb07c100d0d901`), ind-bn-fw2 1 of 227 (`c1a6de14a0de428a`).
- Every other rule gives the same result as v1.2 on all 33 packs, doc_id for doc_id. `clean()` as a whole is the same as v1.2 on 30 packs;
  the 3 that differ are the documents above.
- **ind-bn-fw2 is now over the 1% limit** (was within it): v1.2 changed 1 and dropped 1 of 227 (2, limit 2.27); v1.3 changes 2 and drops 1 (3). The 1 more is
  `c1a6de14a0de428a`, a gold document that keeps an address in v1.2. en-nemotroncc was already over the limit (2 of 129, now 4).
- Over the 1% limit: en-nemotroncc, math-finemath, sci-finepdfs, ind-te-sangraha-v (as with v1.2) and ind-bn-fw2 (new, from `DA-F1-007`).
- Five packs have no gold file, so gold cannot test them: `cadj-notebooks`, `cadj-stackexchange`, `ind-ml-fw2`, `ind-or-fw2`, `ind-ta-sangraha-s`.

## Every sample document (`compare_v1_2_v1_3.txt`)

```bash
python -I teams/01-data-a/spec_v1_3/scripts/compare_v1_2_v1_3.py --packs <the 38 sample pack Parquets>
```

19,000 documents (500 in each of the 38 packs). 18,830 are identical. 5 differ only in the placeholder (code-go 1, code-java 1, code-js-ts 2, code-rust 1):
`DA-E3-003` or `DA-E3-004` masked a key there, and v1.3 writes `<SECRET>` where v1.2 wrote `EXAMPLE_SECRET`. 165 differ because of the e-mail card
(checked against a run of v1.3 without it): sci-finepdfs 112, en-nemotroncc 8, cadj-commits 5, ind-bn-fw2 5, en-dclm 4, en-fineweb-edu 4, ind-gu-fw2 4,
ind-te-fw2 4, and 19 in the other packs. In all 165 the card adds `<EMAIL>` to the text and no document is dropped or kept differently otherwise.
With the placeholder and the e-mail card taken out, all 19,000 are equal: the key rule `DA-E3-005` changes none, since no key is in the sample packs
beyond what the code rules already mask. "other" is 0.

## Four real parts (`real_part_keys.txt`)

```bash
python -I teams/01-data-a/spec_v1_3/scripts/real_part_keys.py --out result.json <part.parquet> ...
```

Parts: `train/math-megamath/part-00000`, `train/en-nemotroncc/part-00001`, `train/code-js-ts/part-00001`, `train/code-python/part-00000`
(127,811 rows). The same number of documents is kept by v1.2 and v1.3 in every part.

- 440 documents differ from v1.2: 83 only in the placeholder (code-js-ts 27, code-python 56), 4 by the key rule (code-python: a PEM header with no END
  line; v1.2 keeps the header, v1.3 masks it and the base64 line after it in one document, and keeps the text after it), and 353 by the e-mail card
  (math-megamath 57, en-nemotroncc 281, code-js-ts 2, code-python 13). "other" is 0.
- Cleaned text holding one of the shard writer's five key patterns: v1.2 4, v1.3 0, in all four parts.
- Kept v1.3 documents where `DA-F1-007` would still change the text (an address left): 0.
- The first version of the key card cut a PEM header with no END line to the end of the text and removed up to 15,887 characters of these
  four documents. This run found it; the fix is test `test_a_pem_header_named_in_code_is_masked_and_the_code_after_it_is_kept`.

## The placeholder (TSAI, review of #1342)

v1.3 first wrote `EXAMPLE_SECRET` (14 bytes) for a masked key, from `DA-E3-003`, `DA-E3-004` and `DA-E3-005`. It now writes `<SECRET>`, exactly 8 bytes,
from all of them (commit "one placeholder for every masked key"). Test file `test_clean_v1_3.py`, section "the placeholder":
- 8 forms of key on all 38 packs through `clean()`: the placeholder is there once, in place of the key, and neither the old string nor any part of the
  key is left. A document another rule drops is not tested (on some Indic packs and sci-finepdfs a Latin key drops it), and neither is ind-sa-fw2, where
  `DB-H3-001` deletes a Latin line of 25 or more characters before the key rule runs.
- 7 forms inside code on every code pack (seed, assigned value, Pusher, Stripe, SendGrid, JWT, AWS) through `clean()`.
- The old string is in neither `clean.py` nor the sheet. The placeholder is not matched again (idempotent).
- One difference from v1: a key used as a name (`<key> = "<value>"`) no longer makes the value a secret, because `>` ends the name. Test `test_e4_a_masked_key_used_as_a_name_no_longer_makes_the_name_word`.
- `DA-B4-009`'s `<KEY>` to `EXAMPLE_KEY` and `<PASSWORD>` to `EXAMPLE_PASSWORD` are privacy markers already in the text, not masked keys. They are not changed.

## Not covered

- Gold cannot test the key rule on the five packs without a gold file. The sample comparison and the unit tests (one key of each type on all 38 packs) are what covers them.
- The key rule changes nothing in the sample packs, so the sample runs show that it does no harm there; the unit tests show that it masks. The real-part run shows it on 4 code-python documents.

## E-mail addresses (TSAI ruling, review of #1342)

Every e-mail address in any pack becomes `<EMAIL>`, role mailboxes too. New card `DA-F1-007`, last on every pack, so the older e-mail rules and their
phone, address and drop decisions are unchanged. The matcher is the ligature-aware one of #1049, moved in by Vijay Patil's #4 (which replaces #1049); a
test keeps the card's pattern equal to `_F1_EMAIL_WITH_LIGATURES` in `build/f1_rule.py`. The tests are in `test_clean_v1_3.py`, section "e-mail": each
kind of address (personal, role, example domain, `noreply`, `git@`, URL user name) on all 38 packs and through `clean()`, all 7 ligatures in 6 positions,
a key and an address in the same text, idempotence, and no change on text with no address.

- A name whose last part is a file ending is not an address and stays: `logo@2x.png`, `.jpg`, `.svg`, `.js`, `.css` and the others of `_F1_FILE_END`
  except `.md`, `.py` and `.rs`, which are also country domains, so an address there is masked. This is the one deviation from "every address".
- the `git@` user of a git remote (`git@<host>:org/repo`) and the user name of `https://user@host` are masked, as the ruling says every address. In `cadj-commits` this changes
  `ssh git@...` and clone URLs in the commit text.
- `ind-sa-fw2`: `DB-H3-001` deletes a Latin line of 25 or more characters before the shared cards run, so an address (or key) there is gone without a
  placeholder. On some Indic packs and `sci-finepdfs` a document with Latin text is dropped before the shared cards (accepted by TSAI).
- The frozen p1536 tokenizer (`teams/03-tokenizer/release/tokenizer.json`) has no unit for `<EMAIL>` or `<SECRET>`: each is 3 tokens (`<`, a word piece, `>`).
- Gold harm: 4 gold documents change, and ind-bn-fw2 goes over the 1% limit (see above).
