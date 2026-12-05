# Cleaner v1.3 (T01 R6)

`spec_v1_3/clean.py` is built from [`sheets/specv1_3.md`](sheets/specv1_3.md) by [`build/build_clean.py`](build/build_clean.py):

```
python -I teams/01-data-a/spec_v1_3/build/build_clean.py
```

It starts as a copy of spec v1.1 (commit `4b1d7720`, byte for byte) and differs from the v1.2 cleaner
(`spec_v1_1/clean.py`) in five ways. `spec_v1_1/`, its sheet, its cleaner and every earlier pin are not changed.

## Pin

`CLEANER_VERSION = "1.3"`. The pin is the SHA-256 of `spec_v1_3/clean.py`:

`5136c82d1fdd663fcbe40dea96f7fa641acde2c9b45df4e9107fc5ed22d9a45a`

It is in `pipeline/clean.json` (`clean` and `clean_sha256`). The v1.2 pin `d2fc1ee5182a92e124e340a35e6dac136f46a35211a3090a0a558c35be11e6b0`
and `b9e78f73…` (#948) stay as they are in the job configs that used them.

## What changed from v1.2

1. **Keys on every pack.** New card `DA-E3-005` (family `shared`, code E3): AWS, GitHub (`ghp_`, `github_pat_`), Google (`AIza`), `sk-`,
   Slack and PEM keys become `<SECRET>`, and the document is kept. A PEM block with a BEGIN line and no END line (a cut document, or code that only names the header) is replaced together with the
   base64 lines right after it, and the text after that is kept. It runs last, after the family's rules and the shared F1, on every pack in the cleaner's table.
   The card says `SPEC_PACKS = EVERY_PACK`, which the builder replaces with that table. The code packs keep `DA-E3-003` and `DA-E3-004`.
2. **Unknown packs are refused.** `clean()` raises `UnknownPackError` when `pack_id` is missing or not in `_FAMILY`; `check_packs(packs)`
   does the same for a list, so a run can refuse before it starts. Before, such a document passed unchanged.
3. **Six packs registered:** `cadj-notebooks`, `cadj-stackexchange` (code-adjacent), `ind-ml-fw2`, `ind-or-fw2`, `ind-ta-fw2`,
   `ind-ta-sangraha-s` (Indic). They have no medicine of their own: only the shared cards run on them. The table now has 38 packs.
4. **One placeholder for every masked key: `<SECRET>`** (exactly 8 bytes, so the tokenizer sees one unit; TSAI, review of #1342).
   Before, v1.3 wrote `EXAMPLE_SECRET` (14 bytes) from `DA-E3-003` (known formats and base32 seeds), `DA-E3-004` (known formats, assigned
   values, Pusher key) and the new `DA-E3-005`. All four writes now give `<SECRET>`. One consequence in `DA-E3-004`: a key used as a name
   (`<key> = "<value>"`) no longer makes the value after it a secret, because `>` ends the name. The `<KEY>` and `<PASSWORD>` markers that
   `DA-B4-009` turns into `EXAMPLE_KEY` and `EXAMPLE_PASSWORD` are not masked keys and are not changed.

5. **Every e-mail address becomes `<EMAIL>`, on every pack** (TSAI's ruling). New card `DA-F1-007` (family `shared`, code F1), the last rule on every pack,
   after the family's rules, the shared F1 and `DA-E3-005`. Role mailboxes (`info@`, `support@`), example and test domains, `noreply` and `git@`
   addresses are masked too, and so is the user name of `https://user@host`. The older e-mail rules (English `DA-F1-005`, the shared F1, `cadj-commits`,
   Indic F1) are not changed and run first, so nothing else changes: their phone, address and drop decisions are the same as in v1.2. The matcher
   is the ligature-aware one of #1049, moved in by #4 (a Latin ligature U+FB00 to U+FB06 in an address counts as its letters); a test keeps the card's
   pattern equal to `_F1_EMAIL_WITH_LIGATURES` in `build/f1_rule.py`. One deviation from "every address": a name whose last part is a file ending
   (`logo@2x.png`, `.jpg`, `.svg`, `.js`, `.css` and the others of `_F1_FILE_END`, without `.md`, `.py` and `.rs`, which are also country
   domains) is not an address and stays.

Known behaviour of the e-mail card: the `git@` user of a git remote (`git@<host>:org/repo`) and `https://user@host` become `<EMAIL>` (the ruling covers every address);
on `ind-sa-fw2` a Latin line of 25 or more characters is deleted by `DB-H3-001` before the shared cards run, so an address (or key) on that
line is gone without a placeholder; on some Indic packs and `sci-finepdfs` a document with Latin text is dropped before. The frozen p1536
tokenizer has no unit for `<EMAIL>` or `<SECRET>`: each is 3 tokens (`<`, a word piece, `>`), as `EXAMPLE_SECRET` was 3 tokens.

## Registering a pack

Add it to `NO_MEDICINE_PACKS` in `build/build_clean.py` (pack name and family), or name it in a family card's `SPEC_PACKS` in the sheet if
it has rules. Then rebuild, and pin the new SHA-256 in `pipeline/clean.json`. The key rule reaches it at the build; a pack that is not
registered is refused.

## Tests

`python -m pytest teams/01-data-a/spec_v1_3/tests -q` (run each tests folder on its own: `spec_v1_1/tests` has files with the same names).

- `tests/test_clean_v1_3.py`: new, for what v1.3 adds (the pin, the 38-pack table, refusing unknown packs, one key of each type on every pack,
  a pack registered at the next build, v1.2 and v1.3 giving the same output on text with no key or address, the e-mail card on every pack, the ligature
  positions, the file-name exception and the country domains).
- The cleaner tests of `spec_v1_1/tests` are ported and run on `spec_v1_3/clean.py`: `test_clean`, `test_clean_regressions`,
  `test_binary_phone_guard`, `test_da_b4_001_latex`, `test_f1_org_email`, `test_narrow_collation_guards`, `test_medicine_english`,
  `test_medicine_indic`, `test_medicine_math`, `test_medicine_sci` and the five `test_speed_equivalence_*` files. Only the paths changed,
  and the tests whose subject changed on purpose: the version (1.3), the rule count (248), unknown packs raise, the six packs are registered
  (not in F1), the key and e-mail cards are in the scope table, and `cadj-commits` is also in their scope. The `test_medicine_*` files now read
  the rules from `specv1_3.md`, and test only the rule IDs they always tested.
- Not ported, because they test tools that stay in `spec_v1_1/` and are not copied: `test_combine_spec` (the one-time sheet merge),
  `test_collect_reading_prs`, `test_reading_check`, `test_reading_recall`, `test_show_examples`, the `use_clean.py` tests of `test_clean`, and
  `test_code_lang_label` (a check of the spec v1 sheet).

## Evidence

[`../jobs/logs/2026-12-04-r6-cleaner-v1-3/`](../jobs/logs/2026-12-04-r6-cleaner-v1-3/README.md):

- the full test output, with tree-sitter 0.26.0 and tree-sitter-language-pack 1.22.1 (`spec_v1_3` 2176, `spec_v1_1` 2050, `pipeline` 1002 and 2 skipped, `ke2` 141);
- gold harm on the 38 sample packs: `DA-E3-005` changes 0 of 4,768 gold documents; `DA-F1-007` changes 4 (cadj-commits 1, en-nemotroncc 2, ind-bn-fw2 1), which puts ind-bn-fw2 over the 1% limit; every other result equals v1.2's (`scripts/run_current_harm.py`);
- the 19,000 sample documents against v1.2: 18,830 identical, 5 that differ only in the placeholder and 165 only by the e-mail card; the key rule changes none (`scripts/compare_v1_2_v1_3.py`);
- four real parts, 127,811 rows: 440 documents differ, 83 only in the placeholder, 4 by the key rule (a PEM header with no END line in code-python) and 353 by the e-mail card; no key pattern and no address is left in the cleaned text (`scripts/real_part_keys.py`).
