# Spec v1.3 (Data A)

Spec v1.3 is spec v1.1 plus two rules, **`DA-E3-005`, keys masked on every pack**, and **`DA-F1-007`, every e-mail address masked on every pack**, and one placeholder, `<SECRET>`, for every masked key (T01 R6, 4 Dec 2026). Its cleaner is the next production pin.
`spec_v1_1/`, its sheet, its cleaner (v1.2) and every earlier pin are not changed.

| | |
|---|---|
| Sheet | [`sheets/specv1_3.md`](sheets/specv1_3.md): the 364 cards of spec v1.1 unchanged, and cards 365 `DA-E3-005` and 366 `DA-F1-007` at the end |
| Builder | [`build/build_clean.py`](build/build_clean.py) (with [`build/f1_rule.py`](build/f1_rule.py), the shared F1 rule that is not in the sheet) |
| Cleaner | [`clean.py`](clean.py), generated: `python -I teams/01-data-a/spec_v1_3/build/build_clean.py`. Do not edit it by hand |
| Pin, what changed, how to register a pack | [`README_clean.md`](README_clean.md) |
| Tests | [`tests/`](tests/): `python -m pytest teams/01-data-a/spec_v1_3/tests -q` (run this folder on its own) |
| Scripts | [`scripts/`](scripts/): gold harm (`run_current_harm.py`), v1.2 against v1.3 on every sample document (`compare_v1_2_v1_3.py`), and on real parts (`real_part_keys.py`) |
| Evidence | [`../jobs/logs/2026-12-04-r6-cleaner-v1-3/`](../jobs/logs/2026-12-04-r6-cleaner-v1-3/README.md) |

## What is different from spec v1.1

1. A new card, `DA-E3-005`, masks AWS, GitHub, Google, `sk-`, Slack and PEM keys on every pack in the cleaner's table.
2. The cleaner raises `UnknownPackError` on a pack that is not in its table (v1.2 passed such documents through).
3. Six packs are registered: `cadj-notebooks`, `cadj-stackexchange`, `ind-ml-fw2`, `ind-or-fw2`, `ind-ta-fw2`, `ind-ta-sangraha-s`.
4. Every masked key is written as `<SECRET>` (8 bytes), by `DA-E3-003`, `DA-E3-004` and the new card; v1.2 wrote `EXAMPLE_SECRET`.
5. A new card, `DA-F1-007`, masks every e-mail address as `<EMAIL>` on every pack, role mailboxes and example domains too (TSAI's ruling). It runs after all the other rules, so nothing else changes. A name that ends like a file (`logo@2x.png`) is not an address and stays. The ligature-aware matcher is Vijay Patil's (#4, which replaces #1049).

## For the next spec

The commits of this folder start with a byte-for-byte copy of spec v1.1 (`4b1d7720`), so `git log` shows each change on its own.
A later spec (v1.4) can be made the same way: copy this folder to `spec_v1_4/`, commit the copy, then change the sheet and the builder.
A new pack or a new rule changes `clean.py`, so it needs a new pin in `pipeline/clean.json`.
