# Cleaner v1.4 pin move (TSAI, 7 Dec 2026)

`pipeline/clean.json` and `cleaner_sha256` in `teams/02-data-b/pipeline/pins_v1.json` move from cleaner v1.3 (`5136c82d…`) to
cleaner v1.4, `teams/01-data-a/spec_v1_4/clean.py`, sha256 `6af615c1aec05c08c5a175b4f3ee494ca6300820a78e09265bcb017521c0af8d`.
Two builds of `build_clean.py` give the same file. `spec_v1_3/clean.py` is not changed (it stays the pin of the corpus-v1 run of record).

Three commits, so the diff reads in order: (1) `spec_v1_4` and the shards pack table as in #1450 (head `733c7399`, `clean.py` `82346075…`);
(2) the rule below, which changes the C1 repair cards' code; (3) the pin move, its tests and this folder.

## The rule (cards `DA-A3-003` english and `DA-A3-004` math)

After the repairs, if the text still holds a C1 control, or a mojibake lead pair (`Ã` or `Â` followed by a C1 control or by
`U+00A0`), the card repairs nothing in that document. v1.3's rules then run on the text as it came in, so v1.3's action stands: a
document v1.3 drops is dropped. Cause: row R021 of #1463 (a text garbled more than once; the repair read the first layer, left
`Â U+00A0`, and v1.3's drop became a fix). Tests: `test_a_document_still_broken_after_the_repair_keeps_v1_3s_action_r021` (R021 and
three more cases, then the whole cleaner against v1.3) and `test_a_single_layer_garble_is_repaired_and_kept`.

Effect on sample v0 (`c1_rule_impact.py`, documents with a C1 control; the cleaner runs on the packs of the repo's sample v0 copy):

| Pack | With a C1 control | Repaired before the rule | Repaired now | Left as they came in |
|---|---:|---:|---:|---:|
| en-dclm | 221 | 92 | 77 | 15 |
| en-nemotroncc | 28 | 1 | 1 | 0 |
| en-nemotroncc-synth | 7 | 0 | 0 | 0 |
| math-finemath | 261 | 172 | 161 | 11 |

For each of these 26 documents v1.4's final result equals v1.3's. One en-dclm document (`fb9ef791d9f8f1ae`, R021) goes back from
fix to drop; three math-finemath documents go back from fix to keep.

## Checks

`preflight_v14.py` (output `preflight_v14.txt`): the two builds, the three pins and v1.3's file. The tests of `spec_v1_4/tests` (98),
`teams/02-data-b/pipeline/test_stream_v1.py` (199, the pin values in it follow the move) and `teams/01-data-a/ke2/tests` pass. In
`teams/01-data-a/pipeline/tests` one test needs the `tree-sitter` package, which is not installed where these were run.

Not run here: the corpus-scale preflight of #1449 (it needs the lab's packs). A store holds one pinned configuration, so the first run with
v1.4 needs a new store (`stream_v1.md`).

## Registration PR (7 Dec 2026)
The registration PR adds 27 packs to the cleaner's table and the shards pack table (the eight FineWeb-2 and fourteen Sangraha packs of
the new Indic languages, code-ling-coder-sqa, code-stack-v3, en-finephrase, en-smollm-cosmopedia-v2, math-open-web-math). Like the 11
packs of #1450 they have no medicine of their own: only the shared cards (keys, e-mail addresses) run on them. `clean.py` changes
with the table, so the pin moves with it: sha256 `5589d8f43a147443217f4fc0eb866cbafa01f2ca23fe3fd38747c7ec13fd68d9`
(`preflight_v14.txt` is the check for that file).
