# F1: an address next to an organisation word is no longer kept (1 Dec 2026)

Evidence for the candidate change to the shared F1, prose path (math and science packs): `spec_v1_1/build/f1_rule.py`,
`spec_v1_1/clean.py` rebuilt from it, commit `4fab1d39`. **Adopted by TSAI on 3 Dec 2026 (option B, #1154):** the pins
(`pipeline/clean.json`, `jobs/tokenizer_sample_v0_clean.json`) moved from `b9e78f73…` (#948) to spec v1.2, `clean.py`
sha256 `d2fc1ee5182a92e124e340a35e6dac136f46a35211a3090a0a558c35be11e6b0`: the candidate `4da3c91d…` below plus the
`CLEANER_VERSION = "1.2"` line, nothing else. The frozen sheet `specv1_1.md` is unchanged. Everything below was recorded on
1 Dec on the candidate `4da3c91d…`, before the adoption and the version line. Every number below comes from a file in this
folder, made by the command listed; files hold IDs, counts, hashes and seconds, never text or an address.

**Why.** `_F1P_email_is_private` kept any address with an organisation word ("university", "department", "council",
"contact us", ...) in the 160 characters before or 40 after it. In lecture notes and papers those words say where the
author works, so a named person's own address stayed in the text, and `shards/shard_writer.py` then leaves out every
document that still holds an address-like string (its `SECRET` pattern): the whole document was lost. First reported in
the rotation shard check of #482 (math-finemath sample-v0 shard: 174 of 28,262 documents left out as secret-like) and
again by the tokenizer team. Now an address is private unless it is a role mailbox or an example domain; `_F1P_EMAIL_ORG`
(unused after this) is removed. Unchanged: phones and street addresses (they keep the organisation exemption), the Indic
path, code (comments and strings only), cadj-commits' e-mail-only path, English's `DA-F1-005`, the pack scope. The
change adds no compatibility fold: the lab's NFC-only rule is untouched (TSAI, 28 Nov).

## Input

- Baseline: `git show main:teams/01-data-a/spec_v1_1/clean.py`, sha256 `b9e78f73ec5b4a892d978e7bfc1759fa05e9386054a626e5645e6dce49b58d10`
  (the #948 pin). Candidate: `spec_v1_1/clean.py`, sha256 `4da3c91d95c46289c600722535871700003c75fa3516ed518dd5ca934e3b5a29`
  (adopted as spec v1.2 with the pin `d2fc1ee5…`, which adds only the `CLEANER_VERSION` line).
  The hashes of the other files are under Environment.
- The 38 sample packs (19,000 documents, week 1) and their gold (`teams/01-data-a/gold`, `teams/02-data-b/gold`: 4,768 gold
  documents in 33 testable packs).
- Tokenizer sample v0: all 86 parts, 1,444,766 documents, every part's sha256 equal to `sample_manifest.json`
  (`7fd647c8…`): `sample_input_mismatches` and `sample_missing_parts` are empty in `validation.json`. This is the canonical
  sample, not a local copy.

## Commands (from the repository root)

```bash
E=teams/01-data-a/jobs/logs/2026-12-01-f1-org-email; PACKS=<week-1 packs dir>; SAMPLE=<tokenizer sample v0 dir>; B=<scratch>/f1_baseline.py
T=teams/01-data-a/spec_v1_1/tests; S=teams/01-data-a/spec_v1_1
git show main:$S/clean.py > $B
# tests.txt: each command and its result, in this order
python -I $S/build/build_clean.py --out <scratch>/rebuilt.py && cmp $S/clean.py <scratch>/rebuilt.py
python -m pytest $T -q -p no:cacheprovider --ignore=$T/test_speed_equivalence_round4_f1.py --ignore=$T/test_speed_equivalence_round4_indic.py
python -m pytest $T/test_f1_org_email.py -q -p no:cacheprovider
#   the same file against the baseline: <scratch2>/teams/01-data-a/{spec_v1_1/clean.py = $B, spec_v1_1/tests/test_f1_org_email.py, shards -> teams/01-data-a/shards}
python -m pytest <scratch2>/$T/test_f1_org_email.py -q -p no:cacheprovider -rf
python -m pytest teams/01-data-a/pipeline/tests/test_clean_job.py teams/01-data-a/jobs/2026-11-19-first-training/tests -q -p no:cacheprovider
# harm.txt: the harm run (exit 1: the four packs that failed before), then its comparison with 23 Nov
python -I $S/scripts/run_current_harm.py --packs $PACKS --out <scratch>/harm
cmp <scratch>/harm/summary.csv $S/results/cleaner/harm_2026_11_23/summary.csv
python -I -c "import json,sys;n,o=(json.load(open(d+'/reports.json')) for d in sys.argv[1:3]);rules=lambda v:{r['rule']:r for r in v.get('rules_alone',[])};f=[r for v in n.values() for r in rules(v).values() if r['rule']=='f1_rule.py'];print(len(f),'packs run the shared F1; results',{r['result'] for r in f},'; gold changed',sum(r.get('changed') or 0 for r in f),'dropped',sum(r.get('dropped') or 0 for r in f));print('rules only in the old run:',{p:sorted(set(rules(o[p]))-set(rules(n[p]))) for p in n if set(rules(o[p]))-set(rules(n[p]))},'; only in the new run:',{p:sorted(set(rules(n[p]))-set(rules(o[p]))) for p in n if set(rules(n[p]))-set(rules(o[p]))});print('rules in both with another result:',sum(json.dumps(rules(n[p])[k],sort_keys=True)!=json.dumps(rules(o[p])[k],sort_keys=True) for p in n for k in set(rules(n[p]))&set(rules(o[p]))),'; packs whose clean() result differs:',[p for p in n if json.dumps(n[p].get('pipeline'),sort_keys=True)!=json.dumps(o[p].get('pipeline'),sort_keys=True)])" <scratch>/harm $S/results/cleaner/harm_2026_11_23
# validation.json: every document of the 38 packs and of sample v0, both cleaners
python -I $E/validate_f1_org_email.py --baseline $B --candidate $S/clean.py \
    --packs $PACKS --gold teams/01-data-a/gold teams/02-data-b/gold --sample-root $SAMPLE --workers 8 --out $E/validation.json
# the writer's left-outs per part (the table below): the parts where the before and after lists differ
python -I -c "import json,sys;r=json.load(open(sys.argv[1]));[print(p['part'],len(p['writer_left_out_before']),len(p['writer_left_out_after']),len(set(p['writer_left_out_before'])-set(p['writer_left_out_after'])),len(set(p['writer_left_out_after'])-set(p['writer_left_out_before']))) for p in r['sample_parts'] if p['writer_left_out_before']!=p['writer_left_out_after']]" $E/validation.json
# remaining_drops.txt: why the writer left documents out, with the baseline and then the candidate
for c in $B $S/clean.py; do CLEANER=$c python -I $E/classify_remaining_drops.py - $SAMPLE/train/math-finemath/part-00000.parquet \
    $SAMPLE/train/math-megamath/part-00000.parquet $SAMPLE/train/sci-finepdfs/part-00000.parquet; done
# speed.json: both cleaners over the 19,000 documents, 12 rounds
python -I $E/time_clean_compare.py --baseline $B --candidate $S/clean.py --packs $PACKS --rounds 12 --out $E/speed.json
# static grep for the speed rule (output under Speed)
git diff main -- $S/build/f1_rule.py $S/clean.py | grep '^+' | grep -v '^+++' | grep -n -E '\bfor\b|\bwhile\b|\.tolist\(|\.item\(|\.cpu\(|\.numpy\(|torch|cuda|\.apply\(|iterrows|itertuples'
```

## Environment

AMD Ryzen 7 6800H (8 cores, 16 threads), Linux 7.0, Python 3.12.15, NumPy 2.5.2, PyArrow 26.0.0, pytest 9.2.0,
tree-sitter-language-pack 1.22.1; run on 1 Dec 2026 on `main` at `e5f2997b` plus commit `4fab1d39`. The validation took 500 s
with 8 workers; the speed run is one process, with no other job of ours running. sha256 of the files used:

| File | sha256 |
|---|---|
| `spec_v1_1/build/f1_rule.py` | `3a62c749cd67bbf89659dfd9303b78480f205f266a7d7ef4e0cca6160f97426d` |
| `spec_v1_1/tests/test_f1_org_email.py` | `9a7e01308cb1e2794b0164e4d42bd36874011575f10381d5ff9648ed1e0a4d31` |
| `validate_f1_org_email.py` (this folder) | `f89ee3f61480be2cdb2ee56a19c3ef2feffaceba772af2f9164cab09ac306949` |
| `time_clean_compare.py` (this folder) | `34c69d5e5de801863202816b19aae72b5a949436ab95592527c7e3adf2b5ac3a` |
| `sample_manifest.json` (sample v0) | `7fd647c8d4662d17e2310efbcc20981d70656fdad2fabb7663c266a2153a1b7e` |

## Results

| Check | Result | File |
|---|---|---|
| `clean.py` is the build of `f1_rule.py` | byte-identical rebuild | `tests.txt` |
| Cleaner suite | **2,049 passed, 26 subtests passed** (the 1,961 of `main` plus 88 new); two untracked local round-4 test files are left out (the F1 one fails to import on `main` too) | `tests.txt` |
| The 88 new tests tell the cleaners apart | 88 pass on the candidate. On the baseline 32 fail (the new behaviour: 24 organisation-word cases, 3 shard-writer cases, mailing-list form, several addresses, the word after the address, phone beside a masked address, `_F1P_EMAIL_ORG` gone) and 56 pass (role mailboxes, example domains, phones and addresses, Indic, English, cadj-commits, code, pass-through packs, listing page) | `tests.txt` |
| Cleaner-job and first-training job tests | 149 passed | `tests.txt` |
| Harm, 38 sample packs | 29 PASS, 4 FAIL, 5 NOT_TESTABLE; the four FAIL are those of #948 (en-nemotroncc, math-finemath, sci-finepdfs, ind-te-sangraha-v). its `summary.csv` is byte-identical to `harm_2026_11_23/summary.csv` | `harm.txt` |
| Shared F1 alone, on gold | PASS on all 28 packs that run it; drops no gold document; changes 2 gold documents, the same 2 as the baseline | `harm.txt`, `validation.json` (`summary.gold`) |
| Gold, baseline against candidate | 0 of 4,768 gold documents differ; F1 gold harm 2 with both cleaners | `validation.json` (`summary.gold`) |
| Every document of the 38 packs | 19,000 documents: 8 differ, all only an address → `<EMAIL>` (math-finemath 3, math-megamath 5); 0 unexplained; 0 drops changed; 0 idempotence failures | `validation.json` (`summary.packs`) |
| Every document of sample v0 | 1,444,766 documents: **257 differ**, 0 unexplained, 0 drops changed, 0 idempotence failures (table below); the other 82 parts give identical `(action, text)` | `validation.json` (`summary.sample_v0`) |
| Shard writer's secret-like left-outs, sample v0 | 3,475 → 3,247: **228 recovered, 0 newly lost** (table below) | `validation.json`, the command under Commands |
| What is still left out on math | all 59 (finemath) and 49 (megamath) remaining documents hold a role mailbox except 3 (one `BEGIN … PRIVATE KEY` header and one `domain.com` address in finemath, one address F1's matcher does not see in megamath); the 2 left in sci-finepdfs are an address on a domain F1 treats as safe and an address F1's matcher does not see | `remaining_drops.txt` |
| Speed | see below | `speed.json` |
| Speed rule, static grep | no loops and no GPU-sync calls added; the grep hits are the word "for" in comments | Speed section |

The 257 changed documents (IDs in `validation.json`, `sample_parts[].differences`; before and after action, added tags):

| sample v0 part | rows | changed | only address → `<EMAIL>` | `<EMAIL>` added, other address shape | `<EMAIL>` and `<ADDRESS>` added |
|---|---:|---:|---:|---:|---:|
| train/math-finemath | 29,122 | 71 | 70 | 1 | 0 |
| train/math-megamath | 17,647 | 184 | 179 | 3 | 2 |
| heldout/math-megamath | 169 | 1 | 1 | 0 | 0 |
| train/sci-finepdfs | 6,011 | 1 | 1 | 0 | 0 |
| the other 82 parts | 1,391,817 | 0 | 0 | 0 | 0 |
| **all 86 parts** | 1,444,766 | **257** | 251 | 4 | 2 |

Writer left-outs (the command under Commands, on `validation.json`):

| sample v0 part | before | after | recovered | newly lost |
|---|---:|---:|---:|---:|
| train/math-finemath | 125 | **59** | 66 | 0 |
| train/math-megamath | 209 | **49** | 160 | 0 |
| train/sci-finepdfs | 3 | 2 | 1 | 0 |
| heldout/math-megamath | 3 | 2 | 1 | 0 |
| all 86 parts | 3,475 | 3,247 | 228 | 0 |

Before the fix, the same documents by why F1 had kept the address (`remaining_drops.txt`, "before": math-finemath 125, math-megamath 209):
a named person's address next to an organisation word in 37 and 91 of them, another organisation-context address in 38 and
95, a role mailbox in 57 and 48 (documents can have several kinds).

## Differences from the reference, written down

The reference is the approved cleaner `b9e78f73` (#948) and its harm run (`harm_2026_11_23`).

1. **257 documents of sample v0 and 8 of the 38 packs differ**, listed by ID in `validation.json`. Each gains `<EMAIL>`
   tags (1 to 72 per document; `added_email_tags` in `validation.json`). 251 differ only by an address becoming `<EMAIL>`; 4 more
   have only `<EMAIL>` added (an address shape the plain check does not parse); 2 also gain `<ADDRESS>`: masking one more
   personal address makes the block a contact card (two personal fields), so F1's existing card rule masks the street
   address beside it. 140 of them (30 + 109 + 1) were `keep` before and are `fix` now.
2. **Harm:** none, apart from the 23 Nov comparison's one known line: `DA-A5-002` is no longer tested on the two math packs
   (deferred in `b9e78f73`); `clean()` gives the same result there (`harm.txt`).
3. **No change** on any other pack, any drop decision, gold, or the second pass.

## Speed (TSAI's rule of 14 Nov)

`time_clean_compare.py`: one process, both cleaners over the same 19,000 documents, order alternating each round, 12
rounds, reading not timed, 0 errors; 18,992 of 19,000 results identical (the 8 above) (`speed.json`).

| `clean()` | baseline `b9e78f73`, best (median) | candidate `4da3c91d`, best (median) | candidate / baseline, best (median) |
|---|---:|---:|---:|
| all 19,000 documents | 23.64 s (24.06) | 24.00 s (24.28) | 1.015 (1.009) |
| the 1,500 math and science documents | 7.26 s (7.43) | 7.31 s (7.50) | 1.007 (1.010) |
| math-finemath, 500 | 1.41 s | 1.42 s | 1.009 |
| math-megamath, 500 | 1.02 s | 1.02 s | 1.001 |
| sci-finepdfs, 500 | 4.70 s | 4.68 s | 0.998 |
| shared F1 alone (`f1()`), the 1,500 math and science documents | 2.54 s (2.62) | 2.48 s (2.55) | 0.976 (0.976) |

The two cleaners differ in code only inside the prose F1's address test, which runs on the math and science packs and does
less work now (no 200-character slice, no regex search, no substitution per address): the shared F1 alone is 2.4% faster.
The 1.5% on all 19,000 documents is on documents that take the same code in both cleaners (17,500 of them never reach the
changed function), so it is run-to-run noise on this laptop. No Python loops over rows, documents or tokens are added
(static grep below). No GPU code, so no host-device sync to check; rule 6 (gradient coverage) does not apply. The
two new tools loop over documents because `clean()` takes one document at a time, as the clean job does; neither runs in
the pipeline.

Static grep of the added lines (`for`, `while`, `.tolist(`, `.item(`, `.cpu(`, `.numpy(`, `torch`, `cuda`, `.apply(`, `iterrows`,
`itertuples`): 6 hits, all the word "for" in a comment or the docstring ("... and for toll-free numbers", "... next to an
address"). The only code line added is `return not (_F1P_SAFE_DOMAIN.search(domain) or _F1P_ROLE_LOCAL.match(local))`; `git diff
--numstat` gives 8 added and 14 removed lines in each of `f1_rule.py` and `clean.py`.

## Files

- `tests.txt`: the rebuild check and every test run, each with its command
- `harm.txt`: the harm run and its comparison with 23 Nov
- `validate_f1_org_email.py`: compares two cleaners on every document and counts the shard writer's left-outs. The logged run used the
  copy in `teams/01-data-a/tools/`, byte-identical to this one except the default path of `--writer` (one level
  deeper in this folder: `parents[1]` became `parents[3]`); a smoke run of this copy reads the same writer (sha256 `5bb72cec…`)
  as the logged run
- `time_clean_compare.py`: times two cleaners on the same documents, alternating order
- `validation.json`: every document of the 38 packs and sample v0, both cleaners (`validate_f1_org_email.py`)
- `remaining_drops.txt`, `classify_remaining_drops.py`: why the shard writer leaves documents out, before and after
- `speed.json`: the speed comparison (`time_clean_compare.py`)

## Limits

- A cleaner comparison, not a new end-to-end cleaning, dedup, F2 and sharding run; the pipeline suite
  (`teams/01-data-a/pipeline/tests`) was not run for the 1 Dec evidence above, because no pin moved then; it was run at the
  adopted head (see the test comment on #1154). With the cleaner adopted, the 257 documents change text, so their hashes
  change in every later stage.
- Role mailboxes are still kept by F1, and the shard writer still leaves a document out for one. Whether the writer should
  exempt them, or replace an address instead of dropping the document, is a separate decision for the lead and TSAI.
- English's `DA-F1-005` has its own e-mail rule and was not changed.
- Related candidate on the same function: #1049 (ligature-spelled addresses). They do not depend on each other; the one
  that merges second needs a small rebase.
