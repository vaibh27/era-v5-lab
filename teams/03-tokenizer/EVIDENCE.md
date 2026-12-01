# Team 3 Tokenizer: week 5 evidence

Due Wed 2 Dec 2026, 7 AM IST. Frozen tokenizer p1536, sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`
(unchanged). Evidence owner: Soham. Draft by Rajiv; every number below is in the file named next to it, made by the
script named there.

## Done

| Task | PR | Files | Result |
|---|---|---|---|
| Task 0: special tokens | #873 (merged) | `release/SPECIAL_TOKENS.md`, `release/special_slots.{json,py}`, `results/special_tokens_test.md` | test PASS, `verify_release.py` passes; TheAdmin chose option (a) on 29 Nov: sha stays, ids 130827/130828 keep their slot strings |
| Tasks A–D | #874 (merged) | `harness/determinism_shards.py`, `harness/fertility_domains.py`, `results/determinism_shards*.md`, `results/fertility_domains.md`, `results/stage1_coverage.md` | 22 shards, 19,970 docs, 36.0M tokens byte-identical; round trip 0 failures; sha and EOS enforced: PASS |
| Task 5: FLORES on p1536 | #876 (merged) | `harness/flores_task5.py`, `results/flores_task5.md`, `results/flores_task5_findings.md` | every sentence round trips. Negative: Sarvam-1 uses 8–10% fewer tokens on Hi/Mr/Ta/Te/Gu; o200k fewer on Fr/De/Es/Ru |
| Design tasks 1–4, v1 | #887 (merged) | `harness/design_units.py`, `results/design_units*.md` | first version, replaced by v2 below |
| Design tasks 1–4, v2 (sample v0) | #977 (follow-up to #887) | `harness/design_units.py`, `results/design_units.{md,json}`, `results/design_units_findings.md`, `results/design_units_{curve,sets,matched}.png`, `results/design_units_*_frozen.json` | see below |
| Task 00, G3's half | #924 (Rajiv) | `harness/task00_units.py`, `results/task00_proposal.md`, `results/task00_units.md` | SuperBPE on top of p1536: 1.37x fewer tokens at 262k ids, 1.49x at 524k, 1.55x at 847k (public text); scoring cost 1.48x / 2.75x / 4.30x logits per byte; Team 4 columns pending |
| Task 5 on our own lists; design tasks 2, 3 on public text | #939 (Rajiv) | `harness/design_units_unseen.py`, `harness/flores_ours.py`, `results/week5_ours_findings.md` | FLORES Indic tokens vs p1536: −8.2% (plain 100k) to −22.1% (SuperBPE t180k→200k); all 20 languages lossless |

**Design tasks v2, on sample v0** (`results/design_units_findings.md`; 12 brief domains, 14,459 held-out docs; private
Kaggle run):

- **Compression:** SuperBPE "names", 1 GB, ≤32 B: 1.22x fewer tokens than p1536 at 131k ids (0.82x logits per byte),
  1.29x at 200k, 1.48x at 1M. **2–3x is not reached by merges alone.** Plain BPE at 131k: 1.03x.
- **Lossless:** 14,459 / 14,459 for all 79 of our lists. p1536 14,040 (its normalizer changes 419 docs).
- **Names kept whole** (`x45`, `E.UFL`): 0% for p1536, o200k, Sarvam-1, plain BPE; 20.6% for SuperBPE "names" at 131k.
- **Unseen units:** p1536 0.61% of held-out tokens; ours ≤0.0085%. Nothing is out of vocabulary (byte alphabet);
  rare units back off to their p1536 spelling (#924).
- **Numbers:** blocks of 3 digits; right to left costs nothing and keeps place value; single digits cost 1.7%.
- **Text needed:** 100 MB is enough for 100k plain units (+1.9% from 1 GB); SuperBPE at 1M gains 6.1% from 1 GB.
- **Caps:** 64 B ≤0.1%, 32 B ≤0.4% up to 200k ids.
- **Encoder rate**, one core: p1536 0.30M tokens/s, ours 0.24–0.27M at 131k (Kaggle CPU).
- **Published lists:** none beats our own merges at the same size; released SuperBPE is English-only.
- **Dictionary proposal, three sizes** (agreed with Rajiv: SuperBPE "names", 1 GB sample v0, ≤32 B; TSAI picks the
  size). Unseen units: share of held-out tokens whose unit never occurs in the list's own training text; #924 gives the
  same against a smaller model text (1.1–4.1%). Full sha256 of each file is in `results/design_units_*_frozen.json`
  and `results/design_units_findings.md` (the record). The files are not hosted (built from the private
  sample); Soham shares them on request, checked against these sha256 (TSAI, 29 Nov: same rule as fork releases).

| Size | Ids | Fewer tokens than p1536 | Unseen units (held-out) | Logits per byte vs p1536 | Names kept whole | sha256 |
|---|---:|---:|---:|---:|---:|---|
| 100k | 100,210 | 1.18x | 0.0001% | 0.65x | 14.6% | `7da00460…` |
| 131k | 131,003 | 1.22x | 0.0001% | 0.82x | 20.6% | `6597c2e2…` |
| 200k | 199,910 | 1.29x | 0.0004% | 1.19x | 25.3% | `1945067b…` |


**Handoffs:** to Teams 1, 2, 4, 6, 9, 10, 12 posted in CAP's G (acks pending). Release asks answered on #877, #879, #881.

## Open (due Wed 2 Dec, 7 AM IST)

| Item | Owner |
|---|---|
| Task 00 with KE2: Team 4 columns of the shared table (#924). **Open: awaiting Team 4 numbers.** Handed to Team 4 (@mukund-23) in CAP's G, files on @rjvim's Drive: 29 Nov, 12:02 PM IST: the 262k cap-32 list (folder `g3-task00-262k`) and per-unit counts, same run as #924 (stage-2 `superbpe262k_cap32_stage2.tokenizer.json` sha256 `db9592eedaeff24a32c8fbc6490a141f002faeab79cde0728b9236c35d04a0fb`, `units262k_cap32.tsv` `31dc1c19cdd894463c5d983688e24225089b4758cb8abaa59c90028f02fb32e1`). 30 Nov, 9:04 PM IST: held-out text C (since 1 Dec in a separate restricted folder, no link access, readable only by named Team 3 and Team 4 accounts) as one JSONL (1,205 docs, 9 domains × ~1 MB, raw text as #924 measured it; `task00_textC_heldout.jsonl` sha256 `a77bcc1ac3a84eec03555aed87d8c082d4f15d3717a81eefd8c74d478d5203f8`, shared gzipped, `.gz` sha256 `cdbc91a79d11dfe9948e3b60232a4f0c09fb94df6170727268ee70d4c8105f2a`); encoding it with the 262k list reproduces every `count_C` in the tsv (1,078,500 tokens, 0 mismatches). @mukund-23, 30 Nov: list wired in, #924 encoder reproduced, 49M job (p1536 vs 262k, 2 seeds) submitted; Team 4 columns follow TSAI's runs. | @rjvim + @swatibansal, @mukund-23 (Team 4) |
| Unit dictionary size: three sizes measured (above, #977; #924 on p1536 merges) | TSAI decides |
| chat_format_check v2 on the release (embedded template, `apply_chat_template`, stop ids 130816/130822) | **Done**: v2 #1071 (Sonu); v3 after G10's #1072, template re-embedded, 0 failed (Rajiv, 30 Nov) |

## Caveats

- Ids 130827 / 130828 keep the names `g10_slot_05/06` (option (a)); G10 uses them by id.
- The sample-v0 lists are trained and tested on the same packs (train vs held-out split), which flatters them against
  p1536; #939 repeats the method on public FineWeb as a check.
- SuperBPE stage 2 at 1M merges on 1 GB did not fit in 26 GB RAM and ran on half of the 1 GB (every other doc).
- p1536's normalizer makes decode(encode(x)) return normalized text for 419 of 14,459 held-out docs. TheAdmin (29 Nov):
  p1536's joins stay frozen and stored text stays NFC, so p1536's round trips are checked against its normalized text.
