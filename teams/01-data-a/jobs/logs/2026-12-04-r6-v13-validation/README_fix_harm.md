# Harm test with the e-mail fix suggested on #1342 (4 Dec 2026)

This is main's harm test for cleaner v1.3 (`spec_v1_3/scripts/run_current_harm.py`), run twice on the 38 sample packs:
- on v1.3 as merged;
- with the DA-F1-007 fix suggested on #1342 (comment 7405315974, not implemented; see "The gap" in `README.md`).

DA-F1-005 is included.

**How.** `scripts/harm_fix.py` copies `run_current_harm.py`'s per-pack loop and its `indic_result` line for line; they are equal ignoring spaces. It writes `summary.json` and one report per pack, but not `reports.json` or `summary.csv`. For each pack it runs:
- every rule alone on the gold documents (`harm_test.py`);
- `clean()` on the gold documents;
- on Data B packs, the Indic engine (`harm_test_indic.py`).

The engines and `clean.py` are main's files, loaded unchanged. The cleaner is loaded with `f1_007_candidate.load()`, which checks the pin `5136c82d`. For the fix it replaces the DA-F1-007 card in memory; for v1.3 it swaps nothing.

**Result** (`logs/harm_fix_compare.txt`):

| Run | Compared with | Result |
|---|---|---|
| v1.3 | #1342's `harm.txt` | the same status line for all 38 packs |
| v1.3 | `run_current_harm.py` on the same packs and cleaner | 38 of 38 per-pack reports byte-identical (this checks the harness) |
| the fix | v1.3 | 38 of 38 per-pack reports byte-identical: every rule alone (DA-F1-007 alone included), `clean()` and the Indic engine |

So the fix changes no harm result: 28 PASS, 5 FAIL and 5 NOT_TESTABLE, as with v1.3. The 5 FAIL packs are:
- the 4 packs over the 1% limit before v1.3;
- ind-bn-fw2, from v1.3's e-mail card.

The reports list which gold documents a rule changes, not the text it writes. So `scripts/card_alone_gold.py` also compares the text: DA-F1-007 alone, on the raw text of all 4,768 gold documents (`logs/card_alone_gold.txt`). It changes 4 of them with v1.3's pattern and the same 4 with the fix, and gives the same action and text on all 4,768. No gold document holds an address that the fix newly masks.

**Commands.** Run from a checkout of main after #1342. `L` stands for this folder.
```
python3 -I -B L/scripts/harm_fix.py --variant v13 --packs <38 sample packs> --out <v13 dir>
python3 -I -B L/scripts/harm_fix.py --variant B --packs <38 sample packs> --out <B dir>
python3 -I -B L/scripts/card_alone_gold.py --packs <38 sample packs>
```
Logs:
- `logs/harm_fix_v13.log` and `logs/harm_fix_B.log`: one status line per pack, then `COMPLETE`;
- `logs/harm_fix_v13_summary.json` and `logs/harm_fix_B_summary.json`.

The per-pack reports themselves are not committed; the comparison counts are.

The runs took 14.0 s and 11.4 s wall time, on one laptop, CPU only.
