# xLAM-60k: v3.2 overlap check of the staged file

Team 9, TSAI closure list item 3 (G9, Fri 4 Dec 19:20 IST). Record: [`xlam_v32_check.json`](xlam_v32_check.json).
It holds ids, counts and hashes only. No row text and no benchmark text are in this PR.

## Result

| | |
|---|---|
| File checked | TSAI's staged xLAM file, rebuilt here byte for byte (see below) |
| Rows | 59,816 |
| Bytes | 320,275,493 |
| sha256 | `d369286b9f5d8fd0c6f8a888cc0235fe1a5ad5e486e9c2ce0a34d0abd9c77b5e` (same as TSAI's) |
| Fingerprint set | v3.2, `set_sha256` `6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c`, full set (39 benchmarks) |
| **F2 flagged** | **0** |
| **Canary hits** | **0** (4 canaries checked) |
| Exit code | 0 |

The staged file passes: 0 flagged documents and 0 canary hits on v3.2.

## How the file was built

TSAI's facts (G9, 4 Dec 13:23): 59,816 rows (184 dropped from 60,000), 320,275,493 bytes, sha256 `d369286b…`,
source `Salesforce/xlam-function-calling-60k`.

1. Downloaded `xlam_function_calling_60k.json` at revision `26d14ebf…` (96,116,570 bytes). Its sha256
   `4ef5c6f0…` equals the pin in Team 1's `xlam_profile.py`.
2. Ran Team 10's converter, which drops the 184 rows on Team 1's v3 list
   (`teams/01-data-a/post_training/evidence/xlam_v3_check.json`, sha256 `f67b5b6c…`, the file `convert.py` pins):

   ```
   G10_LOCAL_ROOT=<root> python -s teams/10-post-training/sft/convert.py --set sft-salesforce-xlam-60k \
       --hf-file 60000 --revisions-json <rev.json> --tokenizer teams/03-tokenizer/release/tokenizer.json \
       --out <out>/xlam_p1536.jsonl
   ```

   `<rev.json>` pins the Hub revision `26d14ebfe18b1f7b524bd39b404b50af5dc97866`. The tokenizer is the frozen p1536
   (`e6b93a93…`). The manifest says 60,000 rows in, 184 skipped ("row on Team 1's v3 drop list (#1204)"),
   59,816 written.
3. The output has the same bytes and sha256 as TSAI's staged file. So, as TSAI asked, the check ran on this copy.
   A second run gave the same sha256. (Without `--tokenizer` the converter writes 111,207,656 bytes, sha256
   `3f1f3cfc…`, which is a different file.)

TSAI's post names Team 1's converter. Team 1's tool (`tools/xlam_profile.py`) writes only a check projection
(`doc_id`, `text`), not the training file. The file that matches TSAI's sha256 comes from Team 10's `convert.py`,
which applies Team 1's drop list. Team 1's projection is used below, as the positive control.

## The check

```
python -s teams/09-evaluation/decontam/check_jsonl.py <out>/xlam_p1536.jsonl --work <work> \
    --fingerprints teams/09-evaluation/fingerprints/v32 \
    --expect-set-sha256 6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c
```

Output:

```
xlam_p1536.jsonl: docs 59816 flagged 0 canary hits 0 (6 part(s), 80.3 s)
| 1 | `xlam_p1536.jsonl` | `d369286b9f5d8fd0c6f8a888cc0235fe1a5ad5e486e9c2ce0a34d0abd9c77b5e` | 320,275,493 | 59,816 | 0 | 0 |
Fingerprint set: v32, set_sha256 `6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c`, scope `full set`
Canaries checked per file: 4
Total: 1 file(s), 59,816 docs, 320,275,493 bytes, 0 flagged, 0 canary hits
```

`verify_fpset.py --version v32` passed on the same folder before the run.

## Positive control

The same v3.2 set on Team 1's projection of all 60,000 source rows (from `xlam_profile.py`, before the drop)
flags **184 rows, and they are exactly the 184 ids on Team 1's drop list**: no extra id, none missing.
By benchmark: BFCL v3 164, SWE-bench Live 13, HLE 4, MATH 1, MILU 1, TruthfulQA 1. So the checker finds these rows when
they are present. The four sets added in v3.1 and v3.2 (IndicQA and three IndicGenBench tasks) add no hits.

`xlam_profile.py` itself, rerun on the same source file, gave the same profile as the committed
`evidence/xlam_profile_v1.json` in every field (182 v2 hits, 0 canaries) except the sha256 of its parquet file
(`9b235577…` here, `5fe50e94…` committed; this run wrote it with pyarrow 26.0.1).

## Setup

Laptop CPU (Windows 11), Python 3.12.10, pyarrow 26.0.1, tokenizers 0.23.3, lab main at `dc96abc5`.
Converter 30 s, check 80 s, positive control 112 s. Tool sha256 values are in the JSON record.
