# R2: why the scale plan's size per document went from 5.4 KB to 5.9 KB (TSAI on #1398)

TSAI's ask on #1398: explain the change from 5.4 KB to 5.9 KB per document (the has-url byte adds only one byte per
document) and post the measurement.

## Answer

The has-url file is not the reason; the change corrects a unit.

| Figure | Source | Arithmetic |
|---|---|---|
| 5.4 KB | the full-sample total as reported in the #1298 review, "7.8 GB" (in the plan from #1339) | 7.8e9 B / 1,432,487 documents = 5,445 B |
| 5.87 KB | the #1339 review's exact count of the same sample's format-2 signature files (in the plan from #1398) | 8,407,946,979 B / 1,432,487 = 5,869 B |

8,407,946,979 B is 7.83 GiB and 8.41 GB: the reported "7.8 GB" was GiB. Both figures are format 2, without has-url files.

## Measurement: what format 3 adds

Format 3 (#1390) adds `<stem>.url.npy` per part: a 128-byte .npy header and one uint8 per document. Signed with the
current signer on a small local cleaned run of all 38 packs (86 parts, 14,106 documents) and measured with the new
`dedup/signature_size.py`, which reads only the part records and file sizes (`signature_size.txt`):

- has-url files: 25,114 B = 14,106 documents + 128 x 86 parts, exactly;
- that is 1.78 B per document here (0.03% of the files), because these parts are small (164 documents each); at
  production part sizes (16.9k to 100k documents) it is 1.0 B per document;
- all files together: 5,880 B per document, close to the full sample's 5,869 B. The word 5-gram hashes are 53% and the
  code-token hashes 22%, as in the plan.

So the plan's range stays 5.9 to 7.2 KB per document, format 3 included.

## Commands

    python3 -B teams/01-data-a/dedup/part_signature.py --inputs <cleaned root> --out <signature root> --workers 4
    python3 -B teams/01-data-a/dedup/signature_size.py <signature root>
    python3 -B -m pytest teams/01-data-a/dedup/tests -q

Test: `test_signature_size_counts_each_file_and_the_has_url_file_is_one_byte_per_document` (the script's total equals
the bytes on disk, and every has-url file is documents + 128 bytes). Run on a Linux VM, CPU, Python 3.10.12:
`432 passed, 7 skipped` for `dedup/tests` (`pipeline/tests/test_clean_job_minhash.py` needs Python 3.11, for
`hashlib.file_digest`, and is not touched here).
