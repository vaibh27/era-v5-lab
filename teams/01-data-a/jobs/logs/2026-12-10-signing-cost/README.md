# Signing cost of the clean stage: measurements, fixes and a proposal (9 to 11 Dec 2026)

Team 1 evidence for #1582 (MinHash off for the v1.4 run of record). It reproduces #1582's cost, finds the cause of its
10 GB memory peak, and measures three fixes. The run of record is unchanged: `"minhash": false`.

Machine for every number below: one 16-CPU machine, 1 clean worker. Other machines give other times; the ratios are
the point.

**What can be reproduced from main.** Sections 1 and 2, and the memory fix (merged as #1802), use only code on main.
The fast code tokeniser and the compiled signer (section 3, marked *fork only*) are prototypes on branches of the Team 1
fork (`t01-signer-speed`, `t01-signer-compiled`; the fork is the source of this PR). They are not on main, so their
numbers, `bench_sign_cost.py --also-fast` / `--kernel` and `code_tokens_eval.py` cannot be reproduced from main.

## 1. What signing cost (reproduces #1582)

`bench_sign_cost.py`: the real clean stage (`clean_job.py --claim`, the run of record's config, cleaner v1.5) on one raw
sample part, MinHash off and on, alternating, median CPU seconds.

| Part | Signing off | Signing on | Slowdown |
| --- | --- | --- | --- |
| en-nemotroncc-synth (118 MB, 147,754 documents) | 73 s | 164 s | 2.2x |
| en-dclm (112 MB, 46,245 documents) | 77 s | 174 s | 2.3x |
| ind-hi-indiccorp (23 MB, 110,836 documents) | 28 s | 57 s | 2.1x |
| code-js-ts (77 MB, 89,960 documents) | 43 s | 344 s | 8.0x |
| code-python (74 MB, 55,143 documents) | 42 s | 518 s | 12.4x |

Where signing time goes (the same script, each piece of `PartSigner.add` timed):

- **Code:** Pygments lexing is about three quarters of it.
- **Prose:** the 128-hash MinHash is about a third; the H1 key normalisation (25 to 34%) and the word 5-gram hashing
  (22 to 28%) take most of the rest.

Code is about 42% of the first 1T's lane shares (#1406), so code sets the real cost.

**Memory** (`mem_sign.py`: each measurement in its own fresh process, peak RSS): with signing off the clean stage stays
flat at 0.2 to 0.3 GB per part, as #1582 found. With signing on it grew by 4.5 to 7.4 KB per document, against the
1 KB the design assumed. At about 5 KB per document, #1582's 10 GB is about 2 million documents in one part.

## 2. Why it was missed

Signing was built into the clean stage (R2, #1298), so the dedup channel's per-part cost landed on every streaming
worker. R2's outputs were correct; what was missing was a measurement where it runs.

1. R2b's memory, disk and time were sized and checked; signing was never compared with the clean stage it joined.
2. Batch reasoning carried into the stream: in a batch job signing divides by the workers; in the stream every worker
   pays it.
3. Memory per document was not tested at production part size: sample parts held about 16,000 to 150,000 documents,
   and the signer kept a NumPy array and Python objects per document, then copied the signatures at write time.
4. Correctness was gated (byte-identical drop lists, recall); a time or memory budget per worker was not.
5. Pygments was known to be the slowest step, but code's 42% share was never set beside it.

## 3. Fixes (Team 1 fork)

### Memory: signatures spooled to disk (merged to main as #1802)

The signer writes word and code signatures to disk in blocks of 8,192 documents and keeps other per-document values in
typed arrays. Every file is byte-identical to main's (a test against the earlier write path; prose, code, short and
empty parts, one block and many), so signatures and drop lists cannot change.

| Part | Signing off | Signing on, before | Signing on, after |
| --- | --- | --- | --- |
| en-nemotroncc-synth | 262 MB | 935 MB | 380 MB |
| en-dclm | 255 MB | 498 MB | 394 MB |
| code-js-ts | 236 MB | 844 MB | 384 MB |
| ind-hi-indiccorp | 185 MB | 671 MB | 268 MB |

What remains is mostly fixed per part. On 200,000 made-up documents: 936 MB before, 114 MB after (about 4.6 KB to
0.3 KB per extra document); at 2 million documents in one part, an estimated 0.7 GB against 9.4 GB.

### Code: a fast tokeniser for signing (*fork only*: branch `t01-signer-speed`, prototype, not on main)

`fast_code_tokens.py` follows each Pygments lexer's rules (comments, docstrings, Rust doc comments, how each language
cuts strings) with one compiled regular expression per language. It changes the code 5-grams, so it is a method
change. `code_tokens_eval.py` compared it with Pygments on the cleaned sample's six code packs (candidate pairs from LSH
32 x 4 under either tokeniser, then the code duplicate rule, Jaccard at least 0.85 and at least 20 lines, both ways):

| Pack | Documents | Speed-up | Pairs: Pygments / fast / both |
| --- | --- | --- | --- |
| code-rust | 58,200 | 4.4x | 530 / 530 / 530 |
| code-python | 72,604 | 6.3x | 24 / 23 / 23 |
| code-go | 76,955 | 3.9x | 6 / 6 / 6 |
| code-cpp | 54,587 | 6.7x | 5 / 4 / 4 |
| code-java | 84,678 | 4.3x | 3 / 3 / 2 |
| code-js-ts | 116,061 | 4.9x | 0 / 0 / 0 |
| All | 462,885 | 5.1x | 568 / 566 / 565 |

565 of Pygments' 568 pairs (99.5%), 1 extra; three of the four disagreements sit at the threshold (Pygments 0.854 to
0.861, fast 0.831 to 0.842). A threshold of 0.84 would add 85 extra pairs, so the rule stays at 0.85. 36 documents count
lines differently for the 20-line rule.

With `"minhash": {"code_tokens": "fast"}` (the default is unchanged and the value is recorded, so `global_dedup.py`
refuses parts signed both ways), the clean stage with signing on:

| Part | Signing off | Signing on, Pygments | Signing on, fast tokeniser |
| --- | --- | --- | --- |
| code-js-ts | 42.8 s | 344 s (8.0x) | 166.5 s (3.9x) |
| code-python | 41.9 s | 518 s (12.4x) | 191 s (4.6x) |

Signing's extra time on code falls by 59 to 69%.

### Hashing in Rust: a compiled signer (*fork only*: branch `t01-signer-compiled`, prototype, not on main)

`dedup/sigkernel` is a small Rust program (standard library only) that does the word and code 5-gram hashing and the
128-hash MinHash; the signer sends it documents in batches of 512 when `DEDUP_SIGKERNEL` names the built binary. Its
output is byte-identical to the Python path (tests on 3,000 documents and on every signer file, with each tokeniser),
so it is not a method change. The H1 key, the number digest and code tokenising stay in Python.

Clean stage with signing on, same raw parts, 11 Dec, `bench_sign_cost.py --kernel` (and `--also-fast` for code),
2 runs each. For code the table gives the lower run per mode: two Pygments-mode runs were slowed 2 to 3 times, in CPU
as well as wall time, while the machine was idle. Prose is the median; its two runs agree within 5%.

| Part | Signing off | Python signer | Python, fast tokeniser | Compiled | Compiled, fast tokeniser |
| --- | --- | --- | --- | --- | --- |
| en-dclm | 106.1 s | 238.8 s (2.3x) | | **168.8 s (1.6x)** | |
| code-js-ts | 42.8 s | 324.3 s (7.6x) | 166.7 s (3.9x) | 285.4 s (6.7x) | **128.8 s (3.0x)** |
| code-python | 39.6 s | 430.2 s (10.9x) | 161.8 s (4.1x) | 379.6 s (9.6x) | **129.1 s (3.3x)** |

- **Prose:** signing's extra time halves (133 to 63 s); the hashing was 60% of prose signing. What remains is the H1
  key (27%) and the number digest (12%), both Python.
- **Code:** from Pygments to the fast tokeniser with the compiled signer, signing's extra time falls from 282 to 86 s
  (code-js-ts) and from 391 to 90 s (code-python). The compiled signer alone saves 33 to 51 s a part: with Pygments the
  hashing was 12 to 17% of signing and Pygments 72 to 81%.
- The machine ran slower overall on the morning of the prose run (signing off 106 s against 77 s on 9 Dec), so compare
  ratios across days, not seconds.

## 4. Proposal: dedup as its own channel

Run signing beside the stream, not inside its clean stage: the stream runs at full speed, and signing costs machines,
not calendar time. The drop list reaches Team 6's loader as today (#1322); no shard is rewritten.

| Source of text for the side channel | Extra storage | Change to the stream | Proof needed first |
| --- | --- | --- | --- |
| Decode the committed shards through the byte table | None | None | Signatures from decoded text equal those from cleaned text on the sample |
| Keep the cleaned parts and sign them later (`part_signature.py --inputs`) | About the cleaned text | Upload cleaned parts | None beyond today's tests |
| H1 only in the stream, near copies on the side | Small | A key hash per document | Measured today: about 1.3x on prose, 1.6x on code |

With the fast tokeniser and the compiled signer a code part still takes about 3 times the CPU of cleaning it, and
prose about 1.6 times, so keeping pace with the stream needs roughly that many times the cores the stream spends
cleaning, or the drop list comes later. No per-document speed-up brings the clean stage back to 1 times; that is the
case for a separate channel. Moving the fast tokeniser into Rust would take code to about 1.8 to 1.9 times (an
estimate); the H1 key and number digest in Python set a floor near 1.6 to 1.7 times.

## 5. Decisions asked

1. Does dedup return for a later run or corpus? (v1.4 keeps MinHash off.)
2. When does training need the drop list? The loader's `config_sha256` includes the drop list's SHA256, so a run started
   without one cannot take one mid-run: training waits, or the list applies from a later stage or mixture change.
3. Where does a side channel read text: decoded shards, kept cleaned parts, or H1 in the stream?
4. Is the fast code tokeniser acceptable (565 of 568 pairs, 1 extra, 59 to 69% less signing time on code)?

Not done: 14 tests in the dedup and provenance suites fail on main (streamed-run and caps-table helpers changed by later
PRs; the same with and without these fixes) and need repair before dedup can return; the compiled signer is measured
on one prose part and two code parts only.

## Files

| File | What it does |
| --- | --- |
| `bench_sign_cost.py` | Clean stage off / on (and `--also-fast`; `--kernel` needs a sigkernel built from the `t01-signer-compiled` branch), median CPU (with 2 repeats, the mean: read the per-run lines), per-piece signing breakdown; its memory columns are not valid (a child inherits the parent's peak on Linux), use `mem_sign.py` |
| `mem_sign.py` | Peak memory of the clean stage off and on, and of the signer alone against a read-only baseline, each in a fresh process |
| `code_tokens_eval.py` | Pygments against `fast_code_tokens.py` on a cleaned sample's code packs (needs the `t01-signer-speed` branch) |

Run each from the repository root on Linux or WSL; outputs go under `out/` (counts and timings only, no document text):

    python teams/01-data-a/jobs/logs/2026-12-10-signing-cost/bench_sign_cost.py <raw part.parquet> ... --repeats 3
    python teams/01-data-a/jobs/logs/2026-12-10-signing-cost/mem_sign.py <raw part.parquet> ...
    python teams/01-data-a/jobs/logs/2026-12-10-signing-cost/code_tokens_eval.py --docs <cleaned sample>/train
