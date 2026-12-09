# Run report: Training Data: General Text and Code (first draft)

**Date:** 9 Dec 2026
**Owner of this section:** Data A, with Evaluation
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## Training Data: General Text and Code

### Source inventory and selection

Data A's source inventory recorded existing packs and additional candidates, with their access terms, stated licences and estimated supply.
A pack is the set of files that Data A takes from one source dataset.
The inventory grouped sources by domain and marked where candidate material might overlap with existing packs.
These estimates informed source selection. Corpus composition uses the sources and splits confirmed by the run records.

### Source onboarding and admission

For selected candidates, Data A recorded source revisions where available and mapped source fields to the text and metadata used by the converter.
Bounded pilots tested conversion and proposed cleaning rules on samples.
The pilot evidence describes candidate readiness. Source selection, acquisition, cleaner adoption, production execution and training admission each require a recorded decision.

The streamed queue uses source file lists, a source registry and caps by data category.
The sealed admission record ties admitted parts to that queue.
The committed records identify which of those parts produced corpus outputs.
The list of sources, revisions and subsets admitted for the main run is [text: waiting for TSAI].

### Cleaning and quality validation

The clean stage cleans each streamed part with cleaner v1.5, the cleaner that the run of record pins.
Cleaner v1.5 switched off rules that TSAI's audit found changing valid text ([#1590](https://github.com/theschoolofai/era-v5-lab/pull/1590), [#1652](https://github.com/theschoolofai/era-v5-lab/pull/1652)).
The clean stage refuses a cleaner whose hash differs from the pin, and a part from a source the cleaner does not support.
The streamed stages apply no quality score filter.

Unicode normalisation happens in the cleaner and in the tokenizer.
Of the sources in this section, only the English web sources go through the cleaner's NFC rule.
The tokenizer's normaliser, which also applies NFC, runs at encoding, as Tokenisation and sharding describes.

Their publishers selected the English web sources with quality classifiers, and some also with heuristic rules ([FineWeb-Edu](https://arxiv.org/abs/2406.17557), [DataComp-LM](https://arxiv.org/abs/2406.11794), [Nemotron-CC](https://arxiv.org/abs/2412.02595)).
Their publishers selected the math web sources with math classifiers, and extracted them again with the formulas kept ([FineMath](https://arxiv.org/abs/2502.02737), [MegaMath](https://arxiv.org/abs/2504.02807)).
Within the cleaner, drop rules remove whole documents.
Across the sources, they remove truncated or joined documents and keyword or link lists.
On code sources, they also remove minified or generated files and files with embedded data blobs.
On math and science sources, they remove pages made for search traffic, and documents whose content was lost in extraction.
Other drop rules target badly machine-translated English web text, blank science forms and synthetic rewrites that got facts wrong.
Sources added after the reading of samples ended get only the shared e-mail and key rules.

Each part records the hashes of the cleaner and of its configuration.
It counts the documents kept, fixed and dropped, the errors, and the actions of each rule.
For each rule, it also records the IDs of a small sample of documents that the rule fixed or dropped.
A hash of the rule ID and document ID selects the sample, so a rerun selects the same documents.

| Measure | Value |
|---|---|
| Executed cleaner and configuration hashes | [text: waiting for TSAI] |
| Documents kept, fixed and dropped, by source | [number: waiting for TSAI] |
| Documents with a cleaning error | [number: waiting for TSAI] |

Before a rule enters the cleaner, a harm test runs it on the gold set of each source it covers.
The cleaner should leave gold documents unchanged.
A rule fails when it changes or drops more gold documents than a small limit.
Data A also tested an earlier build of cleaner v1.5 as a whole on every gold set.
Packs that passed, failed or had no gold set: [number: waiting for TSAI].
The [v1.5 preflight](../../01-data-a/jobs/logs/2026-12-07-v15-preflight/README.md) found that the shared e-mail rule changed gold documents from the Nemotron-CC web source.
On the FineMath source and the FinePDFs science source, the cleaner changes or drops more gold documents than the limit.
The test record attributes these failures to disputed gold labels ([#1609](https://github.com/theschoolofai/era-v5-lab/pull/1609)).
TSAI has not waived these failures.
The FineMath and FinePDFs science sources remain outside the stage mix pending a second-reader check and TSAI's decision.
Some sources have no gold set, so the harm test could not check their rules.
Team readers also compared raw and cleaned text for random samples of changed or dropped documents.

These checks have limits.
A gold harm test sees damage only on the documents in its gold set.
A rule that touches no gold document passes without evidence either way.
A random audit sample can also miss a rule that acts on few documents.
The per-rule samples that each part records allow a check of each rule's own fixes and drops.
Privacy masking covers only the patterns that the cleaner's rules match.
For keys only, the shard writer adds a backstop, as Documents the writer leaves out describes.

### Deduplication

The streamed configuration skips corpus-wide deduplication. Some converters still drop repeated text within a part.

The cleaning step is set to run with MinHash switched off. The decision of 7 Dec 2026 records this ([#1582](https://github.com/theschoolofai/era-v5-lab/pull/1582)).
The cleaner writes no MinHash signature files, and the batch overlap job is skipped.
The decision record gives its reasons: it judges the corpus sources clean, and signatures cost the clean stage time and memory.
On a test slice, the clean stage took [number: waiting for TSAI] times as long with signatures.
On one full part, the memory peak was [number: waiting for TSAI] with signatures and [number: waiting for TSAI] without.
The record also names the cost of switching them off. Without signatures there is no global drop list.
The shard writer reads the cleaned parts directly. There is no remove list, and the loader gets no drop list.
Provenance records overlap, deduplication and apply as `minhash_disabled`, with an empty drop-list hash.
The dedup rules that write a drop list also drop the train documents of any pack whose licence is marked unusable.
Without a drop list, that rule does not run, so licence eligibility rests on which packs the queue admits.

The streamed run also applies no cross-language matching.
TSAI decided on 4 Dec 2026 that the global drop list covers exact and near copies only ([#1415](https://github.com/theschoolofai/era-v5-lab/pull/1415)).
The Hindi and English removal belongs to the November batch corpus, an earlier corpus that the lab built in one batch job in November. It does not apply to the streamed run.

Exact copies, near copies and translations can therefore remain in the corpus.
They can also sit on both sides of the split between training and validation.
A validation document with a copy in training can make the validation loss look better than on unseen text. The size of this effect is unmeasured.
The per-source caps allow a source to be read more than once in training ([#1406](https://github.com/theschoolofai/era-v5-lab/pull/1406)).
Those repeat reads come from the caps. They are not copies that a matching step found.

Data A built and tested the following methods. The streamed run applies none of them.
In the table, a lane is a data category, such as web text or code.

| Method | What Data A built | Tested on | Streamed run |
|---|---|---|---|
| Exact copies | A hash of normalised text, compared across packs and splits | An early sample of the packs, called sample v0 | Not applied |
| Near copies | Shingle similarity with rules for prose, code and mathematics | Sample v0 | Not applied |
| MinHash and LSH | Candidate pairs from sketches, decided by the exact rules | Sample v0 | Off by #1582 |
| Global drop list | One drop list from signature files, with no shard rewritten | Parts of sample v0 and a rehearsal store | No signatures, so no list |
| Sharded global job | Near copies within a lane and exact copies across lanes | The full sample and rehearsal stores | Not run |
| Cross-language matching | Sentence encoder candidates, confirmed by sentence alignment | Known translation pairs and the batch corpus | Not applied |

On sample v0, the exact and near methods removed [number: waiting for TSAI] documents.
On the train parts of an earlier cleaning of sample v0, the MinHash version gave the same remove list as the exact version.
The sharded job gave the same drop list as the single-machine job on the full sample.
These are tests of the methods on a sample. They are not results on the corpus.
The sizes of a sharded run at full corpus scale are estimates and not measurements at scale.

If a later run switches MinHash on, each part manifest names the drop list through a stamped copy under its own key.
The committed manifest and its done marker stay unchanged, so a resumed run still reuses the part ([#1588](https://github.com/theschoolofai/era-v5-lab/pull/1588)).

Which stages ran, and whether any signature file or drop list exists, is in the executed manifests and the finish receipt.
They are [text: waiting for TSAI].

### Tokenisation and sharding

The shard writer turns one cleaned part into token shards that the training loader reads.
The streamed configuration sends the cleaner's output directly to the shard writer.
The writer sizes Parquet reads using the densest row group and limits the text bytes per batch.
Peak memory with concurrent production workers remains unmeasured. See [#1711](https://github.com/theschoolofai/era-v5-lab/pull/1711).
Before it writes, the writer checks the chain from the part back to its raw file. The streaming part describes that chain.

#### Tokenizer settings

The writer takes the vocabulary size, the end-of-document (EOS) id and the tokenizer's sha256 as required arguments.
No tokenizer value is fixed in the code, so a change of tokenizer needs a new run configuration and no code change.
The writer refuses a tokenizer file with a different hash or vocabulary size.
It also refuses a file whose token at the EOS id is not named `<|endoftext|>`.
Only test runs may skip these checks, and their shards carry the dataset version `test`.
The writer has a file mode, which takes one tokenizer file. Tests and the pipeline's batch job use it.
It also has a dictionary mode, which the streamed shard stage is configured to use. There the ids come from the dictionary and its encoder program, and the writer appends the EOS id.
The writer then decodes each document with a pinned byte table and checks that the text comes back. The encoder runs its own round-trip check as well.
The Tokenizer section describes the tokenizer and the dictionary.
The values used for the main run are **[text: waiting for TSAI]**.
The dictionary, encoder and byte-table hashes of the executed run are **[text: waiting for TSAI]**.

#### Encoding and document boundaries

Each document ends with one EOS id. The writer adds no beginning-of-document token and no language tag.
The normaliser is part of the tokenizer files, so the writer applies none of its own.
The writer never splits a document across shards. It does not pack documents into fixed-length samples either.
The sequence length is a training setting, so the same shards serve any length. The index file marks where each document starts, for document masking.
Each shard holds one pack and one split, so the loader can set mixture weights by choosing shards.

#### Token storage and indexing

Each shard has these files:

| File | Content |
|---|---|
| `.bin` | A fixed-size header, then the token ids as unsigned 32-bit integers, read by the Performance team's loader |
| `.idx.npy` | The start offset of each document, then the total token count |
| `.docs.parquet` | One row per document: id, source part and row, token count, character count and byte counts. It holds no text |
| `.dump.md` | A readable summary of the shard: file hashes, header, counts and the documents left out. It holds no text |
| `.json` | The manifest: hashes, counts, pack, language, script, domain, capability lane, licence, tokenizer hash and writer commit |
| `.quality_report.json` | Counts and document ids left out, and the upstream drops. It holds no text |

The header holds the sha256 of the tokenizer, or of the dictionary in dictionary mode, so a shard shows which one made it.
The writer puts the hash into unused header slots after the Performance team's own shard function has written the header.
The header version does not change, because the Performance team's loader reads only the first slots and the size.
Every part record in the run summary also holds the hash. In dictionary mode the manifest records the dictionary and encoder hashes as well.
The manifest also records the hash of the raw input part and the hash of the cleaning record. That record names the cleaner's sha256.
The manifest never changes after the writer writes it.
The metadata keeps the byte length of the cleaned text before normalisation. The Evaluation team uses it as the bits-per-byte denominator.
The writer fills a shard up to a token budget of **[number: waiting for TSAI]**. It then opens the next shard with the document that did not fit.
Shard ids run on across the parts of a pack. The writer writes each manifest last, so a stopped run restarts from the parts that finished.

#### Documents the writer leaves out

The writer counts documents it leaves out. The quality report lists document IDs for writer exclusions.
The writer records validation documents outside the configured slice as a count.
A part with no document to write gets no shard, so there is no empty shard.

| Reason | Meaning |
|---|---|
| Key | A credential pattern matches. This backstop covers keys only. The cleaner owns the policy on other personal data |
| Empty | The text encodes to no tokens |
| Special | A special id appears inside the text, for example from a literal special-token string |
| Round trip | Decoding the ids does not give the normalised text |
| Oversize | The document alone exceeds the shard token budget, or its text exceeds a byte limit that bounds encoder memory |
| Not in slice | A held-out document outside the validation slice. This applies only when a run sets a slice fraction below one |

On the executed run, the count of documents left out, by reason, is **[number: waiting for TSAI]**.

#### Shard-level validation

The writer, the verifier and two further checks each validate the shards.

The writer checks each shard after it writes it. It reopens the `.bin` with the loader's reader and checks the sizes against the manifest.
It checks that the index agrees with the manifest and that the header holds the tokenizer hash.
It also checks that every id is below the vocabulary size. The only special id in a shard is the EOS at the end of each document.

Data A's verifier checks the shards again from the files on disk, not from the run summary alone.
It recomputes the file hashes and checks the index, the metadata and the pack fields against the pack table.
It names a header hash that differs from the manifest's, and a non-zero slot after the hash.
It also names a part record whose hash differs from its shards' hash.

In the streamed run, each worker verifies its shards before it uploads them. It also re-encodes the first and last document of each shard.
The full comparison of every shard with its cleaned part is skipped. It runs on one part per pack, the first part by id.

### Streaming and committed artefacts

The run reads each source part, writes its shards and uploads them. A queue lists the parts.
For each part, the stages are these: convert the source file, clean it, write and verify the shards, keep a sample, and upload.
The converter writes the part with a claim that records its row count, byte count and hash.
The clean stage takes that claim as its input in place of a manifest, because the pinned cleaning configuration names only a sample manifest ([#1385](https://github.com/theschoolofai/era-v5-lab/pull/1385)).
It checks the part's bytes and hash before it writes anything, the row count as it reads, and the hash again at the end.
The configuration file is the same for every part, so the configuration hash is the same in every part manifest.
The job records the claim, and a resumed part must have the same claim.
Data B's converter for Hugging Face Hub files reads and writes Parquet in batches of rows. In a memory check, its peak did not grow with the file size ([#1490](https://github.com/theschoolofai/era-v5-lab/pull/1490)).
Before this change, reading one large file at once peaked at [number: waiting for TSAI] of memory.
A large file can also be split by row groups into several parts, and each part is named by its range.

Each streamed part gets a block of shard numbers, so parts of one pack never write the same shard id ([#1422](https://github.com/theschoolofai/era-v5-lab/pull/1422)).
The upload comes last. The worker writes the done marker after verifying the stored checksum of each uploaded object.

A committed part is what its done marker lists. The marker names each object by key, size and hash, and it records the pins and the counts of the part.
The objects of a part are its shard files, shard manifests, quality reports, shard summary, processing record and part manifest.
A part also includes a dump of each shard. For one part per pack, the kept cleaned part is uploaded too.
A file that no marker lists is not read. The loader and the token ledger take their object keys from the markers, as the [stream guide](https://github.com/theschoolofai/era-v5-lab/blob/main/teams/02-data-b/pipeline/stream_v1.md) describes.
With MinHash off, no signature file is written, so none is committed.

The stream and the checks after it cover the following. Each check is merged and tested.

| Check | Where it runs | What it covers |
|---|---|---|
| Part claim | Clean stage | The converted part matches its recorded rows, bytes and hash |
| Shard verification | Worker, before upload | Shard files, headers, indexes and hashes, and the first and last document of each shard |
| Upload checksum | Worker, after upload | The stored checksums match the checksums recorded for the upload |
| Pins | Worker and store check | The cleaner, configuration, tokenizer, dictionary and encoder hashes are the approved ones |
| Store check | After the stream | Done markers cover the queue. Committed file hashes match and counts balance |
| Sample check | After the stream | For each pack's first part id in sorted order, the shards match the kept cleaned part |
| Object storage read-back | After the stream | The finisher reads back the done markers and the committed objects they list. It compares each object's size and hash with its marker. With MinHash off, the check is read-only. |
| Finish receipt | After the stream | One record of the steps, with `status` and `completion`. It records verification in object storage only after the read-back passes. |

The finish script runs the store check, the sample check and the read-back in order, and it stops at the first failure.
With MinHash off, it skips the global dedup, the reconcile, the stamp and the stamped check. The receipt records each as skipped, with the reason.
Handover to Performance requires a complete receipt that confirms verification in object storage.
The loader runs with no drop-list setting, so it leaves out no document of the committed store.
The full check of every shard against its cleaned part is skipped, by the decision of 7 Dec 2026 ([#1546](https://github.com/theschoolofai/era-v5-lab/pull/1546)).
Each worker already verifies its shards before the upload. The sample check covers one part per pack.
The sample plan names each pack's first part id in sorted order, and the worker launcher refuses a plan made for another queue ([#1606](https://github.com/theschoolofai/era-v5-lab/pull/1606)).
A retried part can leave an earlier attempt in the store. The checks read only the attempt that the done marker commits ([#1604](https://github.com/theschoolofai/era-v5-lab/pull/1604)).

The rehearsals ran on small stores with earlier configurations. The stream rehearsal of 4 Dec 2026 ([#1405](https://github.com/theschoolofai/era-v5-lab/pull/1405)) ran with the earlier cleaner and with MinHash on.
That is a different configuration from the run of record, which has MinHash off ([#1582](https://github.com/theschoolofai/era-v5-lab/pull/1582)).
They show that the steps work. They do not show the outcome of the executed run.
The executed queue, the committed manifests, the store-check report, the sample-check result and the finish receipt are [text: waiting for TSAI].

In the stream rehearsal, sample v0 parts from different packs went through Data A's stages into one local store.
The clean stage took a claim, and the shard stage ran without F2.
Then the global dedup job, the drop-list reconcile and the strict shard check ran on that store, and each passed.
A control added a byte copy of one part. The dedup job dropped every document of the copy, as expected.
The reconcile then refused, because parts of one pack used the same shard ids.
The block of shard numbers per part, described above, closes that gap.

### Evaluation contamination checks

TSAI decided to skip benchmark fingerprint filtering (F2) in the streamed configuration. See [#1392](https://github.com/theschoolofai/era-v5-lab/pull/1392) and [#1721](https://github.com/theschoolofai/era-v5-lab/pull/1721).
The configured shard stage records the check as skipped, so benchmark overlap is unmeasured by F2.
Independent benchmark checks and their coverage are [text: waiting for TSAI].

Data A built a per-part version of F2 for the stream ([#1313](https://github.com/theschoolofai/era-v5-lab/pull/1313), [#1323](https://github.com/theschoolofai/era-v5-lab/pull/1323), [#1332](https://github.com/theschoolofai/era-v5-lab/pull/1332)).
It checks one part against fingerprint set v3.2, the set that Evaluation pinned for production ([#1307](https://github.com/theschoolofai/era-v5-lab/pull/1307)).
An earlier result for a part is reused only when the input, the set and the code have the same hashes.
The output must also still have its recorded hash. Otherwise the part is checked again.
On the uncleaned parts of sample v0 and on the diagnosis packs, the filtered data matched the reference F2 output byte for byte.
The reports differed only in run time and the code hash.
The diagnosis packs are the samples of each source that readers labelled for defects, before the cleaning rules were written.
On the gold sets, set v3.2 passed the harm test.
The streamed run does not run it, by the decision above.

The configuration forms no duplicate groups and produces no F2 drop report.
Survivor loss, where F2 removes the copy chosen by deduplication, is inapplicable.

Data A's B4 check compares training and validation shards for shared document IDs, exact token sequences and exact normalised text.
A sample test found a planted leak. Whether B4 covered the executed shards is [text: waiting for TSAI].

### Corpus composition

The composition table uses committed shard manifests for the executed queue.
It reports the train and validation splits separately. Token totals include end-of-document markers. Content-token totals have a separate field.

| Measure | Train | Validation |
|---|---|---|
| Admitted sources, revisions and selected subsets | [text: waiting for TSAI] | [text: waiting for TSAI] |
| Documents written | [number: waiting for TSAI] | [number: waiting for TSAI] |
| Shards committed | [number: waiting for TSAI] | [number: waiting for TSAI] |
| Stored shard bytes | [number: waiting for TSAI] | [number: waiting for TSAI] |
| Tokens including end-of-document markers | [number: waiting for TSAI] | [number: waiting for TSAI] |
| Content tokens, where available | [number: waiting for TSAI] | [number: waiting for TSAI] |
| Token totals and shares by source, data category and language label | [number: waiting for TSAI] | [number: waiting for TSAI] |

### Limitations

Source labels describe the collection. An individual document can differ from its source label.
The onboarding trials cover bounded samples. Coverage and findings for the executed run are [text: waiting for TSAI].

The streamed configuration skips corpus-wide deduplication ([#1582](https://github.com/theschoolofai/era-v5-lab/pull/1582)).
Exact copies, near-duplicates and translations can remain, including across the train and validation splits. See [Deduplication](#deduplication).

Benchmark fingerprint filtering (F2) is skipped by decision, so F2 does not measure benchmark text in the training data.
Evaluation contamination checks gives the decision and the other checks.

Privacy masking covers only the patterns that the cleaner's rules match, so other personal data can remain.
Cleaning and quality validation and the [data card](../../01-data-a/data_card_v1.md) give the details.

The FineMath and FinePDFs science sources remain outside the stage mix pending a second-reader check and TSAI's decision.
The harm findings for the executed cleaner are [text: waiting for TSAI].

The full comparison of every shard with its cleaned part is skipped ([#1546](https://github.com/theschoolofai/era-v5-lab/pull/1546)).
The sample check covers one part per pack, as Shard-level validation and Streaming and committed artefacts describe.

---

## Review record (remove before publishing)

| Part | Owner team | Source | Lead OK |
|---|---|---|---|
| Inventory and onboarding | Data A | [Source inventory](../../01-data-a/supply/README.md) and [candidate evidence](../../01-data-a/onboarding/results/README.md) | Data A: pending |
| Admission and composition | Data A | [Streamed data card](../../01-data-a/data_card_v1.md) and [stream admission](../../02-data-b/pipeline/stream_v1.md) | Data A: pending |
| Cleaning, deduplication, shards and streaming | Data A | [Streamed data card](../../01-data-a/data_card_v1.md) and [runbook](../../01-data-a/pipeline/RUNBOOK_streamed_run.md) | Data A: pending |
| Tokenisation and sharding | Data A | [Shard format](../../01-data-a/shards/shard_format_v1.md), [shard writer](../../01-data-a/shards/shard_writer.py), [shard verifier](../../01-data-a/shards/verify_shards.py) and [leak check design](../../01-data-a/shards/leak_check_design.md) | Data A: pending |
| Contamination checks | Data A, Evaluation | [Streamed data card](../../01-data-a/data_card_v1.md) and [held-out leakage design](../../01-data-a/shards/leak_check_design.md) | Data A and Evaluation: pending |

- [ ] Team leads reviewed the draft text.
- [ ] Release checked the text and evidence.
- [ ] TSAI approved the text and any reported numbers.
