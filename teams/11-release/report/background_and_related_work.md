# Run report: Background and Related Work (first draft)

**Date:** 9 Dec 2026
**Owner of this section:** Release, with Data A, Tokenizer, KE2, Architecture and Post-training
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## Background and Related Work

The ERA V5 lab of The School of AI (TSAI) builds on published work and on the lab before it. This section names that
work and describes each method in general terms. It keeps a clear line between what others published and what this
lab adds. It does not describe the design of the model. TSAI publishes the design with the release.

### The previous lab

The ERA V4 lab of TSAI trained a model and published its run report at https://lightninglm.theschoolofai.in/. This
report follows the shape of that report. [text: Release writes what the V5 lab keeps from the V4 lab, and what it does
differently, after TSAI approves the comparison]

### Training data

#### Source preparation and onboarding

Data A catalogued candidate sources with their access terms, stated licences and estimated supply.
For selected candidates, Data A mapped source fields and tested conversion on bounded samples.
The trials used [Apache Parquet](https://parquet.apache.org/docs/file-format/) for converted parts.

#### Cleaning and normalisation

Their publishers filtered most public sources in this corpus before release.
Data A's cleaner repairs the defects that remain, rather than filtering the sources again.
Each rule targets one defect, and it fixes a line, rewrites a span or drops a document.
Each rule runs only on the sources where readers saw its defect, except the e-mail and key rules, which run on every source.
[C4](https://arxiv.org/abs/1910.10683) (the Colossal Clean Crawled Corpus) used heuristic rules at the line level and the page level.
It removed lines with the word "Javascript", and pages with the placeholder text "lorem ipsum".

The character rules follow published standards and tools.
They remove invisible format characters, such as byte order marks, zero width spaces and direction marks.
The Unicode Character Database defines this category ([Unicode Standard Annex (UAX) #44](https://www.unicode.org/reports/tr44/)).
For Unicode normalisation, the cleaner uses NFC, the composed normal form defined in [UAX #15](https://www.unicode.org/reports/tr15/).
Data A's rules use no other normal form.
On the English web and math sources, the cleaner repairs mojibake, text decoded with the wrong character encoding.
It uses the [ftfy](https://doi.org/10.5281/zenodo.2591652) library on the English web sources, and decodes the broken byte sequences again on both.
On the English web sources, the cleaner decodes HTML entities with [Python's `html.unescape`](https://docs.python.org/3/library/html.html), which follows the [HTML named character references](https://html.spec.whatwg.org/multipage/named-characters.html).

Web pages also carry residue from their templates.
[C4](https://arxiv.org/abs/1910.10683) removed lines with boilerplate policy notices, such as cookie and privacy policy lines.
[RefinedWeb](https://arxiv.org/abs/2306.01116) removes lines such as calls to action, navigation buttons and social counters.
Data A's rules remove known menu and widget lines in the same way.
[The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) removed lines repeated across many documents, and notes that this also removes some good text.
[Gopher](https://arxiv.org/abs/2112.11446) measures repeated lines and paragraphs inside a document, and drops documents with too much repetition.
[FineWeb](https://arxiv.org/abs/2406.17557) also drops documents in which repeated lines make up too large a share of the characters.
Data A's rule keeps the first copy of a repeated line or passage, and removes the later copies instead.
The rules for tag lists and keyword markers are Data A's own.

[Codex](https://arxiv.org/abs/2107.03374) filtered out files that were likely auto-generated, had very long lines, or had few alphanumeric characters.
[StarCoder](https://arxiv.org/abs/2305.06161) also filtered out files with very long lines.
Data A's code rules drop generated files, found by generator markers, build folder paths or very long lines.
The rules for embedded data blobs and licence headers are Data A's own.

Published pipelines treat personal data in different ways.
[StarCoder](https://arxiv.org/abs/2305.06161) found names, e-mail addresses, keys and passwords with a trained model, and replaced them with placeholder tokens.
[Dolma](https://arxiv.org/abs/2402.00159) finds e-mail addresses, IP addresses and phone numbers with regular expressions.
It masks each one in documents with few of them, and removes documents with many.
[SantaCoder](https://arxiv.org/abs/2301.03988) found secret keys with [detect-secrets](https://github.com/Yelp/detect-secrets), which looks for known key formats and random-looking strings.
Data A's cleaner uses regular expressions for both.
On every source, it turns e-mail addresses into `<EMAIL>`, and keys in known provider formats into `<SECRET>`.
On the English web sources, it also masks phone numbers and street addresses, except an organisation's public contact details.
It removes no document for personal data.

The cleaning method also has steps of its own.
[Quality at a Glance](https://arxiv.org/abs/2103.12028) audited web corpora by having people read random samples of each one.
Data A's readers also read samples of each source in the reading rounds, and each rule answers a defect they found.
[Documenting Large Webtext Corpora](https://arxiv.org/abs/2104.08758) found that a word blocklist in C4 removed text from and about some groups more often.
Data A checks each rule for damage to valid text on gold sets, samples of documents that readers labelled by hand.
Each rule in the cleaner comes from a card in Data A's rule sheet, which records the rule's evidence and scope.
Each run records the cleaner's hash.

#### Exact and near-duplicate detection

Training text can hold the same document more than once. A page can be copied to several sites, or a source can be released in several versions.
This part describes the methods that Data A built and tested to find such copies.
Training Data records which of them the streamed run applies.

Data A implemented exact matching on hashed, normalised text.
Documents are exact copies when a standard cryptographic hash of their normalised text is equal.
The normalisation removes control characters and folds case, [Unicode compatibility forms](https://www.unicode.org/reports/tr15/) and white space.
It is used for matching only, and the stored text does not change.

For near copies, Data A compared the sets of overlapping word windows, called shingles, of the documents in a pair.
The Jaccard similarity of a pair is the number of shingles in both documents, divided by the number of shingles in either.
Broder defined the resemblance of a pair of documents in this way, and introduced the MinHash sketch that estimates it.
Data A set a threshold for each family of documents: prose, code and mathematics.
Code is compared on lexer tokens. Mathematics must also match its numbers. A pair that mixes families must pass the rules of both.
Prose below a minimum length is matched exactly only.

Comparing every pair of documents exactly does not scale to the full corpus. TSAI ruled on 23 Nov 2026 that it is not to be run at that scale. Data A therefore also implemented MinHash sketches and locality-sensitive hashing (LSH).
LSH splits each sketch into bands. A pair becomes a candidate when any band of their sketches is equal.
See [On the Resemblance and Containment of Documents](https://www.cs.princeton.edu/courses/archive/spring13/cos598C/broder97resemblance.pdf), [Approximate Nearest Neighbor: Towards Removing the Curse of Dimensionality](https://dspace.mit.edu/entities/publication/5351a372-aa4f-46f1-946a-7eb422f243cf) and [Mining of Massive Datasets](http://www.mmds.org/).
MinHash and LSH only choose candidates. The exact Jaccard similarity and the rules above decide every pair.
On a cleaned sample, the first band setting found every qualifying pair that the exact method found. The count of pairs is [number: waiting for TSAI].
A later setting that cut the number of candidates missed a qualifying pair, and the document of that pair was still removed through its cluster. The drop list was the same.

Qualifying pairs are joined into clusters, and a priority list picks the survivor of each cluster.
The list prefers a held-out copy first.
Then it prefers a copy in a pack, the set of files from one source dataset, with a usable licence.
After that it prefers a copy with a source address and the longer copy.
The pack order breaks any tie that remains.
Data A's code never rewrites the data. It writes a remove list and a log, so each removal can be reversed.

Data A later moved the sketches into the cleaning pass. Each part writes its signature files, and one global job reads only those files and writes one drop list.
No shard is rewritten. The shard step or the loader leaves out the listed documents.
A sharded version of the global job splits the work by signature bucket and by lane, a data category such as web text or code.
So no step holds the whole corpus in memory. The sharded job removes near copies within each lane and exact copies across all lanes. In the form built, its jobs run on one machine.
Data A tested these jobs on parts of a sample, on the full sample and on small rehearsal stores.
The sizes for a full first run are estimates and not measurements at scale.

Other published pipelines also remove repeated text across documents.
CCNet hashes each normalised paragraph. It drops the paragraphs that the shards it compares against already hold ([CCNet: Extracting High Quality Monolingual Datasets from Web Crawl Data](https://arxiv.org/abs/1911.00359), Deduplication section).
The third Llama generation removes lines that repeat more often than a set limit within large buckets of documents.
It also applies global MinHash to remove near-duplicate documents ([the Llama technical report, The Herd of Models](https://arxiv.org/abs/2407.21783), Web Data Curation section).
Data A's global job works at the level of whole documents.

A translation shares no hash and almost no word windows with its source, so these methods cannot find it.
Data A built a separate cross-language method. It finds candidates with the multilingual sentence encoder [LaBSE](https://arxiv.org/abs/2007.01852) and confirms a pair by aligning sentences.
Data A checked the encoder on known translation pairs before it used the method.
The November batch corpus is an earlier corpus that the lab built in one batch job in November.
There, removal was switched on for the Hindi and English pair only, where a train document translates a held-out one.
Other language pairs were reported, not removed.

#### Tokenisation and shard writing

Data A stores the training text as token ids in binary shards. Published projects use similar layouts.
This part describes them and says where the lab's shard format differs.

The Tokenizer part of this section covers the tokenizer methods. The shard writer takes the ids from the tokenizer or, in dictionary mode, from the dictionary encoder.

Open projects store token ids in flat binary files with an index of the sequences.
The [indexed dataset of Megatron-LM](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/datasets/indexed_dataset.py) keeps a data file and an index file.
That index holds the number of tokens per sequence, the byte offsets of the sequences and the document boundaries.
The lab's shards use the same general plan: a flat file of ids and a separate index of document starts.
The index uses the [NumPy `.npy` format](https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html).
The lab keeps one metadata row per document in an [Apache Parquet](https://parquet.apache.org/docs/file-format/) file. These rows hold ids and counts and no text.

Training can join documents into fixed-length sequences in more than one way.
[Ding and others (2024)](https://arxiv.org/abs/2404.10830) study the truncation that this joining causes and propose best-fit packing.
[Zhao and others (2024)](https://arxiv.org/abs/2402.13991) study causal masking across joined documents and propose intra-document masking.
The shard writer chooses neither method. It keeps whole documents and their boundaries, so the loader can apply either one.
The method of the main run is **[text: waiting for TSAI]**.

The lab's shards also carry records that let a reader check how they were made.
Each shard header holds the hash of the tokenizer or dictionary that made its ids. Each shard has a manifest with file hashes.
The manifest also holds the hash of the raw input part and of the cleaning record, which names the cleaner.
The writer lists the id of every document it leaves out. A verifier checks the shards against these records.
Training Data describes these checks.

#### Streaming, provenance and verification

The pipeline that Data A and Data B built processes the training data as a stream of parts. Each worker keeps on its local disk only the part it processes and the next part.
A part is one source file, or a range of row groups of a large [Apache Parquet](https://parquet.apache.org/docs/file-format/) file.
A queue lists the parts. A worker downloads a part, converts it, cleans it, writes its shards and uploads the result to object storage.
Then the worker deletes its local copy. Data B built the stream orchestrator. Data A built the per-part cleaning and shard stages and the checks that follow the stream.

The orchestrator records the state of each part.
A worker claims a part with a claim that expires, and renews the claim while it works.
A part is finished only when its done marker exists, and the worker writes the marker last, after the worker checks the stored checksums.
A part without a marker starts again from its download, and an interrupted download resumes with an HTTP range request.
For a finished part, the worker checks each stored checksum against its upload record before deleting the raw files.

A store guard keeps data from reaching the wrong place.
Each queue line carries a worker class, and the store path must match that class.
The stages file lists the output names that may be uploaded. A part fails if it has any other file, or a file with the same hash as a raw download.

Provenance means that every output can be traced to its input.
For each part, Data A's shard stage writes a part manifest. It holds the hash of the raw part and the hashes of the cleaner and its configuration.
It also holds the rows in and out, the drops by rule and the hashes of the tokenizer files. These hashes are the part's pins.
The done marker repeats the pins and the counts, and it holds a fingerprint of the part, the stage commands and the code that ran.
A run refuses a part whose manifest names a pin other than the approved one.
Every streamed part is cleaned with the configuration pinned for the run of record, so each part manifest holds the same configuration hash.
The manifest also records each stage that did not run. A benchmark check that was not run is recorded as `not run by decision`.
A completed part is published under a key that names its attempt, and the marker is created only if none exists.
So a worker that lost its claim cannot change a completed part. The loader reads only the objects that the marker lists.

After the stream, Data A's checks cover the store as a whole.
A store check reads the queue and the done markers. It checks that the done markers cover the queue and that the committed files match those markers.
It confirms that the pins are the approved ones and that row and token counts balance.
It also confirms that each committed file has its recorded hash.
The finisher reads back each done marker and its listed objects from object storage to verify their hashes.
One cleaned part per pack is kept, and its shards are checked again against it.
One script runs these steps in order and stops at the first failure. It writes one receipt.
Handover requires a complete receipt that confirms verification in object storage.

These checks show that what was uploaded matches what each stage recorded. They do not show that the text is right or that the sources are the intended ones.
Data A tested them on small rehearsal stores, and the object-storage read-back against a local stand-in for object storage.
The stream rehearsal used a different configuration from the run of record. Training Data states which of them ran on the executed run.

The public data sources and their licences are in Training Data and in Licence and Attribution.

### Tokenizer

The Tokenizer team froze the tokenizer p1536 for training. This part names the published methods that p1536 builds on.
The Tokenizer section says what the team built and how it checked it.

p1536 uses byte-pair encoding (BPE). BPE starts from single symbols and joins the pair that occurs most often, again and again.
[Sennrich and others (2016)](https://arxiv.org/abs/1508.07909) applied it to split rare words into known pieces.
[Radford and others (2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) ran BPE on bytes instead of characters, so any text can be encoded.
p1536 is a byte-level BPE tokenizer in the format of the [Hugging Face `tokenizers` library](https://github.com/huggingface/tokenizers).
It starts from BrahmicTokenizer-131K, a tokenizer that The School of AI published before this lab.
For English and code, it takes tokens from o200k_base, a published tokenizer in the [tiktoken library](https://github.com/openai/tiktoken).

The tokenizer applies Unicode normalisation form C (NFC) to text before it splits the text.
[Unicode Standard Annex 15](https://unicode.org/reports/tr15/) defines this form.
NFC writes each letter in one standard form, so the same word always gives the same tokens.

A tokenizer can need many more tokens for one language than for another, for the same meaning.
[Petrov and others (2023)](https://arxiv.org/abs/2305.15425) show that this raises the cost of a model for some languages.
[Rust and others (2021)](https://arxiv.org/abs/2012.15613) measure a tokenizer by its fertility, the mean number of tokens per word.
The Tokenizer team used fertility to compare its candidates.
It measured fertility on [FLORES-200](https://arxiv.org/abs/2207.04672), a public set of the same sentences in many languages.

### The model

[text: waiting for TSAI. Architecture and KE2 write this part after TSAI publishes the model design, because the
related work points to the design]

### Post-training

The Post-training team's code covers supervised fine-tuning (SFT), reinforcement learning (RL) and Deletion Tuning.
Others published each of these methods before this lab began.

Supervised fine-tuning adapts a base language model to follow instructions and structured chat formats by training on prompt and response examples.
Published instruction-tuning work established this stage as the standard bridge from pre-training to assistant behaviour: [FLAN](https://arxiv.org/abs/2109.01652) and [InstructGPT](https://arxiv.org/abs/2203.02155).
In this lab, SFT also tests forgetting on held-out pre-training slices alongside chat turn closure.

Reinforcement learning with verifiable rewards (RLVR) updates a model using automated checks, such as unit tests for code or exact graders for maths.
Group-relative policy optimisation scores multiple completions per prompt without a separate critic network.
The lab's loop implements [GRPO](https://arxiv.org/abs/2402.03300), [Dr. GRPO](https://arxiv.org/abs/2503.20783), [RLOO](https://arxiv.org/abs/2402.14740) and [GSPO](https://arxiv.org/abs/2507.18071).
Each method normalises rewards across completions from the same prompt and updates the policy toward higher-scoring responses.
Published RL reports also study stability controls, such as keeping routing parameters fixed or replaying rollout paths during policy updates.

Deletion Tuning ([The Surprising Effectiveness of Deleting Weights in LLM Post-Training](https://arxiv.org/abs/2611.10866)) adapts a pretrained model by learning binary weight masks over linear layers.
During training, continuous gate logits modulate weights smoothly, and at evaluation time the hard mask bakes directly into standard linear layers.
This lab ports the official code repository ([agentic-learning-ai-lab/deleting-weights](https://github.com/agentic-learning-ai-lab/deleting-weights), pinned commit `94f0340e`) alongside full-parameter fine-tuning so both methods can be compared directly.

### Position of this work

[text: Release writes this last, after each team's part is in and TSAI publishes the model design. It says what is
prior work and what is new to this lab]

---

## Review record (remove this section before publishing)

This record is public, like the rest of the pull request. Put only public facts in it: yes or no, and links to
public pull requests. Never link to the CAP chat.

How to fill it:

1. Each owner team writes its part in place of its `[text: ...]` line, or sends the text to Release.
2. Release edits each part for style only, and sends the edit back to the writer.
3. The lead of each owner team gives an OK on its part in a pull request comment.
4. Write `[number: waiting for TSAI]` for any number that TSAI has not approved.
5. Run `python teams/11-release/style/check_style.py <this file> --numbers` and clear every error.
6. TSAI approves and merges this pull request.

| Part | Owner team | Source | Lead OK |
|---|---|---|---|
| Opening and the previous lab | Release | `report/report_outline.md` (the V4 run report as the model for the shape) | Release: yes |
| Training data | Data A | [Source inventory](../../01-data-a/supply/README.md), [onboarding](../../01-data-a/onboarding/README.md) and [deduplication design](../../01-data-a/dedup/dedup_design_v1.md) | Data A: no |
| Tokenisation and shard writing | Data A | [Shard format](../../01-data-a/shards/shard_format_v1.md), [shard writer](../../01-data-a/shards/shard_writer.py), and the published sources linked in the text | Data A: no |
| Tokenizer | Tokenizer | `report/report_outline.md` (claim table: the frozen tokenizer p1536, approved at Gate 3), `report/tokenizer.md`, `teams/03-tokenizer/release/README.md`, and the published sources linked in the text | Tokenizer: yes |
| The model | Architecture, KE2 | Waits until TSAI publishes the model design ([TSAI review on #1023](https://github.com/theschoolofai/era-v5-lab/pull/1023#pullrequestreview-6103258935)) | Architecture: yes (placeholder only); KE2: no |
| Post-training | Post-training | `teams/10-post-training/README.md`, `teams/10-post-training/rl-loop/README.md`, `teams/10-post-training/dt/README.md` | Post-training: no |
| Position of this work | Release | Written last | Release: no |

- [ ] The text names teams only, and no person
- [ ] The text states no model design detail
- [ ] Every number is approved by TSAI, or reads `[number: waiting for TSAI]`
- [ ] A team member commented on this pull request
- [ ] TSAI approved this pull request
