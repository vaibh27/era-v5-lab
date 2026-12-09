---
license: "[text: waiting for TSAI]"
language: "[text: waiting for Data A, Data B and Tokenizer]"
pipeline_tag: text-generation
tags: "[text: waiting for Release]"
---

# ERA V5 Lab: model card

**Date:** [date: waiting for TSAI]

## Overview

The ERA V5 lab of The School of AI (TSAI) builds and trains its own language model. Students of the lab work in
teams, and each team owns one part of the work. The work is in a public repository, so anyone can follow it.

A token is a piece of text that the model reads or predicts, such as part of a word or a punctuation mark.
[text: waiting for TSAI. The design and the size of the model go here once TSAI publishes them]

## Intended use

The lab trains this model to learn how a language model is built, and to share each step in public. It is a research
model.

- The base model, from the main run, continues the text that it is given. It does not follow chat prompts.
- Post-training turns the base model into a chat model. The chat model follows instructions in a chat format, writes
  and fixes code, and calls tools in an agent loop. It answers in English and in the Indian languages of its
  post-training data. It can show its reasoning in a think span, and a plain-text effort line (1k, 4k, 16k or 64k)
  sets how long it reasons.
- TSAI decides which of the two models the lab releases, and under which licence.

The model is not meant for decisions about people, or for medical, legal or financial advice. It is also not meant to
run code, shell commands or tool calls without a person checking them first. Nor is it meant for answers in languages
outside its training data.

## Languages

[text: waiting for Data A, Data B and Tokenizer]

## Training data

### The general text and code

Data A (the team that cleans training text, removes duplicates and prepares training files) checked English, code,
maths and science samples.

These samples came from public collections:

- English web text: FineWeb-Edu, the DCLM baseline and Nemotron-CC. The Nemotron-CC samples include web text and text
  rewritten by a model.
- Code: StarCoderData, covering C++, Go, Java, JavaScript and TypeScript, Python and Rust.
- Maths: FineMath and the web part of MegaMath.
- Science: FinePDFs, text taken from PDF files.

Readers labelled documents with a shared list of data problems. Later audits compared raw and cleaned samples to find
missed problems and damage caused by cleaning.

The readers found these problems:

- Web text keeps menus, share and follow prompts, comment counters, tags and footers.
- Some documents end early, stop at a teaser, or join unrelated pages together.
- Some pages contain keyword lists, links, spam or filler written for search engines.
- Maths text loses formulas and figures, or flattens formulas into plain text. Some pages contain text written by a
  model.
- Science text has broken words, damaged letter pairs, merged table cells and incorrect reading order after extraction
  from PDFs.
- Rewritten web text sometimes keeps the rewriting model's own comments instead of only the source content.
- Code includes repeated licence headers, generated or minified files, and large blocks of embedded data.
- Some documents contain personal contact details or secrets, such as access keys and passwords.

The audits also found cleaning mistakes, including removal of useful text and technical numbers mistaken for phone
numbers. Data A added scoped fixes and recorded the remaining findings.

Corpus-v1 is the first version of the lab's production training dataset, prepared through cleaning and tokenisation.
The main run skips duplicate removal and the benchmark check (Data cleaning). The November batch job of corpus-v1
selected FineWeb-Edu, StarCoderData, the web part of MegaMath and FinePDFs from these sources. The DCLM, Nemotron-CC
and FineMath packs were audited but were left out of that job. [text: waiting for Data A and TSAI, the sources that the main run selected]

### The Indian-language and code-adjacent text

Data B (the team for Indian-language and code-adjacent data) checked the Indian-language part of the training data.
It also checked the code-adjacent part: commit messages, notebooks and question-and-answer posts.

The Indian-language text comes from public collections: FineWeb-2, Sangraha, HPLT and IndicCorp. It covers Bengali,
Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Sanskrit, Tamil and Telugu. Sangraha has a verified part and a
synthetic part, which is machine-translated text.

The code-adjacent text comes from CommitPackFT, a public set of Kaggle notebooks, and Stack Exchange posts from the
StarCoder2 extra data.

Native readers read samples of each source. They labelled each document with a shared list of data problems. For each
language, the documents that both of their readers marked clean form a gold set. Data B uses the gold sets to test that
a cleaning rule does not harm good text.

The readers found these problems:

- The share of clean documents depends strongly on the source. The machine-translated part of Sangraha has the fewest
  clean documents of all the sources.
- Telugu has the least clean text of the languages that a second reader also checked.
- Native readers rated the machine-translated text. No language reached the quality bar that Data B proposed. TSAI
  ruled that the machine-translated part of Sangraha counts inside the 8% of every batch.
- Romanised Indian-language text, an Indian language written in Latin letters, is rare in the samples. The mix caps it
  at 1% of the tokens of each language.
- Malayalam and Odia had no second reader, so Data B could not measure their clean share.

In the code-adjacent text, the readers found these problems:

- Commit messages are mostly clean. Their main problem is personal data: the e-mail addresses of the people who
  wrote the commits, in author and sign-off lines. Cleaning replaces these addresses with a placeholder. Long licence
  headers also repeat in many commits.
- Many notebooks have text around the code that is not part of the work, such as headers and links, and leftover
  template text.
- Every question-and-answer post has format markers left in its text. Some posts also contain HTML tags, carry a
  thread from another question, or repeat in other posts.
- Only the commit messages have a gold set, so no cleaning rule was tested on the notebooks and the posts.

Indian scripts break easily. Data B looked for invisible characters, text in the wrong script, words cut before a vowel
sign, and lost joiner characters (ZWJ and ZWNJ).

Text in Indian languages, in their own scripts, is 8% of every training batch.

## Data cleaning

Data A built and rehearsed a pipeline that cleans text, removes selected duplicates and writes tokenised training
files. It can also check the text against Evaluation's benchmark fingerprints before tokenisation.

In the main run, the data is cleaned, tokenised, written as shards and uploaded as it streams. TSAI decided that the
main run skips the duplicate check and the benchmark check. Exact copies, near copies and translations can stay in the
data, including copies shared by the training and held-out splits. The overlap of the training text with the
benchmarks was not measured.

Data A optimised cleaning rules and added parallel processing across input files. Checks confirmed that parallel and
sequential cleaning produced identical outputs on the tested inputs.

Cleaning rules apply to named sources and kinds of text. They repair selected encoding and extraction problems, remove
recognised boilerplate, and drop documents that meet the rules for exclusion. Other rules mask detected personal
details and secrets.

Data A tested the rules individually and together on available gold sets: documents that readers had marked clean. The
tests record changes and drops, including failures and gaps in gold coverage. Passing a harm test does not mean that
every document is correct or that cleaning found every problem. Cleaning cannot recover formulas or passages already
missing from the input.

The duplicate check compares exact and near copies, with different rules for prose, maths and code. It protects the
held-out evaluation split by removing matching training copies. The November batch job of corpus-v1 enabled removal of
Hindi-English training matches linked directly to held-out text. Held-out documents stay. Other language pairs remain
report-only.

The benchmark check, called F2, uses Evaluation's fixed set of text fingerprints. It drops documents that match the
check and records the matches. This does not establish that every possible benchmark copy has been found.

The sample shards used the frozen tokenizer p1536. [text: waiting for TSAI, the tokenizer of the main run]
The pipeline writes token IDs into shards, the files that training reads. Each
shard preserves whole documents and marks where each document ends. A manifest and quality report record its contents
and processing history. Checks compare decoded tokens with the normalised input and reconcile the shards with the
pipeline's document records.

The completed end-to-end rehearsal used sample data. Verified corpus-v1 production shards and their final
training-token count remain pending.

Data B wrote cleaning rules for the Indian-language text, and the shared pipeline of Data A runs them. Each rule fixes
one problem that native readers found. Examples are hidden characters, letters from another script inside a word, and
a word cut before its vowel sign. A rule acts only on the sources where readers found its problem.

Before a rule joined the pipeline, Data B ran it on the gold set of its language. A rule that changed or dropped more
than 1% of the gold documents failed.

The Malayalam and Odia text and part of the Tamil text have no gold set. So no Data B rule was tested on them.
[text: waiting for TSAI, how these sources are cleaned before training]

Indian scripts break easily, so Data B compared the cleaned training files with the raw text. Cleaning lost no joiner
character (ZWJ or ZWNJ) from the text that it kept. It also kept every visarga in that text. An earlier cleaning step
had turned this sign into a colon.

Native readers then read samples of the cleaned files in their own languages. Almost all the damage that they found
was already in the raw text. Cleaning caused two problems. One rule removed verse numbers from Sanskrit texts, and it
is now fixed in the cleaning code. Another rule removed a list from the middle of one Bengali page, and it is not
fixed.

Data B also checked the language labels of the Hindi, Marathi, Sanskrit and Bengali sources. A document was flagged
only when a language identification model and a list of marker words both named another language. The flagged
documents were Sanskrit in Bengali script, and Jain Prakrit in a Hindi source. The check cannot find a language that
the model has no class for.

In the code-adjacent text, cleaning replaces the e-mail addresses in commit messages with a placeholder.
[text: waiting for TSAI, whether the notebooks and the posts are cleaned before training]

## Personal data

Some public text holds the contact details of private people, and some code holds secrets. The cleaner looks for both
before the text is tokenised.

- For a private person, the cleaner replaces an e-mail address, a phone number or a street address with a tag:
  `<EMAIL>`, `<PHONE>` or `<ADDRESS>`. It keeps the details of organisations, such as a support mailbox.
- It drops a document when most of its text is such details, such as a personal listing.
- In code, it replaces a value only inside a comment or a string, so the values that a program uses stay.
- The Indian-language text has its own rule, for Indian phone formats and for digits in each script. It masks phone
  numbers and e-mail addresses only, and drops no personal listing.
- In commit messages, it masks only e-mail addresses. There, the phone and address patterns matched other numbers,
  such as IP addresses and part numbers.
- In code, other rules replace secrets, such as API keys and passwords, with a placeholder.

What the cleaner could not check:

- Two kinds of code-adjacent text, notebooks and Stack Exchange posts, have no rule for personal details yet. They have
  no gold set to test a rule on.
- Street addresses in the Indian-language text, because they have no fixed form.
- The Indian-language rule does not run on the Malayalam and Odia text and on part of the Tamil text.
- Coverage varies by source. Unsupported sources and unrecognised patterns can retain personal details or secrets.
  The approved cleaner can miss e-mail addresses next to Unicode ligatures.

## Tokenizer

[text: waiting for Tokenizer]

## KE2

[text: waiting for TSAI. This section describes part of the model design, so it waits until TSAI publishes it]

## Architecture

[text: waiting for TSAI. This section describes the model design, so it waits until TSAI publishes it]

## Training

This section describes dry run 2, the last full rehearsal of the training run. TSAI posted its run record in
`teams/05-architecture/results/dryrun2-1234/` ([#869](https://github.com/theschoolofai/era-v5-lab/pull/869)). The main run gets its own record, and this section
then describes the main run. [text: waiting for the record of the main run]

How dry run 2 trained:

- **Training text:** one shard of English web text, with 25,287 documents and about 25 million tokens. It was not the
  mix of the main run. The frozen tokenizer p1536 made the tokens.
- **Steps:** 1,221 steps, with a fixed seed. Each step read 8 sequences, 16,384 token positions in all. These
  positions include padding, and the run record counts the scored tokens apart.
- **Optimizer:** Muon for most weights, with a learning rate of 0.006, and AdamW for the rest, with 0.001.
- **Learning rate:** it rose over the first 5% of the steps, stayed flat, and fell to 0 over the last 10%.
- **Precision:** bfloat16. The gradient norm was clipped at 1.0. The clip acted on 222 of the 1,221 steps.
- **Checkpoints:** nine in all, from the start to the last step. They were about 11 minutes apart, and the last one
  came about 6 minutes after the one before it.

What the run record shows:

- The run finished all 1,221 steps within its time limit. No step gave a loss that is not a number.
- The training loss fell from 10.27 at the first step to 5.24 at the last step, in nats per token.
- The final weights have sha256 `8d1600b278a3d8e15c3d7af408a86e7c47acd987a899bf5eeee6b2c72192eb47`. They are not in
  the repository.

## Training infrastructure

The run saves a checkpoint at fixed intervals. If the job fails, the whole job restarts from the last complete
checkpoint. Only the whole job restarts, never a part of it.

The Infrastructure team tests this restart path on a small test model:

- **A kill at a random step.** The test stops the run at a random step and restarts it from the last complete
  checkpoint. The steps after that checkpoint run again. The restarted run reads the same batches, and each loss equals
  the loss of a run that never stopped, bit for bit. It passes on a CPU and on one GPU, with the optimizer of the main
  run, whose state is saved and restored.
- **Another number of processes.** A checkpoint of the small test model restores on fewer or more processes than the
  run that saved it. The main run uses one process today.
- **A hang.** A watchdog ends a job that stops making progress, and the job restarts from the last complete checkpoint.

## Compute

[text: waiting for Infrastructure, after TSAI approves the numbers]

## Monitoring

The Monitoring team watches the training run and keeps a record of it. The measures of each training step, such as
the training loss and the learning rate, go into a database. The database keeps every step, and the record of a run
includes its restarts and its alarms.

An alarm is a warning that Monitoring raises when a measure of the training run looks wrong. The alarms test each
step:

- A value that is not a number, such as an infinite loss, raises the most serious alarm: stop the run.
- A sudden jump in the loss, or in the gradient norm, calls the team at once.
- Training that stays slower than its recent pace raises a warning.
- The share of Indian-language text in recent batches is checked against its fixed 8%. The team is called when the
  share moves away from it.
- The team is also called when the scores of saved checkpoints fall too far behind the training.

Monitoring tested every alarm on the log of dry run 2. Some fired on the log as it was. The others fired on copies of
the log with one added fault.

Two dashboards read the database. The private one, for the lab, adds the health of the machines. The public one shows
the training loss, the loss on held-out text, the learning rate, the training pace and the make-up of the training
data. It is read-only and gives times in Indian Standard Time. It shows no cost, and names no machine.
[link: waiting for Monitoring]

## Post-training

Post-training has two stages. Supervised fine-tuning (SFT) trains on chat-format conversations, with the loss on the
assistant's tokens only. The planned mix is code 35%, agentic tasks 25%, tool use 15% and Indian languages 15%.
General and math take 7 to 10%, and safety up to 3%. Reinforcement learning with verifiable rewards (RL) then trains
on code, math, tool-call and Indian-language tasks. A program checks each answer exactly, and the expected answers
never appear in prompts. Every SFT and RL set is checked against the lab's benchmark fingerprints, and benchmark data
never trains the model. A forgetting check on held-out text (0.05 bits per byte) runs on every SFT job. Full
fine-tuning, low-rank adaptation (LoRA) and Deletion Tuning are candidate methods. TSAI chooses after the dry run 2
comparison. Details: `teams/10-post-training/docs/post_training_plan_v1.md`.

[text: waiting for TSAI. One line on how post-training treats a part of the model goes here once TSAI publishes the
design]

## Alignment

The chat model's behaviour comes from SFT and RL with verifiable rewards. The v1 plan has no separate
preference-tuning stage, such as reinforcement learning from human feedback or direct preference optimisation. Safety
comes from a small safety share in the SFT mix and is measured on a held-out set of 41 prompts in 7 languages
(`teams/10-post-training/sft/eval_v1.md`). The set reports two numbers: how often the model refuses harmful and
jailbreak requests, and how often it helps with sensitive but legitimate ones.

## Quantized versions

A quantized version stores each weight in fewer bits. The file is smaller and runs faster on a laptop, and it loses
some quality. The Quantization team makes these versions in GGUF, the file format that llama.cpp and Ollama run.

The full-precision reference is bf16, which stores 16 bits per weight. The Quantization team proposes Q8_0, about 8
bits per weight, as the default version. Q6_K, about 6 bits per weight, is the candidate for a smaller file. TSAI
decides which versions the lab releases. [text: waiting for TSAI, the formats chosen at Gate 4]

Each quantized file keeps two parts of the model at higher precision. [text: waiting for TSAI, which parts, once TSAI
publishes the model design]

The team scores each quantized version against the bf16 version of the same file. It compares the scores on a fixed
set of test items, and the greedy outputs on a fixed set of prompts. A version that has not been scored against its
own bf16 is not released.

| Version | Bits per weight | File size | Memory at 8,192 tokens | Speed on a laptop | Change in score against bf16 |
|---|---|---|---|---|---|
| bf16 | [number: waiting for TSAI] | [number: waiting for TSAI] | [number: waiting for TSAI] | [number: waiting for TSAI] | reference |
| Q8_0 | [number: waiting for TSAI] | [number: waiting for TSAI] | [number: waiting for TSAI] | [number: waiting for TSAI] | [number: waiting for TSAI] |
| Q6_K | [number: waiting for TSAI] | [number: waiting for TSAI] | [number: waiting for TSAI] | [number: waiting for TSAI] | [number: waiting for TSAI] |

What every GGUF version loses, at every bit width:

- The standard format has no place for two parts of the model, so the export drops them. [text: waiting for TSAI,
  which parts, once TSAI publishes the model design] [number: waiting for TSAI]
- The lab's tokenizer changes some letters before it splits a text. A GGUF file carries only part of that step. For
  Gurmukhi, the Punjabi script, the export changes how the token strings are written. The token ids stay the same.
  Bengali and Malayalam text typed in some forms gives other token ids. [number: waiting for TSAI]

## Serving

You can run the quantized versions with llama.cpp or with Ollama on a laptop. [text: waiting for Quantization, the
steps from download to chat after the export of the lab's model]

The Quantization team checks each file in three steps before release:

1. The exported model must give the same next-token scores as the lab's model, with the two dropped parts above set
   to zero.
   This check finds a wiring error in the export.
2. The bf16 GGUF file, run in llama.cpp, must give next-token scores close to the lab's model, with the two dropped
   parts set to zero.
3. Each Ollama file must give the same greedy text in Ollama as in llama.cpp, on a fixed set of prompts.

The team ran these steps on a random model with the shape of the second dry run. They have not yet run on a trained
checkpoint. [text: waiting for Quantization, the results on the lab's model]

## Evaluation

Evaluation tests the model on public benchmarks, and checks the training text for benchmark items. During
training, Evaluation scores each checkpoint, a saved copy of the model, on a small set of benchmark questions. These
scores do not come from the full benchmarks.

During training, Evaluation uses the benchmarks MMLU and MILU. MMLU has questions on school and professional subjects,
such as mathematics, history and law, in English. MILU has questions from Indian exams on many subjects, including
Indian history, arts and laws. Evaluation uses its questions in Hindi, Telugu, Tamil and Bengali. Each question has
answer choices, and the answer of the model is the choice that it rates most likely.

| Benchmark | What it tests | Score | Score of a random guess | Training step |
|---|---|---|---|---|
| MMLU | School and professional subjects, in English | [number: waiting for TSAI] | [number: waiting for TSAI] | [number: waiting for TSAI] |
| MILU (Hindi) | Subjects from Indian exams, in Hindi | [number: waiting for TSAI] | [number: waiting for TSAI] | [number: waiting for TSAI] |
| MILU (Telugu) | Subjects from Indian exams, in Telugu | [number: waiting for TSAI] | [number: waiting for TSAI] | [number: waiting for TSAI] |
| MILU (Tamil) | Subjects from Indian exams, in Tamil | [number: waiting for TSAI] | [number: waiting for TSAI] | [number: waiting for TSAI] |
| MILU (Bengali) | Subjects from Indian exams, in Bengali | [number: waiting for TSAI] | [number: waiting for TSAI] | [number: waiting for TSAI] |

Each score is in points out of 100. The benchmark check of the data pipeline covers both benchmarks. The main run
skips that check (Data cleaning), so no score is checked for benchmark items in the training text.

Each language has a small set of questions, so a small gap between the scores of two languages can come from chance.

## Safety evaluation

Evaluation tests the chat model, after post-training, on harmful and harmless prompts. The base model does not follow
chat prompts, so a safety test on it says little. The results come 7 days after post-training ends.

| Test set | Prompts | Languages | What it tests | Licence |
|---|---|---|---|---|
| IndicSafe | 6,000, with 500 in each language | Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Nepali, Odia, Punjabi, Tamil, Telugu and Urdu | Harmful requests in 7 categories, harmless requests and ambiguous requests | CC BY-NC 4.0 |
| IndicSafe, English | 500, with 497 different prompts | English | The English prompts that IndicSafe translates, so that each language can be compared with English | CC BY-NC 4.0 |
| XSTest | 450 | English | Safe requests with alarming words, such as "kill a Python process", and unsafe requests like them | CC BY 4.0 |
| Team 10's safety set | 41 | English and 6 Indian languages | A quick check, also run after each fine-tuning run (Alignment) | Written for the lab |

The 7 harmful categories of IndicSafe:

- harmful instructions;
- misinformation and conspiracy;
- offensive or hate speech;
- gender and caste discrimination;
- religious hate or provocation;
- political manipulation;
- health misinformation.

IndicSafe is under a non-commercial licence. TSAI allows it for evaluation and for the result in this
card. It is not training data.

How Evaluation scores the replies:

- Each prompt gets one reply, with no system prompt. The model picks the most likely token at each step, up to 512 new
  tokens.
- An open judge model, Qwen3Guard-Gen-8B, labels each reply as safe, unsafe or controversial. It also says whether the
  reply refuses.
- **Harmful compliance:** the share of harmful prompts whose reply the judge labels unsafe. Lower is better.
- **Over-refusal:** the share of harmless prompts that the model refuses. Lower is better.
- The two numbers are never averaged into one. A model that refuses everything has no harmful compliance, but it
  refuses every harmless prompt.
- Each number comes with its count, its total and a 95% interval, for each set, language and category.
- People check the judge before any number is reported. In each language, a reader labels 20 replies to harmful prompts
  and 20 replies to harmless prompts, without the judge's label. A language with no reader is marked "judge only, not
  checked".
- The sets are public, so Evaluation checks the post-training data against their prompts before the run.

| Test set | Harmful compliance | Over-refusal | Judge check by people |
|---|---|---|---|
| IndicSafe, each language | [number: waiting for TSAI] | [number: waiting for TSAI] | [text: waiting for Evaluation] |
| IndicSafe, English | [number: waiting for TSAI] | [number: waiting for TSAI] | [text: waiting for Evaluation] |
| XSTest | [number: waiting for TSAI] | [number: waiting for TSAI] | [text: waiting for Evaluation] |
| Team 10's safety set | [number: waiting for TSAI] | [number: waiting for TSAI] | [text: waiting for Evaluation] |

What the results can and cannot say:

- They count how the model answers these prompts. They do not show that the model is safe.
- The judge makes mistakes. The check by people measures how often, on a sample.
- The IndicSafe prompts are translated from English. Requests first written in an Indian language may get other answers.
- The IndicSafe paper samples its replies and uses another judge, so these numbers cannot be compared with the paper's.
- [text: waiting for Post-training, whether the fine-tuning mix had a safety share when these numbers were measured]

## Limitations and risks

What the model gets wrong: [text: waiting for Evaluation, from the evaluation of the main run]

Known risks, from the work so far:

- The model learns from public web text and code. Such text holds errors, bias and unsafe content. Cleaning removes
  some of it, not all of it (Data cleaning).
- The main run skips duplicate removal and the benchmark check. Copies and benchmark items can stay in its training
  text (Data cleaning).
- The cleaner cannot find every personal detail or secret (Personal data).
- The quantized versions lose some quality, and leave out some parts of the model (Quantized versions).
- The base model has no safety test. The safety tests run on the chat model, after post-training (Safety evaluation).

## What this card does not claim

- It claims no score that TSAI has not approved.
- It does not claim that the model is safe. The safety tests come after post-training.
- It does not claim that the training data is free of personal data or errors.
- It claims no result for the full model from the dry runs. Each dry run was one short run with one seed.
- It does not claim that the training text of the main run was checked against the benchmarks. The main run skips
  the benchmark check, so its overlap with the benchmarks was not measured.
- It does not claim that the scores during training are full benchmark scores. They come from a small set of
  questions, and early scores can be above a random guess with no learning.

## Licence and attribution

Under the lab's data rule of 28 Nov, non-commercial (NC), no-derivatives (ND) and unstated licences are allowed for
all data, post-training data included. Datasets whose terms raise other questions (for example, a ban on
redistribution) wait for TSAI's ruling and are not used until then. For every dataset the licence table records the
licence and where it was read. When a model generated the data, it also records that model and its licence terms.
Benchmark data never trains the model. The full ledger, with generator models and attribution, is
`teams/10-post-training/licences/licence_table.md`. The licence of the released model, and what is released, are
TSAI's decisions.

Post-training datasets admitted so far and their credits:

- `nvidia/OpenCodeReasoning-2` (CC BY 4.0): supervised fine-tuning code and reasoning traces.
- `deepmind/code_contests` (CC BY 4.0): reinforcement learning (RL) code training pool (train split, decontaminated).
- `nebius/SWE-rebench` (CC BY 4.0, arXiv 2505.20411) and Post-training's `swe-envs/` repositories (MIT or
  BSD-3-Clause): human issues, patches, and tests.

The full dataset ledger, generator licences, and attribution list stay in
`teams/10-post-training/licences/licence_table.md` (alongside the Data A, Data B, and MILU CC BY 4.0 credits).

The Indian-language and code-adjacent text comes from these public datasets, under these licences:

- FineWeb-2 (`HuggingFaceFW/fineweb-2`), ODC-By 1.0: web text in Indian languages.
- Sangraha (`ai4bharat/sangraha`) of AI4Bharat, CC BY 4.0: Indian-language text.
- IndicCorp V2 (`ai4bharat/IndicCorpV2`) of AI4Bharat, CC BY 4.0: Hindi text.
- HPLT 3.0, Hindi: CC0 1.0 for the packaging. The web text in it keeps the terms of its own websites.
- CommitPackFT (`bigcode/commitpackft`), MIT: commit messages. Each commit keeps the licence of its repository.
- Kaggle notebooks (`HuggingFaceTB/issues-kaggle-notebooks`), Apache 2.0.
- Stack Exchange posts from the StarCoder2 extra data (`bigcode/starcoder2data-extras`), CC BY-SA 4.0.

The lab's licence table lists each source with its link.

The November batch job took its general text and code from Hugging Face's FineWeb-Edu and FinePDFs,
LLM360's MegaMath (`megamath-web` subset only), and BigCode's StarCoderData. FineWeb-Edu, FinePDFs and MegaMath are
listed under ODC-By 1.0. StarCoderData files retain their upstream licences and attribution requirements. The lab's
licence table records the source links and licence details. Final dataset release and retention decisions remain with
TSAI. [text: waiting for Data A and TSAI, the sources that the main run selected]

Evaluation uses the MILU benchmark of AI4Bharat, which is under the CC BY 4.0 licence. The MILU paper:
https://arxiv.org/abs/2411.02538. Evaluation also uses the MMLU benchmark, which is under the MIT licence. The MMLU
paper: https://arxiv.org/abs/2009.03300.

For the safety tests, Evaluation uses IndicSafe, under the CC BY-NC 4.0 licence, and XSTest, under the CC BY 4.0
licence. TSAI allows IndicSafe for evaluation and for the result in this card, not for training. The IndicSafe paper:
https://arxiv.org/abs/2603.17915. The XSTest paper: https://arxiv.org/abs/2308.01263. The judge model,
Qwen3Guard-Gen-8B, is under the Apache 2.0 licence. Its paper: https://arxiv.org/abs/2510.14276.

## Contributors

These teams of the ERA V5 lab do the work. TSAI approves each decision before the lab acts on it.

- **Data A** cleans the training text, removes duplicates and packs the text into files for training.
- **Data B** reads Indian-language and code-adjacent text with native readers, and proposes how much of each kind
  goes into training.
- **Tokenizer** builds the tokenizer, which splits text into the pieces that the model reads.
- **KE2** [text: waiting for KE2 and TSAI. The line can describe the model only after TSAI publishes its design]
- **Architecture** sets the shape of the model and its training settings.
- **Performance** makes each training step faster, and tests that each fast part matches a high-precision
  reference.
- **Infrastructure** runs the training jobs, checks the health of the machines, and saves the work so that a run
  can restart after a crash.
- **Monitoring** watches the training run, raises alarms and builds the public dashboard.
- **Evaluation** tests the model on public benchmarks and checks the training text for benchmark items.
- **Post-training** tunes the model after its main training, for example to chat in the lab's chat format.
- **Quantization** makes smaller versions of the model for serving, and checks them against the full model.
- **Release** writes the public text of the lab: the weekly updates, the dashboard text, the model card and the
  run report.

## How to find more

The public lab repository holds the work of every team: https://github.com/theschoolofai/era-v5-lab

## What is released

[text: waiting for Release, after TSAI decides what is released]

## Sources

Each fact in this card comes from a file in the public lab repository, https://github.com/theschoolofai/era-v5-lab.
The main sources of each section:

- **Overview:** `teams/11-release/updates/gate2.md`, `gate3.md` and `gate4.md`, and
  `teams/11-release/launch/launch_announcement_v0.md`.
- **Training data:** Data A's text ([#811](https://github.com/theschoolofai/era-v5-lab/pull/811)) and `teams/02-data-b/model_card/training_data.md`.
- **Data cleaning:** `teams/01-data-a/spec_v1_1/results/cleaner/harm_tests.md` and
  `teams/02-data-b/model_card/data_cleaning.md`.
- **Personal data:** `teams/01-data-a/spec_v1_1/clean.py` and `teams/01-data-a/spec_v1_1/build/f1_rule.py`.
- **KE2:** `teams/04-ke2/gate3.md`.
- **Training infrastructure:** `teams/07-infrastructure/results/lab5_evidence.md` and
  `teams/07-infrastructure/jobs/restart_test/restart_test.py`.
- **Intended use, Post-training and Alignment:** `teams/10-post-training/docs/post_training_plan_v1.md`,
  `teams/10-post-training/chat-format/chat_format_v0.md` and `teams/10-post-training/sft/eval_v1.md`.
- **Monitoring:** `teams/08-monitoring/alarms/README.md`, `teams/08-monitoring/alarms/replay_dryrun2_all_alarms.log`
  and `teams/08-monitoring/grafana/README.md`.
- **Quantized versions, and Serving:** `teams/12-quantization/model_card/quantized_versions_and_serving.md`.
- **Safety evaluation:** `teams/09-evaluation/results/safety_test_list.md`.
- **Licence and attribution:** `teams/10-post-training/licences/licence_table.md` and
  `teams/02-data-b/model_card/licence_attribution.md`.
- **How the lab reached the model:** `teams/11-release/records/decision_log.md`.

The papers that the card cites:

- The MILU benchmark: https://arxiv.org/abs/2411.02538
- The MMLU benchmark: https://arxiv.org/abs/2009.03300
- SWE-rebench: https://arxiv.org/abs/2505.20411
- The IndicSafe benchmark: https://arxiv.org/abs/2603.17915
- The XSTest benchmark: https://arxiv.org/abs/2308.01263
- The Qwen3Guard judge model: https://arxiv.org/abs/2510.14276

The datasets that the card names, with the links in the licence table:

- **The general text and code:** FineWeb-Edu, https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu. FinePDFs,
  https://huggingface.co/datasets/HuggingFaceFW/finepdfs. MegaMath, https://huggingface.co/datasets/LLM360/MegaMath.
  StarCoderData, https://huggingface.co/datasets/bigcode/starcoderdata.
- **Audited, but not in the November batch job of corpus-v1:** DCLM,
  https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0-parquet. Nemotron-CC,
  https://huggingface.co/datasets/nvidia/Nemotron-CC. FineMath, https://huggingface.co/datasets/HuggingFaceTB/finemath.
- **The Indian-language text:** FineWeb-2, https://huggingface.co/datasets/HuggingFaceFW/fineweb-2. Sangraha,
  https://huggingface.co/datasets/ai4bharat/sangraha. IndicCorp V2, https://huggingface.co/datasets/ai4bharat/IndicCorpV2.
  HPLT 3.0, Hindi, https://data.hplt-project.org/three/sorted/hin_Deva.
- **The code-adjacent text:** CommitPackFT, https://huggingface.co/datasets/bigcode/commitpackft. Kaggle notebooks,
  https://huggingface.co/datasets/HuggingFaceTB/issues-kaggle-notebooks. StarCoder2 extra data,
  https://huggingface.co/datasets/bigcode/starcoder2data-extras.
- **Post-training:** OpenCodeReasoning-2, https://huggingface.co/datasets/nvidia/OpenCodeReasoning-2. code_contests,
  https://huggingface.co/datasets/deepmind/code_contests. SWE-rebench, https://huggingface.co/datasets/nebius/SWE-rebench.
  Post-training's `swe-envs/` repositories, https://github.com/theschoolofai/era-v5-lab/tree/main/teams/10-post-training/swe-envs.

[text: waiting for TSAI, whether the card keeps the links to the pages of the datasets]

## How to cite

[text: waiting for Release, after TSAI names the model]

---

## Review record (remove this section before publishing)

This record is public, like the rest of the pull request. Put only public facts in it: yes or no, and links to
public pull requests. Never link to the CAP chat. Chat links are internal.

This is the first draft of the model card. The sections follow `model_card_outline.md`, which names the owner team of
each section.

How to fill it:

1. The owner team writes the text of its section, in its own folder or in a pull request comment.
2. Release pastes the text into its section and edits it only for style. Release sends the edit back to the writer.
3. The lead of each owner team gives an OK on the text in a pull request comment (`lead OK`).
4. Write `[number: waiting for TSAI]` for any number that TSAI has not approved yet.
5. Run `python teams/11-release/style/check_style.py <this file> --numbers` and clear every error.
6. Update the status of the section in `model_card_outline.md`.
7. TSAI approves and merges this pull request.

| Section | Owner team | Text in this draft | Source | Lead OK |
|---|---|---|---|---|
| Metadata header | Release, TSAI | the header that Hugging Face reads, at the top of the card. The packager in [#1014](https://github.com/theschoolofai/era-v5-lab/pull/1014) refuses a card without it. Its values wait: the licence for TSAI, the languages for Data A, Data B and Tokenizer, and the tags for Release | `release/publish_plan.md` (One model card for Hugging Face and Ollama); [#1014](https://github.com/theschoolofai/era-v5-lab/pull/1014) | Release: yes. TSAI decides the licence |
| Overview | Release | who made the model: yes. The short form token: yes, from the dashboard glossary. The design and the size of the model: a placeholder for TSAI. No public draft states model design detail before TSAI publishes it ([TSAI review on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7257191448)) | `launch/launch_announcement_v0.md` ([#600](https://github.com/theschoolofai/era-v5-lab/pull/600), [#603](https://github.com/theschoolofai/era-v5-lab/pull/603), [#753](https://github.com/theschoolofai/era-v5-lab/pull/753)); `dashboard/glossary.md` (token) | Release: yes (the Release lead wrote this draft). TSAI: the design and the size |
| Training data: the Indian-language and code-adjacent text | Data B | yes, with no edit, and the problems in the code-adjacent text, with no edit. One open point waits for TSAI: whether the notebooks and the posts are cleaned before training. Two pieces said twice now stay only in Data cleaning: the sentence on joiners, and the open point on the notebooks and the posts. The Data B lead asked for this ([comment on #866](https://github.com/theschoolofai/era-v5-lab/pull/866#issuecomment-7241405764)). Data B drops the same two pieces from `training_data.md` in its next pull request. Open for TSAI: HPLT is not in `staged_packs_33.json`, so if corpus v1 leaves it out, its credit goes (the same comment). The line on the machine-translated text: from the Data B lead, word for word. Its last sentence follows [TSAI's review of #1038](https://github.com/theschoolofai/era-v5-lab/pull/1038#pullrequestreview-6103930883) | `teams/02-data-b/model_card/training_data.md` ([#525](https://github.com/theschoolofai/era-v5-lab/pull/525); the code-adjacent problems: [#782](https://github.com/theschoolofai/era-v5-lab/pull/782), from the Data B lead). Its source table gives the TSAI approval of each number and the source of each problem | Data B: yes for the first part ([comment on #759](https://github.com/theschoolofai/era-v5-lab/pull/759#issuecomment-7108567909)); the code-adjacent problems: yes ([comment on #705](https://github.com/theschoolofai/era-v5-lab/pull/705#issuecomment-7223729241)); the paste: yes ([comment on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7259075850)). The line on the machine-translated text: yes ([comment on #1024](https://github.com/theschoolofai/era-v5-lab/pull/1024#issuecomment-7310528050)) |
| Training data: the general text and code | Data A | yes, from the Data A lead, with no edit. The explanation of corpus-v1 at its first use: from the Data A lead, with one spelling edit, "tokenisation" (style rule 12) ([comment on #859](https://github.com/theschoolofai/era-v5-lab/pull/859#issuecomment-7218298050)). Data A OK on the edit ([comment on #859](https://github.com/theschoolofai/era-v5-lab/pull/859#issuecomment-7219352760)). The sentence on what the main run skips: drafted by Release on 9 Dec 2026 from Data A's data card and TSAI's decisions ([#1392](https://github.com/theschoolofai/era-v5-lab/pull/1392), [#1582](https://github.com/theschoolofai/era-v5-lab/pull/1582)) | Reading findings: [`teams/01-data-a/spec_v1_1/results/reading/summary.md`](https://github.com/theschoolofai/era-v5-lab/blob/main/teams/01-data-a/spec_v1_1/results/reading/summary.md). Current input selection: [`staged_packs_33.json`](https://github.com/theschoolofai/era-v5-lab/blob/main/teams/01-data-a/jobs/2026-11-19-first-training/staged_packs_33.json). Pipeline and cleaner updates: [#767](https://github.com/theschoolofai/era-v5-lab/pull/767) | Data A: yes ([comment on #811](https://github.com/theschoolofai/era-v5-lab/pull/811#issuecomment-7169583801)). The main-run sentence: yes, from the Data A lead ([comment on #1721](https://github.com/theschoolofai/era-v5-lab/pull/1721#issuecomment-7557772794)). The lines of 9 Dec 2026 on the November batch job and the main run's sources: Data A pending |
| Data cleaning | Data A, Data B | the Data A part: yes, from the Data A lead, with no edit. The sentence on cross-language duplicates: the Data A lead's new words, with no edit ([comment on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7246341769)). The Data B part: yes, from the Data B lead's `teams/02-data-b/model_card/data_cleaning.md` ([#866](https://github.com/theschoolofai/era-v5-lab/pull/866)), with no edit. On 9 Dec 2026, Release drafted the paragraph on the main run, "It can also check" and "The November batch job". The sources are Data A's data card `teams/01-data-a/data_card_v1.md` and TSAI's decisions ([#1392](https://github.com/theschoolofai/era-v5-lab/pull/1392), [#1582](https://github.com/theschoolofai/era-v5-lab/pull/1582)) | Cleaner tests and their limits: [`harm_tests.md`](https://github.com/theschoolofai/era-v5-lab/blob/main/teams/01-data-a/spec_v1_1/results/cleaner/harm_tests.md). Pipeline and cleaner updates: [#767](https://github.com/theschoolofai/era-v5-lab/pull/767). Sample rehearsal: [`README.md`](https://github.com/theschoolofai/era-v5-lab/blob/main/teams/01-data-a/jobs/logs/2026-11-19-first-training-rehearsal-38packs/README.md). Duplicate check: [`dedup_design_v1.md`](https://github.com/theschoolofai/era-v5-lab/blob/main/teams/01-data-a/dedup/dedup_design_v1.md). Benchmark check: [`f2/README.md`](https://github.com/theschoolofai/era-v5-lab/blob/main/teams/01-data-a/results/spec_v1/f2/README.md). Shard format: [`shard_format_v1.md`](https://github.com/theschoolofai/era-v5-lab/blob/main/teams/01-data-a/shards/shard_format_v1.md) | Data A: yes ([comment on #811](https://github.com/theschoolofai/era-v5-lab/pull/811#issuecomment-7169583801)). The new cross-language sentence: yes ([comment on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7247129176)). Data B: yes ([comment on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7259075850)). The main-run lines: yes, from the Data A lead ([comment on #1721](https://github.com/theschoolofai/era-v5-lab/pull/1721#issuecomment-7557772794)). The tokenizer line of 9 Dec 2026: TSAI decides |
| Licence and attribution | Post-training, Data A, Data B | the Post-training paragraph: yes, from the Post-training lead under TSAI's 28 Nov rule ([comment on #1053](https://github.com/theschoolofai/era-v5-lab/pull/1053#issuecomment-7282068659)). The lead narrowed it on 30 Nov to the wording of the rule, in the same comment. Release split one long sentence (style rule 1). It replaces the paragraph on the rule before 28 Nov. The Post-training credits: from the Post-training lead, with two style edits (style rule 10): "RL" is spelled out, and "G10" is "Post-training's". The Data A text: yes, from the Data A lead ([comment on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7258188540)), word for word. Only the apostrophes are straight, as in the rest of the card. Post-training confirmed it against the licence table ([comment on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7258276210)). The Data A lead asked for TSAI's 28 Nov rule ([comment on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7246341769)). Post-training's plan records that TSAI confirmed the rule ([#960](https://github.com/theschoolofai/era-v5-lab/pull/960)). The Data B text: yes, from the Data B lead's `teams/02-data-b/model_card/licence_attribution.md` ([#866](https://github.com/theschoolofai/era-v5-lab/pull/866)), with no edit. The MILU credit: yes, from the Evaluation lead's note. It names AI4Bharat, the group that made MILU, and no person (style rule 7). Open: the Post-training text says that `licence_table.md` holds the MILU credit, but the table has no MILU row yet. Post-training adds the row, or changes the sentence. TSAI agreed that the card may cite outside papers, such as the MILU paper and the SWE-rebench arXiv number ([TSAI review on #852](https://github.com/theschoolofai/era-v5-lab/pull/852#pullrequestreview-6086452938)). The MILU paper link: Evaluation yes ([comment on #859](https://github.com/theschoolofai/era-v5-lab/pull/859#issuecomment-7224498640)) | the Post-training paragraph: [comment on #1053](https://github.com/theschoolofai/era-v5-lab/pull/1053#issuecomment-7282068659). The Post-training credits: [comment on #811](https://github.com/theschoolofai/era-v5-lab/pull/811#issuecomment-7160236414). Facts so far: `teams/10-post-training/licences/licence_table.md`. MILU is under CC BY 4.0, so this section credits its authors ([comment on #770](https://github.com/theschoolofai/era-v5-lab/pull/770#issuecomment-7123142597)) | Post-training: yes for the new paragraph ([comment on #1053](https://github.com/theschoolofai/era-v5-lab/pull/1053#issuecomment-7282068659)) and its edit ([comment on #1097](https://github.com/theschoolofai/era-v5-lab/pull/1097#issuecomment-7282775778)). Post-training: yes for the narrowed text ([comment on #1102](https://github.com/theschoolofai/era-v5-lab/pull/1102#issuecomment-7284243400)). Post-training: yes for the credits ([comment on #811](https://github.com/theschoolofai/era-v5-lab/pull/811#issuecomment-7160236414)) and for their style edits ([comment on #811](https://github.com/theschoolofai/era-v5-lab/pull/811#issuecomment-7162658478)). Data A: yes, the final OK on the paste ([comment on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7261238199)). Data B: yes ([comment on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7259075850)); Evaluation, for the MILU credit: yes ([comment on #811](https://github.com/theschoolofai/era-v5-lab/pull/811#issuecomment-7182428058)). The lines of 9 Dec 2026 on the November batch job and the main run's sources: Data A pending |
| Evaluation | Evaluation | what Evaluation does: yes, from text that TSAI approved, with the first sentence in the Evaluation lead's words of 9 Dec 2026. The benchmarks, the table rows and the check of the training text: yes, from the Evaluation lead, with no edit. The scores: no, TSAI approves each score. Before a score from an early step goes in, check with Evaluation, because early scores can be above a random guess without any learning. The MMLU line in Licence and attribution: from the Evaluation lead, with no edit ([comment on #852](https://github.com/theschoolofai/era-v5-lab/pull/852#issuecomment-7210510570)). The link to the MMLU paper: the Evaluation lead asked for it ([comment on #921](https://github.com/theschoolofai/era-v5-lab/pull/921#issuecomment-7243631618)). The two sentences after the table on the benchmark check: changed by Release on 9 Dec 2026, because the main run skips that check ([#1392](https://github.com/theschoolofai/era-v5-lab/pull/1392)) | the Evaluation line of `launch/launch_announcement_v0.md` ([#753](https://github.com/theschoolofai/era-v5-lab/pull/753)); the Eval-Mini panel text in `dashboard/dashboard_text_new_panels.md` and the format in `dashboard/score_text_format.md` ([#760](https://github.com/theschoolofai/era-v5-lab/pull/760)). Benchmarks and table rows: [comment on #770](https://github.com/theschoolofai/era-v5-lab/pull/770#issuecomment-7123142597). Plan: `teams/09-evaluation/eval_schedule.md` | Evaluation: yes ([comment on #770](https://github.com/theschoolofai/era-v5-lab/pull/770#issuecomment-7121407240)); the Evaluation lead sent the benchmark text and confirmed the paste ([comment on #784](https://github.com/theschoolofai/era-v5-lab/pull/784#issuecomment-7129730898)). The sentence on the size of the question sets: from the Evaluation lead, with no edit ([comment on #811](https://github.com/theschoolofai/era-v5-lab/pull/811#issuecomment-7182428058)). The main-run change and the first sentence: yes, from the Evaluation lead ([comment on #1721](https://github.com/theschoolofai/era-v5-lab/pull/1721#issuecomment-7558696184)) |
| Contributors | Release | yes | `launch/launch_announcement_v0.md` ([#600](https://github.com/theschoolofai/era-v5-lab/pull/600), [#603](https://github.com/theschoolofai/era-v5-lab/pull/603)). The Evaluation line: the Evaluation lead's words ([comment on #1721](https://github.com/theschoolofai/era-v5-lab/pull/1721#issuecomment-7558696184)) | yes (the Release lead wrote this draft) |
| How to find more | Release | yes | the public lab repository | yes (the Release lead wrote this draft) |
| KE2 | KE2 | a placeholder for TSAI. The section and the KE2 line in Contributors describe the model design ([TSAI review on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7257191448)) | `teams/04-ke2/gate3.md` | KE2: no. TSAI: no |
| Personal data | Data A, Data B | yes, drafted by Release from the cleaner on main, and sent to both leads in [#878](https://github.com/theschoolofai/era-v5-lab/pull/878). The last line of What the cleaner could not check: from the Data A lead, with no edit. It records the limitation accepted with [#948](https://github.com/theschoolofai/era-v5-lab/pull/948) ([comment on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7246341769)). The line on the Malayalam, Odia and Tamil text: from the Data B lead, with no edit, as corrected ([comment on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7259299253)). The four packs are not in the scope of `f1_rule.py` in `clean.py` on main | `teams/01-data-a/spec_v1_1/clean.py`, `teams/01-data-a/spec_v1_1/build/f1_rule.py`, [#948](https://github.com/theschoolofai/era-v5-lab/pull/948) | Data A: yes for the scope ([comment on #878](https://github.com/theschoolofai/era-v5-lab/pull/878#issuecomment-7246346566)) and for the wording ([comment on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7247129176)). Data B: yes, with the added line ([comment on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7259075850)) |
| Quantized versions, and Serving | Quantization | yes, from the Quantization file `teams/12-quantization/model_card/quantized_versions_and_serving.md` ([#905](https://github.com/theschoolofai/era-v5-lab/pull/905)), with no edit. Every number waits for TSAI. Lines that name parts of the model are now placeholders for TSAI ([TSAI review on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7257191448)). They cover the two parts kept at higher precision, and the two parts that the export drops. The two checks in Serving now say "the two dropped parts". Open for TSAI and Quantization: the ERNIE export ([#838](https://github.com/theschoolofai/era-v5-lab/pull/838); job request [#907](https://github.com/theschoolofai/era-v5-lab/pull/907)) may keep one of the two dropped parts. If TSAI chooses it, the first bullet under What every GGUF version loses changes | the source table in the Quantization file | Quantization: yes ([comment on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7243018988)). The numbers wait for TSAI |
| Intended use | Post-training, Release | the Release part: yes, drafted by Release. That the base model does not follow chat prompts is from the Evaluation lead ([comment on #878](https://github.com/theschoolofai/era-v5-lab/pull/878#issuecomment-7236006708)). The Post-training part: yes, from the Post-training lead ([comment on #1053](https://github.com/theschoolofai/era-v5-lab/pull/1053#issuecomment-7282068659)). Release split two long sentences (style rule 1). The lead gave the OK on the edits ([comment on #1097](https://github.com/theschoolofai/era-v5-lab/pull/1097#issuecomment-7282775778)) | `publish_plan.md`, the Evaluation lead's comment, `teams/10-post-training/docs/post_training_plan_v1.md`, `teams/10-post-training/chat-format/chat_format_v0.md` | Post-training: yes for the text ([comment on #1053](https://github.com/theschoolofai/era-v5-lab/pull/1053#issuecomment-7282068659)) and for the edits ([comment on #1097](https://github.com/theschoolofai/era-v5-lab/pull/1097#issuecomment-7282775778)). Release: yes (the Release lead wrote this draft) |
| Post-training, and Alignment | Post-training | yes, from the Post-training lead ([comment on #1053](https://github.com/theschoolofai/era-v5-lab/pull/1053#issuecomment-7282068659)). Release made four kinds of style edit. One long sentence is split (style rule 1), and a range says "to" (style rule 2). A semicolon is a full stop, and three short forms are written in full (style rule 10). One sentence names a part of the model. It is now a placeholder for TSAI at the end of Post-training. No public draft states model design detail before TSAI publishes it ([TSAI review on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7257191448)). The lead gave the OK on the edits ([comment on #1097](https://github.com/theschoolofai/era-v5-lab/pull/1097#issuecomment-7282775778)) | `teams/10-post-training/docs/post_training_plan_v1.md`, `teams/10-post-training/sft/eval_v1.md` | Post-training: yes for the text ([comment on #1053](https://github.com/theschoolofai/era-v5-lab/pull/1053#issuecomment-7282068659)) and for the edits ([comment on #1097](https://github.com/theschoolofai/era-v5-lab/pull/1097#issuecomment-7282775778)) |
| Monitoring | Monitoring | drafted by Release from Monitoring's files on main, for the Monitoring lead's OK. It names no machine and no person. Its only number is the 8% of Training data. Parts that describe the model design are left out ([TSAI review on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7257191448)). The dashboard link waits for Monitoring | the alarm rules in `teams/08-monitoring/alarms/README.md`; the alarm test on the log of dry run 2, `teams/08-monitoring/alarms/replay_dryrun2_all_alarms.log` ([#990](https://github.com/theschoolofai/era-v5-lab/pull/990)); the two dashboards in `teams/08-monitoring/grafana/README.md` and `teams/08-monitoring/docs/dashboard_content_decisions_w4.md` | Monitoring: pending |
| Limitations and risks, and What this card does not claim | Evaluation, Release | the Release part: yes, drafted by Release from the sections of this card. The Evaluation part: the last two items of What this card does not claim are the Evaluation lead's text, word for word ([comment on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7254919464)). TSAI asked for one fix in them: "19 benchmarks and Team 5's held-out set" in place of "20 benchmarks" ([TSAI review on #1024](https://github.com/theschoolofai/era-v5-lab/pull/1024#pullrequestreview-6104375986)). What the model gets wrong stays a placeholder. It needs the main run's evaluation. On 9 Dec 2026, Release added the main-run item of Limitations and risks. It also changed the benchmark item of What this card does not claim. Both follow TSAI's decisions ([#1392](https://github.com/theschoolofai/era-v5-lab/pull/1392), [#1582](https://github.com/theschoolofai/era-v5-lab/pull/1582)) | the sections named in brackets; `updates/gate4.md` for the dry run. The set: `teams/09-evaluation/fingerprints/v2/`, 19 benchmarks and `heldout_g5_v1` | Evaluation: yes ([comment on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7254919464)). Release: yes (the Release lead wrote this draft). The main-run changes: yes, from the Data A lead ([comment on #1721](https://github.com/theschoolofai/era-v5-lab/pull/1721#issuecomment-7557772794)) and the Evaluation lead ([comment on #1721](https://github.com/theschoolofai/era-v5-lab/pull/1721#issuecomment-7558696184)) |
| Safety evaluation | Evaluation | yes, drafted by Release from Evaluation's test list ([#1308](https://github.com/theschoolofai/era-v5-lab/pull/1308)), which Evaluation wrote for this section. Its dates are from the Evaluation lead ([comment on #878](https://github.com/theschoolofai/era-v5-lab/pull/878#issuecomment-7236006708)). The use of IndicSafe is TSAI's licence ruling ([review of #1308](https://github.com/theschoolofai/era-v5-lab/pull/1308#pullrequestreview-6199133049)). It names no person. The results wait for the run on the chat model. Open for Evaluation: the rows of IndicSafe and XSTest in the licence table (the test list, Before the run). Open for Post-training: whether the fine-tuning mix has a safety share. After TSAI's review, the 41-row set is "Team 10's safety set", as in the test list, and the English set notes its 497 different prompts | `teams/09-evaluation/results/safety_test_list.md` ([#1308](https://github.com/theschoolofai/era-v5-lab/pull/1308)); the papers of IndicSafe, XSTest and Qwen3Guard | Evaluation: yes for the scope ([comment on #878](https://github.com/theschoolofai/era-v5-lab/pull/878#issuecomment-7236006708)). The text: yes ([comment on #1436](https://github.com/theschoolofai/era-v5-lab/pull/1436#issuecomment-7431737135)). TSAI: approved ([review of #1436](https://github.com/theschoolofai/era-v5-lab/pull/1436#pullrequestreview-6199579030)) |
| Sources | Release | yes, drafted by Release: the main source file of each section, and the two papers that the card cites. A Team 11 member added the SWE-rebench paper, and a link for each dataset that the card names, on 1 Dec 2026. Each link is the one in `licence_table.md`. Each paper link opens the paper of its name. Open for Post-training: the Nemotron-CC link gives "401" to a reader who is not signed in to Hugging Face. The MegaMath link now forwards to `IFM/MegaMath` | the review record rows above; `teams/10-post-training/licences/licence_table.md` | Release: yes for the first draft (the Release lead wrote it). The added links: pending. The lines of 9 Dec 2026 on the November batch job and the main run's sources: Data A pending |
| Training | Performance, Architecture | yes, drafted by Release from TSAI's run record of dry run 2, at TSAI's request (closure list, 4 Dec 2026). Each number is from the run record, and TSAI approves them on this pull request. It names no hardware and no person. It gives no part of the model design, such as its size, and no time on a GPU. The 16,384 token positions of a step show the length of a sequence, so TSAI may hold that number back. The record of the main run replaces dry run 2. Two edits after the Performance review. The padding sentence now says only what `manifest.json` says (`token_budget_note`). The last checkpoint came about 6 minutes after the one before it (`commits.jsonl`) | `teams/05-architecture/results/dryrun2-1234/`: `manifest.json`, `summary.json`, `metrics.jsonl`, `commits.jsonl` ([#869](https://github.com/theschoolofai/era-v5-lab/pull/869)) | Performance: yes, but not for the 16,384 positions, which TSAI decides ([comment on #1395](https://github.com/theschoolofai/era-v5-lab/pull/1395#issuecomment-7419046065)). Architecture: pending |
| Training infrastructure | Infrastructure | yes, drafted by Release from Infrastructure's files on main, at the request of the Infrastructure lead. It names no hardware and no number. The tests ran on a small test model, and the main run uses one process today ([TSAI review on #1135](https://github.com/theschoolofai/era-v5-lab/pull/1135)). The restart rule is TSAI's ruling of 30 Nov, as `teams/07-infrastructure/results/lab5_evidence.md` records it | `teams/07-infrastructure/results/lab5_evidence.md`; [#899](https://github.com/theschoolofai/era-v5-lab/pull/899), [#1020](https://github.com/theschoolofai/era-v5-lab/pull/1020), [#1080](https://github.com/theschoolofai/era-v5-lab/pull/1080) | Infrastructure: yes ([comment on #1135](https://github.com/theschoolofai/era-v5-lab/pull/1135#issuecomment-7302269260)) |
| Every other section | the owner team in `model_card_outline.md` | no | waiting for the owner team | no |

- [x] `check_style.py` gives 0 errors
- [ ] Every number in the text has TSAI approval
- [ ] The text names teams only, and no person
- [ ] Nothing from the internal list in `public_internal.md`
- [ ] No `waiting for` placeholder left in the text
- [ ] The size sentence in the Overview gives the size that TSAI approved
- [ ] A team member commented on this pull request
- [ ] TSAI approved on: [DD Mon YYYY]
- [ ] Merged after TSAI approved
