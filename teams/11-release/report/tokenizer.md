# Run report: Tokenizer (first draft)

**Date:** 10 Dec 2026
**Owner of this section:** Tokenizer
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## Tokenizer

A tokenizer turns text into token IDs, the numbers that the model reads and writes.
The Tokenizer team built the lab's tokenizer, checked it and published it for the other teams.
TSAI froze the tokenizer p1536 for training.
This section says how the team built p1536, why TSAI chose it and how the team checked it.

### Where the team started

The team started from BrahmicTokenizer-131K, a tokenizer that The School of AI published before this lab.
It is a byte-level BPE tokenizer in the format of the Hugging Face `tokenizers` library.
Byte-level means that any text can be encoded, because every byte has a token of its own.
The team first rebuilt the measurements of BrahmicTokenizer-131K and matched them exactly ([#72](https://github.com/theschoolofai/era-v5-lab/pull/72)).
It then named the reserved slots for special tokens ([#107](https://github.com/theschoolofai/era-v5-lab/pull/107)).
A special token marks a role, such as the end of a document or the start of a chat turn.
The team also listed the weak spots of the base tokenizer, language by language ([#145](https://github.com/theschoolofai/era-v5-lab/pull/145)).

The team measured a tokenizer by its fertility, the number of tokens per word.
Fewer tokens per word means that the model sees more text for the same compute.
The main test set was FLORES-200, a public set of the same sentences in many languages.
For code, the team counted tokens per character on HumanEval and MBPP.

The team set a pass bar for its candidates ([#276](https://github.com/theschoolofai/era-v5-lab/pull/276)).
A candidate passes if it needs fewer tokens than BrahmicTokenizer-131K on the mean of the Indian languages.
It must also be at most [number: waiting for TSAI] worse on English, HumanEval and MBPP.

### The candidates C1, C2 and C3

The team built three candidates in steps ([#166](https://github.com/theschoolofai/era-v5-lab/pull/166), [#183](https://github.com/theschoolofai/era-v5-lab/pull/183), [#195](https://github.com/theschoolofai/era-v5-lab/pull/195)).

- C1 replaced base tokens that never appeared in a usage check with English and code tokens from o200k_base.
  o200k_base is a published tokenizer for English and code.
- C2 also set a budget of merges for each Indian script.
  The team chose the budgets on held-out FineWeb-2 text, not on FLORES-200.
- C3 also added a normaliser ([#134](https://github.com/theschoolofai/era-v5-lab/pull/134)).
  The normaliser applies Unicode NFC, and it joins the old form of some Malayalam letters and some Bengali and Gurmukhi letters into one form.
  So one letter always gives the same tokens.

The team trained all three with a fixed text mix for each script, from the lab's tokenizer sample and other text pinned by hash.
All three passed the bar, and C3 had the best mean on the Indian languages.
At Gate 2, TSAI froze C3, with the end-of-document token `<|endoftext|>` at id 130822 ([#340](https://github.com/theschoolofai/era-v5-lab/pull/340), [#407](https://github.com/theschoolofai/era-v5-lab/pull/407)).
TSAI also ran a job that built C3 again from the pinned inputs, and the new file was byte for byte the same ([#218](https://github.com/theschoolofai/era-v5-lab/pull/218)).

### How p1536 replaced C3

After Gate 2, the team tested one more idea ([#414](https://github.com/theschoolofai/era-v5-lab/pull/414)).
It took more of the o200k_base tokens that the English and code text never used.
It gave their IDs to extra merges for each Indian script, added after the merges of C3.
The candidate p1536 adds [number: waiting for TSAI] merges per script.

The team chose the size by a written rule.
The rule used held-out FineWeb-2 text and half of the held-out text of the tokenizer sample. It did not read FLORES-200.
A size was eligible if no Indian language got worse than C3, and English and code stayed within the bar.
The team chose the largest eligible size.

The special tokens of p1536 keep the IDs that they had in C3, so `<|endoftext|>` is still 130822.
The tokens of the Indian scripts that C3 had also keep their IDs.
Only the IDs that held the removed o200k_base tokens changed.
So token IDs made with C3 are not p1536 IDs for Indian-language text, and the two must not be mixed.

On FLORES-200, p1536 passed the bar ([#436](https://github.com/theschoolofai/era-v5-lab/pull/436)).
Its mean on the Indian languages is [number: waiting for TSAI] against BrahmicTokenizer-131K, where C3 had [number: waiting for TSAI].
English, HumanEval and MBPP stayed within the bar.

TSAI chose p1536 in place of C3. The Gate 3 update records this decision.
The team published p1536 and moved C3 to an archive ([#504](https://github.com/theschoolofai/era-v5-lab/pull/504)).
A build of p1536 from the pinned inputs, with no network, gave the same file byte for byte.
The sha256 of the frozen file is `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`.
Data A's shard writer and the release tests refuse a file with any other hash.

### How the team published the tokenizer

The release folder `teams/03-tokenizer/release/` holds the tokenizer and the files around it.

- `SHA256SUMS` and `verify_release.py` check a copy of the tokenizer and the files that it needs.
- `SPECIAL_TOKENS.md` lists every special token with its ID, its role and the team that uses it ([#407](https://github.com/theschoolofai/era-v5-lab/pull/407), [#873](https://github.com/theschoolofai/era-v5-lab/pull/873)).
- The configuration files name the token roles, so the `transformers` library loads the tokenizer the same way for every team.
- The tokenizer card describes the tokenizer for its users ([#446](https://github.com/theschoolofai/era-v5-lab/pull/446), [#507](https://github.com/theschoolofai/era-v5-lab/pull/507)).

At first the file was too large for the repository rules, so the team published a public download link ([#700](https://github.com/theschoolofai/era-v5-lab/pull/700)).
Later the file went into the repository with a test that checks its hash ([#1292](https://github.com/theschoolofai/era-v5-lab/pull/1292)).

### How the team checked the frozen tokenizer

The team checked one rule above all: decoding the tokens of a text gives the text back.
The rule compares against the normalised text, because the normaliser is part of the tokenizer.

- **Round trip on the training files.** The team decoded documents from the first token shards that TSAI made with p1536 ([#658](https://github.com/theschoolofai/era-v5-lab/pull/658)).
  Every document ended with one end-of-document token and had no other special token inside.
  Every document gave the same IDs when the team encoded its text again. No document failed.
- **Determinism.** Data A's shard writer ran twice on the same text, once on one thread and once on all cores ([#874](https://github.com/theschoolofai/era-v5-lab/pull/874)).
  Both runs wrote identical files, and a p1536 built again from the pinned inputs gave the same files.
  The writer refused a tokenizer file with any other hash, including C3 and a copy of p1536 with one extra newline.
- **Special tokens.** Each special token encodes to one ID, its own ([#873](https://github.com/theschoolofai/era-v5-lab/pull/873)).
  Ordinary text and look-alike strings gave no special token.
- **The encoder of the training pipeline.** The team ran these checks on the encoder that the pipeline uses.
  It used fixed test cases first and then real documents ([#1470](https://github.com/theschoolofai/era-v5-lab/pull/1470), [#1478](https://github.com/theschoolofai/era-v5-lab/pull/1478)).
  The checks covered the round trip, determinism across threads and processes, and the special tokens. All passed.
- **The held-out set.** Every document of Architecture's held-out set made the round trip through p1536 ([#1468](https://github.com/theschoolofai/era-v5-lab/pull/1468)).
  The team's counts per slice matched Evaluation's counts exactly.

The checks found one case that the pipeline must handle.
Web and code text sometimes holds the literal text of a special token.
The tokenizer turns that text into the special token.
Data A's shard writer leaves out any document that has a special token inside it, and it counts each one ([#874](https://github.com/theschoolofai/era-v5-lab/pull/874)).

### The chat format

The lab's chat format marks each turn, each tool call and each reasoning span with a special token.
Post-training is the team that tunes the model after pre-training, and it owns the chat format.
The Tokenizer team checked the format with Post-training and Quantization ([#642](https://github.com/theschoolofai/era-v5-lab/pull/642)).

- Each chat marker is one special token with the ID that Post-training set, both in training and when vLLM loads the tokenizer.
  vLLM is a published library for serving models.
- The stock parsers of vLLM did not find these markers. So serving needs a parser for the lab's markers.
- The release files hold Post-training's chat template, so a server needs no separate template file ([#686](https://github.com/theschoolofai/era-v5-lab/pull/686)).
  The team updated the template when Post-training changed it ([#1088](https://github.com/theschoolofai/era-v5-lab/pull/1088)).
- Generation stops at the end of a chat turn or at the end-of-document token ([#686](https://github.com/theschoolofai/era-v5-lab/pull/686)).
- A test with Post-training renders conversations, encodes them, decodes them and parses them again ([#1345](https://github.com/theschoolofai/era-v5-lab/pull/1345)).
  It runs again whenever the tokenizer file changes.

### Encoding speed

The team measured how fast one CPU core encodes text with p1536 ([#505](https://github.com/theschoolofai/era-v5-lab/pull/505), [#1384](https://github.com/theschoolofai/era-v5-lab/pull/1384), [#1400](https://github.com/theschoolofai/era-v5-lab/pull/1400)).
The last measurement used public text in five lanes: code, mathematics, English, science and Indian languages.
One core encoded [number: waiting for TSAI] MB per second, depending on the lane.
Members of other teams, on rotation in the Tokenizer team, compared the speed of p1536 with that of BrahmicTokenizer-131K ([#516](https://github.com/theschoolofai/era-v5-lab/pull/516), [#561](https://github.com/theschoolofai/era-v5-lab/pull/561)).

### Checks on the dictionary of the main run

[text: waiting for TSAI. What the dictionary of the main run is, and how it relates to p1536]

The Tokenizer team wrote checks for the dictionary, its byte table and its encoder before the files were public ([#1481](https://github.com/theschoolofai/era-v5-lab/pull/1481), [#1494](https://github.com/theschoolofai/era-v5-lab/pull/1494), [#1509](https://github.com/theschoolofai/era-v5-lab/pull/1509), [#1581](https://github.com/theschoolofai/era-v5-lab/pull/1581)).
When the files were released, the team ran the checks on them ([#1707](https://github.com/theschoolofai/era-v5-lab/pull/1707), [#1722](https://github.com/theschoolofai/era-v5-lab/pull/1722)).
The checks compare each file with its pinned hash, test the round trip on real documents and test determinism. No check failed.
The team also wrote a guide and a script that run all the checks on a released package in order ([#1753](https://github.com/theschoolofai/era-v5-lab/pull/1753)).

### Work for other teams

- Architecture got the token counts of p1536 on the text that p1536 was built from, with their sources ([#719](https://github.com/theschoolofai/era-v5-lab/pull/719)).
- Evaluation got a comparison of p1536 with published tokenizers on FLORES-200 ([#876](https://github.com/theschoolofai/era-v5-lab/pull/876)).
  FLORES-200 was used only to report on p1536 there, not to choose it.

### Experiments for Capstone Lab 5

For Capstone Lab 5, the Tokenizer team built its own lists of units and compared them with p1536 ([#887](https://github.com/theschoolofai/era-v5-lab/pull/887), [#977](https://github.com/theschoolofai/era-v5-lab/pull/977), [#939](https://github.com/theschoolofai/era-v5-lab/pull/939)).
With KE2, it proposed a list of longer units on top of p1536 ([#924](https://github.com/theschoolofai/era-v5-lab/pull/924)).
Some of these runs used public text in place of the lab's tokenizer sample, and the results say so.
TSAI keeps the list of new results, because unpublished work stays internal.
[text: waiting for TSAI, the results that TSAI publishes]

### What this section cannot tell

- FLORES-200 did not choose p1536, but the team used it to compare C1, C2 and C3. So it is not a fully unseen test for this family of tokenizers.
- The round trip gives back the normalised text, not always the raw text. Tools that skip the normaliser can give other IDs on such text.
  Quantization tested the GGUF file format on C3, which has the same normaliser. The IDs matched once the normaliser ran first, apart from one known difference in how text is split ([#427](https://github.com/theschoolofai/era-v5-lab/pull/427)).
- The tokenizer sample had no Punjabi or Assamese text, so the merges for those scripts come from other text. Sanskrit was not in the training text of p1536.
- The team removed o200k_base tokens by their use in English and code text. So French, German, Spanish, Russian, Chinese, Japanese and Korean need more tokens with p1536 than with o200k_base ([#876](https://github.com/theschoolofai/era-v5-lab/pull/876)).
- The speed depends on the CPU. The last measurement used public text, not the lab's training text.

---

## Review record (remove this section before publishing)

This record is public, like the rest of the pull request. Put only public facts in it: yes or no, and links to
public pull requests. Never link to the CAP chat.

How to fill it:

1. Tokenizer writes the section, or sends the text to Release.
2. Release edits for style only, and sends the edit back.
3. The Tokenizer lead gives an OK in a pull request comment.
4. Write `[number: waiting for TSAI]` for any number that TSAI has not approved.
5. Run `python teams/11-release/style/check_style.py <this file> --numbers` and clear every error.
6. TSAI approves and merges this pull request.

| Part | Owner team | Source | Lead OK |
|---|---|---|---|
| Where the team started | Tokenizer | `teams/03-tokenizer/COMPARE.md`, [#72](https://github.com/theschoolofai/era-v5-lab/pull/72), [#107](https://github.com/theschoolofai/era-v5-lab/pull/107), [#145](https://github.com/theschoolofai/era-v5-lab/pull/145), [#276](https://github.com/theschoolofai/era-v5-lab/pull/276) | Tokenizer: yes |
| The candidates C1, C2 and C3 | Tokenizer | `updates/gate2.md`, `teams/03-tokenizer/freeze_report.md`, [#134](https://github.com/theschoolofai/era-v5-lab/pull/134), [#166](https://github.com/theschoolofai/era-v5-lab/pull/166), [#183](https://github.com/theschoolofai/era-v5-lab/pull/183), [#195](https://github.com/theschoolofai/era-v5-lab/pull/195), [#218](https://github.com/theschoolofai/era-v5-lab/pull/218), [#340](https://github.com/theschoolofai/era-v5-lab/pull/340), [#407](https://github.com/theschoolofai/era-v5-lab/pull/407) | Tokenizer: yes |
| How p1536 replaced C3 | Tokenizer | `updates/gate3.md`, `teams/03-tokenizer/release/README.md`, `teams/03-tokenizer/jobs/2026-11-16-p1536-rebuild.log`, [#414](https://github.com/theschoolofai/era-v5-lab/pull/414), [#436](https://github.com/theschoolofai/era-v5-lab/pull/436), [#504](https://github.com/theschoolofai/era-v5-lab/pull/504) | Tokenizer: yes |
| How the team published the tokenizer | Tokenizer | [#446](https://github.com/theschoolofai/era-v5-lab/pull/446), [#507](https://github.com/theschoolofai/era-v5-lab/pull/507), [#700](https://github.com/theschoolofai/era-v5-lab/pull/700), [#873](https://github.com/theschoolofai/era-v5-lab/pull/873), [#1292](https://github.com/theschoolofai/era-v5-lab/pull/1292) | Tokenizer: yes |
| How the team checked the frozen tokenizer | Tokenizer | `updates/gate4.md`, [#658](https://github.com/theschoolofai/era-v5-lab/pull/658), [#874](https://github.com/theschoolofai/era-v5-lab/pull/874), [#873](https://github.com/theschoolofai/era-v5-lab/pull/873), [#1468](https://github.com/theschoolofai/era-v5-lab/pull/1468), [#1470](https://github.com/theschoolofai/era-v5-lab/pull/1470), [#1478](https://github.com/theschoolofai/era-v5-lab/pull/1478) | Tokenizer: yes |
| The chat format | Tokenizer, with Post-training and Quantization | [#642](https://github.com/theschoolofai/era-v5-lab/pull/642), [#686](https://github.com/theschoolofai/era-v5-lab/pull/686), [#1088](https://github.com/theschoolofai/era-v5-lab/pull/1088), [#1345](https://github.com/theschoolofai/era-v5-lab/pull/1345) | Tokenizer: yes |
| Encoding speed | Tokenizer | `teams/03-tokenizer/speed_r2/README.md`, [#505](https://github.com/theschoolofai/era-v5-lab/pull/505), [#516](https://github.com/theschoolofai/era-v5-lab/pull/516), [#561](https://github.com/theschoolofai/era-v5-lab/pull/561), [#1384](https://github.com/theschoolofai/era-v5-lab/pull/1384), [#1400](https://github.com/theschoolofai/era-v5-lab/pull/1400) | Tokenizer: yes |
| Checks on the dictionary of the main run | Tokenizer | `teams/03-tokenizer/encoder_checks/`, [#1481](https://github.com/theschoolofai/era-v5-lab/pull/1481), [#1494](https://github.com/theschoolofai/era-v5-lab/pull/1494), [#1509](https://github.com/theschoolofai/era-v5-lab/pull/1509), [#1581](https://github.com/theschoolofai/era-v5-lab/pull/1581), [#1707](https://github.com/theschoolofai/era-v5-lab/pull/1707), [#1722](https://github.com/theschoolofai/era-v5-lab/pull/1722), [#1753](https://github.com/theschoolofai/era-v5-lab/pull/1753). The opening waits until TSAI publishes the model design | Tokenizer: yes |
| Work for other teams | Tokenizer | `updates/gate4.md`, [#719](https://github.com/theschoolofai/era-v5-lab/pull/719), [#876](https://github.com/theschoolofai/era-v5-lab/pull/876) | Tokenizer: yes |
| Experiments for Capstone Lab 5 | Tokenizer, with KE2 | [#887](https://github.com/theschoolofai/era-v5-lab/pull/887), [#924](https://github.com/theschoolofai/era-v5-lab/pull/924), [#939](https://github.com/theschoolofai/era-v5-lab/pull/939), [#977](https://github.com/theschoolofai/era-v5-lab/pull/977). Results wait for TSAI | Tokenizer: yes |
| What this section cannot tell | Tokenizer | `teams/03-tokenizer/TOKENIZER_CARD.md` (known limits), `teams/03-tokenizer/results/flores_task5_findings.md`, [#427](https://github.com/theschoolofai/era-v5-lab/pull/427) | Tokenizer: yes |

### Numbers for TSAI to approve

Each placeholder in the text stands for a number in the repository. TSAI approves it or leaves the placeholder.

| Placeholder | Value in the repository | Source |
|---|---|---|
| The pass bar on English, HumanEval and MBPP | at most 2% worse | `teams/03-tokenizer/COMPARE.md` ([#276](https://github.com/theschoolofai/era-v5-lab/pull/276)) |
| Extra merges per script in p1536 | 1,536 | `teams/03-tokenizer/COMPARE.md` ([#414](https://github.com/theschoolofai/era-v5-lab/pull/414)) |
| p1536, mean of the Indian languages on FLORES-200 against BrahmicTokenizer-131K | 24.81% fewer tokens per word | `teams/03-tokenizer/COMPARE.md` ([#436](https://github.com/theschoolofai/era-v5-lab/pull/436)) |
| C3, the same measure | 17.10% fewer tokens per word | `teams/03-tokenizer/freeze_report.md` ([#340](https://github.com/theschoolofai/era-v5-lab/pull/340)) |
| Encoding speed on one CPU core | about 1.2 to 2.6 MB per second | `teams/03-tokenizer/speed_r2/README.md` ([#1384](https://github.com/theschoolofai/era-v5-lab/pull/1384)) |

- [x] The text names teams only, and no person
- [x] The text states no model design detail
- [x] Every number is approved by TSAI, or reads `[number: waiting for TSAI]`
- [ ] A team member commented on this pull request
- [ ] TSAI approved this pull request
