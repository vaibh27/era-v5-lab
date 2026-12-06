# Special-token text in the sample v0 packs (Team 3's #1470 finding)

Ask (G1, 5 Dec): the literal text `<think>`, `</think>` and `<tool_call>` in an ordinary document encodes to the special
ids 128512, 128601 and 130174; `verify_shards.special_ids()` counts every special added token as not allowed inside a
document, and the writer does not turn off special-token splitting, so such a document is rejected, not written. Count
the affected documents in the sample v0 packs; TSAI then decides between encoding ordinary text with special-token
splitting off, escaping the tags upstream, or accepting the loss.

## Result

All 38 sample v0 packs (the week-1 pack files: `Part_1`, `Part_2` and `Heldout` of each, 86 files, 1,444,766 documents,
raw text before cleaning), checked against **every** special added token of the release tokenizer (356), not only the
three:

| | Documents |
|---|---:|
| All | 1,444,766 |
| With any special tag | **10** (0.0007%), all train |
| `code-python` | 9 (of 74,943 train) |
| `cadj-notebooks` | 1 (of 15,563 train) |
| `<\|endoftext\|>` | 10 |
| `<\|pad\|>` | 2 (both also hold `<\|endoftext\|>`) |
| `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<\|im_start\|>`, any other special tag | 0 |

Each affected document, encoded with the release tokenizer as the writer encodes (`add_special_tokens=False`, special
tokens split), holds special ids inside it: 130822 in all 10, 130726 in 2 (`special_tags_sample_v0.json`, `affected`:
file, doc_id, tags, ids).

## Two notes for the decision

- **`<|endoftext|>` encodes to 130822, the EOS id.** With special-token splitting on, a document containing that text
  would hold an end-of-document token in its middle; `verify_shards` refuses it, so today it is lost, not split.
- **Sample v0 has no reasoning-trace packs.** The first-1T sources that carry `<think>` and `<tool_call>` (reasoning
  code and math: OPC annealing, Swallow, Nemotron) are not in it, so their count is not measured here. The script runs on
  any folder of `<pack>/<folder>/*.parquet` files with a `doc_id` and a `text` column.

## Inputs

- The week-1 pack files (sample v0): 86 Parquet files; sha256 of their sorted `sha256sum` listing
  `59c8170cca2c4d1a57d2775df214a9d6aa1e6f111a8fe2d362cdbbd2dd1858ef`. Raw text: the cleaner runs before encoding, so the
  count after cleaning can differ slightly.
- `teams/03-tokenizer/release/tokenizer.json`, sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`
  (the pin of the shards stage). 356 special added tokens: 9 below the reserved block (`<|end_of_text|>`, `<think>`,
  `</think>`, `<|response|>`, `<|context|>`, `<|im_start|>`, `<|newline|>`, `<tool_call>`, `</tool_call>`) and the block
  130725 to 131071 (`<|endoftext|>` is 130822, `<|pad|>` 130726).

## Command

    python3 count_special.py <week-1 packs dir> teams/03-tokenizer/release/tokenizer.json <out dir>

One JSON per file in `<out dir>` (resumable); `special_tags_sample_v0.json` gathers them. IDs and counts only, no text.
Run on a Linux VM, CPU, Python 3.12.16, pyarrow 23.0.1, tokenizers 0.23.1: about 2 minutes for the 86 files.
