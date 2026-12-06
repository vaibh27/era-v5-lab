# Special tags in text that Team 9 encodes (T09 R2)

Team 3's #1470 note: a text that contains the literal `<|endoftext|>`, `<think>` or `<tool_call>` encodes to the
special id, also with `add_special_tokens=False`. That flag only controls the post-processor, not the added tokens found
in the text. TSAI ruled on 5 Dec (G1, 17:19) that this splitting stays on, as in the shard writer, and that the verifier
rejects documents with special text. So there is no switch. This file lists every place in Team 9 that encodes text.
`tests/test_special_tags.py` shows with made-up text that each one keeps the splitting, and fails if a new encode call
appears that is not listed here.

p1536 (frozen tokenizer): `<|endoftext|>` 130822 (the production EOS), `<think>` 128512, `<tool_call>` 130174, and
`<|end_of_text|>` 36 are one id each. It has no BOS/EOS template (its post-processor is ByteLevel, which adds no tokens), so
the default call and `add_special_tokens=False` give the same ids.

## Where text is encoded

| File | Call | What it does with the tags |
|---|---|---|
| `harness_lab/lm_eval_lab.py` (`LabLM._encode_many`) | `encode_batch(..., add_special_tokens=False)` | Tags split. This is the lm-eval path of every lab checkpoint. |
| `harness_lab/minibench_gguf.py` (`FixedTokensLM.token_ids`) | `encode_batch(..., add_special_tokens=False)` | Tags split, the same ids as the native scorer. This path carries the Indic generation tasks (`igb_*_gen`, gold text). |
| `harness_lab/minibench_lab.py` (code and label tasks) | `art.encode(...)` | Team 5's `Artifacts.encode`, below. Tags split. |
| `harness_lab/tokenizer_units.py` (`ntokens`, `measure`) | `encode(..., add_special_tokens=False)` | Tags split; they count as one token each. |
| `harness_lab/heldout_lengths.py` | `encode(..., add_special_tokens=False)` | Tags split. |
| `data_plan/eval_data_plan.py` | `encode_batch_fast(..., add_special_tokens=False)` | Tags split; token counts only. |
| `harness_lab/verify_bpb_scorer.py` | `encode(text, add_special_tokens=False)` | Tags split. Set to `False` after TSAI's #1483 review, so a BOS template added to the tokenizer later cannot put a start token into the scored ids. p1536 has no BOS/EOS template, so the ids are the same as with the old default call. |
| `05-architecture/harness/week2/artifacts.py` (`Artifacts.encode`) | `tokenizer.encode(text, add_special_tokens=False)` | Team 5's file, not ours. It then checks the ids rebuild the exact text from the byte table. `minibench_lab.py` calls it directly; `val_bpb.py` reaches it through Team 5's `DocumentWindows` (`data.py` calls `artifacts.encode`). |
| `harness_code_indic/run_codegen.py`, `codegen_2023_protocol.py` | `encode(PROBE, add_special_tokens=False)` and the HF tokenizer's default | The CodeGen 2023 protocol with its own HF tokenizers, not p1536. Not part of the lab scorers. |

The Indic generation loader (`minibench_items.py`) does not encode. It builds the text, and the scorers above encode
it. None of the three tags, nor `<|end_of_text|>`, occurs in the 8 IndicGenBench files at the pinned commit (counted on
the raw files, 0 each), so the tags cannot reach those prompts or answers.

## What the test checks

- The three tags are single ids with and without the flag, and none falls back to `[UNK]`.
- `encode`, `encode_batch` and `encode_batch_fast`, the three call forms in the code, give the same ids.
- `tokenizer_units.ntokens`, `FixedTokensLM.token_ids` and `LabLM._encode_many` return the split ids (the last two need
  `lm_eval` and `torch`, as the scorers do).
- A tokenizer with a BOS template adds a start or end token only on the default call.
- `verify_bpb_scorer.independent_bpb` (run with a stand-in model, `tests/test_bpb_scorer_no_added_specials.py`) scores the ids without a start token, also for a tokenizer with a BOS template, and with the real p1536 the ids equal the default call's.
- With `MINIBENCH_TOKENIZER` set, the real p1536 splits the tags and adds no start or end token (its post-processor is ByteLevel).
- Every tokenizer encode call in the Team 9 folder and in Team 5's `Artifacts.encode` is in the list above. Only `harness_code_indic/compare.py` (it uses a 3.12 f-string) may be skipped, and only on Python older than 3.12; any other file that does not parse fails.
