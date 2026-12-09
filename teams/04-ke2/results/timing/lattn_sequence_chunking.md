# Sequence-chunked layer-attention prototype

## Problem and hypothesis

The #1439 checkpoint comparison measures retained memory. It does not reduce
the temporary peak inside one `lattn_mix` call. That peak includes a stacked
`[batch, sequence, depth, width]` tensor, so at sequence length 8,192 it can
exhaust memory even when earlier blocks are recomputed.

The prototype calls the pinned layer-attention mix on contiguous sequence
chunks. The pinned mix normalizes and reduces over width and depth, not across
sequence positions, so each position has the same mathematical computation.
Chunking bounds the stack created by one call to
`[batch, chunk_size, depth, width]`. Inputs, final output, and other model
activations still span the full sequence. Optional per-chunk checkpointing
recomputes those chunks in backward; it is independently switchable so its
memory and speed effect can be measured separately from chunking.

## Interface

`teams/04-ke2/src/timing/chunked_lattn.py` provides
`chunked_lattn_mix(x, deltas, reference_mix, chunk_size, *, n_heads,
per_slice_norm, recompute)`. It accepts the reference mix as a callback and
does not copy or alter the production `lattn.py` implementation. The callback
must be sequence-position independent.

Follow-up (b89488af): `n_heads`, `per_slice_norm` and `recompute` are
keyword-only with no default (TSAI, 6 Dec). Each tensor is split once with
`torch.split` instead of sliced per chunk: a slice per chunk gave a
`SliceBackward0` per chunk and delta, each building a full-size zero gradient
in the backward.

## CPU correctness checks

The test suite covers sequence length 65 with chunk sizes 1, 7, 64, and 80;
single and four heads; both normalization modes; FP32, FP64, BF16; checkpoint
on/off; outputs and gradients; invalid shapes and empty sequences.

Command:

```bash
PYTHONPATH=teams/04-ke2/src python -m pytest teams/04-ke2/tests/test_chunked_lattn.py -q
```

Result: `74 passed in 2.41s` on CPU with PyTorch 2.15.0.

Ruff check command:

```bash
python -m ruff check teams/04-ke2/src/timing/chunked_lattn.py teams/04-ke2/tests/test_chunked_lattn.py
```

Result: `All checks passed!`.

## CUDA comparison

Measured at the three #1526 R1 stages, bf16, chunk sizes 512, 1024 and 2048,
every arm in its own process under the 90% cap: see
[`r1_lattn_chunked/README.md`](r1_lattn_chunked/README.md) (code b89488af).
On that card and at those shapes:

- chunking alone lowered the peak (s4096: 8,433 to 5,917 MiB at chunk 512)
  with the summed time within 5% of the unchunked arm, and made s8192 fit,
  where the unchunked arm runs out of memory;
- checkpointing each chunk lowered the peak further (s8192, chunk 512: 6,416
  MiB) and added 28% to 30% to the summed time;
- the output and every gradient of the deepest block were bit-equal to the
  unchunked arm's at s4096 and w2048_s2048_r4. At s8192 the unchunked arm
  fits up to block 17, and there they were bit-equal too (26458f63).

The #1526 results remain the baseline.
