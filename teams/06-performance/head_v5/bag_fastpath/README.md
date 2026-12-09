# TST bag identity lookup

For identity codec matrices, `forward_bags` can form its byte-position lookup by rearranging the projection weights. Other codecs and compiled execution use the existing contractions. The identity decision is cached and recomputed if either codec buffer changes or is replaced.

## Basis

The `onehot8192` codec uses identity byte and position matrices, as described in `teams/04-ke2/output_shape.md`. TST bag inputs average token embeddings as described in section 3.1 of [Efficient Pre-Training with Token Superposition](https://arxiv.org/abs/2605.06546).

## Gradient coverage

Run `python teams/06-performance/head_v5/bag_fastpath/gradient_coverage.py`. Both the identity path and fallback report `projection.weight: nonzero` with and without the optional residual. With the residual enabled both also report `res_w2.weight: nonzero` and `res_w1.weight: zero`. The latter is expected at initialization because `res_w2` is initialized to zero. No trainable parameter has a `None` gradient in these runs.

Run the CPU checks from the repository root:

```sh
python -m pytest -q teams/06-performance/head_v5/bag_fastpath/test_bags.py
```

The Colab notebook contains the reference, proposal and benchmark used for `bag-finished-results.json`, with subsequent output anonymization. The checked-in implementation subsequently received a comment about non-finite weights; its executable code is unchanged. Select a CUDA runtime and run all cells. It compares synthetic bags with an identity or changed codec, checks exact output and projection-gradient parity, alternates execution order and records ten samples after three warm-ups. The stored JSON substitutes generic hardware and CUDA-version descriptions. The codec check was already cached before timing; these are component forward-and-backward times, not full model steps. BF16 denotes parameter storage; the lookup calculation is FP32.

The original run's script is embedded in `bag_finished_colab.ipynb` at the PR #1551 merge commit and is identified by the JSON hash. The current notebook and `colab_finished.py` were subsequently updated to write generic hardware and CUDA-version descriptions; their benchmark computation is unchanged. New runs record the updated script hash.

On a GPU, with torch 2.14.1, the identity cases were:

| dtype | width | bags of up to 16 | reference ms | proposal ms | peak allocated MiB, reference / proposal |
|---|---:|---:|---:|---:|---:|
| fp32 | 128 | 64 | 2.553 | 1.631 | 37.67 / 34.52 |
| fp32 | 512 | 512 | 7.528 | 5.341 | 99.03 / 98.77 |
| bf16 | 128 | 64 | 4.059 | 2.408 | 37.65 / 30.38 |
| bf16 | 512 | 512 | 6.850 | 5.181 | 98.35 / 83.13 |

The nonidentity fallback and identity cases passed exact output and projection-gradient parity in all eight runs. GPU peak allocation includes the process baseline. Initial identity detection, post-mutation CUDA behavior, residual-path parity and end-to-end training performance are not measured by this run.

The direct lookup can differ from the einsum path if projection weights contain NaN or Inf: multiplying non-finite values by zero in an einsum can propagate NaNs.

## Width 4096 follow-up

`bag_width4096_colab.ipynb` and `bag-width4096-results.json` contain a separate run on a GPU at width 4096 and 64 synthetic bags of up to 16 tokens. With FP32 storage, the reference and fast path took 38.40 and 25.55 ms, with peak allocations of 658.64 and 547.97 MiB. With BF16 storage, they took 39.38 and 27.25 ms, with peaks of 658.13 and 418.06 MiB. Identity and nonidentity cases matched outputs and projection gradients bitwise. These are warmed-cache component measurements, not full-step results; the BF16 lookup calculation is FP32. The stored JSON substitutes generic hardware and CUDA-version descriptions.

The JSON's `script_sha256` identifies the original run script at commit `81af307`. The checked-in script and notebook were subsequently updated to write `a GPU` in place of device and CUDA-version details; the measured computation is unchanged. New runs record the updated script hash.
