#!/usr/bin/env python3
"""minibench_v1 on a Hugging Face folder served by vLLM: the bf16 baseline and the W8A16 run of the dry run 2 export (G12, T12 R1).

    python minibench_vllm.py --model-dir <hf export> --dtype bfloat16 --format vllm_bf16 --out bf16.json <Team 9's arguments>
    python minibench_vllm.py --model-dir <hf export> --dtype bfloat16 --quantization experts_int8 --format vllm_W8A16 --out w8a16.json <same arguments>
    python teams/09-evaluation/harness_lab/minibench_compare.py bf16.json w8a16.json

Team 9's arguments are those of minibench_gguf.py (--model-config --tokenizer --tokenizer-sha256 --byte-table --profile --cache ...; run with --help).
Everything but the model call is Team 9's: the items, Team 5's input token ids (BOS first, the byte table), the held-out windows, the scoring
(`score_items`, `heldout_scores`) and the sidecar format (`minibench_cont_v1`), so `minibench_compare.py` pairs the two files item by item. Only the
log-likelihood comes from vLLM: a sequence is given as token ids and vLLM's `prompt_logprobs=0` returns the log-probability of every prompt token
given the ones before it (computed in float32 from the model's logits, before any sampling transform); the last token of a continuation is not in the
input, so it is scored from the generation step, forced to that token with allowed_token_ids (so the model never sees more than its context).

--quantization experts_int8 is vLLM's online weight-only int8 for the MoE experts (activations stay bf16/fp16): the experts' weights are quantized per
output channel when the model is loaded, with no calibration data, and attention, the shared expert, the router, the embedding and the head stay in
bf16. It needs a GPU of compute capability 8.0 or higher; below that this script stops before loading (vLLM would refuse as well).
The export carries neither the head bias nor the logit softcap (no vLLM architecture has them); both runs lack them alike, so the comparison isolates
the quantization.
"""
from __future__ import annotations

import argparse, hashlib, json, math, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HARNESS = HERE.parents[1] / "09-evaluation" / "harness_lab"
sys.path.insert(0, str(HARNESS))

from minibench_gguf import FixedTokensLM, heldout_scores  # noqa: E402  Team 9's scorer
from minibench_items import json_bytes  # noqa: E402
from minibench_lab import MiniBenchmark, atomic_write, score_items, scorer_parser, software_versions, summarize  # noqa: E402


class VllmLM(FixedTokensLM):
    """Team 9's FixedTokensLM with vLLM as the model: same token handling and `loglikelihood` / `loglikelihood_tokens` (inherited).
    A job is `tokens` (the input, at most the context long) and `targets` (the last tokens of the sequence, which is `tokens` plus one more token):
    the targets that lie inside the input are scored from vLLM's `prompt_logprobs`; the last target is not in the input, so it is scored from the
    generation step: `allowed_token_ids=[target]` makes vLLM sample exactly that token and `logprobs=0` returns its raw log-probability. The model
    therefore never sees a sequence longer than its context. Sequences go to vLLM `batch` at a time."""

    def __init__(self, llm, artifacts, block_size, make_params, batch=8, vocab_size=None):
        self.llm, self.art, self.block_size, self.make_params, self.batch = llm, artifacts, block_size, make_params, batch
        if vocab_size is not None and vocab_size != len(artifacts.lengths):
            raise ValueError(f"the model has {vocab_size} tokens, the pinned tokenizer {len(artifacts.lengths)}")

    def sequence_logps(self, jobs):
        """[(tokens, targets)] -> the summed log-probability of each continuation (logits at position j predict token j + 1, as in FixedTokensLM)."""
        prompts, params, spans = [], [], []
        for tokens, targets in jobs:
            tokens, targets = list(tokens), list(targets)
            offset = len(tokens) - len(targets)
            if offset < 0 or tokens[offset + 1:] != targets[:-1]:
                raise ValueError("the targets are not the tail of the sequence")
            if len(tokens) > self.block_size:
                raise ValueError(f"an input of {len(tokens)} tokens does not fit the context of {self.block_size}")
            prompts.append({"prompt_token_ids": tokens}); params.append(self.make_params(targets[-1])); spans.append(offset + 1)
        out = []
        for i in range(0, len(prompts), self.batch):
            results = self.llm.generate(prompts[i:i + self.batch], params[i:i + self.batch], use_tqdm=False)
            for prompt, start, par, res in zip(prompts[i:i + self.batch], spans[i:i + self.batch], params[i:i + self.batch], results):
                tokens, last = prompt["prompt_token_ids"], par_target(par)
                lp = res.prompt_logprobs
                if lp is None or len(lp) != len(tokens):
                    raise ValueError("vLLM returned no prompt log-probabilities (is prefix caching on?)")
                step = res.outputs[0]
                if list(step.token_ids) != [last] or not step.logprobs:
                    raise ValueError("vLLM did not return the log-probability of the forced last token")
                parts = [lp[j][tokens[j]].logprob for j in range(start, len(tokens))] + [step.logprobs[0][last].logprob]
                value = math.fsum(parts)
                if not math.isfinite(value):
                    raise ValueError("Nonfinite vLLM log likelihood")
                out.append(value)
        return out

    def sequence_logp(self, tokens, targets):
        return self.sequence_logps([(tokens, targets)])[0]

    def loglikelihood_tokens(self, pairs, *, allow_truncation=True):
        jobs = []
        for base, targets in pairs:
            if not len(targets):
                raise ValueError("A continuation produced no tokens")
            if not allow_truncation and len(base) + len(targets) > self.block_size:
                raise ValueError("context and continuation exceed the model context window")
            tokens = ([self.art.bos_id] + base + targets)[-(self.block_size + 1):]
            targets = tokens[-min(len(targets), len(tokens) - 1):]
            jobs.append((tokens[:-1], targets))
        return [(v, False) for v in self.sequence_logps(jobs)]


def par_target(params) -> int:
    """The one token a request was forced to sample (its allowed_token_ids)."""
    return list(params.allowed_token_ids)[0]


def make_vllm_params(target: int):
    from vllm import SamplingParams
    return SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0, logprobs=0, allowed_token_ids=[target], detokenize=False)


def hardware_type() -> str:
    import torch
    n = torch.cuda.device_count()
    return f"{n} GPU, {round(torch.cuda.get_device_properties(0).total_memory / 2**30)} GB" if n else "CPU"


def check_capability(quantization: str | None, capability: tuple) -> None:
    """experts_int8 needs compute capability 8.0 or higher: stop with the reason before the model loads."""
    if quantization and tuple(capability) < (8, 0):
        raise SystemExit(f"--quantization {quantization} needs a GPU of compute capability 8.0 or higher; this one is below it. "
                         "The bf16 baseline (--dtype half on this GPU) runs without --quantization.")


def main(argv=None) -> int:
    parser = scorer_parser()
    parser.add_argument("--model-dir", type=Path, required=True, help="the Hugging Face export of the checkpoint (export_hf.py --drop-head-bias)")
    parser.add_argument("--dtype", default="bfloat16", help="bfloat16 on a GPU of compute capability 8.0 or higher; half on a GPU below that")
    parser.add_argument("--quantization", default=None, help="a vLLM quantization method, for example experts_int8; none = the unquantized baseline")
    parser.add_argument("--format", required=True, help="label of this run in the sidecar, for example vllm_bf16 or vllm_W8A16")
    parser.add_argument("--batch", type=int, default=8, help="sequences per vLLM call (prompt log-probabilities over the 131,072-token vocabulary are large)")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("vLLM needs a CUDA GPU")
    check_capability(args.quantization, torch.cuda.get_device_capability())
    from vllm import LLM
    import vllm

    start = time.perf_counter()
    suite = MiniBenchmark(args)
    manifest = json.loads(args.model_config.read_text(encoding="utf-8"))
    suite.check(manifest)
    weights = args.model_dir / "model.safetensors"
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    block = int(suite.m["block_size"])
    llm = LLM(model=str(args.model_dir), dtype=args.dtype, quantization=args.quantization, max_model_len=block, seed=0, enforce_eager=True,
              gpu_memory_utilization=args.gpu_memory_utilization, skip_tokenizer_init=True, enable_prefix_caching=False, max_num_seqs=args.batch)
    vocab = getattr(llm.llm_engine.model_config, "get_vocab_size", lambda: None)()
    lm = VllmLM(llm, suite.art, block, make_vllm_params, args.batch, vocab)
    heldout = heldout_scores(lm, suite.heldout_dataset())
    end_heldout = time.perf_counter()
    per_item = score_items(lm, suite.tasks)
    evidence = {
        **suite.evidence_identity(), "model_sha256": digest, "format": args.format, "dtype": args.dtype, "quantization": args.quantization or "none",
        "backend": "vllm", "device": "cuda", "hardware": hardware_type(), "software": {**software_versions(), "vllm": vllm.__version__},
        "heldout": heldout, "tasks": {name: summarize(rows) for name, rows in per_item.items()}, "items": per_item,
        "timing_seconds": {"load_and_heldout": end_heldout - start, "tasks": time.perf_counter() - end_heldout},
    }
    atomic_write(args.out, json_bytes(evidence))
    print(f"wrote {args.out}: {args.format}, {len(per_item)} tasks, {hardware_type()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
