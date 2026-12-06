"""Train one D6 proxy run: a small dense LM on a data mix, from shard-v1 train shards.

    python train_proxy.py --weights ../weights/B0.yaml --shards <dir with train shards> --seed 1234 \
        --tokens 100000000 --device cuda --out /data/runs/B0/s1234

Optional --doc-weights <csv|parquet doc_id,weight>: per-document weights (0 drops, 0 < w < 1 keeps with probability w per epoch by a
seeded hash, 1 or absent keeps, > 1 refused); lane shares stay those of --weights (mixture.py, README "Per-document weights").
Every arm and seed takes the same number of steps: steps = tokens // (seq_len * rows). The seed sets the model
initialisation (drawn on the CPU, so it is the same on every device) and the data order (mixture.py).
Optimizer and schedule are Team 5's (teams/05-architecture/harness/week2/optim.py): Muon on every 2D matrix, AdamW on
the 1D gains, WSD (5% warmup, 10% decay to 0), Muon 0.006, AdamW 0.001, betas (0.9, 0.999), eps 1e-8, no weight
decay, gradient clip 1.0 -- the values of configs/arms/dryrun2.yaml.
Writes to --out (never inside the repo): metrics.jsonl, composition.jsonl, model.pt, run_manifest.json, sampler_summary.json.
"""
from __future__ import annotations

import argparse
import json
import queue
import resource
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from common import P1536_SHA256, REPO, TEAMS, code_provenance, discover_shards, doc_weights_arm, git_info, load_tokenizer_info, sha256_file, shard_set_sha256  # noqa: E402
from mixture import MixtureSampler, load_doc_weights, load_weights  # noqa: E402
from model import ModelConfig, ProxyLM, autocast_ctx  # noqa: E402
from reuse import indic_split_sha256  # noqa: E402

# Team 5's optimizer: add its harness dir to the path (nothing is vendored).
sys.path.insert(0, str(TEAMS / "05-architecture" / "harness"))
from week2.optim import build_optimizer, describe, lr_scale, set_lr_scale  # noqa: E402

# configs/arms/dryrun2.yaml as resolved by week2.config.load_runtime (checked in tests/test_train.py when available).
OPTIM = {"name": "muon", "lr": 0.001, "muon_lr": 0.006, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0,
         "schedule": "wsd", "warmup_frac": 0.05, "decay_frac": 0.1, "final_lr_frac": 0.0, "head_sgd": False}
GRAD_CLIP = 1.0


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def mem_bytes(device):
    """Peak memory in bytes: exact on cuda; on mps the largest allocation seen at our sample points; cpu: max RSS."""
    if device == "cuda":
        return torch.cuda.max_memory_allocated()
    if device == "mps":
        return torch.mps.driver_allocated_memory()
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


class Prefetcher:
    """Builds batches on a background thread, in order, so the data order stays the sampler's."""

    def __init__(self, sampler, steps, depth=3):
        self.q, self.sampler, self.steps = queue.Queue(depth), sampler, steps
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        try:
            for _ in range(self.steps):
                self.q.put(self.sampler.next_batch())
        except BaseException as e:  # noqa: BLE001 - handed to the consumer
            self.q.put(e)

    def get(self):
        b = self.q.get()
        if isinstance(b, BaseException):
            raise b
        return b


def print_doc_weights_report(dw, rep, arm):
    """Log what a --doc-weights file does: per lane and per pack the documents dropped / fractional / kept, the tokens available after the
    weights, and the lanes that would repeat. Warnings are printed last."""
    print(f"[{arm}] doc weights {dw.path} sha256 {dw.sha256[:16]}: {dw.rows:,} rows = {dw.n_zero:,} dropped (0), {dw.n_fractional:,} fractional, "
          f"{dw.n_one:,} kept (1); {rep['doc_ids_unmatched']:,} doc_ids match no train document", flush=True)
    for lane, r in rep["lanes"].items():
        print(f"  lane {lane:13s} docs {r['docs']:>9,} dropped {r['docs_dropped']:>8,} fractional {r['docs_fractional']:>8,} kept {r['docs_full']:>9,} | "
              f"tokens {r['tokens_total']:>12,} -> available {r['tokens_available_expected']:>14,.0f} (epoch 0: {r['tokens_available_epoch0']:,}), "
              f"asked {r['asked_tokens']:>13,.0f}{'  REPEATS' if r['repeats'] else ''}", flush=True)
    quiet = 0
    for k, r in rep["packs"].items():
        if not (r["docs_dropped"] or r["docs_fractional"] or r["repeats"]):
            quiet += 1  # untouched and not repeating: only counted (the full table is in run_manifest.json / sampler_summary.json)
            continue
        print(f"    pack {k:28s} docs {r['docs']:>8,} dropped {r['docs_dropped']:>7,} fractional {r['docs_fractional']:>7,} kept {r['docs_full']:>8,} | "
              f"available {r['tokens_available_expected']:>13,.0f} of {r['tokens_total']:>12,}, asked {r['asked_tokens']:>12,.0f}{'  REPEATS' if r['repeats'] else ''}", flush=True)
    if quiet:
        print(f"    ({quiet} packs untouched by the file and not repeating are not listed)", flush=True)
    for w in rep["warnings"]:
        print(w, flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help="mix yaml (teams/01-data-a/mix/weights/*.yaml)")
    p.add_argument("--shards", required=True, help="folder holding the train shard-v1 files (searched recursively)")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--doc-weights", default=None, help="per-document weights, csv or parquet with columns doc_id,weight: 0 drops the "
                   "document, 0 < w < 1 keeps it with probability w in each epoch of its pack (seeded hash), 1 or absent keeps it, > 1 is refused. "
                   "Needs <shard>.docs.parquet beside the train shards. The lane shares stay those of --weights.")
    p.add_argument("--allow-unmatched-doc-ids", action="store_true",
                   help="with --doc-weights: do not refuse when more than 1%% of its doc_ids match no train-shard document")
    p.add_argument("--tokens", type=int, required=True, help="total training tokens (rounded down to whole steps)")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--rows", type=int, default=16, help="rows per optimizer step")
    p.add_argument("--micro-rows", type=int, default=0, help="rows per forward/backward (0 = all rows); same maths")
    p.add_argument("--device", choices=["mps", "cuda", "cpu"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tokenizer", default=None, help="tokenizer.json (default: the frozen p1536)")
    p.add_argument("--allow-other-tokenizer", action="store_true", help="tests only: skip the p1536 sha256 check")
    p.add_argument("--autocast", choices=["auto", "bf16", "none"], default="auto")
    p.add_argument("--head-chunk", type=int, default=4096)
    p.add_argument("--eval-every", type=int, default=0, help="steps between heldout_v1 scores (0 = none)")
    p.add_argument("--heldout", default=None, help="folder with heldout_v1.jsonl (needed with --eval-every)")
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--no-prefetch", action="store_true")
    for k, d in [("n-layer", 8), ("d-model", 512), ("n-head", 8), ("ffn-hidden", 1344)]:
        p.add_argument(f"--{k}", type=int, default=d, help="model size (defaults = the D6 proxy; change for tests only)")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out).expanduser().resolve()
    if REPO in out.parents or out == REPO:
        raise SystemExit(f"--out {out} is inside the repository; write run outputs elsewhere")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "run_manifest.json").exists():
        raise SystemExit(f"{out} already holds a finished run")
    if a.device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("mps is not available")
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda is not available")
    step_tokens = a.seq_len * a.rows
    steps = a.tokens // step_tokens
    if steps < 1:
        raise SystemExit(f"--tokens {a.tokens} is less than one step ({step_tokens} tokens)")
    micro = a.micro_rows or a.rows
    if a.rows % micro:
        raise SystemExit("--rows must be a multiple of --micro-rows")

    tok = load_tokenizer_info(a.tokenizer, expect_sha=None if a.allow_other_tokenizer else P1536_SHA256)
    mix = load_weights(a.weights)
    shards = discover_shards(a.shards, "train", tokenizer_sha=None if a.allow_other_tokenizer else tok.sha256)
    if not shards:
        raise SystemExit(f"no train shard-v1 manifests under {a.shards}")
    if a.allow_unmatched_doc_ids and not a.doc_weights:
        print("WARNING: --allow-unmatched-doc-ids has no effect without --doc-weights", file=sys.stderr, flush=True)
    dw = load_doc_weights(a.doc_weights) if a.doc_weights else None
    sampler = MixtureSampler(shards, mix, seed=a.seed, rows=a.rows, seq_len=a.seq_len, bos_id=tok.bos_id, eos_id=tok.eos_id,
                             doc_weights=dw, max_unmatched_frac=1.0 if a.allow_unmatched_doc_ids else 0.01)
    arm = mix.name
    dw_report = None
    if dw is not None:
        # its own arm, never the plain mix: `<mix>+<file stem>-<sha8 of the file>`. analyze.py compares such an arm with the baseline but keeps it out
        # of the log-weight fit (its lane weights are the mix's); the hash keeps a changed file of the same name apart (and from the Modal skip).
        arm = doc_weights_arm(mix.name, dw.path, dw.sha256)
        dw_report = sampler.doc_weights_report(steps * step_tokens)
        print_doc_weights_report(dw, dw_report, arm)

    cfg = ModelConfig(vocab_size=tok.vocab_size, n_layer=a.n_layer, d_model=a.d_model, n_head=a.n_head, ffn_hidden=a.ffn_hidden)
    torch.manual_seed(a.seed)
    model = ProxyLM(cfg)  # initialised on the CPU: the same weights on every device
    params = model.n_params()
    model.to(a.device)
    opt = build_optimizer(model, OPTIM)
    opt_desc = describe(model, OPTIM)
    print(f"[{arm} seed {a.seed}] {params['total']/1e6:.1f}M params ({params['non_embedding']/1e6:.1f}M non-embedding), "
          f"{steps} steps x {step_tokens} tokens, device {a.device}", flush=True)

    ev = None
    if a.eval_every:
        if not a.heldout:
            raise SystemExit("--eval-every needs --heldout")
        import eval_proxy  # noqa: PLC0415
        ev = eval_proxy.HeldoutScorer(a.heldout, tok, seq_len=a.seq_len)

    stream = None if a.no_prefetch else Prefetcher(sampler, steps)
    metrics = (out / "metrics.jsonl").open("w")
    comp = (out / "composition.jsonl").open("w")
    curve = (out / "eval_curve.jsonl").open("w") if ev else None
    t_run, peak, first_loss, last = time.time(), 0, None, {}
    for step in range(1, steps + 1):
        batch = stream.get() if stream else sampler.next_batch()
        scale = lr_scale(step, steps, OPTIM)
        set_lr_scale(opt, scale)
        sync(a.device)
        t0 = time.time()
        x = torch.from_numpy(batch.inputs).to(a.device)
        y = torch.from_numpy(batch.targets).to(a.device)
        seg = torch.from_numpy(batch.seg).to(a.device)
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        model.train()
        for r in range(0, a.rows, micro):
            with autocast_ctx(a.device, a.autocast):
                nll, n = model.loss_sum(x[r:r + micro], y[r:r + micro], seg[r:r + micro], chunk=a.head_chunk)
            (nll / step_tokens).backward()
            loss_sum += float(nll.detach())
        loss = loss_sum / step_tokens
        if not np.isfinite(loss):
            raise SystemExit(f"non-finite loss at step {step}")
        peak = max(peak, mem_bytes(a.device))
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP))
        sync(a.device)
        t1 = time.time()
        opt.step()
        sync(a.device)
        t2 = time.time()
        peak = max(peak, mem_bytes(a.device))
        if first_loss is None:
            first_loss = loss
        dt = t2 - t0
        last = {"step": step, "loss": loss, "grad_norm": gnorm, "lr_scale": scale,
                "lr_muon": OPTIM["muon_lr"] * scale, "lr_adamw": OPTIM["lr"] * scale,
                "tokens_per_s": step_tokens / dt, "step_s": dt, "optimizer_share": (t2 - t1) / dt,
                "peak_mem_gb": peak / 2**30, "elapsed_s": time.time() - t_run}
        if step % a.log_every == 0 or step == steps:
            metrics.write(json.dumps(last) + "\n")
            metrics.flush()
        comp.write(json.dumps({"step": step, "lane_tokens": batch.lane_tokens, "pack_tokens": batch.pack_tokens,
                               "docs_started": batch.docs_started, "pack_epochs": batch.pack_epochs,
                               "lane_segments": batch.lane_segments, "lane_seg_mean_len": batch.lane_seg_mean_len,
                               "lane_mean_ctx": batch.lane_mean_ctx, "ready_tokens": batch.ready_tokens}) + "\n")
        if step % 50 == 0 or step == steps or step == 1:
            print(f"step {step}/{steps} loss {loss:.4f} lr x{scale:.3f} {last['tokens_per_s']:.0f} tok/s "
                  f"opt {last['optimizer_share']:.2f} mem {peak/2**30:.1f} GB", flush=True)
        if ev and (step % a.eval_every == 0 or step == steps):
            r = ev.pooled(model, a.device, lambda: autocast_ctx(a.device, a.autocast))
            curve.write(json.dumps({"step": step, **r}) + "\n")
            curve.flush()
            model.train()
    metrics.close(), comp.close()
    if curve:
        curve.close()

    sync(a.device)
    torch.save({"config": cfg.as_dict(), "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "step": steps, "seed": a.seed, "weights_name": arm}, out / "model.pt")
    summary = sampler.summary()
    if dw_report is not None:
        summary["doc_weights"] = dw_report
    (out / "sampler_summary.json").write_text(json.dumps(summary, indent=1))
    manifest = {
        "arm": arm, "mix_name": mix.name, "seed": a.seed, "git": git_info(), "args": vars(a), "steps": steps,
        "step_tokens": step_tokens, "total_tokens": steps * step_tokens,
        "weights_file": mix.path, "weights_sha256": mix.sha256, "lane_weights": mix.lanes,
        "exclude_packs": list(mix.exclude_packs), "indic_split_sha256": indic_split_sha256(a.weights), **code_provenance(a.weights),
        "doc_weights": None if dw is None else {"path": dw.path, "sha256": dw.sha256, **dw.counts(), "doc_ids_unmatched": sampler.unmatched_ids,
                                                "allow_unmatched": a.allow_unmatched_doc_ids, "report": dw_report},
        "train_shards": len(shards), "train_shard_manifests_sha256": {s.shard_id: s.manifest_sha256 for s in shards},
        "train_shard_set_sha256": shard_set_sha256(shards),
        "tokenizer_sha256": tok.sha256, "vocab_size": tok.vocab_size, "bos_id": tok.bos_id, "eos_id": tok.eos_id,
        "model": cfg.as_dict(), "params": params, "optimizer": opt_desc, "optim_config": OPTIM, "grad_clip": GRAD_CLIP,
        "torch": torch.__version__, "device": a.device,
        "device_name": torch.cuda.get_device_name() if a.device == "cuda" else a.device,
        "first_step_loss": first_loss, "final": last, "model_sha256": sha256_file(out / "model.pt"),
        "wall_s": time.time() - t_run,
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"done: {out}", flush=True)
    return manifest


if __name__ == "__main__":
    main()
