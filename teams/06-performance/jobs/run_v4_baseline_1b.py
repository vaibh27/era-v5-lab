"""Lab 5 design task 1(b): time the V4 body + KAS v2 head (models/v4_kas.py), one seed per process.

    PYTHONPATH=. python jobs/run_v4_baseline_1b.py --seed 1234 --out results/v4_1b/kas_s1234.json
    PYTHONPATH=. python jobs/run_v4_baseline_1b.py --seed 1234 --head dense --out results/v4_1b/dense_s1234.json
    ... key=value overrides any key of configs/v4_baseline_1b.yaml, e.g. data.batch=4 model.shape.hidden_size=2048
    1(c) loss/head arms (#1069): model.ce_impl=chunked (the pin) | chunked_one_mask | fold_chunked | fold_fused |
    kas_v10 | kas_v10_fp32 (the fused KAS head kernel, #1167), e.g.
    PYTHONPATH=. python jobs/run_v4_baseline_1b.py --seed 1234 model.ce_impl=fold_fused data.batch=1 --out ...

Reports the three #888 rates from perfkit.bench.throughput_rates (scored tokens/s is the headline), the tokens per step,
peak memory, and the loss parts. After the timed steps (so peak memory is the training steps' own): the head + loss
alone, forward and backward, on hidden states of the step's shape (head_loss_ms, head_share_of_step), and for the
fold arms the fold's own time (in-step forward, and forward + backward alone). Then the head's share of real training
steps (head_phase, KAS head only): --phase-steps more steps with CUDA events at body forward / head forward / head
backward / body backward / optimizer (the head backward ends at the last gradient into the head's inputs or
parameters; models/v4_kas.py enable_phase_marks); and a torch.profiler cross-check (--profile-steps, after 1 warm-up
step): GPU kernel time under the head-loss forward label vs all kernel time, with the trace saved next to --out.
Also the lab rule 6 gradient coverage after the first step (trainable parameters whose gradient is None or all zero).
Step time is the median of the timed steps; every step is synchronised. Phase and profiler steps are not timed steps.

Training follows V4's DeepSpeed bf16 mode: the V4 body holds bf16 weights, the optimizer steps fp32 master copies
(AdamW, V4's betas/eps, clip 1.0), and the master values are copied back after every step. The KAS head is fp32.
AdamW is hard-coded because this is the V4 baseline: there is no optim.name, so optim.name=muon would be ignored.
Not yet: bpb on Team 5's heldout_v1 (needs the p1536 data path); the p1536 mixture loader (synthetic ids until then).
"""
from __future__ import annotations

import argparse
import gzip
import shutil
import tempfile
import json
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.v4_kas import V4KAS, explain_no_grad  # noqa: E402
from perfkit.bench import throughput_rates  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "v4_baseline_1b.yaml"


def set_key(cfg: dict, dotted: str, raw: str):
    *path, last = dotted.split(".")
    node = cfg
    for k in path:
        node = node.setdefault(k, {})
    node[last] = yaml.safe_load(raw)


def git(*args):
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()
    except Exception:
        return "unknown"


def pkg_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


class MasterAdamW:
    """AdamW on fp32 master copies of the bf16 parameters (fp32 parameters are stepped in place), as DeepSpeed bf16."""

    def __init__(self, params, o: dict):
        self.pairs = []                       # (model param, master param)
        for p in params:
            if not p.requires_grad:
                continue
            master = p if p.dtype == torch.float32 else p.detach().float().clone().requires_grad_(True)
            self.pairs.append((p, master))
        self.clip = float(o["grad_clip"])
        self.opt = torch.optim.AdamW([m for _, m in self.pairs], lr=float(o["lr"]), betas=tuple(o["betas"]),
                                     eps=float(o["eps"]), weight_decay=float(o["weight_decay"]), fused=True)

    def zero_grad(self):
        for p, m in self.pairs:
            p.grad = None
            m.grad = None

    def step(self):
        for p, m in self.pairs:
            if m is not p:
                m.grad = None if p.grad is None else p.grad.float()
        torch.nn.utils.clip_grad_norm_([m for _, m in self.pairs], self.clip)
        self.opt.step()
        with torch.no_grad():
            for p, m in self.pairs:
                if m is not p:
                    p.copy_(m)


def grad_coverage(model) -> list:
    """Lab rule 6: trainable parameters whose gradient is None or all zero, after one forward and backward."""
    return [n for n, p in model.named_parameters()
            if p.requires_grad and (p.grad is None or not bool(p.grad.detach().ne(0).any()))]


def grad_report(uncovered: list) -> dict:
    """Rule 6 record: every parameter without a gradient, with its reason; passed when none is unexplained."""
    explained, unexplained = explain_no_grad(uncovered)
    reasons = {}
    for n, r in explained.items():
        reasons.setdefault(r, []).append(n)
    return {"uncovered_count": len(uncovered), "explained": [{"reason": r, "params": ps} for r, ps in reasons.items()],
            "unexplained": unexplained, "passed": not unexplained}


def cuda_ms(fn, reps: int, warm: int = 2) -> float:
    """Median ms of fn() over reps calls after warm calls, each synchronised (CUDA events)."""
    for _ in range(warm):
        fn()
    out = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        out.append(start.elapsed_time(end))
    return sorted(out)[len(out) // 2]


def head_timings(model, B: int, T: int, vocab: int, dev, reps: int) -> dict:
    """The head + loss (NTP and MTP, through model.head_loss) alone, forward + backward, on bf16 hidden states of the
    step's shape; and for the fold arms the fold alone, forward + backward. Gradients are cleared afterwards."""
    d = model.v4_cfg.hidden_size
    g = torch.Generator(device=dev).manual_seed(0)
    h = [torch.randn(B, T, d, device=dev, generator=g).to(torch.bfloat16).requires_grad_(True) for _ in range(2)]
    y = [torch.randint(0, vocab, (B, T), device=dev, generator=g) for _ in range(2)]

    def head_step():
        loss, _ = model.head_loss(h[0], y[0], h[1], y[1])
        loss.backward()

    out = {"head_loss_ms": round(cuda_ms(head_step, reps), 2)}
    if model.folds:
        def fold_step():
            W, b = model.fold_head()
            (W.sum() + b.sum()).backward()
        out["fold_fwd_bwd_ms"] = round(cuda_ms(fold_step, reps), 2)
    model.zero_grad(set_to_none=True)
    return out


def train_step(model, ids, opt, marks: bool):
    _, loss, _ = model(ids)
    if marks:
        model.mark("bwd_start")
    loss.backward()
    if marks:
        model.mark("bwd_end")
    opt.step()
    opt.zero_grad()
    if marks:
        model.mark("step_end")


def median(xs):
    return sorted(xs)[len(xs) // 2]


def head_phase(model, ids, opt, dev, steps: int) -> dict:
    """Median ms per phase over `steps` training steps with phase marks, and the head's share of the step."""
    model.enable_phase_marks()
    rows = []
    for _ in range(steps):
        torch.cuda.synchronize(dev)
        train_step(model, ids, opt, marks=True)
        torch.cuda.synchronize(dev)
        rows.append(model.phase_times())
    model.record_phases = False
    out = {f"{k}_ms": round(median([r[k] for r in rows]), 2) for k in rows[0] if k != "head_first"}
    out["head_first_all_steps"] = all(r["head_first"] for r in rows)   # else the split is not valid
    out["head_share_of_step"] = round(median([(r["head_fwd"] + r["head_bwd"]) / r["step"] for r in rows]), 3)
    out["steps"] = steps
    return out


def profile_head(model, ids, opt, dev, steps: int, trace_path: Path | None) -> dict:
    """torch.profiler over `steps` training steps after 1 warm-up step: GPU kernel time under the labels in
    V4KAS.forward (kas_head_loss_fwd, v4_body_fwd) vs all GPU kernel time. The backward runs on autograd's thread,
    outside these labels, so this checks the forward split only; head_phase gives the backward split."""
    from torch.profiler import ProfilerActivity, profile
    model.profile_labels = True                    # the record_function labels in V4KAS.forward
    train_step(model, ids, opt, marks=False)       # warm-up, not profiled
    torch.cuda.synchronize(dev)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            train_step(model, ids, opt, marks=False)
        torch.cuda.synchronize(dev)
    model.profile_labels = False
    ev = prof.key_averages()

    def dev_total(e):
        return getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0)

    by = {e.key: dev_total(e) for e in ev if e.key in ("kas_head_loss_fwd", "v4_body_fwd")}
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "trace.json"
        prof.export_chrome_trace(str(raw))
        # All GPU activity: kernels, copies, memsets (not the gpu_user_annotation spans of the labels).
        kernel_us = sum(e.get("dur", 0) for e in json.loads(raw.read_text())["traceEvents"]
                        if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"))
        if trace_path is not None:
            with open(raw, "rb") as f, gzip.open(trace_path, "wb") as g:
                shutil.copyfileobj(f, g)
    out = {"steps": steps, "gpu_busy_ms_per_step": round(kernel_us / steps / 1e3, 2),
           "head_fwd_kernel_ms_per_step": round(by.get("kas_head_loss_fwd", 0) / steps / 1e3, 2),
           "body_fwd_kernel_ms_per_step": round(by.get("v4_body_fwd", 0) / steps / 1e3, 2)}
    out["head_fwd_share_of_gpu_busy"] = round(by.get("kas_head_loss_fwd", 0) / max(kernel_us, 1), 3)
    if trace_path is not None:
        out["trace"] = trace_path.name
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--head", choices=("kas_v2", "dense"), default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--phase-steps", type=int, default=10, help="steps with phase marks (KAS head); 0 = skip")
    ap.add_argument("--profile-steps", type=int, default=2, help="torch.profiler steps (KAS head); 0 = skip")
    ap.add_argument("overrides", nargs="*", help="key=value")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    for kv in a.overrides:
        k, v = kv.split("=", 1)
        set_key(cfg, k, v)
    if a.head:
        cfg["model"]["head"] = a.head
    assert torch.cuda.is_available(), "V4's DeltaNet (fla) and GSA kernels need CUDA"
    if cfg["data"]["source"] != "synthetic":
        raise NotImplementedError("only data.source=synthetic until the p1536 mixture loader lands (PR-A)")
    dev = torch.device("cuda")
    mc, dc, rc = cfg["model"], cfg["data"], cfg["run"]

    torch.manual_seed(a.seed)
    model = V4KAS(head=mc["head"], shape=mc["shape"], vocab_size=mc["vocab_size"], kas_prior=mc["kas_prior"],
                  ce_chunks=mc["ce_chunks"], ce_impl=mc.get("ce_impl", "chunked")).to(dev).body_to(torch.bfloat16).train()
    opt = MasterAdamW(model.parameters(), cfg["optim"])
    total, _ = model.param_counts()
    head_params = sum(p.numel() for p in model.head.parameters())

    B, T = int(dc["batch"]), int(dc["seq"])
    g = torch.Generator().manual_seed(a.seed + 1)
    ids = torch.randint(0, mc["vocab_size"], (B, T + 2), generator=g).to(dev)
    scored = B * T                                       # NTP targets; no padding, no mask (one window per row)
    from models.kas_v2 import load_kas_table
    _, lengths = load_kas_table(mc["vocab_size"])
    scored_bytes = float(torch.as_tensor(lengths)[ids[:, 1:-1].cpu()].sum())

    model.record_fold_time = model.folds
    torch.cuda.reset_peak_memory_stats(dev)
    times, fold_times, losses, parts_first, uncovered = [], [], [], None, None
    steps, warmup = int(rc["steps"]), int(rc["warmup"])
    for i in range(warmup + steps):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        model.report_head_losses = i == 0        # kas_v10*: per-head losses (a host sync) on the first step only
        _, loss, parts = model(ids)
        loss.backward()
        if i == 0:
            uncovered = grad_coverage(model)
            parts_first = {k: float(v) for k, v in parts.items()}
        opt.step()
        opt.zero_grad()
        torch.cuda.synchronize(dev)
        dt = time.perf_counter() - t0
        losses.append(float(loss.detach()))
        if i >= warmup:
            times.append(dt)
            if model.fold_events is not None:
                fold_times.append(model.fold_events[0].elapsed_time(model.fold_events[1]))
    peak_mem = torch.cuda.max_memory_allocated(dev) / 2**30
    srt = sorted(times)
    step_ms = srt[len(srt) // 2] * 1e3
    model.record_fold_time = False
    model.report_head_losses = False
    head_t = head_timings(model, B, T, mc["vocab_size"], dev, reps=max(5, steps // 3))
    if fold_times:
        head_t["fold_fwd_ms_in_step"] = round(sorted(fold_times)[len(fold_times) // 2], 2)
    head_t["head_share_of_step"] = round(head_t["head_loss_ms"] / step_ms, 3)
    phase = prof = None
    if mc["head"] == "kas_v2" and a.phase_steps > 0:
        phase = head_phase(model, ids, opt, dev, a.phase_steps)
    if mc["head"] == "kas_v2" and a.profile_steps > 0:
        trace = Path(a.out).with_suffix(".trace.json.gz") if a.out else None
        prof = profile_head(model, ids, opt, dev, a.profile_steps, trace)
    rates = throughput_rates(step_ms, positions_per_step=B * T, scored_tokens_per_step=scored,
                             scored_bytes_per_step=scored_bytes)
    result = {
        "check": "v4_baseline_1b", "status": "bring-up (synthetic ids, reduced shape; not the official 1(b) number)",
        "head": mc["head"], "ce_impl": model.ce_impl, "kas_masks_per_step": model.masks_per_step(),
        "seed": a.seed, "batch": B, "seq": T,
        "tokens_per_step": {"positions": B * T, "scored_tokens": scored, "scored_bytes": scored_bytes},
        "step_ms_median": round(step_ms, 2), "step_ms_min": round(srt[0] * 1e3, 2), "timed_steps": steps,
        **{k: round(v, 1) for k, v in rates.items()},
        "peak_mem_GiB": round(peak_mem, 3), "head_timing": head_t, "head_phase": phase, "head_profile": prof,
        "params_total": total, "params_head": head_params,
        "loss_first": losses[0], "loss_last": losses[-1], "loss_parts_first_step": parts_first,
        "grad_coverage": grad_report(uncovered),
        "config": cfg, "v4": model.provenance, "v4_shape": {k: getattr(model.v4_cfg, k) for k in mc["shape"]},
        "env": {"device": torch.cuda.get_device_name(dev), "torch": torch.__version__, "cuda": torch.version.cuda,
                "python": platform.python_version(), "triton": pkg_version("triton"),
                "flash-linear-attention": pkg_version("flash-linear-attention")},
        "git_sha": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no", "--", ".")),
        "command": " ".join(["python"] + sys.argv),          # not sys.executable: no local home folder in results
    }
    text = json.dumps(result, indent=2)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text + "\n")
    return 0 if result["grad_coverage"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
