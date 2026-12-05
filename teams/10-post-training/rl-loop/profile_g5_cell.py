#!/usr/bin/env python3
"""Profile one R1 generation cell on the G5 model: where do the milliseconds per decoded token go? (G10-5)

    python teams/10-post-training/rl-loop/profile_g5_cell.py --adapter-config adapter.yaml --device cuda \\
        --prompt-tokens 300 --cap 256 --profile-steps 64 --out profile_g5_cell.json

R1's Stage B runs `TeamFiveBackend.generate` -> `Bundle.sample(ids, 1, cap, 0, None)`: one prompt, batch 1, greedy, at most 1024 new
tokens. #1305 measured 34.1 tok/s with the default path (the whole growing sequence is re-run for every new token) and saw no speed-up
from `kv_cache` (rl-loop/g5_decode.py), so the time looked like per-step overhead. This script runs one such cell through the same
`Bundle.sample`, with `kv_cache` off and on, and reports for each path:
  - the cell: generated tokens, wall seconds, tokens per second, milliseconds per token (after one warm-up call, device synchronised);
  - a torch profiler trace of a short run (--profile-steps new tokens): the device busy time against the wall time, the number of kernel
    launches and of host-device synchronisations per token, the share of time in each part of the model (embedding, attention, MoE,
    norms, head, sampling and the rest) and the ten ops with the most device time and the ten with the most host time.
The prompt is a fixed public sentence repeated to the asked length and passed through the bundle's own chat template, so the cell has the
sequence length of a real Stage B cell without needing the benchmark's sources. Greedy decoding of this checkpoint runs to the cap, as R1 did.
Hardware is reported by type only ("1 GPU, N GB" or "CPU"). Nothing of the prompt text is written.
"""
from __future__ import annotations

import argparse, contextlib, json, re, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SENTENCE = "The committee reviewed the proposal and asked for a clearer plan with measured results before the next meeting."
PARTS = (("embedding", r"embed"), ("attention", r"attn|attention"), ("moe", r"moe|expert|router|ffn"), ("norm", r"norm|\bn1\b|\bn2\b|\.n1|\.n2"),
         ("head", r"head|unembed|lm_head"))


def hardware_type(device: str) -> str:
    import torch
    if str(device).startswith("cuda") and torch.cuda.is_available():
        return f"1 GPU, {round(torch.cuda.get_device_properties(device).total_memory / 2**30)} GB"
    return "CPU"


def sync(device: str) -> None:
    import torch
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def part_of(name: str) -> str | None:
    for part, pattern in PARTS:
        if re.search(pattern, name):
            return part
    return None


@contextlib.contextmanager
def annotate(model):
    """Wrap the top-most module of each part (embedding, attention, MoE, norm, head) in a profiler range named g5/<part>."""
    from torch.profiler import record_function
    stacks, handles, hooked = {}, [], []
    for name, mod in model.named_modules():
        part = part_of(name) if name else None
        if part is None or any(name.startswith(h + ".") for h in hooked):
            continue
        hooked.append(name)

        def pre(m, args, part=part, key=id(mod)):
            ctx = record_function(f"g5/{part}"); ctx.__enter__(); stacks.setdefault(key, []).append(ctx)

        def post(m, args, out, key=id(mod)):
            stacks[key].pop().__exit__(None, None, None)

        handles += [mod.register_forward_pre_hook(pre), mod.register_forward_hook(post)]
    try:
        yield hooked
    finally:
        for h in handles:
            h.remove()


def cell_ids(bundle, tokens: int, effort: str = "1k") -> list[int]:
    """Chat-template prefix of a user turn made of the fixed sentence, as long as `tokens` (shortest repeat count that reaches it)."""
    n = 1
    while True:
        ids = bundle.encode_generation_prefix([{"role": "user", "content": " ".join([SENTENCE] * n)}], effort=effort)
        if len(ids) >= tokens or n > 4096:
            return list(ids)
        n += max(1, (tokens - len(ids)) // 20)


def time_cell(bundle, ids: list[int], cap: int, device: str) -> dict:
    import torch
    sync(device)
    t0 = time.perf_counter()
    seq, cmask, reason = bundle.sample(ids, 1, cap, 0.0, None)
    sync(device)
    s = time.perf_counter() - t0
    n = int(cmask.sum())
    return dict(generated_tokens=n, seconds=round(s, 3), tok_per_s=round(n / s, 2), ms_per_token=round(1000 * s / n, 2), stop=reason[0])


FIELDS = ("count", "host_self", "dev_self", "host_total", "dev_total")
SYNC_OPS = ("cudaStreamSynchronize", "cudaDeviceSynchronize")
ITEM_OPS = ("aten::item", "aten::_local_scalar_dense")
COPY_OPS = ("cudaMemcpyAsync", "cudaMemcpy")


def is_device_row(e) -> bool:
    """A CUDA kernel / memcpy row of the profiler table. The op rows (aten::bmm ...) carry the device time of the kernels they launched
    as well, so adding both kinds of row counts every kernel twice."""
    return "cuda" in str(getattr(e, "device_type", "")).lower()


def collect(bundle, ids: list[int], steps: int, device: str) -> tuple:
    """(wall seconds, new tokens, {key: totals}) of one profiled Bundle.sample run of `steps` new tokens, prefill included."""
    from torch.profiler import ProfilerActivity, profile
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if str(device).startswith("cuda") else [])
    dev_self = lambda e: getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0))
    dev_total = lambda e: getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0))
    sync(device)
    with annotate(bundle.model), profile(activities=acts) as prof:
        t0 = time.perf_counter()
        _, cmask, _ = bundle.sample(ids, 1, steps, 0.0, None)
        sync(device)
        wall = time.perf_counter() - t0
    table = {e.key: dict(count=e.count, host_self=e.self_cpu_time_total, dev_self=dev_self(e), host_total=e.cpu_time_total,
                         dev_total=dev_total(e), device_row=is_device_row(e)) for e in prof.key_averages()}
    return wall, int(cmask.sum()), table


def decode_only(long_run: tuple, short_run: tuple) -> tuple:
    """Per-token cost of the decode steps alone: (long run - short run) / extra tokens. Both runs contain the same prefill and first token,
    so the difference is the cost of (n_long - n_short) decode steps. Returns (wall s per token, {key: per-token totals})."""
    (wl, nl, tl), (ws, ns, ts) = long_run, short_run
    dn = nl - ns
    if dn <= 0:
        raise ValueError("the long run must generate more tokens than the short run")
    zero = dict(count=0, host_self=0, dev_self=0, host_total=0, dev_total=0, device_row=False)
    out = {}
    for k in set(tl) | set(ts):
        x, y = tl.get(k, zero), ts.get(k, zero)
        out[k] = dict({f: (x[f] - y[f]) / dn for f in FIELDS}, device_row=x["device_row"] or y["device_row"])
    return (wl - ws) / dn, out


def summarize_table(tab: dict, wall: float, cuda: bool, cell_ms_per_token: float | None, top: int = 10) -> dict:
    """Per-token summary of a decode-only table. Device busy time is the sum of the kernel rows only; its share is taken against
    the wall time of the cell measured without the profiler."""
    ops = {k: v for k, v in tab.items() if not k.startswith("g5/")}
    kernels = {k: v for k, v in ops.items() if v["device_row"]}
    cpu_ops = {k: v for k, v in ops.items() if not v["device_row"]}
    busy_ms = sum(v["dev_self"] for v in kernels.values()) / 1000
    calls = lambda names: round(sum(ops[n]["count"] for n in names if n in ops), 2)
    row = lambda k, v: dict(op=k, calls_per_token=round(v["count"], 2), device_ms_per_token=round(v["dev_self"] / 1000, 3), host_ms_per_token=round(v["host_self"] / 1000, 3))
    parts = {k[3:]: dict(host_ms_per_token=round(v["host_total"] / 1000, 3), device_ms_per_token=round(v["dev_total"] / 1000, 3), calls_per_token=round(v["count"], 2)) for k, v in tab.items() if k.startswith("g5/")}
    out = dict(decode_wall_ms_per_token_profiled=round(1000 * wall, 2), device_busy_ms_per_token=round(busy_ms, 3),
               kernel_launches_per_token=round(sum(v["count"] for v in kernels.values()), 1),
               stream_syncs_per_token=calls(SYNC_OPS), item_calls_per_token=calls(ITEM_OPS), memcpy_calls_per_token=calls(COPY_OPS),
               launch_api_host_ms_per_token=round(ops.get("cudaLaunchKernel", dict(host_self=0))["host_self"] / 1000, 3), parts=parts,
               top_ops_by_device=[row(k, v) for k, v in sorted(cpu_ops.items(), key=lambda kv: -kv[1]["dev_self"])[:top]],
               top_kernels_by_device=[row(k[:90], v) for k, v in sorted(kernels.items(), key=lambda kv: -kv[1]["dev_self"])[:top]],
               top_by_host=[row(k, v) for k, v in sorted(ops.items(), key=lambda kv: -kv[1]["host_self"])[:top]])
    if cuda and cell_ms_per_token:
        share = busy_ms / cell_ms_per_token
        out["device_busy_share_of_cell_wall"] = round(share, 3)
        out["bound"] = ("host-bound (the device is idle more than half of the time)" if share < 0.5 else
                        "device-bound (the device is busy at least 85% of the time)" if share >= 0.85 else
                        "mixed (the device is busy 50 to 85% of the time)")
    else:
        out["bound"] = "CPU run: all time is host time" if not cuda else "no cell timing given"
    return out


def trace(bundle, ids: list[int], steps: int, device: str, cell_ms_per_token: float | None = None) -> dict:
    """Decode-only profile: a run of `steps` new tokens minus a run of 1 token (the prefill cancels), per token."""
    wall, tab = decode_only(collect(bundle, ids, max(steps, 2), device), collect(bundle, ids, 1, device))
    return summarize_table(tab, wall, str(device).startswith("cuda"), cell_ms_per_token)


def run(bundle, device: str, prompt_tokens: int, cap: int, profile_steps: int, warmup: int = 1) -> dict:
    ids = cell_ids(bundle, prompt_tokens)
    if len(ids) + cap > bundle.spec["block_size"]:
        raise SystemExit(f"prompt {len(ids)} + cap {cap} exceeds block_size {bundle.spec['block_size']}")
    result = dict(hardware=hardware_type(device), prompt_tokens=len(ids), cap=cap, profile_steps=profile_steps, paths={})
    for name, kv in (("no_cache", False), ("kv_cache", True)):
        bundle.kv_cache = kv
        for _ in range(warmup):
            bundle.sample(ids, 1, min(8, cap), 0.0, None)
        cell = time_cell(bundle, ids, cap, device)
        result["paths"][name] = dict(cell=cell, trace=trace(bundle, ids, profile_steps, device, cell["ms_per_token"]))
    bundle.kv_cache = False
    return result


def to_markdown(r: dict) -> str:
    L = [f"# One R1 generation cell on the G5 model ({r['hardware']})", "",
         f"Batch 1, greedy, prompt {r['prompt_tokens']} tokens, cap {r['cap']}. Cell timing is measured without the profiler. The profile is decode-only: "
         f"a run of {r['profile_steps']} new tokens minus a run of 1 token (the prefill cancels), per token; the profiler adds host overhead.", "",
         "| Path | tokens | seconds | tok/s | ms/token (no profiler) | device busy ms/token | busy share of the cell wall | kernel launches/token | stream syncs/token | .item() calls/token | bound |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, p in r["paths"].items():
        c, t = p["cell"], p["trace"]
        L.append(f"| {name} | {c['generated_tokens']} | {c['seconds']} | {c['tok_per_s']} | {c['ms_per_token']} | {t['device_busy_ms_per_token']} | {t.get('device_busy_share_of_cell_wall', 'n/a')} | {t['kernel_launches_per_token']} | {t['stream_syncs_per_token']} | {t['item_calls_per_token']} | {t['bound']} |")
    for name, p in r["paths"].items():
        t = p["trace"]
        L += ["", f"## {name}: time of one decoded token by part", "", "| part | host ms/token | device ms/token | calls/token |", "|---|---|---|---|"]
        L += [f"| {k} | {v['host_ms_per_token']} | {v['device_ms_per_token']} | {v['calls_per_token']} |" for k, v in sorted(t["parts"].items(), key=lambda kv: -kv[1]["device_ms_per_token"])]
        L += ["", f"{name}: ten ops with the most device time (PyTorch ops, with the kernels they launched)", "", "| op | calls/token | device ms/token | host ms/token |", "|---|---|---|---|"]
        L += [f"| `{o['op']}` | {o['calls_per_token']} | {o['device_ms_per_token']} | {o['host_ms_per_token']} |" for o in t["top_ops_by_device"]]
        L += ["", f"{name}: ten kernels with the most device time", "", "| kernel | calls/token | device ms/token |", "|---|---|---|"]
        L += [f"| `{o['op']}` | {o['calls_per_token']} | {o['device_ms_per_token']} |" for o in t["top_kernels_by_device"]]
        L += ["", f"{name}: ten ops with the most host time", "", "| op | calls/token | device ms/token | host ms/token |", "|---|---|---|---|"]
        L += [f"| `{o['op']}` | {o['calls_per_token']} | {o['device_ms_per_token']} | {o['host_ms_per_token']} |" for o in t["top_by_host"]]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--adapter-config", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--prompt-tokens", type=int, default=300)
    ap.add_argument("--cap", type=int, default=256)
    ap.add_argument("--profile-steps", type=int, default=64)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(HERE))
    import team5_adapter as ta
    result = ta.build(a.adapter_config, device=a.device)
    bundle = ta.require_learning_ready(result)
    r = run(bundle, a.device, a.prompt_tokens, a.cap, a.profile_steps)
    a.out.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")
    a.out.with_suffix(".md").write_text(to_markdown(r), encoding="utf-8")
    print(to_markdown(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
