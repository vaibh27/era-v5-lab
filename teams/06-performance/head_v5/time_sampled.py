"""Head-only time of the sampled kas_v10 head at production dims (tracker C13): forward + backward of
v5.model.head_sampled.sampled_ce_sparse (the sampled head path of the E2 runs, row-sparse tok_u / unigram), d 4096, rows V (1,131,084), N tokens per micro-batch,
M shared samples in {8192, 16384, 32768}. Median of --iters after warmup, ms and peak GiB above the resident tables, plus the resident tables. Rows and lengths are
random (timing does not depend on the byte values); the proposal q is the (count+0.1)^0.75 shape with random counts. The timed step includes the row-sparse update (sparse_apply).
usage: python time_sampled.py --out file.json [--device cpu --V 3000 --d 64 --N 64 --ms 64,128 for a smoke test]"""
import argparse, json, os, statistics, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from head_v5.embedding_head import KASCodec, KASHead
from head_v5 import head_sampled as hs
from head_v5.head_ce import fused_kas_ce, fused_kas_ce_multi
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
ap.add_argument("--V", type=int, default=1131084); ap.add_argument("--d", type=int, default=4096); ap.add_argument("--N", type=int, default=8192)
ap.add_argument("--ms", default="8192,16384,32768"); ap.add_argument("--exact_V", type=int, default=131072); ap.add_argument("--iters", type=int, default=10); ap.add_argument("--warm", type=int, default=3)
a = ap.parse_args(); dev = a.device
g = torch.Generator().manual_seed(0)
# EXACT kas_v10 head at the p1536 table (production candidate): single head, and NTP + 3 MTP heads sharing one cell-table build (production has MTP depth 3)
def exact_arms():
    Ve = a.exact_V
    le = torch.randint(1, 33, (Ve,), generator=g); re = torch.randint(0, 256, (Ve, 32), generator=g, dtype=torch.uint8)
    hd = KASHead(re, le, a.d, KASCodec.onehot8192().to(dev), tok_dropout=0.0).to(dev).train()
    if dev == "cuda": torch.cuda.synchronize(); res_e = torch.cuda.memory_allocated() / 2**30
    else: res_e = float("nan")
    h0 = [torch.randn(a.N, a.d, device=dev) for _ in range(4)]; ys = [torch.randint(0, Ve, (a.N,), device=dev) for _ in range(4)]
    def one():
        for p_ in hd.parameters(): p_.grad = None
        hd.begin_step(torch.Generator().manual_seed(1)); h = h0[0].clone().requires_grad_(True); fused_kas_ce(hd, h, ys[0], 15.0).backward(); hd.end_step()
    def four():
        for p_ in hd.parameters(): p_.grad = None
        hd.begin_step(torch.Generator().manual_seed(1)); hh = [x.clone().requires_grad_(True) for x in h0]
        fused_kas_ce_multi(hd, [(hh[0], ys[0], 1.0)] + [(hh[k], ys[k], 0.1) for k in (1, 2, 3)], 15.0).backward(); hd.end_step()
    r = {"V": Ve, "resident_GiB": res_e}
    for name, fn in (("exact_1head", one), ("exact_4heads_shared", four)):
        for _ in range(a.warm): fn()
        if dev == "cuda": torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
        ts = []
        for _ in range(a.iters):
            if dev == "cuda":
                s_, e_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); s_.record(); fn(); e_.record(); torch.cuda.synchronize(); ts.append(s_.elapsed_time(e_))
            else:
                t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) * 1000)
        pk = (torch.cuda.max_memory_allocated() - base) / 2**30 if dev == "cuda" else float("nan")
        r[name] = {"ms_median": statistics.median(ts), "ms_min": min(ts), "ms_max": max(ts), "peak_GiB_above_resident": pk}
        print(f"{name} V {Ve}: {statistics.median(ts):.1f} ms (min {min(ts):.1f}, max {max(ts):.1f}), peak +{pk:.2f} GiB, resident {res_e:.2f} GiB", flush=True)
    del hd, h0, ys
    if dev == "cuda": torch.cuda.empty_cache()
    return r
exact_res = exact_arms()
lens = torch.randint(1, 33, (a.V,), generator=g); rows = torch.randint(0, 256, (a.V, 32), generator=g, dtype=torch.uint8)
head = KASHead(rows, lens, a.d, KASCodec.onehot8192().to(dev), tok_dropout=0.0).to(dev).eval()
rows, lens = rows.to(dev), lens.to(dev)
hs.init_sparse_state(head)
cnt = torch.rand(a.V, generator=g) ** 4 * 1000; q = (cnt + 0.1) ** 0.75; q = (q / q.sum()).to(dev)
if dev == "cuda": torch.cuda.synchronize(); resident = torch.cuda.memory_allocated() / 2**30
else: resident = float("nan")
out = {"V": a.V, "d": a.d, "N": a.N, "device": dev, "gpu": "cuda" if dev == "cuda" else "cpu", "resident_GiB": resident, "exact": exact_res, "runs": {}}
print(out["gpu"], "resident GiB", resident, flush=True)
for M in [int(x) for x in a.ms.split(",")]:
    gen = torch.Generator(device=dev).manual_seed(1)
    def step():
        h = torch.randn(a.N, a.d, device=dev, requires_grad=True)
        y = torch.multinomial(q, a.N, replacement=True, generator=gen)
        r = hs.sampled_ce_sparse(head, rows, lens, h, y, q, M, generator=gen)
        loss = r[0] if isinstance(r, tuple) else r
        loss.backward(); hs.sparse_apply(head, 1e-3); head.zero_grad(set_to_none=True)
    for _ in range(a.warm): step()
    if dev == "cuda": torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
    ts = []
    for _ in range(a.iters):
        if dev == "cuda":
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); s.record(); step(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
        else:
            t = time.perf_counter(); step(); ts.append((time.perf_counter() - t) * 1000)
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30 if dev == "cuda" else float("nan")
    out["runs"][str(M)] = {"ms_median": statistics.median(ts), "ms_min": min(ts), "ms_max": max(ts), "peak_GiB_above_resident": peak}
    print(f"M {M}: {statistics.median(ts):.1f} ms (min {min(ts):.1f}, max {max(ts):.1f}), peak +{peak:.2f} GiB", flush=True)
json.dump(out, open(a.out, "w"), indent=1); print("HEAD_TIME_DONE")
