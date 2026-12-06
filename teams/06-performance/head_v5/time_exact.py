"""Head-only time of the EXACT head (fused_kas_ce, kas_v10) at production width: forward + backward of the softcapped CE over all V rows.
Makes the table in HEAD_TIME (rows: M tokens per call; columns: ms, peak GiB). M is tokens (positions) per call, not sampled rows.
  python teams/06-performance/head_v5/time_exact.py --V 1131084 --width 4096 --ms 8192,16384,32768            (GPU: the real table)
  python teams/06-performance/head_v5/time_exact.py --device cpu --V 3000 --width 64 --ms 64,128 --iters 2      (CPU smoke: tiny, only checks that it runs)
--tables DIR (optional): a dictionary package's tables folder (units_bytes.pkl, inv.u32) to use the real byte rows; default random rows (the cost does not depend on the bytes)."""
import os, sys, time, json, pickle, argparse, statistics
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from head_v5.embedding_head import KASCodec, KASHead
from head_v5.head_ce import fused_kas_ce
ap = argparse.ArgumentParser(); ap.add_argument("--V", type=int, default=1131084); ap.add_argument("--width", type=int, default=4096); ap.add_argument("--ms", default="8192,16384,32768")
ap.add_argument("--device", default="cuda"); ap.add_argument("--iters", type=int, default=3); ap.add_argument("--warm", type=int, default=2); ap.add_argument("--tables", default=None)
a = ap.parse_args(); dev = a.device
if a.tables:
    tbs = pickle.load(open(a.tables + "/units_bytes.pkl", "rb")); inv = np.fromfile(a.tables + "/inv.u32", dtype="<u4"); V = len(inv)
    rows = np.zeros((V, 32), np.uint8); lens = np.zeros(V, np.int64)
    for b in range(V):
        x = tbs[int(inv[b])]; n = min(len(x), 32); rows[b, :n] = np.frombuffer(x[:n], np.uint8); lens[b] = max(n, 1)
    rows, lens = torch.from_numpy(rows), torch.from_numpy(lens)
else:
    V = a.V; g = torch.Generator().manual_seed(0); lens = torch.randint(1, 33, (V,), generator=g); rows = torch.randint(0, 256, (V, 32), generator=g, dtype=torch.uint8)
head = KASHead(rows, lens, a.width, KASCodec.onehot8192(), tok_dropout=0.05).to(dev).train()
object.__setattr__(head, "codec", head.codec.to(dev))
sync = (lambda: torch.cuda.synchronize()) if dev == "cuda" else (lambda: None)
base = torch.cuda.memory_allocated() / 2**30 if dev == "cuda" else float("nan"); res = []
for M in [int(x) for x in a.ms.split(",")]:
    torch.manual_seed(0); h = torch.randn(M, a.width, device=dev, dtype=torch.bfloat16 if dev == "cuda" else torch.float32, requires_grad=True); y = torch.randint(0, V, (M,), device=dev)
    def step():
        head.begin_step()
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            l = fused_kas_ce(head, h, y)
        l.backward(); head.end_step(); head.zero_grad(set_to_none=True); h.grad = None
    try:
        for _ in range(a.warm): step()
        sync(); ts = []
        if dev == "cuda": torch.cuda.reset_peak_memory_stats()
        for _ in range(a.iters):
            t = time.perf_counter(); step(); sync(); ts.append((time.perf_counter() - t) * 1000)
        pk = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else float("nan")
        res.append({"M": M, "head_fwd_bwd_ms": round(statistics.median(ts), 1), "peak_GiB": round(pk, 2)})
    except torch.cuda.OutOfMemoryError:
        res.append({"M": M, "oom": True}); torch.cuda.empty_cache()
    print(json.dumps(res[-1]), flush=True)
print(json.dumps({"width": a.width, "V": V, "device": dev, "head_params_and_buffers_GiB": round(base, 2), "results": res}))
