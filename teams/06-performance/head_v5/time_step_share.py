"""Share of the stage 0 training step taken by the head (labelled proxy): whole forward+backward steps at the stage 0 width with 2 and 3 layers, split into a per-layer and a fixed part.
Needs the V5 model tree (V5_TREE=...) and a dictionary package (DICT_TABLES=...tables). Not runnable from main alone; the head-only tables are made by time_exact.py and time_sampled.py."""
import os, sys, time, json, pickle, dataclasses, numpy as np, torch
sys.path.insert(0, os.environ["V5_TREE"])          # the V5 model tree (v5/run.py, v5/model/model.py): NOT on main; this script is kept for provenance of the step-share table
from v5.run import load_stage, build_config
from v5.model.model import V5Model
from v5.model.context import BatchContext
D = os.environ["DICT_TABLES"].rstrip("/") + "/"          # a dictionary package tables folder
tbs = pickle.load(open(D + "units_bytes.pkl", "rb")); inv = np.fromfile(D + "inv.u32", dtype="<u4"); V = len(inv)
rows = np.zeros((V, 32), np.uint8); lens = np.zeros(V, np.int64)
for b in range(V):
    x = tbs[int(inv[b])]; n = min(len(x), 32); rows[b, :n] = np.frombuffer(x[:n], np.uint8); lens[b] = max(n, 1)
base = build_config(load_stage("stage0")); print("stage0 cfg: d", base.d_model, "pattern", base.pattern, "ffn", base.ffn, "d_ffn", base.d_ffn, "mtp_depths", base.mtp_depths, "stack", base.stack_mode, flush=True)
def run(nl, B, T):
    cfg = dataclasses.replace(base, pattern="G" * nl, stack_mode="midpoint_stored" if False else base.stack_mode)
    torch.manual_seed(0); m = V5Model(cfg, torch.from_numpy(rows), torch.from_numpy(lens)).cuda().train()
    ids = torch.randint(0, 1000, (B, T + 1 + cfg.mtp_depths), device="cuda")
    def step():
        m.begin_step()
        with torch.autocast("cuda", dtype=torch.bfloat16): out = m(ids, BatchContext())
        out["loss"].backward(); m.end_step(); m.zero_grad(set_to_none=True)
    for _ in range(2): step()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    for _ in range(3): step()
    torch.cuda.synchronize(); ms = (time.time() - t0) / 3 * 1000; pk = torch.cuda.max_memory_allocated() / 2**30
    n = sum(p.numel() for p in m.parameters()); del m, ids; torch.cuda.empty_cache(); return ms, pk, n
out = []
for nl in (2, 4):
    try: ms, pk, n = run(nl, 2, 4096); out.append((nl, ms, pk, n)); print(json.dumps({"layers": nl, "tokens": 8192, "step_fwd_bwd_ms": round(ms, 0), "peak_GiB": round(pk, 2), "params_M": round(n / 1e6, 0)}), flush=True)
    except torch.cuda.OutOfMemoryError: print("OOM at", nl, flush=True); torch.cuda.empty_cache()
if len(out) == 2:
    (l1, m1, _, _), (l2, m2, _, _) = out; c = (m2 - m1) / (l2 - l1); F = m1 - l1 * c
    print(json.dumps({"per_layer_ms": round(c), "fixed_ms_head_mtp_embed": round(F), "step_at_8_layers_ms": round(F + 8 * c), "fixed_share_at_8_layers": round(F / (F + 8 * c), 3), "fixed_share_at_20_layers": round(F / (F + 20 * c), 3)}))
