"""Open checkpoint.pt with weights_only=True and compare the resolved config with the run's manifest."""
import json, sys, hashlib
from pathlib import Path
import torch
run, tree = Path(sys.argv[1]), Path(sys.argv[2])
import numpy
allowed = [numpy._core.multiarray._reconstruct, numpy.ndarray, numpy.dtype]
allowed += [type(numpy.dtype(t)) for t in ("uint32", "uint64", "int64", "float64", "float32")]
with torch.serialization.safe_globals(allowed):
    ck = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True, mmap=True)
print("weights_only=True load ok; extra globals allowed: numpy array types only")
print("top-level keys:", sorted(ck))
for k, v in ck.items():
    if not isinstance(v, dict):
        text = repr(v)
        print(" ", k, "=", text if len(text) <= 120 else f"<{type(v).__name__}, {len(text)} characters>")
state = ck["model"]
n = sum(v.numel() for v in state.values())
print("model tensors:", len(state), "elements:", n, "dtypes:", sorted({str(v.dtype) for v in state.values()}))
h = hashlib.sha256()
for name, value in sorted(state.items()):
    h.update(name.encode()); h.update(str(value.dtype).encode()); h.update(str(tuple(value.shape)).encode())
    h.update(value.detach().cpu().contiguous().numpy().tobytes())
want = json.loads((run / "summary.json").read_text())["final_model_sha256"]
print("state-dict hash:", h.hexdigest(), "MATCH" if h.hexdigest() == want else "DIFFERENT from summary.json " + want)
sys.path.insert(0, str(tree / "teams/05-architecture/harness"))
from week2.config import load_runtime
cfg = load_runtime(tree / "teams/05-architecture/configs/arms/dryrun2.yaml")
man = json.loads((run / "manifest.json").read_text())
same = cfg["model"] == man["config"]["model"]
print("resolved model config equals manifest config.model:", same)
if not same:
    for k in sorted(set(cfg["model"]) | set(man["config"]["model"])):
        if cfg["model"].get(k) != man["config"]["model"].get(k):
            print("  differs:", k, cfg["model"].get(k), "|", man["config"]["model"].get(k))
