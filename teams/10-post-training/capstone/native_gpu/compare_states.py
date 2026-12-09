"""Hash every tensor, number and string of two saved RL states (ignoring wall-clock fields) and report whether they are identical."""
import hashlib, json, sys
from pathlib import Path
import torch

SKIP = {"saved_unix", "write_s", "times_s", "seconds", "_file", "wall_s", "elapsed_s"}

def walk(h, x, path=""):
    if isinstance(x, torch.Tensor):
        h.update(path.encode()); h.update(str(x.dtype).encode()); h.update(str(tuple(x.shape)).encode())
        h.update(x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes() if x.numel() else b"")
    elif isinstance(x, dict):
        for k in sorted(x, key=str):
            if k in SKIP: continue
            walk(h, x[k], f"{path}/{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x): walk(h, v, f"{path}[{i}]")
    else:
        h.update(f"{path}={x!r}".encode())

def digest(p):
    payload = torch.load(p, map_location="cpu", weights_only=False)
    parts = {}
    for k, v in payload.items():
        h = hashlib.sha256(); walk(h, v, k); parts[k] = h.hexdigest()[:16]
    h = hashlib.sha256(); walk(h, payload); return h.hexdigest(), parts

a, b = Path(sys.argv[1]), Path(sys.argv[2])
da, pa = digest(a); db, pb = digest(b)
print(json.dumps({"a": str(a), "b": str(b), "identical": da == db, "sha_a": da, "sha_b": db, "parts_equal": {k: pa[k] == pb.get(k) for k in pa}}))
