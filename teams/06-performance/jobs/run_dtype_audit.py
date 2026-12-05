"""T06 R4: bf16 dtype audit (every fp32 island) and a profile per component, for one training step.

    PYTHONPATH=. python jobs/run_dtype_audit.py --target bench --config configs/tiny_cpu.yaml --out <dir> \
        data.source=synthetic run.device=cpu optim.name=polar_muon_adamw          # CPU check
    PYTHONPATH=. python jobs/run_dtype_audit.py --target v4 --out <dir> model.ce_impl=kas_v10     # needs CUDA

--target bench: perfkit.bench's own build + train_step (models/gpt.py, configs/*.yaml; key=value overrides).
--target v4:    the V4 step of jobs/run_v4_baseline_1b.py (V4 body in bf16, no autocast, MasterAdamW on fp32 master
                copies; configs/v4_baseline_1b.yaml + overrides). V4's DeltaNet, GSA and Sinkhorn have no CPU path,
                so this target needs CUDA.
The step is run --warmup times first (optimizer state exists, kernels are compiled), then once under the audit and
once under the profiler. Writes <out>/<name>.json (audit, profile, environment) and <name>.md.
The production config is set at the 5 Dec briefing: pass it with --config / overrides; nothing here is fixed to a size.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "jobs"))
from perfkit.dtype_audit import audit_step, profile_markdown, profile_step  # noqa: E402


def git_state():
    def g(*a):
        try:
            return subprocess.check_output(["git", "-C", str(ROOT), *a], text=True).strip()
        except Exception:
            return "unknown"
    return {"git_sha": g("rev-parse", "HEAD"), "git_dirty": bool(g("status", "--porcelain", "--", "."))}


def bench_target(config, overrides):
    from models.config import load_config
    from perfkit.bench import build, pick_device, train_step

    cfg = load_config(config, overrides)
    dev = pick_device(cfg["run"]["device"]) if "device" in cfg["run"] else torch.device("cpu")
    s = build(cfg, dev)

    def step(region):
        train_step(s)
    opts = [o for _, o in s.opt.named]
    info = {"target": "bench", "config": str(config), "overrides": list(overrides), "run_dtype": s.dtype,
            "device_type": dev.type, "notes": s.notes}
    return s.core, step, opts, [], info, dev


def v4_target(config, overrides):
    from models.kas_v2 import load_kas_table  # noqa: F401  (the head's table must load before timing)
    from models.v4_kas import V4KAS
    from run_v4_baseline_1b import MasterAdamW, set_key

    assert torch.cuda.is_available(), "V4's DeltaNet (fla), GSA and Sinkhorn kernels need CUDA"
    cfg = yaml.safe_load(open(config))
    for kv in overrides:
        k, v = kv.split("=", 1)
        set_key(cfg, k, v)
    dev = torch.device("cuda")
    mc, dc = cfg["model"], cfg["data"]
    torch.manual_seed(1234)
    model = V4KAS(head=mc["head"], shape=mc["shape"], vocab_size=mc["vocab_size"], kas_prior=mc["kas_prior"],
                  ce_chunks=mc["ce_chunks"], ce_impl=mc.get("ce_impl", "chunked")).to(dev).body_to(torch.bfloat16).train()
    opt = MasterAdamW(model.parameters(), cfg["optim"])
    g = torch.Generator().manual_seed(1235)
    ids = torch.randint(0, mc["vocab_size"], (int(dc["batch"]), int(dc["seq"]) + 2), generator=g).to(dev)

    def step(region):
        _, loss, _ = model(ids)
        loss.backward()
        opt.step()
        opt.zero_grad()
    masters = [dict(optimizer="MasterAdamW", param=n, key="master_weight", param_dtype=str(p.dtype).replace("torch.", ""),
                    dtype=str(m.dtype).replace("torch.", ""), shape=list(m.shape), numel=m.numel())
               for (n, p), (p2, m) in zip([(n, p) for n, p in model.named_parameters() if p.requires_grad], opt.pairs)
               if p is p2]
    info = {"target": "v4", "config": str(config), "overrides": list(overrides), "ce_impl": mc.get("ce_impl", "chunked"),
            "head": mc["head"], "shape": mc["shape"], "batch": dc["batch"], "seq": dc["seq"], "device_type": "cuda",
            "provenance": getattr(model, "provenance", None)}
    return model, step, [opt.opt], masters, info, dev


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", choices=("bench", "v4"), required=True)
    ap.add_argument("--config", default=None, help="default: configs/base.yaml (bench), configs/v4_baseline_1b.yaml (v4)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--name", default=None, help="file name stem (default: dtype_audit_<target>)")
    ap.add_argument("--warmup", type=int, default=2, help="untimed steps before the audit (default 2)")
    ap.add_argument("--no-profile", action="store_true")
    ap.add_argument("overrides", nargs="*", help="key=value")
    a = ap.parse_args(argv)
    config = a.config or str(ROOT / ("configs/v4_baseline_1b.yaml" if a.target == "v4" else "configs/base.yaml"))
    model, step, opts, extra_state, info, dev = (v4_target if a.target == "v4" else bench_target)(config, a.overrides)
    for _ in range(a.warmup):
        step(lambda label: __import__("contextlib").nullcontext())
    rep = audit_step(model, step, optimizers=opts)
    rep.opt_state.extend(extra_state)
    prof = [] if a.no_profile else profile_step(model, step, device=dev)
    env = {"torch": torch.__version__, "python": platform.python_version(),
           "cuda": torch.version.cuda if dev.type == "cuda" else None,
           "gpu_memory_GiB": round(torch.cuda.get_device_properties(dev).total_memory / 2**30) if dev.type == "cuda" else None,
           **git_state()}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = a.name or f"dtype_audit_{a.target}"
    (out / f"{stem}.json").write_text(json.dumps({"info": info, "env": env, "audit": rep.to_dict(), "profile": prof},
                                                 indent=1, default=str))
    md = [f"# dtype audit: {info['target']}", "", "```", json.dumps({**info, **env}, default=str), "```", "",
          "## fp32 islands per component", "", rep.markdown(), ""]
    if prof:
        md += ["## profile per component (one step)", "", profile_markdown(prof), ""]
    (out / f"{stem}.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"\nwrote {out / (stem + '.json')} and {stem}.md")


if __name__ == "__main__":
    main()
