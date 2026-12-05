"""Launch the GRPO arms as separate calls of the DEPLOYED app (modal deploy modal_app.py), so each arm gets its own
container and keeps running if this machine disconnects; collect them later.

    MODAL_PROFILE=... G10_GRPO_DATA=... G10_GRPO_CAP_USD=7 python launch.py spawn rerun1 --steps 40 --lora-lr 1e-4 --full-lr 5e-6
    MODAL_PROFILE=... G10_GRPO_DATA=... python launch.py status rerun1
    MODAL_PROFILE=... G10_GRPO_DATA=... python launch.py collect rerun1

spawn writes a reservation to the spend ledger before the first arm starts, so a later launch counts it; collect
releases it and records what the arms cost. The reservation is the worst case of in-container time: each arm runs
with a Modal timeout of its budget + 15 min (the budget pauses training between steps; the timeout also ends a hang).
Container start-up is billed on top.
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("grpo_modal_app", HERE / "modal_app.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
CALLS = m.HOME / "calls"


def ledger(entry: dict) -> None:
    m.LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(m.LEDGER, "a") as f:
        f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), **entry}) + "\n")


def spawn(a) -> None:
    m._check_data()
    arms = a.arms.split(",")
    worst_s = len(arms) * (a.budget_h * 3600 + 900)
    spent = m._guard(worst_s)
    ids_text = (m.DATA / a.ids_file).read_text()
    fn = modal.Function.from_name(m.app.name, "run_arm").with_options(timeout=int(a.budget_h * 3600 + 900))
    reserved = round(worst_s * m.RATE, 4)
    ledger({"kind": "reserved", "run_id": a.run_id, "usd": reserved, "arms": arms})  # before anything can start
    calls = {}
    for arm in arms:
        c = fn.spawn(arm, a.steps, a.seed, a.ppp, a.k, a.max_new, a.heldout_n, a.eval_every, a.eval_k, a.run_id,
                     a.lora_lr, ids_text, None, None, a.budget_h * 3600, full_lr=a.full_lr)
        calls[arm] = c.object_id
    CALLS.mkdir(parents=True, exist_ok=True)
    (CALLS / f"{a.run_id}.json").write_text(json.dumps({"calls": calls, "reserved_usd": reserved, "args": vars(a)}))
    print(json.dumps({"spent_before_usd": round(spent, 4), "reserved_usd": reserved, "cap_usd": m.CAP_USD,
                      "train_problems": len(ids_text.split()), "calls": calls}, indent=1), flush=True)


def collect(a) -> None:
    rec = json.loads((CALLS / f"{a.run_id}.json").read_text())
    out = {"run_id": a.run_id, "arms": {}}
    for arm, cid in rec["calls"].items():
        out["arms"][arm] = modal.FunctionCall.from_id(cid).get()
    out["seconds"] = max(r["seconds"] for r in out["arms"].values())
    out["usd"] = round(sum(r["usd"] for r in out["arms"].values()), 4)
    ledger({"kind": "release", "run_id": a.run_id, "usd": -rec["reserved_usd"]})
    m._record("arms", out, {k: rec["args"][k] for k in ("steps", "seed", "ppp", "k", "max_new")})
    print(json.dumps({arm: {"rc": r["returncode"], "s": r["seconds"], "usd": r["usd"]} for arm, r in
                      out["arms"].items()}, indent=1))


def status(a) -> None:
    rec = json.loads((CALLS / f"{a.run_id}.json").read_text())
    for arm, cid in rec["calls"].items():
        try:
            r = modal.FunctionCall.from_id(cid).get(timeout=0)
            print(arm, "done", r["returncode"], r["seconds"])
        except TimeoutError:
            print(arm, "running or queued")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("spawn")
    s.add_argument("run_id")
    for k_, v_ in dict(steps=40, seed=1234, ppp=64, k=8, max_new=1024, heldout_n=256, eval_every=10, eval_k=2).items():
        s.add_argument(f"--{k_.replace('_', '-')}", type=int, default=v_)
    s.add_argument("--lora-lr", type=float, default=1.0e-4)
    s.add_argument("--full-lr", type=float, default=5.0e-6)
    s.add_argument("--budget-h", type=float, default=1.7)
    s.add_argument("--arms", default="full,lora,dt")
    s.add_argument("--ids-file", default="train_ids_screened.txt")
    for name in ("collect", "status"):
        sub.add_parser(name).add_argument("run_id")
    a = ap.parse_args()
    {"spawn": spawn, "collect": collect, "status": status}[a.cmd](a)
