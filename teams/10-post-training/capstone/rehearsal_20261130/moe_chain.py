"""Part C: the router freeze on Team 5's MoE with a live router_bias (prereg 5.7, C-C1 to C-C8).

    python moe_chain.py standin --inputs inputs.json --run R --device cpu|cuda [--steps 40]
    python moe_chain.py adapter --g5-root ROOT --run-folder R/out/dryrun2-1234 --inputs inputs.json --out R/adapter.yaml [--no-git]
    python moe_chain.py sft --adapter R/adapter.yaml --inputs inputs.json --arm full|lora|dt --out R/sft/<arm> --device D
    python moe_chain.py canary --dt-arm R/sft/dt --out R/keep_canary/dt
    python moe_chain.py rl --adapter R/adapter.yaml --canary R/keep_canary/dt --out R/rl --device D
    python moe_chain.py prove --adapter R/adapter.yaml --run R --inputs inputs.json --device D --out R/proof.json

inputs.json names the private local files: tokenizer, byte_table, train_data, heldout, heldout_sources, overlay (the
g5 overlay folder), sft_train, sft_eval. The stand-in and its RL output carry FIXTURE_SMOKE_NOT_A_RESULT: mechanics only.
The proof functions take state dicts: one comparison per router tensor (exact bytes and max |difference|).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reh_common as C  # noqa: E402  (not "common": that name is Team 7's package)

ROUTER_W = re.compile(r"(^|\.)moe\.router\.weight$")


def team5_env() -> dict:
    return {"PYTHONPATH": str(C.REPO / "teams" / "07-infrastructure")}


def cmd_standin(a) -> int:
    i = json.loads(a.inputs.read_text())
    ov = Path(i["overlay"])
    run = a.run
    cmd = [C.PY, str(C.REPO / "teams" / "05-architecture" / "harness" / "train_week2.py"),
           "--config", str(ov / "configs" / "arms" / "g10_adp_kas_standin.yaml"),
           "--runtime", str(ov / "configs" / "runtime.yaml"), "--resolution", str(ov / "micro1_resolution.yaml"),
           "--tokenizer-release", "frozen-p1536", "--tokenizer", i["tokenizer"], "--byte-table", i["byte_table"],
           "--train-data", i["train_data"], "--heldout-data", i["heldout"], "--heldout-sources", i["heldout_sources"],
           "--eval-batch-tokens", str(a.eval_batch_tokens),
           "--device", a.device, "--seed", "1234", "--run-id", "dryrun2-1234",
           "--checkpoint-store", str(run / "shared" / "ckpt"), "--checkpoint-interval-s", "600",
           "--checkpoint-at-start", "--expert-load-every", "50", "--smoke", "--smoke-steps", str(a.steps),
           "--out", str(run / "standin" / "out" / "dryrun2-1234")]
    r = C.run(cmd, run / "logs" / "standin.log", env=team5_env(), check=False)
    C.write_json(run / "standin_run.json", r)
    return 0 if r["rc"] == 0 else 1


def cmd_adapter(a) -> int:
    i = json.loads(a.inputs.read_text())
    cmd = [C.PY, str(C.TEAM / "capstone" / "make_adapter_config.py"), "--g5-root", str(a.g5_root), "--run-folder",
           str(a.run_folder), "--tokenizer", i["tokenizer"], "--byte-table", i["byte_table"], "--origin",
           "g10_rehearsal", "--out", str(a.out)] + (["--no-git"] if a.no_git else [])
    C.run(cmd, a.out.parent / "logs" / "adapter.log")
    return 0


def cmd_sft(a) -> int:
    i = json.loads(a.inputs.read_text())
    cmd = [C.PY, str(C.TEAM / "capstone" / "sft_g5.py"), "--adapter-config", str(a.adapter), "--train", i["sft_train"],
           "--eval", i["sft_eval"], *C.PARTC["sft_common"], *C.PARTC["arms"][a.arm], "--device", a.device,
           "--eval-batch-tokens", str(a.eval_batch_tokens),
           "--out", str(a.out)]
    if a.steps:
        cmd[cmd.index("--steps") + 1] = str(a.steps)
    r = C.run(cmd, a.out.parent / "logs" / f"sft_{a.arm}.log", check=False)
    C.write_json(a.out.parent / f"{a.arm}.run.json", r)
    return 0 if r["rc"] == 0 else 1


def cmd_canary(a) -> int:
    import canary  # noqa: PLC0415

    a.out.mkdir(parents=True, exist_ok=True)
    for n in canary.FILES:
        shutil.copyfile(a.dt_arm / n, a.out / n)
    C.write_sha256sums(a.out, list(canary.FILES))
    res = canary.verify(a.out, a.dt_arm / "sft_report.json")
    C.write_json(a.out.parent / "canary_verify.json", res)
    print(json.dumps({k: res[k] for k in ("deleted", "deleted_nonzero", "pass")}))
    return 0 if res["pass"] else 1


def rl_config(a, out: Path, pause: int | None) -> dict:
    import yaml  # noqa: PLC0415

    import canary  # noqa: PLC0415
    tpl = yaml.safe_load((C.TEAM / "rl-loop" / "config" / "task11_code_canary.yaml").read_text())
    _, dig = canary.load_masks(a.canary)
    tpl["device"] = a.device
    tpl["out_dir"] = str(out)
    tpl["model"].update(adapter_config=str(a.adapter), init_state=str(a.canary / "model.safetensors"),
                        init_state_sha256=C.sha256_file(a.canary / "model.safetensors"), allow_fixture_smoke=True)
    tpl["task"] = dict(C.PARTC["rl_task"])
    t = tpl["train"]
    for k in ("screen", "reward_pool", "reward_workers", "deadline_unix"):
        t.pop(k, None)
    t.update(C.PARTC["rl_train"])
    t.update(state_dir=str(out / "rl_state"), save_trainable=str(out / "trainable_fp32.pt"),
             save_trainable_dtype="float32",
             keep_zero={"path": str(a.canary / "dt_keep_masks.bin"), "sha256": dig["sha256"],
                        "metadata_sha256": dig["metadata_sha256"], "enforce": False})
    if not a.device.startswith("cuda"):
        t.pop("autocast", None)
    if pause:
        t["max_steps_this_call"] = pause
    return tpl


def cmd_rl(a) -> int:
    import yaml  # noqa: PLC0415

    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    pause = C.PARTC["rl_pause_at"] if a.pause_at is None else a.pause_at
    calls = []
    for n, p in (("config_call1.yaml", pause), ("config.yaml", None)):
        cfg = rl_config(a, out, p)
        if a.steps:
            cfg["train"]["steps"] = a.steps
        (out / n).write_text(yaml.safe_dump(cfg, sort_keys=False))
        calls.append(C.run([C.PY, str(C.TEAM / "rl-loop" / "train.py"), "--config", str(out / n)], out / "train.log",
                           check=False))
    log = (out / "train.log").read_text()
    resumed = [json.loads(x) for x in log.splitlines() if x.startswith('{"resumed_from"')]
    C.write_json(out / "rl_run.json", {"calls": calls, "resumed": resumed})
    return 0 if calls[-1]["rc"] in (0, 4) else 1


# ---------------------------------------------------------------- proof (state-dict functions are unit tested)


def router_tensors(sd: dict) -> dict:
    return {k: v for k, v in sd.items() if ROUTER_W.search(k) or k.endswith("router_bias")}


def tensor_bytes(t) -> bytes:
    return t.detach().to("cpu").contiguous().view(-1).view(__import__("torch").uint8).numpy().tobytes()


def router_hash(sd: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(k for k in sd if ROUTER_W.search(k)):
        t = sd[k].detach().to("cpu").contiguous()
        h.update(f"{k}|{tuple(t.shape)}|{t.dtype}|".encode())
        h.update(tensor_bytes(t))
    return h.hexdigest()


def compare_router(base: dict, other: dict) -> dict:
    """C-C3: every router weight and router_bias of `base` exists in `other` with equal bytes and max |diff| 0."""
    import torch  # noqa: PLC0415

    rb = router_tensors(base)
    rows, fails = {}, []
    for k, v in sorted(rb.items()):
        if k not in other:
            fails.append(f"{k} missing")
            continue
        o = other[k]
        diff = float((o.detach().cpu().double() - v.detach().cpu().double()).abs().max()) if o.shape == v.shape else None
        same = o.shape == v.shape and o.dtype == v.dtype and tensor_bytes(o) == tensor_bytes(v)
        rows[k] = {"max_abs_diff": diff, "bytes_equal": same}
        if not same or diff != 0.0:
            fails.append(k)
    n_w = sum(1 for k in rb if ROUTER_W.search(k))
    n_b = sum(1 for k in rb if k.endswith("router_bias"))
    if n_w == 0:
        fails.append("no router weights found")
    del torch
    return {"router_weights": n_w, "router_bias_buffers": n_b, "tensors": rows, "failures": fails, "pass": not fails}


def bias_live(sd: dict) -> dict:
    """C-C1: every MoE layer's router_bias has a nonzero entry."""
    per = {k: int((v != 0).sum()) for k, v in sorted(sd.items()) if k.endswith("router_bias")}
    return {"layers": len(per), "nonzero_per_layer": per,
            "max_abs": max((float(v.abs().max()) for k, v in sd.items() if k.endswith("router_bias")), default=0.0),
            "pass": bool(per) and all(n > 0 for n in per.values())}


def gammas(model) -> list[float]:
    return [float(m.balance_gamma) for m in model.modules() if hasattr(m, "balance_gamma")]


def wrong_reader_cases(model, base_sd: dict, probe_rows: list[dict], device: str, micro_tokens: int = 2048) -> dict:
    """C-C5: (a) the same weights read with bias_gamma 0 route some probe positions to another expert set; (b) a state
    dict without router_bias loads without error and the bias comparison then fails; (c) a router weight moved by 1e-3
    changes the router hash."""
    import torch  # noqa: PLC0415

    sft_g5 = C.load_module("sft_g5", C.TEAM / "capstone" / "sft_g5.py")
    routing = C.load_module("routing", C.TEAM / "rl-loop" / "routing.py")
    m1 = copy.deepcopy(model)
    m1.load_state_dict(base_sd, strict=True)
    m0 = copy.deepcopy(m1)
    for m in m0.modules():
        if hasattr(m, "balance_gamma"):
            m.balance_gamma = 0.0
    r1 = sft_g5.routing_probe(m1, probe_rows, device, micro_tokens)
    r0 = sft_g5.routing_probe(m0, probe_rows, device, micro_tokens)
    flip = float(routing.set_flip(r1, r0).float().mean()) if r1 is not None else None
    no_bias = {k: v for k, v in base_sd.items() if not k.endswith("router_bias")}
    m2 = copy.deepcopy(model)
    err = None
    try:
        m2.load_state_dict(no_bias, strict=True)
    except Exception as e:  # noqa: BLE001
        err = repr(e)[:200]
    loaded = {k: v for k, v in m2.state_dict().items()}
    cmp_b = compare_router(base_sd, loaded)
    moved = {k: v.clone() for k, v in base_sd.items()}
    k0 = sorted(k for k in moved if ROUTER_W.search(k))[0]
    with torch.no_grad():
        moved[k0].view(-1)[0] += 1e-3
    return {"a_gamma0_set_flip_share": flip, "a_pass": flip is not None and flip > 0,
            "b_load_error": err, "b_bias_check_fails": not cmp_b["pass"], "b_pass": err is None and not cmp_b["pass"],
            "c_hash_changed": router_hash(moved) != router_hash(base_sd), "c_pass": router_hash(moved) != router_hash(base_sd),
            "probe_positions": int(r1.shape[1]) if r1 is not None else 0}


def load_sd(path: Path) -> dict:
    import torch  # noqa: PLC0415
    from safetensors.torch import load_file  # noqa: PLC0415

    if path.suffix == ".safetensors":
        return load_file(str(path))
    obj = torch.load(path, map_location="cpu", weights_only=False)
    return obj


REQUIRED_PROOF_ARMS = {"full", "lora", "dt", "after_rl"}


def proof_pass(c1: dict, arms: dict, c5: dict) -> bool:
    """Require live bias (C-C1), all three SFT comparisons plus post-RL (C-C3), and all wrong-reader checks (C-C5)."""
    return bool(
        c1.get("pass")
        and set(arms) == REQUIRED_PROOF_ARMS
        and all(v.get("pass") for v in arms.values())
        and c5.get("a_pass")
        and c5.get("b_pass")
        and c5.get("c_pass")
    )


def cmd_prove(a) -> int:
    import torch  # noqa: PLC0415

    sys.path.insert(0, str(C.TEAM / "rl-loop"))
    import team5_adapter  # noqa: PLC0415
    res = team5_adapter.build(str(a.adapter), device=a.device)
    model = res.require_bundle().model
    spec = res.require_bundle().spec
    base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    out = {"adapter_status": res.status, "spec_bias_gamma": spec.get("moe", {}).get("bias_gamma"),
           "fresh_reader_balance_gamma": sorted(set(gammas(model)))}
    out["C-C1"] = {**bias_live(base_sd), "balance_gamma_values": out["fresh_reader_balance_gamma"]}
    run = a.run
    arms = {}
    for arm in ("full", "lora", "dt"):
        p = run / "sft" / arm / "model.safetensors"
        if p.is_file():
            arms[arm] = compare_router(base_sd, load_sd(p))
    rl_dir = run / "rl"
    if (rl_dir / "trainable_fp32.pt").is_file():
        after = dict(load_sd(run / "keep_canary" / "dt" / "model.safetensors"))
        trained = torch.load(rl_dir / "trainable_fp32.pt", map_location="cpu")
        overlap = [k for k in trained if ROUTER_W.search(k) or k.endswith("router_bias")]
        after.update(trained)
        arms["after_rl"] = {**compare_router(base_sd, after), "router_tensors_in_trainable_file": overlap}
    out["C-C3"] = arms
    i = json.loads(a.inputs.read_text())
    rows = [json.loads(x) for x in Path(i["sft_eval"]).read_text().splitlines() if x.strip()]
    rows = sorted(rows, key=lambda r: r["id"])[:8]
    rows = [{"input_ids": r["input_ids"][:512], "loss_mask": r.get("loss_mask", [1] * len(r["input_ids"]))[:512]}
            for r in rows]
    out["C-C5"] = wrong_reader_cases(model, base_sd, rows, a.device)
    out["pass"] = proof_pass(out["C-C1"], arms, out["C-C5"])
    C.write_json(a.out, out)
    print(json.dumps({"C-C1": out["C-C1"]["pass"], "C-C3": {k: v["pass"] for k, v in arms.items()},
                      "C-C5": {k: out["C-C5"][k] for k in ("a_gamma0_set_flip_share", "b_pass", "c_pass")},
                      "pass": out["pass"]}))
    return 0 if out["pass"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("standin")
    s.add_argument("--inputs", type=Path, required=True)
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--device", default="cpu")
    s.add_argument("--steps", type=int, default=C.PARTC["standin_steps"])
    s.add_argument("--eval-batch-tokens", type=int, required=True,
                   help="token budget for train_week2 held-out scoring (no default)")
    d = sub.add_parser("adapter")
    d.add_argument("--g5-root", type=Path, required=True)
    d.add_argument("--run-folder", type=Path, required=True)
    d.add_argument("--inputs", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--no-git", action="store_true")
    f = sub.add_parser("sft")
    f.add_argument("--adapter", type=Path, required=True)
    f.add_argument("--inputs", type=Path, required=True)
    f.add_argument("--arm", choices=sorted(C.PARTC["arms"]), required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--device", default="cpu")
    f.add_argument("--steps", type=int)
    f.add_argument("--eval-batch-tokens", type=int, required=True,
                   help="token budget for sft_g5 held-out scoring (no default)")
    c = sub.add_parser("canary")
    c.add_argument("--dt-arm", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("rl")
    r.add_argument("--adapter", type=Path, required=True)
    r.add_argument("--canary", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--device", default="cpu")
    r.add_argument("--pause-at", type=int)
    r.add_argument("--steps", type=int)
    p = sub.add_parser("prove")
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if getattr(a, "eval_batch_tokens", None) is not None and a.eval_batch_tokens < 1:
        ap.error("--eval-batch-tokens must be at least 1; there is no default")
    os.environ.setdefault("PYTHONPATH", str(C.REPO / "teams" / "07-infrastructure"))
    return {"standin": cmd_standin, "adapter": cmd_adapter, "sft": cmd_sft, "canary": cmd_canary, "rl": cmd_rl,
            "prove": cmd_prove}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
