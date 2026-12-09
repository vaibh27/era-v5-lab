"""config/dr2_matched_compare_template.yaml: every key is one rl-loop/train.py reads, the arms differ only where the
template says they may, the settings respect train.py's own refusals, and each arm runs through train.train().

Two layers:
  1. Static: train.py's source is parsed (ast, nothing executed) for the keys it reads from cfg, cfg["model"],
     cfg["task"], cfg["train"], train.dt, train.lora, train.quant and the VLLMSampler keyword arguments. A key the
     trainer never reads (a typo such as `tis_clp`) fails here instead of being silently ignored at launch.
  2. Live: each merged arm (and the quantized-rollout variant) runs 2 steps of train.train() on CPU with only the
     environment swapped (tiny random OLMoE, toy task, hf_batch instead of vLLM, short lengths, tmp paths). Every
     method block (lr, lora, dt with its alpha_steps rule, save_trainable, routing_log, fail_on_lost_update, dr_grpo +
     tis_clip + sampler quant) goes through the real trainer. Measured on transformers >= 5.19 (OLMoE fused 3D experts);
     test_dt_gate_targets_need_linear_gate_proj_layers skips on transformers 4.x where experts remain nn.Linear.

Run:  python -m pytest teams/10-post-training/rl-loop/test_dr2_template_config.py -q -p no:cacheprovider
"""
from __future__ import annotations

import ast
import copy
import sys
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "config" / "dr2_matched_compare_template.yaml"
TRAIN_SRC = (HERE / "train.py").read_text(encoding="utf-8")
sys.path.insert(0, str(HERE))


# ---------------------------------------------------------------------------------------------- template helpers
def load_template() -> dict:
    return yaml.safe_load(TEMPLATE.read_text(encoding="utf-8"))


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def arm_configs(tpl: dict) -> dict[str, dict]:
    cfgs = {name: deep_merge(tpl["base"], over) for name, over in tpl["arms"].items()}
    cfgs["quantized_rollout_full"] = deep_merge(cfgs["full"], tpl["variants"]["quantized_rollout_full"])
    return cfgs


# ----------------------------------------------------------------------------------- keys train.py actually reads
def _const_str(node) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _is_cfg_section(node, section: str) -> bool:  # cfg["model"] / cfg["task"] / cfg["train"]
    return (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "cfg"
            and _const_str(node.slice) == section)


def read_keys(src: str = TRAIN_SRC) -> dict[str, set[str]]:
    """String keys read through X["k"], X.get("k") and tuples of names fed to {k_: X.get(k_) for k_ in (...)}."""
    names = {"cfg": "top", "t": "train", "mcfg": "model", "tcfg": "task", "dt_cfg": "dt", "lora_cfg": "lora",
             "quant_cfg": "quant"}
    sections = {"model": "model", "task": "task", "train": "train"}
    keys: dict[str, set[str]] = {v: set() for v in names.values()}

    def owner(node) -> str | None:
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id]
        for sec, kind in sections.items():
            if _is_cfg_section(node, sec):
                return kind
        return None

    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            who, key = owner(node.value), _const_str(node.slice)
            if who and key:
                keys[who].add(key)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
            who = owner(node.func.value)
            if who and node.args:
                key = _const_str(node.args[0])
                if key:
                    keys[who].add(key)
                elif isinstance(node.args[0], ast.Name):  # {k_: X.get(k_) for k_ in (...)}: resolved below
                    pass
        elif isinstance(node, ast.DictComp):  # {k_: cfg["model"].get(k_) for k_ in ("kind", ...)}
            val = node.value
            if isinstance(val, ast.Call) and isinstance(val.func, ast.Attribute) and val.func.attr == "get":
                who = owner(val.func.value)
                it = node.generators[0].iter
                if who and isinstance(it, ast.Tuple):
                    keys[who].update(s for s in map(_const_str, it.elts) if s)
    # state_identity: keys = ("algo", ...); keys += ("autocast",) ...; train = {k_: t.get(k_) for k_ in keys}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AugAssign)):
            tgt = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(tgt, ast.Name) and tgt.id == "keys" and isinstance(node.value, ast.Tuple):
                keys["train"].update(s for s in map(_const_str, node.value.elts) if s)
    return keys


def vllm_kwargs(src: str = (HERE / "rollout.py").read_text(encoding="utf-8")) -> set[str]:
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ClassDef) and node.name == "VLLMSampler":
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "__init__":
                    return {a.arg for a in fn.args.args + fn.args.kwonlyargs} - {"self", "model_path", "seed"}
    raise AssertionError("rollout.VLLMSampler.__init__ not found")


def quant_schemes() -> tuple[str, ...]:
    tree = ast.parse((HERE / "quant_rollout.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "SCHEMES":
            return tuple(ast.literal_eval(node.value))
    raise AssertionError("quant_rollout.SCHEMES not found")


def unknown_keys(cfg: dict, keys: dict[str, set[str]], vkw: set[str]) -> list[str]:
    bad = [f"top.{k}" for k in cfg if k not in keys["top"]]
    for sec in ("model", "task", "train"):
        bad += [f"{sec}.{k}" for k in cfg.get(sec, {}) if k not in keys[sec]]
    t = cfg.get("train", {})
    for sub in ("dt", "lora", "quant"):
        if isinstance(t.get(sub), dict):
            bad += [f"train.{sub}.{k}" for k in t[sub] if k not in keys[sub]]
    if isinstance(t.get("vllm"), dict):
        bad += [f"train.vllm.{k}" for k in t["vllm"] if k not in vkw]
    return bad


def refusals(cfg: dict, algos: tuple[str, ...], schemes: tuple[str, ...]) -> list[str]:
    """train.py's config refusals that can be checked without a model (same conditions as in train())."""
    t, kind, why = cfg["train"], cfg["model"]["kind"], []
    v1 = t["algo"] == "objective_v1"
    if t["algo"] not in algos:
        why.append(f"unknown algo {t['algo']}")
    if v1 and float(t.get("kl_coef", 0)) > 0:
        why.append("objective_v1 with kl_coef")
    if v1 and t.get("tis_clip"):
        why.append("objective_v1 with tis_clip")
    sampler = t.get("sampler")
    if float(t["temperature"]) != 1.0:
        why.append("train.temperature must be 1.0")
    if v1 and sampler == "vllm" and float(t["temperature"]) != 1.0:
        why.append("objective_v1 + vllm needs temperature 1.0")
    if (sampler == "quant") != (t.get("quant") is not None):
        why.append("sampler quant and train.quant come together")
    if t.get("quant") is not None:
        if t["quant"].get("scheme") not in schemes:
            why.append(f"quant scheme {t['quant'].get('scheme')} not in {schemes}")
        if float(t["temperature"]) != 1.0 or t.get("dt") or t.get("logprob_gate"):
            why.append("sampler quant needs temperature 1.0 and no dt / logprob_gate")
    if t.get("dt") and (not v1 or kind == "team5_adapter" or t.get("trainable") or t.get("logprob_gate")):
        why.append("train.dt needs objective_v1, an hf model, no trainable patterns, no logprob_gate")
    if t.get("lora") and (t.get("dt") or t.get("trainable") or sampler == "quant" or kind not in ("hf", "tiny_olmoe")):
        why.append("train.lora needs kind hf/tiny_olmoe, no dt, no trainable, no sampler quant")
    if cfg["model"].get("dense") and t.get("router_trainable"):
        why.append("model.dense with router_trainable")
    return why


def flatten(d: dict, prefix: str = "") -> dict[str, object]:
    out = {}
    for k, v in d.items():
        p = f"{prefix}{k}"
        out.update(flatten(v, p + ".") if isinstance(v, dict) else {p: v})
    return out


# ------------------------------------------------------------------------------------------------- static tests
# train.lora (LoRA as the RL method) arrives with PR #199. Before it merges, train.py reads no `lora` key, so the LoRA
# arm cannot pass; its checks skip with this reason and run in full once #199 is in the tree.
LORA_IN_TRAINER = "lora" in read_keys()["train"]
NEEDS_199 = pytest.mark.skipif(not LORA_IN_TRAINER, reason="train.lora lands with PR #199 (not in this tree yet)")
ARMS = [pytest.param("full"), pytest.param("lora", marks=NEEDS_199), pytest.param("dt"),
        pytest.param("quantized_rollout_full")]
over_arms = pytest.mark.parametrize("arm", ARMS)


def test_template_is_marked_unrun_and_holds_no_results():
    tpl = load_template()
    assert tpl["template"]["status"] == "template: not yet run on DR2 checkpoint"
    assert tpl["template"]["results"] == "none"
    assert set(tpl["arms"]) == {"full", "lora", "dt"}
    assert (HERE.parent / tpl["template"]["checklist"].split("teams/10-post-training/", 1)[1]).is_file()


def test_key_reader_finds_known_keys_and_misses_nothing_obvious():
    k = read_keys()
    # spot checks on every section, so a refactor that hides keys from the parser fails here, not silently
    assert {"algo", "k", "max_new", "lr", "tis_clip", "sampler", "quant", "dt", "save_trainable",
            "routing_log", "routing_probe", "fail_on_lost_update", "fp32_master", "state_dir", "vllm"} <= k["train"]
    assert {"kind", "path", "dtype", "stop_at_eos", "dense", "config"} <= k["model"]
    assert {"kind", "tasks", "train_ids", "heldout_ids", "instruction_file"} <= k["task"]
    assert {"seed", "device", "out_dir"} <= k["top"]
    assert {"alpha_steps", "alpha_start", "alpha_end", "targets", "eta", "prior_strength", "lambda",
            "calib_prompts"} <= k["dt"]
    assert {"scheme", "max_k3", "guard"} <= k["quant"]
    if LORA_IN_TRAINER:
        assert {"r", "alpha"} <= k["lora"]
    assert {"gpu_memory_utilization", "max_model_len"} <= vllm_kwargs()


@over_arms
def test_every_key_is_read_by_train_py(arm):
    cfg = arm_configs(load_template())[arm]
    assert unknown_keys(cfg, read_keys(), vllm_kwargs()) == []


def test_a_typo_is_caught():
    keys, vkw = read_keys(), vllm_kwargs()
    cfg = arm_configs(load_template())["quantized_rollout_full"]
    bad = copy.deepcopy(cfg)
    bad["train"]["tis_clp"] = bad["train"].pop("tis_clip")
    bad["train"]["quant"]["max_k"] = 0.05
    bad["train"]["vllm"]["gpu_mem"] = 0.3
    bad["model"]["stop_eos"] = True
    assert sorted(unknown_keys(bad, keys, vkw)) == ["model.stop_eos", "train.quant.max_k", "train.tis_clp",
                                                    "train.vllm.gpu_mem"]


@over_arms
def test_settings_pass_train_py_refusals(arm):
    import grpo  # noqa: PLC0415

    cfg = arm_configs(load_template())[arm]
    assert refusals(cfg, grpo.ALL_ALGOS, quant_schemes()) == []


def test_refusal_checker_matches_train_py_on_known_bad_settings():
    import grpo  # noqa: PLC0415

    cfgs = arm_configs(load_template())
    v1_tis = copy.deepcopy(cfgs["full"])
    v1_tis["train"]["tis_clip"] = 2.0
    lora_g5 = copy.deepcopy(cfgs["lora"])
    lora_g5["model"]["kind"] = "team5_adapter"
    dt_g5 = copy.deepcopy(cfgs["dt"])
    dt_g5["model"]["kind"] = "team5_adapter"
    lora_q = deep_merge(cfgs["lora"], load_template()["variants"]["quantized_rollout_full"])
    for bad in (v1_tis, lora_g5, dt_g5, lora_q):
        assert refusals(bad, grpo.ALL_ALGOS, quant_schemes()), bad["train"]
    # the header's hard limit is train.py's: if Team 5 LoRA / DT support lands, update the template and this test
    assert "train.dt needs algo objective_v1, an hf model" in TRAIN_SRC
    if LORA_IN_TRAINER:
        assert "train.lora needs a Hugging Face model (kind hf or tiny_olmoe)" in TRAIN_SRC


def test_arms_are_matched():
    tpl = load_template()
    allowed = set(tpl["template"]["changes_between_arms"])
    flat = {a: flatten(c) for a, c in arm_configs(tpl).items() if a in tpl["arms"]}
    every = set().union(*flat.values())
    differ = {k for k in every if len({repr(f.get(k)) for f in flat.values()}) > 1}
    assert {k.split(".")[1] if k.startswith("train.") else k for k in differ} <= allowed, sorted(differ)


def test_method_settings_follow_the_week5_findings():
    cfgs = arm_configs(load_template())
    full, lora, dt, q = (cfgs[a]["train"] for a in ("full", "lora", "dt", "quantized_rollout_full"))
    assert full["lr"] == 5.0e-6
    assert 1.0e-4 <= lora["lr"] <= 2.0e-4
    assert dt["dt"]["alpha_steps"] == dt["steps"] * dt["ppo_epochs"]
    for t in (full, lora, dt):
        assert t["algo"] == "objective_v1" and t["ppo_epochs"] == 1 and t["tr_epsilon"] == 0.2
        assert t["fp32_master"] is True and t["fail_on_lost_update"] is True and t["kl_coef"] == 0.0
        assert t["save_trainable"].endswith("trainable.pt")
    assert q["algo"] == "dr_grpo" and q["tis_clip"] == 2.0 and q["quant"]["max_k3"] <= 0.05


# --------------------------------------------------------------------------------------------------- live tests
def smoke(cfg: dict, out: Path) -> dict:
    """Swap only the environment: model, task, device, sampler engine, lengths and paths. Method blocks stay."""
    smoke_src = yaml.safe_load((HERE / "config" / "smoke_objective_v1.yaml").read_text())
    c = copy.deepcopy(cfg)
    c.update(device="cpu", out_dir=str(out), verbose=False, model=smoke_src["model"], task=smoke_src["task"])
    t = c["train"]
    if t.get("sampler") == "vllm":
        t["sampler"] = "hf_batch"
        t.pop("vllm")
    t.update(steps=2, prompts_per_step=4, k=4, max_new=2, eval_every=1, eval_k=2, routing_probe=2, time_sync=False,
             state_dir=str(out / "state"), save_trainable=str(out / "trainable.pt"))
    if t.get("dt"):
        t["dt"]["alpha_steps"] = t["steps"] * t["ppo_epochs"]
        t["dt"]["calib_prompts"] = 8
        # The one method knob the smoke must change: an HF OLMoE under transformers 5.x stores its experts as fused
        # 3D tensors, so `targets: gate` (nn.Linear gate_proj) matches nothing there (test_dt_gate_targets_need_...).
        t["dt"]["targets"] = "attn"
    return c


@over_arms
def test_each_arm_runs_through_the_trainer(arm, tmp_path):
    import train  # noqa: PLC0415

    s = train.train(smoke(arm_configs(load_template())[arm], tmp_path / arm))
    assert s["steps"] == 2 and s["algo"] == ("dr_grpo" if arm.startswith("quant") else "objective_v1")
    assert s["router_unchanged"]
    assert (tmp_path / arm / "trainable.pt").is_file()
    if arm == "lora":
        assert s["lora"]["r"] == 4 and s["lora"]["trainable"] > 0
    if arm == "dt":
        assert s["deletion_tuning"]["alpha_steps"] == 2 and s["deletion_tuning"]["masked_layers"] > 0
    if arm.startswith("quant"):
        assert s["tis_clip"] == 2.0


def test_dt_gate_targets_need_linear_gate_proj_layers():
    """The template's DT arm (`targets: gate`) needs nn.Linear gate_proj layers: a dense HF model has them; an HF MoE
    whose experts are fused 3D tensors (OLMoE under transformers 5.x) has none, and DT then refuses loudly."""
    import torch  # noqa: PLC0415
    import train  # noqa: PLC0415

    dtmask = train.load_dt()
    assert dtmask.TARGET_SETS["gate"] == ("gate_proj",)
    smoke_src = yaml.safe_load((HERE / "config" / "smoke_objective_v1.yaml").read_text())
    policy, _ = train.build_model(smoke_src["model"], "cpu")
    linear_gate = [n for n, m in policy.model.named_modules()
                   if isinstance(m, torch.nn.Linear) and n.endswith("gate_proj")]
    if linear_gate:  # an older transformers with per-expert nn.Linear: DT gate targets would convert
        pytest.skip(f"this transformers keeps per-expert nn.Linear ({len(linear_gate)} gate_proj)")
    with pytest.raises(ValueError, match="no nn.Linear matched"):
        dtmask.convert(policy.model, dtmask.TARGET_SETS["gate"], 1000.0, 10000.0, 2)
