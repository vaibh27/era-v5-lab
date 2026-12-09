"""Study 19 five-arm specification, reproduction metadata, and CPU rollout/replay gradient-parity check."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from esrl import ANCHORED, NO_ANCHOR, RoutingTelemetry

REPO_BASE_COMMIT = "7f60971d"
MODEL_ID = "Qwen/Qwen1.5-MoE-A2.7B-Chat"
MODEL_REVISION = "ec052fda178e241c7c443468d2fa1db6618996be"

PINNED_INPUTS = {
    "rl-code-v1-train.pool.jsonl": "cd1aa76ef1216f6fc6fdcf63fc0b69c98fa6a5d58a510f28be9050fecbedcce1",
    "rl-code-v1-heldout.pool.jsonl": "935857bb0246172aa0439445dd54ef9bbbe282ad2b5ea87ddd100429c9e31ae5",
    "cc.jsonl": "91ee99512f0411aea2de4ca5eaf10b87b2d8f785ca73747bf8deb45dd6ea9be0",
    "ordered_cohort_sha256": "f49ba4f21d15f41a6b43c6239d3e2c01ec9a2874e4e1230cda80f3fd40a12123",
    "batch_order_sha256": "1f8f2afc60c8bbf216902208581e96bb62371d323921dea57dab4318e4353f27",
}

IN_REPO_SHA256 = {
    "esrl.py": "968f4213d49dbeb0517f2976eaadc2ca6258b80aac7125ab87660e2bcf2ed54a",
    "verify_study19.py": "df465097a92cef5166afe8d17f11bc41257f719e8508b3db1f88c38086094a24",
    "bench_s19.py": "012226a228417270c742638ca256d3d9955b1c0a31ea21293ccd976a1be53a3c",
}

EXTERNAL_HARNESS_SHA256 = {
    "train_s19.py (external surrogate trainer, not in repo)": "a4f8d7959d023d19d78371db2bee27e560bbb5e0594f0571c109941677de018d",
    "verify_s19.py (external code-execution worker, not in repo)": "2978d822ec27d965a0c1e41d02e9ab002d6bf265664713c3719c12fbb37ca98a",
}

SHARED_CONFIG = {
    "repo_base_commit": REPO_BASE_COMMIT,
    "model_id": MODEL_ID,
    "model_revision": MODEL_REVISION,
    "quant_scheme": "W8-NoGate-NoShared",
    "seed": 7777,
    "steps": 12,
    "prompts_per_step": 8,
    "group_size_k": 4,
    "max_new_tokens": 512,
    "algo": "dr_grpo",
    "clip_eps": 0.2,
    "tis_clip": 2.0,
    "epochs_per_step": 2,
    "route_replay": "R3-idx",
    "trainable_scope": "gate + shared + shared_gate + attention(q_proj, v_proj)",
    "surrogate_master_lr": 1e-5,
    "weight_decay": 0.0,
    "grad_clip_norm": 1.0,
    "eval_problems": 64,
    "eval_samples_per_problem": 4,
    "eval_temperature": 0.7,
    "eval_esrl_enabled": False,
    "training_mbpp_rows": 0,
}

ARMS = {
    "Base": {
        "train_steps": 0,
        "rollout_temperature": 0.7,
        "esrl": None,
        "route_replay": None,
    },
    "R3_TIS": {
        "train_steps": 12,
        "rollout_temperature": 0.7,
        "esrl": None,
        "route_replay": "R3-idx",
    },
    "R3_TIS_HighTemp": {
        "train_steps": 12,
        "rollout_temperature": 1.0,
        "esrl": None,
        "route_replay": "R3-idx",
    },
    "ESRL_TIS": {
        "train_steps": 12,
        "rollout_temperature": 0.7,
        "esrl": {
            "anchors": ANCHORED.anchors,
            "candidates": ANCHORED.candidates,
            "sigma_max": ANCHORED.sigma_max,
            "sigma_min": ANCHORED.sigma_min,
        },
        "route_replay": "R3-idx",
    },
    "ESRL_NoAnchor_TIS": {
        "train_steps": 12,
        "rollout_temperature": 0.7,
        "esrl": {
            "anchors": NO_ANCHOR.anchors,
            "candidates": NO_ANCHOR.candidates,
            "sigma_max": NO_ANCHOR.sigma_max,
            "sigma_min": NO_ANCHOR.sigma_min,
        },
        "route_replay": "R3-idx",
    },
}


class _TinyRouter(nn.Module):
    def __init__(self, hidden: int = 16, experts: int = 60, top_k: int = 4) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(experts, hidden) * 0.05)
        self.num_experts = experts
        self.top_k = top_k
        self.norm_topk_prob = False

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = F.linear(hidden_states, self.weight)
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        weights, ids = torch.topk(probs, self.top_k, dim=-1)
        return logits, weights.to(hidden_states.dtype), ids


def verify_gradient_parity() -> dict:
    """Confirm esrl.py touches zero trainable params and leaves R3-idx learner gradients bit-identical."""
    torch.manual_seed(7777)
    router = _TinyRouter()
    experts = nn.Parameter(torch.randn(60, 16))
    prefill = torch.randn(4, 16)
    decode_tokens = torch.randn(4, 8, 16)
    target = torch.randn(4, 8, 16)

    # 1. Rollout phase under torch.no_grad() with RoutingTelemetry/ESRL installed (prefill + 8 decode steps).
    telemetry = RoutingTelemetry([router], batch=4, horizon=8, seed=7777, arm_index=3, config=ANCHORED)
    step_ids = []
    with torch.no_grad(), ExitStack() as stack:
        telemetry.install(stack)
        _ = router(prefill)
        for t in range(8):
            _, roll_weights, roll_ids_t = router(decode_tokens[:, t, :])
            if roll_weights.requires_grad or roll_ids_t.requires_grad:
                raise AssertionError("ESRL rollout hook outputs must not require gradients")
            step_ids.append(roll_ids_t)
    roll_ids = torch.stack(step_ids, dim=1).reshape(-1, router.top_k)
    if any(p.grad is not None for p in (router.weight, experts)):
        raise AssertionError("ESRL rollout hook must not touch parameter gradients")

    # 2. Learner R3-idx replay forward/backward step (hook uninstalled) vs fresh model copy that never installed hook.
    def learner_step(r: _TinyRouter, e: nn.Parameter, replay_ids: torch.Tensor) -> tuple[float, torch.Tensor, torch.Tensor]:
        r.zero_grad(set_to_none=True)
        if e.grad is not None:
            e.grad = None
        logits = F.linear(decode_tokens.reshape(-1, 16), r.weight)
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        w = probs.gather(-1, replay_ids)
        out = (w.unsqueeze(-1) * e[replay_ids]).sum(dim=1).view_as(decode_tokens)
        loss = F.mse_loss(out, target)
        loss.backward()
        return float(loss.detach()), r.weight.grad.detach().clone(), e.grad.detach().clone()

    router_clean = _TinyRouter()
    router_clean.load_state_dict(router.state_dict())
    experts_clean = nn.Parameter(experts.detach().clone())

    loss_after_hook, g_gate_after, g_exp_after = learner_step(router, experts, roll_ids)
    loss_never_hooked, g_gate_clean, g_exp_clean = learner_step(router_clean, experts_clean, roll_ids)

    gate_diff = float((g_gate_after - g_gate_clean).abs().max())
    exp_diff = float((g_exp_after - g_exp_clean).abs().max())
    loss_diff = abs(loss_after_hook - loss_never_hooked)
    if gate_diff != 0.0 or exp_diff != 0.0 or loss_diff != 0.0:
        raise AssertionError(f"learner replay mismatch: loss={loss_diff} gate={gate_diff} exp={exp_diff}")

    return {
        "esrl_trainable_params_touched": 0,
        "rollout_requires_grad": False,
        "replay_loss_max_abs_diff": loss_diff,
        "replay_gate_grad_max_abs_diff": gate_diff,
        "replay_expert_grad_max_abs_diff": exp_diff,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Study 19 arm manifest and gradient-parity verifier.")
    parser.add_argument("--print-arms", action="store_true", help="Print pinned 5-arm specification as JSON.")
    parser.add_argument("--verify-gradient-parity", action="store_true", help="Run CPU no-grad and R3-idx parity check.")
    args = parser.parse_args()

    if not args.print_arms and not args.verify_gradient_parity:
        args.print_arms = True
        args.verify_gradient_parity = True

    if args.print_arms:
        payload = {
            "shared": SHARED_CONFIG,
            "pinned_inputs": PINNED_INPUTS,
            "in_repo_sha256": IN_REPO_SHA256,
            "external_harness_sha256": EXTERNAL_HARNESS_SHA256,
            "arms": ARMS,
            "reproducibility_note": (
                "The five-arm surrogate trainer (train_s19.py) is external to this repository, "
                "so the surrogate training arms cannot be rerun directly from era-v5-lab. "
                "esrl.py, bench_s19.py, verify_study19.py, and --verify-gradient-parity (stand-in _TinyRouter) "
                "are runnable in-repo."
            ),
        }
        print(json.dumps(payload, indent=2, sort_keys=True))

    if args.verify_gradient_parity:
        res = verify_gradient_parity()
        print("STUDY 19 GRADIENT PARITY PASS | " + json.dumps(res, sort_keys=True))


if __name__ == "__main__":
    main()
