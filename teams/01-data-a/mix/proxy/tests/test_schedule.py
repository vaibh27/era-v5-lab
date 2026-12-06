import sys

import pytest
import torch

import train_proxy  # noqa: F401  (puts Team 5's harness on sys.path)
from train_proxy import OPTIM
from week2.optim import build_optimizer, lr_scale, set_lr_scale
from model import ModelConfig, ProxyLM


def test_wsd_shape():
    total = 1000
    s = [lr_scale(i, total, OPTIM) for i in range(1, total + 1)]
    assert s[0] == pytest.approx(1 / 50)  # 5% warmup = 50 steps, linear from 0
    assert s[49] == pytest.approx(1.0) and all(v == 1.0 for v in s[49:900])  # flat
    assert s[900] < 1.0 and s[-1] == pytest.approx(0.0, abs=1e-12)  # 10% decay = last 100 steps, to 0
    assert all(a <= b for a, b in zip(s[:50], s[1:50]))
    assert all(a >= b for a, b in zip(s[900:], s[901:]))


def test_optimizer_is_team5s_muon_on_2d_and_adamw_on_1d():
    m = ProxyLM(ModelConfig(vocab_size=300, n_layer=2, d_model=64, n_head=4, ffn_hidden=128))
    opt = build_optimizer(m, OPTIM)
    named = dict(opt.named)
    assert set(named) == {"muon", "adamw"}
    assert {p.ndim for g in named["muon"].param_groups for p in g["params"]} == {2}
    assert {p.ndim for g in named["adamw"].param_groups for p in g["params"]} == {1}
    assert named["muon"].param_groups[0]["lr"] == 0.006 and named["adamw"].param_groups[0]["lr"] == 0.001
    set_lr_scale(opt, 0.5)
    assert named["muon"].param_groups[0]["lr"] == pytest.approx(0.003)


def test_optim_values_match_dryrun2_when_team5_config_loads():
    from pathlib import Path
    from common import TEAMS
    try:
        from week2 import config
        c = config.load_runtime(str(TEAMS / "05-architecture/configs/arms/dryrun2.yaml"))
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Team 5 config not loadable: {e}")
    o = c["optim"]
    for k in ("lr", "muon_lr", "betas", "eps", "weight_decay", "schedule", "warmup_frac", "decay_frac", "final_lr_frac"):
        assert list(OPTIM[k]) == list(o[k]) if k == "betas" else OPTIM[k] == o[k], k
    assert c["run"]["grad_clip"] == train_proxy.GRAD_CLIP
