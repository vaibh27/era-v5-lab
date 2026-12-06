from pathlib import Path

import pytest
import yaml

from mixture import load_weights

WEIGHTS = Path(__file__).resolve().parents[2] / "weights"
EXPECT = {  # lane shares as given in the D6 plan; english adjusted by +0.001 where the listed shares summed to 0.999
    "B0": (0.50, 0.22, 0.05, 0.08, 0.07), "Cup": (0.343, 0.44, 0.034, 0.055, 0.048), "Mup": (0.453, 0.199, 0.045, 0.16, 0.063),
    "Sup": (0.459, 0.202, 0.046, 0.073, 0.14), "Aup": (0.472, 0.207, 0.10, 0.075, 0.066), "Eup": (0.651, 0.141, 0.032, 0.051, 0.045),
    # two mixed arms that move lanes the one-lane arms never move
    "Cdn": (0.52, 0.10, 0.08, 0.12, 0.10), "E30C42": (0.30, 0.42, 0.05, 0.08, 0.07),
    # follow-ups after the 16-run grid: the fitted best mix, and science doubled with English kept at 0.50
    "W1": (0.335, 0.292, 0.100, 0.148, 0.045), "Sswap": (0.50, 0.15, 0.05, 0.08, 0.14)}
GRID = ["B0", "Cup", "Mup", "Sup", "Aup", "Eup", "Cdn", "E30C42"]


def test_the_grid_has_eight_arms_and_two_follow_ups():
    assert sorted(p.stem for p in WEIGHTS.glob("*.yaml") if not p.stem.startswith("caps")) == sorted(EXPECT) and len(EXPECT) == 10
    assert len(GRID) == 8 and set(GRID) <= set(EXPECT)


@pytest.mark.parametrize("name", sorted(EXPECT))
def test_mix_file(name):
    w = load_weights(WEIGHTS / f"{name}.yaml")
    assert w.name == name
    assert sum(w.lanes.values()) == pytest.approx(1.0, abs=1e-12)
    assert w.lanes["indic"] == 0.08
    got = (w.lanes["english"], w.lanes["code"], w.lanes["code-adjacent"], w.lanes["math"], w.lanes["science"])
    assert got == pytest.approx(EXPECT[name], abs=1e-12)
    # TSAI, G1, 29 Nov 14:12Z: the translated sangraha-s packs stay inside the 8% -> no pack is excluded
    assert w.exclude_packs == ()


def test_supply_caps_fit_100m_token_runs():
    caps = yaml.safe_load((WEIGHTS / "caps.yaml").read_text())["caps"]
    for name in EXPECT:
        w = load_weights(WEIGHTS / f"{name}.yaml").lanes
        assert w["math"] <= caps["math"] and w["english"] <= caps["english"], name
    assert caps["math"] * 100e6 <= 20.8e6 + 1 and caps["english"] * 100e6 <= 70.7e6  # train supply: math 20.8M, english 70.7M tokens
