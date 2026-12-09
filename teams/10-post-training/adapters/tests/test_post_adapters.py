import pathlib, sys
import numpy as np
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import post_adapters as pa  # noqa: E402


def test_when2call_refuses_the_default_test_config():
    assert pa.when2call_config("sft") == ("train_sft", "train")
    assert pa.when2call_config("pref") == ("train_pref", "train")
    for bad in [("sft", "test", None), ("sft", None, "test"), ("pref", "train_sft", "train")]:
        with pytest.raises(ValueError):
            pa.when2call_config(*bad)
    with pytest.raises(ValueError):
        pa.when2call_config("eval")


def test_rstar_needs_both_literal_booleans():
    assert pa.rstar_seed_sft_positive({"verified": True, "is_passed": True})
    for row in [{"verified": True}, {"is_passed": True}, {"verified": "true", "is_passed": True}, {"verified": 1, "is_passed": True},
                {"verified": True, "is_passed": False}]:
        assert not pa.rstar_seed_sft_positive(row)


def test_problem_family_groups_siblings_not_other_problems():
    a = pa.problem_family("What is  2+2?")
    assert a == pa.problem_family("what is 2+2?")
    assert a != pa.problem_family("What is 3+3?")


def test_helpsteer3_direction_tie_and_identical():
    row = {"context": "c", "response1": "A", "response2": "B", "overall_preference": -2}
    assert pa.helpsteer3_pair(row) == {"prompt": "c", "chosen": "A", "rejected": "B", "strength": 2}
    assert pa.helpsteer3_pair(dict(row, overall_preference=1))["chosen"] == "B"
    assert pa.helpsteer3_pair(dict(row, overall_preference=0)) is None
    assert pa.helpsteer3_pair(dict(row, response2="A", overall_preference=3)) is None
    with pytest.raises(TypeError):
        pa.helpsteer3_pair(dict(row, overall_preference="-2"))


def test_dpo_sums_not_means_and_excludes_prompt_and_padding():
    lp = np.array([-1.0, -2.0, -3.0, -4.0])
    mask = np.array([0, 0, 1, 1])  # prompt, prompt, answer, answer
    assert pa.branch_logp(lp, mask) == -7.0  # a per-token mean would give -3.5
    assert pa.dpo_loss(-7, -9, -7, -9) == pytest.approx(np.log(2))  # policy equals reference
    assert pa.dpo_loss(-5, -9, -7, -9) < np.log(2)  # chosen raised: loss falls
    assert pa.dpo_loss(-9, -5, -7, -9) > np.log(2)


def test_sft_denominator_is_total_eligible_tokens_not_mean_of_means():
    mb1 = (np.array([1.0, 1.0, 1.0, 1.0]), np.array([1, 1, 1, 1]))  # 4 tokens, mean 1
    mb2 = (np.array([5.0, 9.0]), np.array([1, 0]))                  # 1 eligible token, mean 5
    loss, n = pa.sft_step_loss([mb1, mb2])
    assert n == 5 and loss == pytest.approx((4 + 5) / 5)  # 1.8; the mean of means would be 3.0
    assert pa.sft_step_loss([(np.array([3.0]), np.array([0]))]) == (0.0, 0)
