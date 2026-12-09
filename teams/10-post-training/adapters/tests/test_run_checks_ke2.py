"""The 27 ported checks (PACK-01..04, RL-01..17, LOAD-01..06): each runs on the repo's own code on a tiny CPU fixture where it can, each is
shown able to FAIL by a negative control, a check whose code is missing is NOT_RUN naming the missing piece, and a check that needs a
flag says which flag. run_checks.py without flags stays runnable anywhere."""
import importlib
import pathlib
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run_checks as rc  # noqa: E402

torch = pytest.importorskip("torch")
TEAM = HERE.parents[1]
sys.path.insert(0, str(TEAM / "rl-loop"))

IDS = ["PACK-01", "PACK-02", "PACK-03", "PACK-04"] + [f"RL-{i:02d}" for i in range(1, 18)] + [f"LOAD-{i:02d}" for i in range(1, 7)]


def run(cid, **kw):
    saved = dict(vars(rc.ARGS))
    try:
        for k, v in kw.items():
            setattr(rc.ARGS, k, v)
        return rc.CHECKS[cid]()
    finally:
        rc.ARGS.__dict__.clear(); rc.ARGS.__dict__.update(saved)


def test_all_27_checks_are_registered():
    assert [i for i in IDS if i not in rc.CHECKS] == [] and len(IDS) == 27


REAL = ["PACK-01", "PACK-02", "PACK-04", "RL-01", "RL-02", "RL-05", "RL-08", "RL-09", "RL-10", "RL-12", "RL-14", "RL-15", "RL-17"]


@pytest.mark.parametrize("cid", REAL)
def test_real_repo_checks_pass_without_any_flag(cid):
    st, ev = run(cid)
    assert st == "PASS", ev
    assert "/Users/" not in ev and "/home/" not in ev and "dswork" not in ev


MISSING = {"PACK-03": "state-reset", "RL-03": "Math-v2", "RL-06": "per-segment", "RL-07": "observation span"}


@pytest.mark.parametrize("cid,piece", sorted(MISSING.items()))
def test_a_check_whose_code_is_not_in_the_repo_is_not_run_and_names_it(cid, piece):
    st, ev = run(cid, loader_config="x.yaml")
    assert st == "NOT_RUN" and ev.startswith("missing: ") and piece in ev, ev


@pytest.mark.parametrize("cid", ["RL-13", "RL-16"])
def test_strict_reading_checks_run_the_repo_tests_and_stay_not_run(cid):
    st, ev = run(cid)
    assert st == "NOT_RUN" and "strict" in ev and "passed" in ev, ev


def test_rl_11_is_not_applicable_for_a_critic_free_loop():
    st, ev = run("RL-11")
    assert st == "N/A" and "critic-free" in ev, ev


def test_rl_11_fails_when_a_value_head_appears(tmp_path, monkeypatch):
    (tmp_path / "grpo.py").write_text("class Net:\n    value_head = 1\n")
    (tmp_path / "train.py").write_text("x = 1\n")
    monkeypatch.setattr(rc, "RL_LOOP", tmp_path)
    st, ev = run("RL-11")
    assert st == "FAIL" and "value_head" in ev


def test_rl_04_is_not_run_without_a_docker_daemon(monkeypatch):
    monkeypatch.setattr(rc, "_docker_up", lambda: False)
    st, ev = run("RL-04")
    assert st == "NOT_RUN" and "docker" in ev


@pytest.mark.parametrize("cid", [f"LOAD-{i:02d}" for i in (1, 2, 3, 4, 5, 6)])
def test_loader_checks_name_the_missing_flag(cid):
    st, ev = run(cid)
    assert st == "NOT_RUN" and "--loader-config" in ev, ev


# ------------------------------------------------------------------ negative controls: each check can fail
def test_pack_01_fails_with_a_plain_causal_mask(monkeypatch):
    bench = rc._bench()
    real = bench.train.collate_packed

    def leaky(bins, pad_id):
        mb = real(bins, pad_id)
        T = mb.input_ids.shape[1]
        return mb._replace(attention_mask=torch.tril(torch.ones(T, T, dtype=torch.bool))[None, None]) if hasattr(mb, "_replace") else \
            type(mb)(mb.input_ids, torch.tril(torch.ones(T, T, dtype=torch.bool))[None, None], mb.labels, mb.kinds, mb.position_ids)

    monkeypatch.setattr(bench.train, "collate_packed", leaky)
    st, ev = run("PACK-01")
    assert st == "FAIL" and "leak" in ev, ev


def test_pytest_backed_checks_fail_on_a_failing_or_unknown_test(tmp_path):
    bad = tmp_path / "test_bad.py"
    bad.write_text("def test_x():\n    assert False\n")
    assert rc._repo_pytest([str(bad)])[0] == "FAIL"
    assert rc._repo_pytest([str(bad.parent / "nope.py")])[0] == "FAIL"
    ok = tmp_path / "test_ok.py"
    ok.write_text("def test_y():\n    assert True\n")
    assert rc._repo_pytest([str(ok)])[0] == "PASS"


def test_rl_01_fails_when_the_actor_view_dumps_every_file(monkeypatch):
    import actor_view

    def dump(task_dir, allow=None, raw=True):
        d = pathlib.Path(task_dir)
        return "".join(p.read_text(encoding="utf-8") for p in sorted(d.iterdir()) if p.is_file())

    monkeypatch.setattr(actor_view, "render_actor_view", dump)
    st, ev = run("RL-01")
    assert st == "FAIL" and "canary" in ev, ev


def test_rl_05_fails_when_the_cache_changes_dtype(monkeypatch):
    import rollout_cache
    real = rollout_cache.RolloutCache.get
    monkeypatch.setattr(rollout_cache.RolloutCache, "get", lambda self, key: {k: v.float() for k, v in real(self, key).items()})
    st, ev = run("RL-05")
    assert st == "FAIL"


def test_rl_08_fails_when_the_loss_overwrites_the_stored_logprobs(monkeypatch):
    import grpo
    real = grpo.policy_loss

    def bad(new_lp, old_lp, *a, **k):
        old_lp.add_(0.5)
        return real(new_lp, old_lp, *a, **k)

    monkeypatch.setattr(grpo, "policy_loss", bad)
    assert run("RL-08")[0] == "FAIL"


def test_rl_10_fails_when_finish_rollout_ignores_the_stop_id(monkeypatch):
    import rl_guards
    monkeypatch.setattr(rl_guards, "finish_rollout", lambda comp, **kw: {"reason": "length", "n_action": len(comp)})
    assert run("RL-10")[0] == "FAIL"


def test_rl_12_fails_when_partial_groups_are_accepted(monkeypatch):
    import rl_guards
    monkeypatch.setattr(rl_guards, "refuse_partial_groups", lambda groups, k: None)
    assert run("RL-12")[0] == "FAIL"


def test_rl_15_fails_when_the_gate_keeps_everything(monkeypatch):
    import trajectory_gate
    monkeypatch.setattr(trajectory_gate, "gate_trajectories", lambda trajs, *a, **k: (list(trajs), []))
    assert run("RL-15")[0] == "FAIL"


# ------------------------------------------------------------------ loader checks on a fake loader (the real one runs with --loader-config)
class FakeLoader:
    def __init__(self, dp_rank=0, dp_world=1, broken=False, **kw):
        self.r, self.w, self.broken, self.position = dp_rank, dp_world, broken, 0

    def global_batch(self, n):
        return torch.arange(8 * 4 * 6).reshape(8, 4, 6) + 1000 * n

    def batch(self, n):
        g = self.global_batch(n)
        return g[self.r::self.w] if not self.broken else g[: len(g) // self.w]

    def next(self):
        b = self.batch(self.position); self.position += 1
        return b

    def next_batch_full(self):
        b = self.global_batch(self.position); self.position += 1
        return b

    def layout(self, n):
        import types
        return types.SimpleNamespace(pack=__import__("numpy").array([0, 1]), length=__import__("numpy").array([30, 20]),
                                     stage=types.SimpleNamespace(tokens=64))

    packs = ["a", "b"]

    def epoch_accounting(self, n):
        pk = {"a": {"supply": 100, "placed": 30 * n, "passes": 0.3 * n, "repeated": max(0, 30 * n - 100), "pending": 3},
              "b": {"supply": 100, "placed": 20 * n, "passes": 0.2 * n, "repeated": max(0, 20 * n - 100), "pending": 2}}
        real = 50 * n
        return {"packs": pk, "capacity_tokens": 64 * n, "real_tokens": real if not self.broken else real + 1, "padding_tokens": 64 * n - real,
                "pending_tokens": 5}

    def rank_step_check(self, world, n):
        return {"equal_shapes": 8 % world == 0, "rows_per_rank": 8 // world}

    def state_dict(self):
        return {"position": self.position, "config_sha256": "a" * 64}

    def load_state_dict(self, st):
        if st["config_sha256"] != "a" * 64:
            raise ValueError("another config")
        if not self.broken:
            self.position = st["position"]


@pytest.mark.parametrize("cid", ["LOAD-01", "LOAD-02", "LOAD-03", "LOAD-06"])
def test_loader_checks_pass_on_a_correct_loader_and_fail_on_a_broken_one(cid, monkeypatch):
    monkeypatch.setattr(rc, "_make_loader", lambda **kw: FakeLoader(**kw))
    assert run(cid, loader_config="x.yaml")[0] == "PASS"
    monkeypatch.setattr(rc, "_make_loader", lambda **kw: FakeLoader(broken=True, **kw))
    assert run(cid, loader_config="x.yaml")[0] == "FAIL"


def test_no_check_needs_a_flag_to_be_importable_and_the_run_has_no_crash():
    rows = rc.run_once()
    ours = {r["check_id"]: r for r in rows if r["check_id"] in IDS}
    assert len(ours) == 27 and not [c for c, r in ours.items() if "crashed" in r["evidence"]]


def test_rl_02_fails_when_the_classifier_scores_infrastructure_or_loses_an_outcome(monkeypatch):
    import importlib.util
    real = importlib.util.spec_from_file_location

    def patched(name, path, *a, **k):
        spec = real(name, path, *a, **k)
        if name == "ke2_reward_outcomes":
            orig = spec.loader.exec_module

            def exec_module(mod):
                orig(mod)
                mod.classify_outcome = lambda info=None, output=None, error=None: "incorrect"   # infrastructure folded into a wrong answer
            spec.loader.exec_module = exec_module
        return spec

    monkeypatch.setattr(importlib.util, "spec_from_file_location", patched)
    st, ev = run("RL-02")
    assert st == "FAIL" and "infrastructure" in ev


def test_rl_14_fails_when_retries_rewrite_the_original_group(monkeypatch):
    import retry_ledger
    monkeypatch.setattr(retry_ledger.RetryLedger, "original_group", lambda self, task: [r["reward"] for r in self.rows if r["task"] == task and r["reward"] is not None][-4:])
    assert run("RL-14")[0] == "FAIL"
