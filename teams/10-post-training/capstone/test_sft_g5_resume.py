"""`sft_g5.py --save-every`: a run stopped mid-way and started again with the same command matches an unbroken run.

Most tests use a tiny CPU model of Team 5's real classes (t2 arm shrunk, router bias on) behind a stand-in adapter
result, so no run folder or tokenizer is needed: the tokenizer-dependent measurements are stubbed; the training loop,
the optimizers, the method wrappers, the saved model and its reload are the real ones. The `real_standin` tests run the
trainer's command line on a G10 stand-in run folder named by G10_STANDIN_ADAPTER, with nothing stubbed, and skip
without it (as in test_sft_router_freeze.py). Mechanics only.

    python -m pytest capstone/test_sft_g5_resume.py -q
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
HERE = Path(__file__).resolve().parent
TEAMS = HERE.parents[1]
H5 = TEAMS / "05-architecture" / "harness"
sys.path[:0] = [str(HERE), str(TEAMS / "10-post-training" / "rl-loop"), str(H5)]
import sft_g5  # noqa: E402
import team5_adapter as ta  # noqa: E402
from safetensors import safe_open  # noqa: E402
from test_sft_router_freeze import _py, _standin_args, needs_standin  # noqa: E402
from week2 import config as C  # noqa: E402
from week2.model import LanguageModel  # noqa: E402

_parametrize = pytest.mark.parametrize
_fixture = pytest.fixture
VOCAB = 256


def _spec() -> dict:
    m = copy.deepcopy(C.load_runtime(str(TEAMS / "05-architecture" / "configs" / "arms" / "t2.yaml"))["model"])
    m.update(vocab_size=VOCAB, block_size=32, n_layer=2, n_head=2, n_kv_head=1, n_embd=64)
    m["moe"] = dict(m["moe"], num_experts=4, top_k=2, num_shared=1, ffn_hidden=32, bias_gamma=0.001)
    return m


@_fixture
def deterministic():
    """Two same-seed CPU runs of this model are bit-equal on one thread only, resumed or not."""
    threads, was = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(was)
    torch.set_num_threads(threads)


@_fixture
def standin(tmp_path, monkeypatch, deterministic):
    """Rows on disk and a stand-in for the adapter: every build returns the same fresh base model."""
    bytes_ = torch.randint(0, 255, (VOCAB, 32), generator=torch.Generator().manual_seed(1)).to(torch.uint8)
    lengths = torch.randint(1, 5, (VOCAB,), generator=torch.Generator().manual_seed(2))

    def build(config, device="cpu"):
        torch.manual_seed(0)
        spec = _spec()
        bundle = types.SimpleNamespace(
            model=LanguageModel(spec, bytes_, lengths).to(device), spec=spec,
            artifacts=types.SimpleNamespace(bytes=bytes_, lengths=lengths,
                                            tokenizer=types.SimpleNamespace(token_to_id=lambda name: 7)),
            special={"tokens": {"end_of_turn": {"id": 5}}})
        return types.SimpleNamespace(require_bundle=lambda: bundle, status="stand-in")

    monkeypatch.setattr(ta, "build", build)
    monkeypatch.setattr(sft_g5, "mask_checks", lambda *a, **kw: {})
    monkeypatch.setattr(sft_g5, "marker_lift_stats", lambda *a, **kw: {})
    monkeypatch.setattr(sft_g5, "generate_and_judge", lambda *a, **kw: ({}, []))
    g = torch.Generator().manual_seed(3)
    for split, n in (("train", 8), ("eval", 3)):  # 8 rows, 3 per update: the saved state holds a part-used epoch and a
                                                  # later shuffle still has to come out of the restored generator
        rows = [{"id": f"{split}/{i}", "split": split, "input_ids": torch.randint(0, VOCAB, (12 + i % 5,), generator=g).tolist()}
                for i in range(n)]
        for r in rows:
            r["loss_mask"] = [0] * 3 + [1] * (len(r["input_ids"]) - 3)
        (tmp_path / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return tmp_path


def _run(d: Path, out: str, method: str, *extra: str, steps: int = 7, lr: str = "1e-2", device: str = "cpu") -> dict:
    args = ["--adapter-config", str(d / "adapter.yaml"), "--train", str(d / "train.jsonl"), "--eval", str(d / "eval.jsonl"),
            "--method", method, "--steps", str(steps), "--batch", "3", "--warmup", "2", "--lr", lr, "--micro-tokens", "64",
            "--device", device, "--dt-calib-rows", "6", "--log-every", "100", "--out", str(d / out), *extra]
    return sft_g5.run(sft_g5.parse_args(args))


def _same_saved_model(d: Path, a: str, b: str) -> bool:
    """The two saved files are the same bytes, and each report's sha256 is that file's."""
    shas = {json.loads((d / x / "sft_report.json").read_text())["reload_parity"]["state_sha256"] for x in (a, b)}
    files = {hashlib.sha256((d / x / "model.safetensors").read_bytes()).hexdigest() for x in (a, b)}
    return shas == files and len(files) == 1


def _die_in_update(monkeypatch, update: int):
    """Raise at the start of the given update (the trainer asks for the learning rate once per update)."""
    real, calls = sft_g5.bench.lr_at, {"n": 0}

    def dying(step, args):
        calls["n"] += 1
        if calls["n"] == update:
            raise KeyboardInterrupt("simulated crash")
        return real(step, args)

    monkeypatch.setattr(sft_g5.bench, "lr_at", dying)
    return lambda: monkeypatch.setattr(sft_g5.bench, "lr_at", real)


def _losses(rep: dict) -> list:
    return [(r["step"], r["loss"], r.get("reg"), r["lr"], r["grad_norm"]) for r in rep["log"]]


MUON = ["--optimizer", "hybrid_muon", "--muon-lr", "2e-3"]


@_parametrize("method,extra", [
    ("full", []), ("full", MUON), ("lora", []), ("dt", []), ("dt", MUON),
    ("dt", ["--dt-targets", "g5_gate", "--grad-checkpointing"]), ("markers", ["--marker-rows", "--wd", "0"]),
], ids=["full", "full-muon", "lora", "dt", "dt-muon", "dt-recompute", "markers"])
def test_crash_and_resume_equals_uninterrupted(standin, monkeypatch, method, extra):
    whole = _run(standin, "whole", method, *extra, "--save-every", "2")
    restore = _die_in_update(monkeypatch, 6)  # killed in update 6, after the state of update 4 was saved
    with pytest.raises(KeyboardInterrupt):
        _run(standin, "crashed", method, *extra, "--save-every", "2")
    restore()
    state = torch.load(standin / "crashed" / "train_state.pt", map_location="cpu", weights_only=False)
    assert state["step"] == 4 and ("dt_steps" in state) == (method == "dt")
    done = _run(standin, "crashed", method, *extra, "--save-every", "2")
    assert done["resumed_from_step"] == 4 and "resumed_from_step" not in whole
    assert _losses(done) == _losses(whole)
    assert _same_saved_model(standin, "whole", "crashed") and done["reload_parity"]["pass"]
    assert done["optimizer"]["optim_steps"] == whole["optimizer"]["optim_steps"] == 7
    assert done.get("writeback_step1") == whole.get("writeback_step1")
    for key in ("router_weights", "router_bias_unchanged", "frozen_weights_unchanged"):
        assert done.get(key) == whole.get(key), key
    if method == "dt":
        assert done["method"]["deletion_final"] == whole["method"]["deletion_final"]
        assert (standin / "crashed" / "dt_keep_masks.bin").read_bytes() == (standin / "whole" / "dt_keep_masks.bin").read_bytes()
    assert not (standin / "crashed" / "train_state.pt").exists() and not (standin / "whole" / "train_state.pt").exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@_parametrize("method,extra", [("full", []), ("full", MUON), ("lora", []), ("dt", []), ("dt", MUON)],
              ids=["full", "full-muon", "lora", "dt", "dt-muon"])
def test_crash_and_resume_equals_uninterrupted_on_cuda(standin, monkeypatch, method, extra):
    # The same check on a GPU: deterministic algorithms (the fixture), cuBLAS workspace fixed, the CUDA RNG state saved
    # and restored by the trainer. The resumed run must match the unbroken one in every loss and in the saved model.
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    whole = _run(standin, "whole", method, *extra, "--save-every", "2", device="cuda")
    restore = _die_in_update(monkeypatch, 6)
    with pytest.raises(KeyboardInterrupt):
        _run(standin, "crashed", method, *extra, "--save-every", "2", device="cuda")
    restore()
    state = torch.load(standin / "crashed" / "train_state.pt", map_location="cpu", weights_only=False)
    assert state["step"] == 4 and state.get("cuda_rng") is not None
    done = _run(standin, "crashed", method, *extra, "--save-every", "2", device="cuda")
    assert done["resumed_from_step"] == 4
    assert _losses(done) == _losses(whole)
    assert _same_saved_model(standin, "whole", "crashed") and done["reload_parity"]["pass"]
    assert done["optimizer"]["optim_steps"] == whole["optimizer"]["optim_steps"] == 7


def _with_dropout(monkeypatch, p: float = 0.1):
    """Team 5's model has no dropout, so nothing in training drew from the torch or CUDA generator and those two
    restores went untested (TSAI, #1108). This adds dropout after every block, in training mode only, so every update
    draws from the generator of the model's device: a resume that skips that restore takes different masks."""
    real = ta.build

    def build(config, device="cpu"):
        result = real(config, device)
        lm = result.require_bundle().model
        for blk in lm.blocks:
            blk.register_forward_hook(lambda mod, inp, out: torch.nn.functional.dropout(out, p, training=mod.training))
        return result

    monkeypatch.setattr(ta, "build", build)


def _check_resume(standin, monkeypatch, method, extra, device):
    whole = _run(standin, "whole", method, *extra, "--save-every", "2", device=device)
    restore = _die_in_update(monkeypatch, 6)
    with pytest.raises(KeyboardInterrupt):
        _run(standin, "crashed", method, *extra, "--save-every", "2", device=device)
    restore()
    done = _run(standin, "crashed", method, *extra, "--save-every", "2", device=device)
    assert done["resumed_from_step"] == 4
    assert _losses(done) == _losses(whole)
    assert _same_saved_model(standin, "whole", "crashed") and done["reload_parity"]["pass"]


@_parametrize("method,extra", [("full", []), ("lora", []), ("dt", [])], ids=["full", "lora", "dt"])
def test_crash_and_resume_with_dropout_on_cpu(standin, monkeypatch, method, extra):
    _with_dropout(monkeypatch)
    _check_resume(standin, monkeypatch, method, extra, "cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@_parametrize("method,extra", [("full", []), ("full", MUON), ("lora", []), ("dt", [])],
              ids=["full", "full-muon", "lora", "dt"])
def test_crash_and_resume_with_dropout_on_cuda(standin, monkeypatch, method, extra):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    _with_dropout(monkeypatch)
    _check_resume(standin, monkeypatch, method, extra, "cuda")


def test_dropout_hook_draws_from_the_generator(standin):
    """Guard for the two tests above: with the hook, two training forwards from the same weights differ."""
    mp = pytest.MonkeyPatch()
    try:
        _with_dropout(mp)
        lm = ta.build(None, "cpu").require_bundle().model.train()
        ids = torch.randint(0, VOCAB, (2, 12), generator=torch.Generator().manual_seed(9))
        valid = torch.ones_like(ids, dtype=torch.bool)
        with torch.no_grad():
            a, b = lm(ids, valid), lm(ids, valid)
        first = a[0] if isinstance(a, (tuple, list)) else getattr(a, "logits", a)
        second = b[0] if isinstance(b, (tuple, list)) else getattr(b, "logits", b)
        assert not torch.equal(first, second)
    finally:
        mp.undo()


def test_saving_does_not_change_the_run_and_is_off_by_default(standin, monkeypatch):
    plain = _run(standin, "plain", "dt")
    saved = _run(standin, "saved", "dt", "--save-every", "1")
    assert _losses(plain) == _losses(saved)
    assert _same_saved_model(standin, "plain", "saved")
    restore = _die_in_update(monkeypatch, 4)
    with pytest.raises(KeyboardInterrupt):
        _run(standin, "off", "dt")
    restore()
    assert not (standin / "off" / "train_state.pt").exists()


@_parametrize("change", ["lr", "train_rows", "base_model"])
def test_a_state_from_a_different_run_is_refused(standin, monkeypatch, change):
    restore = _die_in_update(monkeypatch, 4)
    with pytest.raises(KeyboardInterrupt):
        _run(standin, "a", "full", "--save-every", "2")
    restore()
    kept = (standin / "a" / "train_state.pt").read_bytes()
    lr = "1e-2"
    if change == "lr":
        lr = "2e-2"
    elif change == "train_rows":
        p = standin / "train.jsonl"
        p.write_text("".join(p.read_text(encoding="utf-8").splitlines(keepends=True)[:-1]), encoding="utf-8")
    else:
        real = ta.build

        def other(config, device="cpu"):
            result = real(config, device)
            with torch.no_grad():
                result.require_bundle().model.blocks[0].attn.q.weight.add_(1e-3)
            return result

        monkeypatch.setattr(ta, "build", other)
    with pytest.raises(SystemExit, match="belongs to a different run"):
        _run(standin, "a", "full", "--save-every", "2", lr=lr)
    assert (standin / "a" / "train_state.pt").read_bytes() == kept


def test_a_run_stopped_by_the_time_cap_keeps_its_state_and_continues(standin):
    whole = _run(standin, "whole", "full", "--save-every", "5")
    first = _run(standin, "capped", "full", "--save-every", "5", "--max-train-seconds", "1e-9")  # before the first save
    assert first["stopped_early"]["after_step"] == 1 and (standin / "capped" / "train_state.pt").exists()
    done = _run(standin, "capped", "full", "--save-every", "5", "--log-every", "3")  # logging may differ
    assert done["resumed_from_step"] == 1 and "stopped_early" not in done
    assert [r["loss"] for r in done["log"]] == [r["loss"] for r in whole["log"]]
    assert _same_saved_model(standin, "whole", "capped")
    assert not (standin / "capped" / "train_state.pt").exists()


def test_equal_tensors_are_saved_as_equal_files(tmp_path):
    """Without the sorted header, twenty saves of one model give two different hashes (either order of the two keys)."""
    torch.manual_seed(0)
    lm = torch.nn.Linear(4, 3)
    meta = {"g10": "capstone sft full", "adapter_status": 'quote " newline \n accent \u00e9'}
    shas = {sft_g5.save_state(lm, tmp_path / "m.safetensors", meta) for _ in range(20)}
    assert len(shas) == 1
    with safe_open(str(tmp_path / "m.safetensors"), "pt") as f:
        assert f.metadata() == meta
        assert torch.equal(f.get_tensor("weight"), lm.weight) and torch.equal(f.get_tensor("bias"), lm.bias)


# runs sft_g5's command line and sends the process SIGKILL at the start of update G10_KILL_IN_UPDATE
_KILLED_RUN = r"""
import os, signal, sys
sys.path.insert(0, "capstone")
import sft_g5
real, calls = sft_g5.bench.lr_at, []
def lr_at(step, args):
    calls.append(step)
    if len(calls) == int(os.environ["G10_KILL_IN_UPDATE"]):
        os.kill(os.getpid(), signal.SIGKILL)
    return real(step, args)
sft_g5.bench.lr_at = lr_at
sys.exit(sft_g5.main(sys.argv[1:]))
"""


@needs_standin
@_parametrize("method", [
    ["--method", "full"],
    ["--method", "lora", "--marker-rows", "--wd", "0"],
    ["--method", "dt", "--dt-targets", "g5_gate", "--dt-calib-rows", "3", "--optimizer", "hybrid_muon",
     "--grad-checkpointing"],
    ["--method", "markers", "--marker-rows", "--wd", "0", "--marker-lr", "1e-2"],
], ids=["full", "lora-markers", "dt-muon-recompute", "markers"])
def test_real_standin_killed_and_resumed_equals_unbroken(tmp_path, monkeypatch, method):
    """Three processes: an unbroken run, a run killed with SIGKILL in update 4, and the same command again, which
    continues from the state saved after update 2."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")  # same-seed CPU runs are then bit-equal
    common = _standin_args(tmp_path) + ["--steps", "5", *method, "--save-every", "2"]
    whole = _py(common + ["--out", str(tmp_path / "whole")], tmp_path)
    assert whole.returncode == 0, whole.stderr[-3000:]
    cut = common + ["--out", str(tmp_path / "cut")]
    monkeypatch.setenv("G10_KILL_IN_UPDATE", "4")
    killed = _py(["-c", _KILLED_RUN, *cut[1:]], tmp_path)
    assert killed.returncode == -9, (killed.returncode, killed.stderr[-3000:])
    assert not (tmp_path / "cut" / "sft_report.json").exists() and not (tmp_path / "cut" / "model.safetensors").exists()
    state = torch.load(tmp_path / "cut" / "train_state.pt", map_location="cpu", weights_only=False)
    assert state["step"] == 2
    again = _py(cut, tmp_path)
    assert again.returncode == 0, again.stderr[-3000:]
    whole, done = (json.loads((tmp_path / x / "sft_report.json").read_text()) for x in ("whole", "cut"))
    assert done["resumed_from_step"] == 2 and "resumed_from_step" not in whole
    assert _losses(done) == _losses(whole) and len(done["log"]) == 5
    assert _same_saved_model(tmp_path, "whole", "cut")
    for rep in (whole, done):
        assert rep["reload_parity"]["pass"] and rep["router_weights"]["pass"] and rep["router_bias_unchanged"]["pass"]
    assert done["optimizer"]["optim_steps"] == 5
    assert done.get("writeback_step1") == whole.get("writeback_step1")
    assert done.get("frozen_weights_unchanged") == whole.get("frozen_weights_unchanged")
    assert done["im_end_at_targets"] == whole["im_end_at_targets"]
    if "dt" in method:
        assert done["method"]["deletion_final"] == whole["method"]["deletion_final"]
        assert (tmp_path / "cut" / "dt_keep_masks.bin").read_bytes() == (tmp_path / "whole" / "dt_keep_masks.bin").read_bytes()
    assert not (tmp_path / "cut" / "train_state.pt").exists()
