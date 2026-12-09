"""V3-PT-004 and V3-PT-005: the bench trainer's native-record reader keeps a record whole, and its update path rejects a non-finite
loss, DT regulariser or gradient before opt.step (CPU autograd on a tiny random Llama, the real train() loop)."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_bench as tb  # noqa: E402
from test_bench import _run, tiny_setup, train  # noqa: E402,F401  (tiny_setup is a fixture)

sys.path.insert(0, str(tb.BENCH.parents[1] / "chat-format"))
from splice_encode import LIVE_MARKERS  # noqa: E402

nc = tb._load("g10_native_codec_guards", tb.BENCH.parent / "native_codec.py")
MK = {m: 40 + i for i, m in enumerate(LIVE_MARKERS)}       # inside the tiny model's 64-id vocabulary
VOCAB = 60


def codec():
    return nc.NativeCodec.from_encoder(lambda texts: [np.array([ord(c) % 38 + 1 for c in t], dtype=np.uint32) for t in texts], MK,
                                       provenance={"dictionary_sha256": "d" * 64, "encoder_sha256": "e" * 64}, vocab_size=VOCAB)


def record(i=0, answer="ok"):
    c = codec()
    msgs = [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": answer}]
    effort, text, spans = tb.convert.finish_row(msgs, [c.count(s) for s in tb.convert.prepare_row(msgs)])
    return nc.build_record(f"n/{i}", "t", c, text, spans, msgs, effort)


def write(path, rows):
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


# ---------------------------------------------------------------- V3-PT-004

def test_a_native_record_one_token_over_the_limit_is_refused_whole_and_counted(tmp_path):
    rec = record()
    n = len(rec["input_ids"])
    write(tmp_path / "t.jsonl", [rec])
    rows, rejected = train.load_train_rows(tmp_path / "t.jsonl", n - 1, 64)
    assert rows == [] and rejected == {"over_max_tokens": 1}


def test_a_native_record_at_the_limit_keeps_its_ids_mask_and_closing_marker(tmp_path):
    rec = record()
    write(tmp_path / "t.jsonl", [rec])
    rows, rejected = train.load_train_rows(tmp_path / "t.jsonl", len(rec["input_ids"]), 64, {"dictionary_sha256": "d" * 64})
    assert rejected == {} and rows[0]["input_ids"] == rec["input_ids"] and rows[0]["loss_mask"] == rec["loss_mask"]
    assert rows[0]["input_ids"][-1] == MK["<|endoftext|>"] and sum(rows[0]["loss_mask"][1:]) == sum(rec["loss_mask"][1:])
    batch = train.collate(rows, 0)
    assert int((batch.labels != train.IGNORE).sum()) == sum(rec["loss_mask"][1:])         # every selected target, once


def test_a_legacy_row_over_the_limit_is_still_cropped_as_before(tmp_path):
    ids = list(range(1, 30))
    write(tmp_path / "t.jsonl", [{"id": "a", "split": "train", "input_ids": ids, "loss_mask": [0] * 10 + [1] * 19}])
    rows, rejected = train.load_train_rows(tmp_path / "t.jsonl", 20, 64)
    assert len(rows[0]["input_ids"]) == 20 and rejected == {}


# ---------------------------------------------------------------- V3-PT-005

class Spy:
    """Counts optimizer steps and keeps the model and the optimizers the run built."""

    def __init__(self, monkeypatch):
        self.steps, self.model, self.opts = 0, None, []
        real_step, real_load = torch.optim.AdamW.step, train.load_model

        def step(opt, *a, **kw):
            self.steps += 1
            return real_step(opt, *a, **kw)

        def load(*a, **kw):
            out = real_load(*a, **kw)
            self.model = out[0] if isinstance(out, tuple) else out
            self.before = copy.deepcopy(self.model.state_dict())
            return out
        monkeypatch.setattr(torch.optim.AdamW, "step", step)
        monkeypatch.setattr(train, "load_model", load)

    def unchanged(self):
        return all(torch.equal(v, self.model.state_dict()[k]) for k, v in self.before.items())


def test_a_non_finite_loss_stops_before_opt_step(tiny_setup, monkeypatch):
    spy = Spy(monkeypatch)
    real = train.accumulate
    monkeypatch.setattr(train, "accumulate", lambda *a, **kw: (float("nan"), real(*a, **kw)[1]))
    with pytest.raises(SystemExit, match="non-finite loss"):
        _run(tiny_setup, "pt005_loss")
    assert spy.steps == 0 and spy.unchanged()


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_a_finite_loss_with_a_non_finite_gradient_leaves_weights_and_moments_untouched(tiny_setup, monkeypatch, bad):
    spy = Spy(monkeypatch)
    real = train.accumulate

    def poisoned(model, mbs, device):
        out = real(model, mbs, device)
        next(p for p in model.parameters() if p.grad is not None).grad.view(-1)[0] = bad
        return out
    monkeypatch.setattr(train, "accumulate", poisoned)
    with pytest.raises(SystemExit, match="non-finite gradient"):
        _run(tiny_setup, "pt005_grad")
    assert spy.steps == 0 and spy.unchanged()


def test_a_non_finite_dt_regulariser_stops_before_opt_step(tiny_setup, monkeypatch):
    spy = Spy(monkeypatch)
    monkeypatch.setattr(train.dtmask, "regulariser_backward_", lambda *a, **kw: float("nan"))
    with pytest.raises(SystemExit, match="non-finite DT regulariser"):
        args = train.parse_args(["--train", str(tiny_setup / "train.tok.jsonl"), "--model", str(tiny_setup / "base"), "--revision", "main",
                                 "--tokenizer-dir", str(tiny_setup / "tokdir"), "--method", "dt", "--steps", "3", "--warmup", "2",
                                 "--lr", "1e-3", "--seed", "5", "--device", "cpu", "--micro-tokens", "64", "--out", str(tiny_setup / "pt005_dt"),
                                 "--log-every", "100"])
        args.revision = None
        train.train(args)
    assert spy.steps == 0


def test_a_clean_run_after_a_rejected_one_has_its_own_result(tiny_setup):
    a = _run(tiny_setup, "pt005_clean_a")
    b = _run(tiny_setup, "pt005_clean_b")
    assert a["log"][-1]["loss"] == b["log"][-1]["loss"] and np.isfinite(a["log"][-1]["loss"])
