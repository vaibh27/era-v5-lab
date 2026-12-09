"""Tests for in_run_eval.py (Team 9, production readiness R1). CPU only, no model, no benchmark data.

The model is a stand-in that scores every position as uniform over V ids (log V nats), so the bits per byte of any set of documents is
log2(V) * tokens / bytes: a number computed by hand, not by the code under test. `stub_metric` has the signature and the pooling of the review
repo's `metric_v1()`; one test also runs the real v5/eval/metric_v1.py when V5_REVIEW_REPO points at a checkout of era-v5-review-team-09.

Run from the repo root:  python -m pytest -q teams/09-evaluation/in_run_eval/tests
"""
import importlib.util
import json
import math
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import in_run_eval as ev  # noqa: E402

V = 1536
EOS = V - 1
LN2 = math.log(2.0)
WINDOW, BATCH = 2048, 16   # test values only: in_run_eval has no default for either (TSAI's stage-value rule)


def make_docs(seed, n):
    rng = np.random.default_rng(seed)
    return [np.concatenate([rng.integers(0, EOS, size=int(rng.integers(4, 30))), [EOS]]).astype(np.int64) for _ in range(n)]


SHARDS = [{"shard_id": "s0", "lane": "english", "docs": make_docs(0, 9)}, {"shard_id": "s1", "lane": "hindi", "docs": make_docs(1, 7)}]
for _s in SHARDS:
    _s["raw"] = [3 * len(d) + 1 for d in _s["docs"]]


def expected(cap=None):
    """bits per byte by hand: log2(V) per predicted token (every token of a document once, its EOS included)."""
    out, tot_t, tot_b = {}, 0, 0
    for s in SHARDS:
        docs = s["docs"][:cap]
        t, b = sum(len(d) for d in docs), sum(s["raw"][:len(docs)])
        out[s["lane"]] = math.log2(V) * t / b
        tot_t, tot_b = tot_t + t, tot_b + b
    return math.log2(V) * tot_t / tot_b, out


def uniform_score(calls=None):
    def score(inp, tgt, valid):
        if calls is not None:
            calls.append(len(inp))
        return np.where(valid, math.log(V), 0.0)
    return score


def stub_metric(score_fn, manifests=None, window=2048, batch=16, max_docs_per_shard=None, lanes=None):
    bits, byts, ntok, ndoc = {}, {}, {}, {}
    for s in SHARDS:
        if lanes is not None and s["lane"] not in lanes:
            continue
        docs = s["docs"][:max_docs_per_shard]
        for a in range(0, len(docs), batch):
            chunk = docs[a:a + batch]
            width = max(len(d) for d in chunk)
            inp, tgt, val = np.zeros((len(chunk), width), np.int64), np.zeros((len(chunk), width), np.int64), np.zeros((len(chunk), width), bool)
            for k, d in enumerate(chunk):
                tgt[k, :len(d)] = d
                val[k, :len(d)] = True
            nats = np.asarray(score_fn(inp, tgt, val), dtype=np.float64)
            bits[s["lane"]] = bits.get(s["lane"], 0.0) + float(nats[val].sum()) / LN2
        n = len(docs)
        byts[s["lane"]] = byts.get(s["lane"], 0) + sum(s["raw"][:n])
        ntok[s["lane"]] = ntok.get(s["lane"], 0) + sum(len(d) for d in docs)
        ndoc[s["lane"]] = ndoc.get(s["lane"], 0) + n
    return {"bpb": sum(bits.values()) / sum(byts.values()), "per_lane": {k: bits[k] / byts[k] for k in bits}, "bits": bits,
            "bytes": byts, "tokens": ntok, "docs": ndoc, "definition": "stand-in with the pooling of metric_v1 (#971)"}


class Clock:
    """a clock that advances `step` seconds per reading"""
    def __init__(self, step=0.0):
        self.t, self.step = 0.0, step

    def __call__(self):
        self.t += self.step
        return self.t


def rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def run(tmp_path, step=100, score=None, **kw):
    kw.setdefault("metric_fn", stub_metric)
    kw.setdefault("window", WINDOW)
    kw.setdefault("batch", BATCH)
    return ev.in_run_eval(step, score or uniform_score(), tmp_path / "metrics.jsonl", **kw)


def test_the_row_matches_the_hand_computed_bits_per_byte(tmp_path):
    row = run(tmp_path, max_docs_per_shard=None, budget_s=600.0)
    pooled, lanes = expected(cap=row["inrun/docs_per_shard_cap"])
    assert row["validation_bpb"] == pytest.approx(pooled, rel=1e-12)
    assert row["inrun/bpb/english"] == pytest.approx(lanes["english"], rel=1e-12)
    assert row["inrun/bpb/hindi"] == pytest.approx(lanes["hindi"], rel=1e-12)
    assert row["inrun/ok"] == 1.0 and row["step"] == 100
    assert rows(tmp_path / "metrics.jsonl") == [row]


def test_a_fixed_cap_scores_the_same_first_documents_every_time(tmp_path):
    a, b = run(tmp_path, 10, max_docs_per_shard=3), run(tmp_path, 20, max_docs_per_shard=3)
    assert a["validation_bpb"] == b["validation_bpb"] == pytest.approx(expected(3)[0], rel=1e-12)
    assert a["inrun/docs"] == 6 and a["inrun/tokens"] == sum(len(d) for s in SHARDS for d in s["docs"][:3])
    assert not (tmp_path / ev.STATE).exists()


def test_the_cap_is_probed_once_kept_and_reused(tmp_path):
    clock = Clock(step=1.0)   # one reading per score batch and two per call: 1 s per batch
    first = run(tmp_path, 1, clock=clock, budget_s=600.0)
    cap = ev.load_cap(tmp_path / ev.STATE)
    assert cap == first["inrun/docs_per_shard_cap"] and cap >= ev.PROBE_DOCS
    calls = []
    second = run(tmp_path, 2, score=uniform_score(calls), budget_s=600.0)
    assert second["inrun/docs_per_shard_cap"] == cap
    assert len(calls) == 2   # one batch per shard at the saved cap: no probe pass before it


def test_a_step_already_scored_is_not_scored_again(tmp_path):
    calls = []
    run(tmp_path, 50, score=uniform_score(calls), max_docs_per_shard=2)
    n = len(calls)
    again = run(tmp_path, 50, score=uniform_score(calls), max_docs_per_shard=2)
    assert again == {"step": 50, "skipped": True} and len(calls) == n
    assert len(rows(tmp_path / "metrics.jsonl")) == 1


def test_a_failed_step_is_scored_again(tmp_path):
    def broken(inp, tgt, valid):
        raise RuntimeError("out of memory")
    bad = run(tmp_path, 7, score=broken, max_docs_per_shard=2)
    good = run(tmp_path, 7, max_docs_per_shard=2)
    assert bad["inrun/ok"] == 0.0 and good["inrun/ok"] == 1.0
    assert [r["inrun/ok"] for r in rows(tmp_path / "metrics.jsonl")] == [0.0, 1.0]


def test_an_error_writes_a_failed_row_and_does_not_raise(tmp_path, capsys):
    def broken(inp, tgt, valid):
        raise RuntimeError("out of memory")
    row = run(tmp_path, 9, score=broken, max_docs_per_shard=2)
    assert row["inrun/ok"] == 0.0 and row["inrun/timeout"] == 0.0 and "validation_bpb" not in row
    assert "RuntimeError: out of memory" in capsys.readouterr().err
    assert all(isinstance(v, float) or isinstance(v, int) for r in rows(tmp_path / "metrics.jsonl") for v in r.values())


def test_a_non_finite_number_is_never_written_to_the_stream(tmp_path, capsys):
    row = run(tmp_path, 3, score=lambda i, t, v: np.where(v, np.nan, 0.0), max_docs_per_shard=2)
    text = (tmp_path / "metrics.jsonl").read_text(encoding="utf-8")
    assert row["inrun/ok"] == 0.0 and "NaN" not in text and "Infinity" not in text
    assert "not finite" in capsys.readouterr().err


def test_a_pass_that_runs_out_of_time_fails_cleanly_and_halves_the_cap(tmp_path, capsys):
    ev.save_cap(tmp_path / ev.STATE, 8)
    row = run(tmp_path, 5, clock=Clock(step=100.0), budget_s=150.0)   # the second reading is already past the deadline
    assert row["inrun/ok"] == 0.0 and row["inrun/timeout"] == 1.0
    assert ev.load_cap(tmp_path / ev.STATE) == 4
    assert "out of time" in capsys.readouterr().err
    assert run(tmp_path, 6, budget_s=600.0)["inrun/docs_per_shard_cap"] == 4


def test_a_fixed_cap_is_not_changed_by_a_timeout(tmp_path):
    run(tmp_path, 5, clock=Clock(step=100.0), budget_s=150.0, max_docs_per_shard=8)
    assert not (tmp_path / ev.STATE).exists()


def test_maybe_run_scores_only_every_n_steps_and_step_zero(tmp_path):
    stream = tmp_path / "metrics.jsonl"
    for step in range(0, 11):
        ev.maybe_run(step, 5, uniform_score(), stream, metric_fn=stub_metric, max_docs_per_shard=2, window=WINDOW, batch=BATCH)
    assert [r["step"] for r in rows(stream)] == [0, 5, 10]
    assert ev.maybe_run(3, 0, uniform_score(), stream, metric_fn=stub_metric, window=WINDOW, batch=BATCH) is None


def test_a_half_written_stream_line_does_not_swallow_the_row(tmp_path):
    stream = tmp_path / "metrics.jsonl"
    stream.write_text('{"step": 1, "loss": 2.5}\n{"step": 2, "lo', encoding="utf-8")
    run(tmp_path, 3, max_docs_per_shard=2)
    lines = stream.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[-1])["step"] == 3 and json.loads(lines[-1])["inrun/ok"] == 1.0
    assert not ev.done(stream, 2) and ev.done(stream, 3)   # the cut line is not read as a scored step


def test_lanes_restrict_the_pass(tmp_path):
    row = run(tmp_path, 1, max_docs_per_shard=3, lanes=["hindi"])
    assert "inrun/bpb/hindi" in row and "inrun/bpb/english" not in row


def test_team_8_alarms_read_the_stream_with_our_rows_in_it(tmp_path):
    stream = tmp_path / "metrics.jsonl"
    with stream.open("w", encoding="utf-8") as f:
        for step in range(20):
            f.write(json.dumps({"step": step, "loss_ntp": 6.0 - 0.1 * step, "loss": 6.0 - 0.1 * step, "tokens_per_second": 38000.0}) + "\n")
    for step in (0, 10):
        run(tmp_path, step, max_docs_per_shard=2)
    run(tmp_path, 15, score=lambda i, t, v: 1 / 0, max_docs_per_shard=2)
    alarms = HERE.parents[2] / "08-monitoring" / "alarms" / "alarms.py"
    if not alarms.is_file():
        pytest.skip("Team 8's alarms.py is not in this checkout")
    done_ = subprocess.run([sys.executable, "-I", str(alarms), "--jsonl", str(stream)], capture_output=True, text=True)
    assert done_.returncode == 0, done_.stderr
    assert "0 alarm(s)" in done_.stderr


def test_the_command_line_runs_a_factory_and_reports_failure_by_exit_code(tmp_path, monkeypatch, capsys):
    mod = types.ModuleType("fake_factory")
    mod.make = lambda checkpoint, device: uniform_score()
    monkeypatch.setitem(sys.modules, "fake_factory", mod)
    argv = ["--stream", str(tmp_path / "metrics.jsonl"), "--step", "12", "--checkpoint", "ckpt.pt", "--factory", "fake_factory:make",
            "--device", "cpu", "--max-docs-per-shard", "2", "--window", str(WINDOW), "--batch", str(BATCH)]
    assert ev.main(argv, metric_fn=stub_metric) == 0
    assert json.loads(capsys.readouterr().out)["step"] == 12
    mod.make = lambda checkpoint, device: (lambda i, t, v: 1 / 0)
    assert ev.main(argv[:3] + ["13"] + argv[4:], metric_fn=stub_metric) == 1


def test_it_scores_with_the_review_repos_own_metric_v1(tmp_path, monkeypatch):
    import os
    repo = os.environ.get("V5_REVIEW_REPO")
    if not repo or not (Path(repo) / "v5" / "eval" / "metric_v1.py").is_file():
        pytest.skip("set V5_REVIEW_REPO to a checkout of era-v5-review-team-09 to run the real metric_v1.py")

    class Shard:
        def __init__(self, s):
            self.tokens = np.concatenate(s["docs"])
            self.doc_starts = np.cumsum([0] + [len(d) for d in s["docs"]])[:-1]

    manifests = [{"split": "validation", "capability_lane": s["lane"], "eos_token_id": EOS, "shard_id": s["shard_id"]} for s in SHARDS]
    by_id = {s["shard_id"]: s for s in SHARDS}
    corpus = types.ModuleType("v5.data.corpus_v1")
    corpus.read_manifests = lambda: manifests
    corpus.load_shard = lambda m: Shard(by_id[m["shard_id"]])
    corpus.raw_bytes = lambda m: np.asarray(by_id[m["shard_id"]]["raw"])
    for name, mod in (("v5", types.ModuleType("v5")), ("v5.data", types.ModuleType("v5.data")), ("v5.data.corpus_v1", corpus)):
        monkeypatch.setitem(sys.modules, name, mod)
    sys.modules["v5.data"].corpus_v1 = corpus
    spec = importlib.util.spec_from_file_location("metric_v1_real", Path(repo) / "v5" / "eval" / "metric_v1.py")
    real = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(real)
    # window 8 cuts the longer documents into several windows, batch 3 into several score_fn calls: any value gives the same bits
    for step, (window, batch) in enumerate(((WINDOW, BATCH), (8, 3)), 40):
        row = ev.in_run_eval(step, uniform_score(), tmp_path / "metrics.jsonl", metric_fn=real.metric_v1, max_docs_per_shard=4,
                             window=window, batch=batch)
        assert row["inrun/ok"] == 1.0 and (row["inrun/window"], row["inrun/batch"]) == (window, batch)
        assert row["validation_bpb"] == pytest.approx(expected(4)[0], rel=1e-12)
        assert row["inrun/bpb/hindi"] == pytest.approx(expected(4)[1]["hindi"], rel=1e-12)


# ---- stage values (TSAI, 6 Dec): no default, any value runs, the row says which were used ------------------------------------------

@pytest.mark.parametrize("window,batch", [(7, 1), (2048, 16), (16384, 3), (131072, 64)])
def test_any_window_and_batch_reach_the_metric_and_the_row(tmp_path, window, batch):
    seen = []

    def recording(score_fn, **kw):
        seen.append((kw["window"], kw["batch"]))
        return stub_metric(score_fn, **kw)

    row = run(tmp_path, 4, metric_fn=recording, max_docs_per_shard=3, window=window, batch=batch)
    assert seen == [(window, batch)]
    assert (row["inrun/window"], row["inrun/batch"]) == (window, batch)
    assert row["validation_bpb"] == pytest.approx(expected(3)[0], rel=1e-12)   # the stand-in model's bits do not depend on either
    assert rows(tmp_path / "metrics.jsonl") == [row]


def test_a_failed_row_also_says_which_window_and_batch(tmp_path):
    row = run(tmp_path, 9, score=lambda i, t, v: 1 / 0, max_docs_per_shard=2, window=333, batch=5)
    assert row["inrun/ok"] == 0.0 and (row["inrun/window"], row["inrun/batch"]) == (333, 5)


def test_window_and_batch_have_no_default(tmp_path):
    stream = tmp_path / "metrics.jsonl"
    with pytest.raises(TypeError):
        ev.in_run_eval(1, uniform_score(), stream, metric_fn=stub_metric, batch=BATCH)
    with pytest.raises(TypeError):
        ev.in_run_eval(1, uniform_score(), stream, metric_fn=stub_metric, window=WINDOW)
    with pytest.raises(TypeError):   # step 3 is not scored at every_n 5: the trainer still learns at its first call
        ev.maybe_run(3, 5, uniform_score(), stream, metric_fn=stub_metric, batch=BATCH)
    assert not stream.exists()


@pytest.mark.parametrize("window,batch", [(0, 16), (2048, 0), (-1, 16), (2048.0, 16), (None, 16), (True, 16), (2048, "16")])
def test_a_bad_window_or_batch_stops_before_any_scoring(tmp_path, window, batch):
    calls = []
    with pytest.raises(ValueError, match="positive integer"):
        ev.maybe_run(3, 5, uniform_score(calls), tmp_path / "metrics.jsonl", metric_fn=stub_metric, window=window, batch=batch)
    with pytest.raises(ValueError, match="positive integer"):
        run(tmp_path, 5, score=uniform_score(calls), window=window, batch=batch)
    assert calls == [] and not (tmp_path / "metrics.jsonl").exists()


@pytest.mark.parametrize("drop", ["--window", "--batch"])
def test_the_command_line_needs_window_and_batch(tmp_path, capsys, drop):
    argv = ["--stream", str(tmp_path / "metrics.jsonl"), "--step", "12", "--checkpoint", "ckpt.pt", "--factory", "fake_factory:make",
            "--window", "2048", "--batch", "16"]
    i = argv.index(drop)
    with pytest.raises(SystemExit) as e:
        ev.main(argv[:i] + argv[i + 2:], metric_fn=stub_metric)
    assert e.value.code == 2 and drop in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        ev.main(argv[:i + 1] + ["0"] + argv[i + 2:], metric_fn=stub_metric)
    assert e.value.code == 2 and "positive integer" in capsys.readouterr().err
