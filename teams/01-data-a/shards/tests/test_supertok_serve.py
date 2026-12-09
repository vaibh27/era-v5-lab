"""supertok_serve.py, the one shared `supertok_enc serve` worker: started from a command as given (as Team 3's dict_checks.py does) or by KE2's
UnitTokenizer (tokenize_stage.py, which the shard scripts use), with or without `check`, with or without an EOS, with the guards KE2's
UnitTokenizer had (id range, bounded batches, a kept stderr file, a stop timeout). The encoder is fake_supertok_enc.py on the stand-in dictionary of
dictionary_stand_in.py; every value is the test's. What needs the real encoder (its golden ids) is KE2's test_tokenize_stage.py.

  python -m pytest teams/01-data-a/shards/tests/test_supertok_serve.py -q
"""
import hashlib
import json
import os
import shlex
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "pipeline"))
import dictionary_stand_in as si  # noqa: E402
import supertok_serve as ss  # noqa: E402
import tokenize_stage as ts  # noqa: E402

PROGRAM = pytest.mark.skipif(os.name == "nt", reason="the fake encoder is a shell script here")


@pytest.fixture
def dic(tmp_path):
    return si.make(tmp_path)


def command(dic, eos="EOS", field="text", check=True, threads=2):
    eos = dic.eos_id if eos == "EOS" else eos
    return [*si.LAUNCHER, str(si.FAKE_ENCODER), "serve", "unit", str(dic.package / "tokenizer_p1536.json"), str(dic.package / "tables"),
            str(threads), str(-1 if eos is None else eos), field, *(["check"] if check else [])]


def worker(dic, eos="EOS", field="text", check=True, **kw):
    return ss.ServeWorker(command(dic, eos, field, check), field=field, eos_id=dic.eos_id if eos == "EOS" else eos, check=check, **kw)


TEXTS = [" w1 w2 <EMAIL>", "plain text", ""]


@PROGRAM
def test_with_check_and_an_eos_it_gives_what_the_unit_tokenizer_gives(dic, tmp_path):
    program = si.executable_encoder(tmp_path)
    with worker(dic) as w:
        got = w.encode_batch(TEXTS)
    with ts.UnitTokenizer(ts.Dictionary(dic.package), threads=2, binary=program, rt_check=True) as tk:
        want = tk.encode_batch(TEXTS)
    assert [(e.ids.tolist(), e.n_bytes_nfc, e.n_bytes_raw, e.round_trip) for e in got] == \
           [(d.ids.tolist(), d.n_bytes_nfc, d.n_bytes_raw, d.rt_ok) for d in want]
    assert all(int(e.ids[-1]) == dic.eos_id and e.round_trip is True for e in got)


def test_without_check_the_ids_are_the_same_and_there_is_no_flag(dic):
    with worker(dic, check=False) as plain, worker(dic) as checked:
        a, b = plain.encode_batch(TEXTS), checked.encode_batch(TEXTS)
    assert [e.ids.tolist() for e in a] == [e.ids.tolist() for e in b] and all(e.round_trip is None for e in a)


def test_without_an_eos_the_ids_end_without_one(dic):
    with worker(dic, eos=None) as bare, worker(dic) as with_eos:
        a, b = bare.encode_batch(TEXTS), with_eos.encode_batch(TEXTS)
    assert [e.ids.tolist() for e in a] == [e.ids[:-1].tolist() for e in b]  # what Team 3's CmdEncoder returned: the ids without the EOS
    assert a[2].ids.tolist() == []  # an empty document is no ids at all


def test_the_command_may_be_a_string_split_as_a_shell_would(dic):
    with ss.ServeWorker(shlex.join(command(dic)), field="text", eos_id=dic.eos_id, check=True) as w:
        (e,) = w.encode_batch([" w3"])
    assert int(e.ids[-1]) == dic.eos_id


@pytest.mark.parametrize("change, message", [
    ({"field": "body"}, "the command's text field is 'text', the field given is 'body'"),
    ({"eos_id": 5}, "the command's EOS is"),
    ({"check": False}, "but check is False"),
    ({"eos_id": None}, "the command's EOS is"),
])
def test_values_that_disagree_with_the_command_are_refused_before_it_starts(dic, change, message):
    values = {"field": "text", "eos_id": dic.eos_id, "check": True, **change}
    with pytest.raises(ss.ServeError, match=message):
        ss.ServeWorker(command(dic), **values)


@pytest.mark.parametrize("words, message", [(lambda c: [w for w in c if w != "serve"], "has no `serve`"),
                                            (lambda c: [("other" if w == "unit" else w) for w in c], "expected unit"),
                                            (lambda c: c + ["extra"], "but check is True"),
                                            (lambda c: c[:-2], "expected unit")])
def test_a_command_that_is_not_a_serve_command_is_refused(dic, words, message):
    with pytest.raises(ss.ServeError, match=message):
        ss.ServeWorker(words(command(dic)), field="text", eos_id=dic.eos_id, check=True)


@pytest.mark.parametrize("values, message", [({"field": ""}, "text field"), ({"field": None}, "text field"), ({"eos_id": -1}, "is not an id"),
                                             ({"eos_id": True}, "is not an id"), ({"check": 1}, "is not True or False")])
def test_the_values_themselves_are_checked(dic, values, message):
    with pytest.raises(ss.ServeError, match=message):
        ss.ServeWorker(command(dic), **{"field": "text", "eos_id": dic.eos_id, "check": True, **values})


class Mine(Exception):
    pass


def test_the_caller_chooses_the_exception_class(dic, monkeypatch):
    with pytest.raises(Mine, match="text field"):
        ss.ServeWorker(command(dic), field="", eos_id=dic.eos_id, check=True, error=Mine)
    monkeypatch.setenv("FAKE_ENC", json.dumps({"die": 3}))
    with worker(dic, error=Mine) as w:
        with pytest.raises(Mine, match="exit 3: an id was outside the table"):
            w.encode_batch([" w1"])


def test_the_binarys_sha256_is_there_only_when_the_binary_is_given(dic):
    with worker(dic) as w:
        assert w.sha256 is None and w.binary is None
    with worker(dic, binary=si.FAKE_ENCODER) as w:
        assert w.sha256 == hashlib.sha256(si.FAKE_ENCODER.read_bytes()).hexdigest()


@PROGRAM
def test_the_unit_tokenizer_runs_on_the_shared_worker(dic, tmp_path):
    with ts.UnitTokenizer(ts.Dictionary(dic.package), threads=2, binary=si.executable_encoder(tmp_path)) as tk:
        assert isinstance(tk._w, ss.ServeWorker) and tk._w.error is ts.EncoderError and issubclass(ts.EncoderError, RuntimeError)
        assert tk.p is tk._w.proc


def test_a_program_that_does_not_exist_is_a_clear_error(dic, tmp_path):
    words = [str(tmp_path / "no_such_encoder"), *command(dic)[len(si.LAUNCHER) + 1:]]
    with pytest.raises(ss.ServeError, match="did not start"):
        ss.ServeWorker(words, field="text", eos_id=dic.eos_id, check=True)


# --- the guards KE2's UnitTokenizer had, now in the shared worker -----------------------------------------------------------
def test_an_id_outside_the_vocabulary_is_an_error_only_when_the_caller_gives_the_size(dic, monkeypatch):
    monkeypatch.setenv("FAKE_ENC", json.dumps({"big": "BIG"}))
    with worker(dic) as free:
        assert int(free.encode_batch([" w1 BIG"])[0].ids[0]) == len(dic.rows) + 5  # no vocab_size: not checked
    with worker(dic, vocab_size=len(dic.rows)) as w:
        assert w.encode_batch([" w1", " w2"])
        with pytest.raises(ss.ServeError, match=f"an id outside the vocabulary came back \\(id {len(dic.rows) + 5}, vocabulary {len(dic.rows)}\\)"):
            w.encode_batch([" w1 BIG"])


def batches(log):
    return [int(line.rsplit(" ", 1)[1]) for line in Path(log).read_text(encoding="utf-8").splitlines() if line.startswith("fake serve batch docs")]


def test_a_long_list_is_cut_into_bounded_batches_and_the_result_is_the_same(dic, tmp_path):
    texts = [f" w{k % 7} " * (k % 5 + 1) for k in range(40)]
    with worker(dic) as whole, worker(dic, max_batch_bytes=40, log_path=tmp_path / "serve.log") as cut:
        a, b = whole.encode_batch(texts), cut.encode_batch(texts)
    assert [e.ids.tolist() for e in a] == [e.ids.tolist() for e in b] and [e.n_bytes_nfc for e in a] == [e.n_bytes_nfc for e in b]
    sizes = batches(tmp_path / "serve.log")
    assert sum(sizes) == len(texts) and len(sizes) > 5  # many batches, none empty, every document once
    assert all(len((" w1 " * 9).encode()) >= 1 and n >= 1 for n in sizes)


def test_a_document_longer_than_the_bound_goes_alone_and_is_not_split(dic, tmp_path):
    long = " w1" * 50
    with worker(dic, max_batch_bytes=10, log_path=tmp_path / "serve.log") as w:
        got = w.encode_batch([" w2", long, " w3"])
    assert [len(e.ids) for e in got] == [2, 51, 2]
    assert batches(tmp_path / "serve.log") == [1, 1, 1]


@pytest.mark.parametrize("name, value", [("vocab_size", 0), ("vocab_size", True), ("vocab_size", "9"), ("max_batch_bytes", 0), ("max_batch_bytes", -4),
                                         ("max_batch_bytes", 2.5)])
def test_the_guards_are_checked_values(dic, name, value):
    with pytest.raises(ss.ServeError, match=f"{name} .* is not a whole number of 1 or more"):
        worker(dic, **{name: value})


def test_the_stderr_file_is_kept_and_named_in_an_error(dic, tmp_path, monkeypatch):
    log = tmp_path / "kept.log"
    monkeypatch.setenv("FAKE_ENC", json.dumps({"die": 3}))
    with worker(dic, log_path=log) as w:
        with pytest.raises(ss.ServeError, match=f"exit 3: an id was outside the table.*its stderr is in .*{log.name}"):
            w.encode_batch([" w1"])
    monkeypatch.delenv("FAKE_ENC")
    with worker(dic, log_path=log) as w:
        w.encode_batch([" w1"])
    assert log.is_file() and "fake serve batch docs 1" in log.read_text(encoding="utf-8")  # still there after the worker is closed


def test_a_worker_that_will_not_stop_is_killed_when_the_caller_bounds_the_wait(dic, monkeypatch):
    monkeypatch.setenv("FAKE_ENC", json.dumps({"hang_at_end": True}))
    w = worker(dic)
    w.encode_batch([" w1"])
    with pytest.raises(ss.ServeError, match="did not stop within 1 s of the end of its input; it was killed"):
        w.close(timeout=1)
    assert w.proc.poll() is not None


def test_a_failing_run_stops_the_worker_without_waiting_for_it(dic, monkeypatch):
    monkeypatch.setenv("FAKE_ENC", json.dumps({"hang_at_end": True}))
    with pytest.raises(KeyError):
        with worker(dic) as w:
            proc = w.proc
            raise KeyError("the run failed")
    assert proc.poll() is not None  # it hangs when its input ends: only abort() ends it quickly
