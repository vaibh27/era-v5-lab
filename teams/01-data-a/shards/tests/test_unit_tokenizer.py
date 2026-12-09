"""KE2's UnitTokenizer (tokenize_stage.py, #1540) on the shared serve worker (supertok_serve.py), on the stand-in dictionary and the fake encoder.

What it still does, now through one subprocess and protocol implementation: the command from the dictionary, Doc, the golden-ID conformance test
(selfcheck), bounded batches, the id-range check, close with a stop timeout, decode and roundtrip_ok. KE2's own tests (test_tokenize_stage.py) need
the real encoder and dictionary and are skipped without them; these run on the fake. Whether the REAL encoder gives KE2's golden ids is for KE2's tests.
The encoder is a program (a shell script around the fake): these tests are skipped on Windows.

  python -m pytest teams/01-data-a/shards/tests/test_unit_tokenizer.py -q
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "pipeline"))
import dictionary_stand_in as si  # noqa: E402
import supertok_serve as ss  # noqa: E402
import tokenize_stage as ts  # noqa: E402

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the fake encoder is a shell script here")
TEXTS = [" w1 w2 <EMAIL>", "plain text, with café", " w3\nw4", "é w5", "x"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("FAKE_ENC", raising=False)
    monkeypatch.delenv("SUPERTOK_ENC", raising=False)


@pytest.fixture
def dic(tmp_path):
    stand_in = si.make(tmp_path / "dictionary")
    si.add_golden(stand_in, TEXTS)
    return stand_in


@pytest.fixture
def program(tmp_path):
    return si.executable_encoder(tmp_path)


def tokenizer(dic, program, **kw):
    kw.setdefault("threads", 2)
    return ts.UnitTokenizer(ts.Dictionary(dic.package), binary=program, **kw)


def test_it_gives_docs_with_the_eos_last_and_the_counts(dic, program):
    with tokenizer(dic, program) as tk:
        docs = tk.encode_batch(TEXTS)
    assert len(docs) == len(TEXTS)
    for text, doc in zip(TEXTS, docs):
        assert doc.ids.dtype == np.uint32 and int(doc.ids[-1]) == dic.eos_id and (doc.ids[:-1] != dic.eos_id).all()
        assert doc.n_bytes_raw == len(text.encode("utf-8")) and doc.rt_ok is None


def test_the_rows_decode_to_the_normalized_text_and_the_counts_agree(dic, program):
    with tokenizer(dic, program) as tk:
        for text, doc in zip(TEXTS, tk.encode_batch(TEXTS)):
            assert tk.roundtrip_ok(doc.ids[:-1], text), text
            assert len(tk.decode(doc.ids[:-1])) == doc.n_bytes_nfc


def test_with_rt_check_the_encoders_flag_is_used(dic, program, monkeypatch):
    with tokenizer(dic, program, rt_check=True) as tk:
        docs = tk.encode_batch(TEXTS)
        assert all(d.rt_ok is True for d in docs)
        assert all(tk.roundtrip_ok(d.ids[:-1], t, doc=d) for t, d in zip(TEXTS, docs))
        flagged = ts.Doc(docs[0].ids, docs[0].n_bytes_nfc, docs[0].n_bytes_raw, False)
        assert tk.roundtrip_ok(docs[0].ids[:-1], TEXTS[0], doc=flagged) is False  # the flag alone decides here: the limit the independent byte-table decode covers


def test_the_command_is_the_dictionarys_with_text_and_check_as_asked(dic, program):
    with tokenizer(dic, program, threads=3) as tk:
        words = tk._w.command
    assert words[words.index("serve"):] == ["serve", "unit", str(dic.package / "tokenizer_p1536.json"), str(dic.package / "tables"), "3", str(dic.eos_id), "text"]
    with tokenizer(dic, program, eos=False, rt_check=True) as tk:
        assert tk._w.command[-3:] == ["-1", "text", "check"]


def test_without_an_eos_the_ids_end_without_one_and_an_empty_text_is_no_ids(dic, program):
    with tokenizer(dic, program) as with_eos, tokenizer(dic, program, eos=False) as bare:
        a, b = with_eos.encode_batch(TEXTS + [""]), bare.encode_batch(TEXTS + [""])
    assert [d.ids[:-1].tolist() for d in a] == [d.ids.tolist() for d in b] and b[-1].ids.tolist() == []


def test_bounded_batches_change_no_id_and_each_batch_is_bounded(dic, program, tmp_path):
    log = tmp_path / "serve.log"
    with tokenizer(dic, program) as whole, tokenizer(dic, program, max_batch_bytes=40, log_path=str(log)) as cut:
        a, b = whole.encode_batch(TEXTS * 3), cut.encode_batch(TEXTS * 3)
    assert all(np.array_equal(x.ids, y.ids) and x.n_bytes_nfc == y.n_bytes_nfc for x, y in zip(a, b))
    sizes = [int(line.rsplit(" ", 1)[1]) for line in log.read_text(encoding="utf-8").splitlines() if line.startswith("fake serve batch docs")]
    assert sum(sizes[1:]) >= len(TEXTS) * 3 and len(sizes) > 3  # the first batch is the golden check


def test_an_id_outside_the_vocabulary_is_a_runtime_error(dic, program, monkeypatch):
    monkeypatch.setenv("FAKE_ENC", json.dumps({"big": "BIG"}))
    with pytest.raises(RuntimeError, match="an id outside the vocabulary came back"):
        with tokenizer(dic, program, selfcheck=False) as tk:
            tk.encode_batch([" w1 BIG"])


def test_a_worker_that_cannot_speak_the_check_reply_is_a_runtime_error(dic, program, monkeypatch):
    """KE2's test skips when the binary is v1: the error must stay a RuntimeError, from the constructor (the golden check) or from encode_batch."""
    monkeypatch.setenv("FAKE_ENC", json.dumps({"v1": True}))
    with pytest.raises(RuntimeError, match="the encoder's reply has magic"):
        tokenizer(dic, program, rt_check=True)
    with pytest.raises(RuntimeError, match="the encoder's reply has magic"):
        with tokenizer(dic, program, rt_check=True, selfcheck=False) as tk:
            tk.encode_batch(TEXTS)


# --- the golden-ID conformance test ----------------------------------------------------------------------------------------------
def test_the_golden_ids_of_a_conformant_encoder_pass_and_the_check_runs(dic, program, tmp_path):
    log = tmp_path / "serve.log"
    with tokenizer(dic, program, log_path=str(log)):
        pass
    assert "fake serve batch docs %d" % len(TEXTS) in log.read_text(encoding="utf-8")  # the golden texts were sent at start


def test_a_wrong_golden_hash_is_refused_and_the_worker_is_stopped(dic, program, monkeypatch):
    (dic.package / "golden" / "golden_ids.sha256").write_text("0" * 64 + "\n", encoding="utf-8")
    seen = []
    real = ts.ServeWorker
    monkeypatch.setattr(ts, "ServeWorker", lambda *a, **k: seen.append(real(*a, **k)) or seen[-1])
    with pytest.raises(ts.DictionaryError, match="not a conformant encoder for this dictionary"):
        ts.UnitTokenizer(ts.Dictionary(dic.package, verify=False), threads=2, binary=program)
    assert seen[0].proc.poll() is not None


def test_a_dictionary_without_golden_files_skips_the_check(dic, program, tmp_path):
    for f in (dic.package / "golden").iterdir():
        f.unlink()
    log = tmp_path / "serve.log"
    with ts.UnitTokenizer(ts.Dictionary(dic.package, verify=False), threads=2, binary=program, log_path=str(log)):
        pass
    assert log.read_text(encoding="utf-8").strip() == ""  # nothing was sent


def test_selfcheck_false_does_not_send_the_golden_texts(dic, program, tmp_path):
    log = tmp_path / "serve.log"
    with tokenizer(dic, program, log_path=str(log), selfcheck=False):
        pass
    assert log.read_text(encoding="utf-8").strip() == ""


# --- starting and stopping -------------------------------------------------------------------------------------------------------
def test_the_binary_comes_from_the_environment_when_it_is_not_given(dic, program, monkeypatch):
    """KE2's behaviour, kept as it was in this commit (a default that the 6 Dec ruling will remove)."""
    monkeypatch.setenv("SUPERTOK_ENC", str(program))
    with ts.UnitTokenizer(ts.Dictionary(dic.package), threads=1) as tk:
        assert tk.binary == str(program) and tk.encode_batch([" w1"])


def test_closing_a_worker_that_will_not_stop_is_bounded_by_the_stop_timeout(dic, program, monkeypatch):
    monkeypatch.setenv("FAKE_ENC", json.dumps({"hang_at_end": True}))
    monkeypatch.setattr(ts, "STOP_TIMEOUT", 1)
    tk = tokenizer(dic, program, selfcheck=False)
    tk.encode_batch([" w1"])
    with pytest.raises(RuntimeError, match="did not stop within 1 s"):
        tk.close()
    assert tk.p.poll() is not None


def test_an_error_inside_the_with_block_stops_the_worker_at_once(dic, program, monkeypatch):
    monkeypatch.setenv("FAKE_ENC", json.dumps({"hang_at_end": True}))
    monkeypatch.setattr(ts, "STOP_TIMEOUT", 1)  # a close() here would wait this long and raise another error
    with pytest.raises(KeyError):
        with tokenizer(dic, program, selfcheck=False) as tk:
            proc = tk.p
            raise KeyError("the run failed")
    assert proc.poll() is not None


def test_a_worker_that_exits_non_zero_at_the_end_is_an_error_not_silent(dic, program, monkeypatch):
    """#1540's close() ignored the exit status; the shared worker checks it."""
    monkeypatch.setenv("FAKE_ENC", json.dumps({"exit_at_end": 3}))
    with pytest.raises(RuntimeError, match="exit 3"):
        with tokenizer(dic, program, selfcheck=False) as tk:
            tk.encode_batch([" w1"])
