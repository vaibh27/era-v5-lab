"""T03 Lab 6: dict_checks.py on a small synthetic dictionary (no data, no KE2 files). Each check must pass on a good
dictionary and fail on the broken one it is for. Run: python -m pytest -q teams/03-tokenizer/encoder_checks/test_dict_checks.py"""
import importlib.util
import sys
import textwrap
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("tokenizers")
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("t03_dict_checks", HERE / "dict_checks.py")
dc = importlib.util.module_from_spec(_spec)
sys.modules["t03_dict_checks"] = dc
_spec.loader.exec_module(dc)
ec = dc.ec
TEXTS = [t for n, t in ec.FIXTURE if n != "specials_in_text"]


@pytest.fixture(scope="module")
def base():
    return ec.Encoder(ec.RELEASE / "tokenizer.json")


@pytest.fixture(scope="module")
def small(base):
    """Units: every adjacent pair and triple of p1536 ids in the fixture of at most 32 bytes (the build rule); placeholders: the cleaner's 12 strings."""
    groups = []
    for t in TEXTS:
        ids = base.encode(t)
        for k in (3, 2):
            groups += [tuple(ids[i:i + k]) for i in range(len(ids) - k + 1)]
    sp = dc.special_ids(base)
    groups = list(dict.fromkeys(g for g in groups if not set(g) & sp and sum(len(base.table[i]) for i in g) <= dc.MAX_ROW_BYTES))
    units = {dc.BASE + n: g for n, g in enumerate(groups)}
    ph = {dc.BASE + len(units) + j: t for j, t in enumerate(dc.CLEANER_MASKS)}
    return units, ph


@pytest.fixture
def rows(small, monkeypatch):
    units, ph = small
    monkeypatch.setattr(dc, "ROWS", dc.BASE + len(units) + len(ph))


def by(res):
    return {k[:2]: ok for k, (ok, _) in res.items() if ok is not None}


def table_npz(path, want):
    ln = np.array([len(want[i]) for i in range(len(want))], dtype=np.int16)
    b = np.zeros((len(want), int(ln.max())), dtype=np.uint8)
    for i in range(len(want)):
        b[i, :ln[i]] = np.frombuffer(want[i], dtype=np.uint8)
    np.savez(path, bytes=b, lengths=ln)
    return path


def test_dictionary_file_round_trips(tmp_path, small):
    p = tmp_path / "d.tsv"
    dc.write_dictionary(p, *small)
    assert dc.load_dictionary(p) == small


def test_good_dictionary_and_reference_encoder_pass(tmp_path, base, small, rows):
    units, ph = small
    res, want = dc.check_dictionary(units, ph, base, table_npz(tmp_path / "t.npz", dc.row_bytes(base.table, units, ph)))
    enc = dc.ReferenceEncoder(base, units, ph)
    r, per, _ = dc.check_encoder(enc, base, units, ph, want, {"fixture": TEXTS + dc.CLEANER_MASKS})
    res.update(r)
    assert all(by(res).values()), res
    assert per["fixture"]["tokens"] < per["fixture"]["p1536_tokens"]               # the units are used
    assert enc.encode("<EMAIL>") == [min(ph)]                                        # a placeholder is one row


def test_a_broken_byte_table_row_is_named(tmp_path, base, small, rows):
    units, ph = small
    want = dc.row_bytes(base.table, units, ph)
    bad = dict(want)
    u = min(units)
    bad[u] = want[u][:-1] + b"?"                                                     # one unit row, last byte wrong
    res, _ = dc.check_dictionary(units, ph, base, table_npz(tmp_path / "t.npz", bad))
    d5 = next(d for k, (_, d) in res.items() if k.startswith("D5"))
    assert by(res)["D5"] is False and f"first [{u}]" in d5


@pytest.mark.parametrize("edit, check", [
    (lambda u, p: u.pop(min(u)), "D2"),                                             # a gap at the first unit id
    (lambda u, p: u.update({min(u): (ec.EOS, 5)}), "D3"),                            # a unit that holds EOS
    (lambda u, p: u.update({min(u): (5,)}), "D4"),                                   # a unit of one base id
    (lambda u, p: u.update({min(u): u[min(u) + 1]}), "D4"),                          # the same group twice
    (lambda u, p: u.update({min(u): (37,) * 33}), "D6"),                             # a unit of 33 bytes ("E" x 33)
    (lambda u, p: p.update({min(p): "x" * 33}), "D6"),                               # a placeholder of 33 bytes
])
def test_each_dictionary_defect_fails_its_check(base, small, rows, edit, check):
    units, ph = dict(small[0]), dict(small[1])
    edit(units, ph)
    res, _ = dc.check_dictionary(units, ph, base)
    assert by(res)[check] is False


def test_an_encoder_that_writes_a_wrong_or_special_id_fails(base, small, rows):
    units, ph = small
    _, want = dc.check_dictionary(units, ph, base)

    class Bad(dc.ReferenceEncoder):
        def encode_batch(self, texts):
            out = super().encode_batch(texts)
            out[0] = out[0][:1] + [ec.EOS] + out[0][1:]                              # a special id inside a document
            out[1] = [len(want) + 5] + out[1]                                         # an id past the last row
            return out
    res, _, _ = dc.check_encoder(Bad(base, units, ph), base, units, ph, want, {"fixture": TEXTS})
    assert by(res)["E1"] is False and by(res)["E3"] is False                          # encode and encode_batch differ too


def test_encoder_v2_seam_runs_a_process_over_json_lines(tmp_path, base, small, rows):
    """CmdEncoder with a stand-in process that speaks the assumed protocol (JSON lines on stdin and stdout)."""
    units, ph = small
    d = tmp_path / "d.tsv"
    dc.write_dictionary(d, units, ph)
    prog = tmp_path / "fake_encoder_v2.py"
    prog.write_text(textwrap.dedent(f"""
        import importlib.util, json, sys
        s = importlib.util.spec_from_file_location("dc", {str(HERE / "dict_checks.py")!r}); dc = importlib.util.module_from_spec(s)
        sys.modules["dc"] = dc; s.loader.exec_module(dc)
        base = dc.ec.Encoder(dc.ec.RELEASE / "tokenizer.json"); enc = dc.ReferenceEncoder(base, *dc.load_dictionary({str(d)!r}))
        for line in sys.stdin:
            print(json.dumps({{"ids": enc.encode(json.loads(line)["text"])}}), flush=True)
    """))
    enc = dc.CmdEncoder(f"{sys.executable} {prog}", base)
    _, want = dc.check_dictionary(units, ph, base)
    res, _, _ = dc.check_encoder(enc, base, units, ph, want, {"fixture": TEXTS})
    enc.p.stdin.close()
    assert all(by(res).values()), res
