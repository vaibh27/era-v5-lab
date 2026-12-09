"""T03 Lab 6: dict_checks.py on a small package in the final dictionary's layout (no data, no KE2 files). Each check must
pass on a good package and fail on the broken one it is for. Run: python -m pytest -q teams/03-tokenizer/encoder_checks/test_dict_checks.py"""
import hashlib
import importlib.util
import json
import pickle
import struct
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
IN_TEXT = ["Hello <|endoftext|> world <|im_end|> done", "Write to <EMAIL> or call <PHONE>.", "x<ID>y", "two spaces  <NAME> here", "<SECRET><SECRET>",
           "Author: <NAME> <<EMAIL>>", "not forced: <KEY> <PASSWORD> <email> < EMAIL>", "नाम: <NAME>, पता: <ADDRESS>"]
SMALL = dc.Layout(n_learned=60, extra_by_script={"Devanagari": 3, "Tamil": 2})


@pytest.fixture(scope="module")
def base():
    return ec.Encoder(ec.RELEASE / "tokenizer.json")


@pytest.fixture(scope="module")
def rows(base):
    r = dc.stand_in_rows(base, {"fixture": TEXTS}, SMALL)
    assert len(r) == SMALL.rows == dc.BASE + 60 + 12 + 5
    return r


def package(folder, rows):
    dc.write_package(folder, rows, dc.VERSION, encoder_sha=dc.ENCODER_SHA)
    return dc.load_package(folder)


def by(res):
    return {k[:2]: ok for k, (ok, _) in res.items() if ok is not None and not k.startswith("D1")}


def test_the_final_layout():
    assert (dc.FINAL.forced_start, dc.FINAL.extra_start, dc.FINAL.rows) == (1_131_072, 1_131_084, 1_287_967)
    assert -(-dc.FINAL.rows // dc.HEAD_PAD) * dc.HEAD_PAD == 1_288_064 and sum(dc.EXTRA_BY_SCRIPT.values()) == 156_883


def test_package_round_trips_and_a_pickle_with_a_class_is_refused(tmp_path, rows):
    man, meta, got = package(tmp_path, rows)
    assert got == rows and man["vocab_size"] == meta["V"] == len(rows)
    (tmp_path / "tables" / "units_bytes.pkl").write_bytes(pickle.dumps([b"a", Path("x")]))
    with pytest.raises(pickle.UnpicklingError, match="refused"):
        dc.load_package(tmp_path)


def test_good_package_and_reference_encoder_pass(tmp_path, base, rows):
    man, meta, _ = package(tmp_path, rows)
    res = dc.check_package(man, meta, rows, base, SMALL, folder=tmp_path, stand_in=True)
    enc = dc.ReferenceEncoder(base, rows, SMALL)
    r, per, _ = dc.check_encoder(enc, base, rows, {"fixture": TEXTS + IN_TEXT + dc.FORCED_ROWS}, SMALL)
    res.update(r)
    assert all(by(res).values()), res
    assert per["fixture"]["tokens"] < per["fixture"]["p1536_tokens"]               # the learned rows are used
    f = SMALL.forced_start
    assert enc.encode("<EMAIL>") == [f] and enc.encode(" <EMAIL>") == [f + 6]      # TSAI's two examples
    assert enc.encode("<SECRET><SECRET>") == [f + 5, f + 5]
    ids = enc.encode("Author: <NAME> <<EMAIL>>")                                     # " <NAME>", then "<EMAIL>" after a "<"
    assert [i for i in ids if f <= i < f + 12] == [f + 9, f]
    assert not set(enc.encode("not forced: <KEY> <PASSWORD> <email> < EMAIL>")) & set(range(f, f + 12))


def test_d1_pins_and_file_hashes(tmp_path, base, rows):
    man, meta, _ = package(tmp_path, rows)
    res = dc.check_package(man, meta, rows, base, SMALL, folder=tmp_path)
    assert res["D1 every file MANIFEST lists has its sha256 and size"][0] is True
    assert res["D1 built with encoder v2"][0] is True
    assert res["D1 dictionary_sha256 and version are the pins"][0] is False         # our package's sha is not indic3's
    assert res["D1 dictionary_sha256 == manifest_digest(MANIFEST), recomputed"][0] is True
    m2 = dict(man, vocab_size=man["vocab_size"] + 1)                                  # body changed, digest not
    assert dc.check_package(m2, meta, rows, base, SMALL)["D1 dictionary_sha256 == manifest_digest(MANIFEST), recomputed"][0] is False
    m3 = dict(man, built_with_encoder_sha256="0" * 64)                                # not part of the digest
    assert dc.check_package(m3, meta, rows, base, SMALL)["D1 dictionary_sha256 == manifest_digest(MANIFEST), recomputed"][0] is True
    man["dictionary_sha256"] = dc.DICT_SHA
    assert dc.check_package(man, meta, rows, base, SMALL)["D1 dictionary_sha256 and version are the pins"][0] is True
    p = tmp_path / "tables" / "meta.json"
    p.write_text(p.read_text() + " ")                                                # a listed file changed after the manifest
    res = dc.check_package(man, meta, rows, base, SMALL, folder=tmp_path)
    assert res["D1 every file MANIFEST lists has its sha256 and size"][0] is False


def _swap(r, i, j):
    r[i], r[j] = r[j], r[i]


@pytest.mark.parametrize("edit, check", [
    (lambda r: r.pop(), "D2"),                                                       # a row missing
    (lambda r: r.__setitem__(ec.EOS, b"</s>"), "D3"),                                # EOS moved
    (lambda r: r.__setitem__(dc.BASE, b"E" * 33), "D6"),                             # a learned row of 33 bytes
    (lambda r: r.__setitem__(dc.BASE, b""), "D6"),                                   # an empty row (head_v5 refuses it)
    (lambda r: _swap(r, SMALL.forced_start, SMALL.forced_start + 1), "D7"),         # forced rows in the wrong order
    (lambda r: r.__setitem__(SMALL.forced_start, b"<PASSWORD>"), "D7"),             # not one of TSAI's forced strings
    (lambda r: r.__setitem__(SMALL.extra_start, b"hello"), "D8"),                   # an extra row that is not Indic
    (lambda r: _swap(r, SMALL.extra_start, SMALL.rows - 1), None),                  # order inside the extra block: allowed
])
def test_each_package_defect_fails_its_check(tmp_path, base, rows, edit, check):
    r = list(rows)
    edit(r)
    man, meta, _ = package(tmp_path, r)
    res = by(dc.check_package(man, meta, r, base, SMALL, stand_in=True))
    if check:
        assert res[check] is False, res
    else:
        assert all(res.values()), res


def test_plain_byte_table_and_duplicate_rows(tmp_path, base, rows):
    package(tmp_path, rows)
    bt, dup = tmp_path / "byte_table", tmp_path / "byte_table" / "duplicate_rows.tsv"
    man, meta, got = dc.load_package(tmp_path, bt)                                    # rows read without the pickle
    assert got == rows
    res = dc.check_package(man, meta, got, base, SMALL, pickle_rows=dc.load_pickle_rows(tmp_path), byte_table=bt,
                           duplicates=dup, stand_in=True)
    assert all(by(res).values()), res
    assert res["D10 duplicate rows computed from the rows == duplicate_rows.tsv"][0] is True
    assert res["D9 plain byte table: files consistent, sha256 == the pins"][0] is None  # a note on our stand-in
    assert dc.check_package(man, meta, got, base, SMALL, byte_table=bt, duplicates=dup)[
        "D9 plain byte table: files consistent, sha256 == the pins"][0] is False         # not KE2's files
    assert [(i, j) for i, j in dc.duplicate_rows([b"a", b"b", b"a", b"a"])] == [(2, 0), (3, 0)]
    dup.write_text(dup.read_text() + f"{len(rows) - 1}\t0\n")                           # a row listed that is not a duplicate
    res = dc.check_package(man, meta, got, base, SMALL, byte_table=bt, duplicates=dup, stand_in=True)
    assert res["D10 duplicate rows computed from the rows == duplicate_rows.tsv"][0] is False


def test_a_broken_byte_table_row_is_named_and_a_bad_offset_is_refused(tmp_path, base, rows):
    package(tmp_path, rows)
    bt = tmp_path / "byte_table"
    b = bytearray((bt / "byte_table_bytes.bin").read_bytes())
    b[sum(len(x) for x in rows[:SMALL.extra_start])] ^= 1                              # one byte of one row wrong
    (bt / "byte_table_bytes.bin").write_bytes(bytes(b))
    man, meta, got = dc.load_package(tmp_path, bt)
    res = dc.check_package(man, meta, got, base, SMALL, pickle_rows=dc.load_pickle_rows(tmp_path), byte_table=bt, stand_in=True)
    d5 = next(v for k, v in res.items() if k.startswith("D5"))
    assert d5[0] is False and f"first [{SMALL.extra_start}]" in d5[1]
    off = np.fromfile(bt / "byte_table_offsets.u32", "<u4")
    off[3] += 1
    off.tofile(bt / "byte_table_offsets.u32")
    with pytest.raises(SystemExit, match="inconsistent"):
        dc.load_byte_table(bt)


def test_an_encoder_that_merges_a_forced_string_or_writes_a_wrong_id_fails(base, rows):
    class Merges(dc.ReferenceEncoder):                                                # p1536 ids for the tags
        def encode_batch(self, texts):
            return [self.merge(e.ids) for e in self.literal.encode_batch(texts, add_special_tokens=False)]

    class Specials(dc.ReferenceEncoder):                                              # p1536's own special matching
        def encode_batch(self, texts):
            return [self.merge(ids) for ids in self.base.encode_batch(texts)]

    class Bad(dc.ReferenceEncoder):
        def encode_batch(self, texts):
            out = super().encode_batch(texts)
            if len(texts) > 1:                                                        # encode() goes through here too
                out[0] = out[0][:1] + [ec.EOS] + out[0][1:]                           # a special id inside a document
                out[1] = [len(rows) + 5] + out[1]                                     # an id past the last row
            return out
    res, _, _ = dc.check_encoder(Merges(base, rows, SMALL), base, rows, {"t": IN_TEXT}, SMALL)
    assert by(res)["E4"] is False
    res, _, _ = dc.check_encoder(Specials(base, rows, SMALL), base, rows, {"t": IN_TEXT[:1]}, SMALL)
    assert by(res)["E1"] is False                                                     # <|endoftext|> in text became id 130822
    res, _, _ = dc.check_encoder(Bad(base, rows, SMALL), base, rows, {"t": TEXTS}, SMALL)
    assert by(res)["E1"] is False and by(res)["E3"] is False


WORKER = """
import importlib.util, json, struct, sys
s = importlib.util.spec_from_file_location("dc", {dc!r}); dc = importlib.util.module_from_spec(s); sys.modules["dc"] = dc
s.loader.exec_module(dc)
base = dc.ec.Encoder(dc.ec.RELEASE / "tokenizer.json"); rows = dc.load_package({pkg!r})[2]
enc = dc.ReferenceEncoder(base, rows, dc.Layout({n}, {extra!r}))
assert sys.argv[1:3] == ["serve", "unit"], sys.argv                              # the command is a real serve command
eos, field, check, batch = int(sys.argv[6]), sys.argv[7], sys.argv[8:] == ["check"], []
for line in sys.stdin.buffer:
    if line.strip():
        batch.append(json.loads(line)[field])
        continue
    out = [ids + ([eos] if eos >= 0 else []) for ids in enc.encode_batch(batch)]
    w = sys.stdout.buffer
    w.write(struct.pack("<II", 0x53544B32 if check else 0x53544B31, len(out)))
    for t, ids in zip(batch, out):
        w.write(struct.pack("<IQQ", len(ids), len(base.normalize(t).encode()), len(t.encode())))
        if check:
            w.write(struct.pack("<I", 1))
    for ids in out:
        w.write(struct.pack(f"<{{len(ids)}}I", *ids))
    w.flush()
    batch = []
"""


def serve_command(prog, eos, field, check):
    return f"{sys.executable} {prog} serve unit tokenizer_p1536.json tables 1 {eos} {field}" + (" check" if check else "")


@pytest.mark.parametrize("check", [False, True])
def test_encoder_v2_seam_speaks_the_serve_protocol(tmp_path, base, rows, check):
    """CmdEncoder with a stand-in worker that writes #1510's serve reply byte for byte (magic, n_docs, per document
    n_tokens u32 / n_bytes_nfc u64 / n_bytes_raw u64 [/ round trip u32], then ids u32), EOS after each document."""
    package(tmp_path / "p", rows)
    prog = tmp_path / "fake_supertok_enc.py"
    prog.write_text(textwrap.dedent(WORKER.format(dc=str(HERE / "dict_checks.py"), pkg=str(tmp_path / "p"),
                                                  n=SMALL.n_learned, extra=SMALL.extra_by_script)))
    enc = dc.CmdEncoder(serve_command(prog, ec.EOS, "body", check), base, eos=ec.EOS, field="body")
    res, _, _ = dc.check_encoder(enc, base, rows, {"fixture": TEXTS + IN_TEXT}, SMALL)
    assert all(by(res).values()), res
    assert any(k.startswith("E1 encoder v2's own counts") for k in res)
    assert enc.encode(" <EMAIL>") == [SMALL.forced_start + 6]
    golden = tmp_path / "golden"
    golden.mkdir()
    (golden / "golden_in.jsonl").write_text("".join(json.dumps({"id": i, "text": t}) + "\n" for i, t in enumerate(IN_TEXT)))
    flat = [i for t in IN_TEXT for i in dc.ReferenceEncoder(base, rows, SMALL).encode(t)]
    sha = hashlib.sha256(struct.pack(f"<{len(flat)}I", *flat)).hexdigest()
    (golden / "golden_ids.sha256").write_text(sha + "\n")
    assert list(dc.check_golden(enc, golden).values())[0][0] is False                 # our ids are not KE2's golden ids
    keep, dc.GOLDEN_IDS_SHA = dc.GOLDEN_IDS_SHA, sha
    try:
        assert list(dc.check_golden(enc, golden).values())[0][0] is True
    finally:
        dc.GOLDEN_IDS_SHA = keep
    assert list(dc.check_serve_golden(enc, golden).values())[0][0] is None            # no serve-check golden here
    (golden / "golden_serve_check_in.jsonl").write_text((golden / "golden_in.jsonl").read_text())
    (golden / "golden_serve_check.json").write_text(json.dumps({"documents": len(IN_TEXT), "ids": len(flat), "ids_sha256": sha}))
    keep, dc.SERVE_CHECK_IDS_SHA = dc.SERVE_CHECK_IDS_SHA, sha
    try:
        assert list(dc.check_serve_golden(enc, golden).values())[0][0] is check       # flags exist only with `check`
    finally:
        dc.SERVE_CHECK_IDS_SHA = keep
    enc.close()


def reply_worker(tmp_path, reply, exit_code=0):
    """A worker that reads one batch, writes `reply` (bytes) and exits with exit_code: for what CmdEncoder does with a bad reply."""
    prog = tmp_path / "bad_worker.py"
    prog.write_text(f"import sys\nfor line in sys.stdin.buffer:\n    if not line.strip():\n        break\nsys.stdout.buffer.write({reply!r})\n"
                    f"sys.stdout.buffer.flush()\nsys.exit({exit_code})\n")
    return prog


@pytest.mark.parametrize("check", [False, True])
def test_a_byte_string_in_the_section_4_layout_is_read_through_the_shared_worker(tmp_path, base, check):
    """TSAI's review of #1509: a test on a byte string built in section 4's layout (magic u32 0x53544b31, n_docs u32, per
    document n_tokens u32, n_bytes_nfc u64, n_bytes_raw u64, then all ids as u32; with `check` magic 0x53544b32 and a
    round-trip u32 after each document's counts). Since #1536 the reply is read by Team 1's ServeWorker under CmdEncoder."""
    docs = [([5, 1_131_072, ec.EOS], 12, 13), ([ec.EOS], 0, 0), ([1_287_966, ec.EOS], 4, 4)]   # one empty document
    head = "<IQQI" if check else "<IQQ"
    raw = struct.pack("<II", 0x53544B32 if check else 0x53544B31, 3)
    raw += b"".join(struct.pack(head, len(i), n, r, *([1] if check else [])) for i, n, r in docs)
    raw += b"".join(struct.pack(f"<{len(i)}I", *i) for i, _, _ in docs)
    enc = dc.CmdEncoder(serve_command(reply_worker(tmp_path, raw), ec.EOS, "text", check), base, eos=ec.EOS)
    assert enc.encode_batch(["a", "", "b"]) == [[5, 1_131_072], [], [1_287_966]]                # EOS cut off each document
    assert enc.facts == [(12, 1 if check else None), (0, 1 if check else None), (4, 1 if check else None)]
    enc.close()


@pytest.mark.parametrize("reply, message", [
    (struct.pack("<II", 0x12345678, 1), "magic"),
    (struct.pack("<II", 0x53544B31, 2), "2 documents"),
    (struct.pack("<IIIQQ", 0x53544B31, 1, 3, 0, 0) + b"\0" * 4, "stopped.*its reply was read"),
])
def test_a_reply_with_the_wrong_magic_or_count_or_cut_short_is_refused(tmp_path, base, reply, message):
    """Through the shared ServeWorker; every failure is still a SystemExit, as it was when CmdEncoder read the reply itself."""
    enc = dc.CmdEncoder(serve_command(reply_worker(tmp_path, reply), ec.EOS, "text", False), base, eos=ec.EOS)
    with pytest.raises(SystemExit, match=message):
        enc.encode_batch(["x"])


def test_eos_field_and_check_must_be_the_commands_own(tmp_path, base):
    prog = reply_worker(tmp_path, b"")
    with pytest.raises(SystemExit, match="the command's EOS"):
        dc.CmdEncoder(serve_command(prog, ec.EOS, "text", False), base, eos=ec.EOS + 1)
    with pytest.raises(SystemExit, match="the command's EOS"):
        dc.CmdEncoder(serve_command(prog, ec.EOS, "text", False), base)               # no --eos: the command must say -1
    with pytest.raises(SystemExit, match="text field"):
        dc.CmdEncoder(serve_command(prog, ec.EOS, "body", False), base, eos=ec.EOS)    # the field defaults to text
    with pytest.raises(SystemExit, match="has no `serve`"):
        dc.CmdEncoder(f"{sys.executable} {prog}", base, eos=ec.EOS)


def test_a_worker_that_exits_non_zero_after_its_last_reply_fails_the_close(tmp_path, base):
    good = struct.pack("<IIIQQ", 0x53544B31, 1, 1, 1, 1) + struct.pack("<I", ec.EOS)
    enc = dc.CmdEncoder(serve_command(reply_worker(tmp_path, good, exit_code=3), ec.EOS, "text", False), base, eos=ec.EOS)
    assert enc.encode_batch(["x"]) == [[]]
    with pytest.raises(SystemExit, match="exit 3"):
        enc.close()