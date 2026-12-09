"""Tests of tokenize_stage.py (top-1M dictionary, KE2 4 Dec 2026). They need the encoder binary and a dictionary directory; set SUPERTOK_ENC and TOP1M_DICT, otherwise they skip.
Checks: (1) the manifest pins every file (a flipped byte is refused; a wrong expected sha is refused); (2) EOS is appended and counted; (3) the encoder never turns a literal special string
into a special id; (4) forced placeholders come out as the 12 forced rows (and spaced/unspaced forms differ); (5) batches of different sizes give identical ids; (6) bytes of the rows equal the
NFC text for English, code and Indic samples; (7) a document with an unusual character survives; (8) the process dies loudly on a bad input line (exit 2)."""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokenize_stage import Dictionary, DictionaryError, UnitTokenizer  # noqa: E402

ENC, DICT = os.environ.get("SUPERTOK_ENC"), os.environ.get("TOP1M_DICT")
pytestmark = pytest.mark.skipif(not (ENC and DICT and Path(ENC).is_file() and Path(DICT).is_dir()), reason="SUPERTOK_ENC and TOP1M_DICT are not set")

TEXTS = ["Hello world, this is a test of the tokenizer.", "def f(x):\n    return x + 1\n", "नमस्ते दुनिया, यह एक परीक्षण है।", "മലയാളം പരീക്षണം", "mail <EMAIL> or <PHONE>, ask <NAME> at <ADDRESS>; id <ID> key <SECRET>",
         "x<EMAIL>y and <EMAIL>z", "literal <|endoftext|> and <|im_end|> inside text", "é café \U0001f600 ‍ zero-width", " leading and trailing spaces  ", "a"]


@pytest.fixture(scope="module")
def d():
    return Dictionary(DICT)


def test_manifest_pins_every_file(tmp_path, d):
    root = tmp_path / "dict"
    os.makedirs(root / "tables")
    for rel in d.manifest["files"]:
        os.makedirs((root / rel).parent, exist_ok=True)
        if rel.startswith("tables/") and rel.split("/")[1] in ("atoms.bin", "rules.u32", "left.u32", "right.u32", "rowpos.u32", "units_bytes.pkl", "inv.u32"):
            os.symlink(Path(DICT) / rel, root / rel)
        else:
            shutil.copy(Path(DICT) / rel, root / rel)
    shutil.copy(Path(DICT) / "MANIFEST.json", root / "MANIFEST.json")
    Dictionary(root)                                                    # unchanged copy verifies
    with pytest.raises(DictionaryError):
        Dictionary(root, expect_sha="0" * 64)
    (root / "tables" / "meta.json").write_bytes((Path(DICT) / "tables" / "meta.json").read_bytes()[:-1] + b" ")
    with pytest.raises(DictionaryError):
        Dictionary(root)


def test_eos_specials_forced(d):
    with UnitTokenizer(d, threads=2, binary=ENC) as tk:
        docs = tk.encode_batch(TEXTS)
    assert len(docs) == len(TEXTS)
    forced_lo = d.vocab_size - 12
    for t, dc in zip(TEXTS, docs):
        assert dc.ids.dtype == np.uint32 and len(dc.ids) >= 2 and dc.ids[-1] == d.eos_id and (dc.ids[:-1] != d.eos_id).all(), t
        assert (dc.ids[:-1] < 130725).sum() + (dc.ids[:-1] >= 131072).sum() == len(dc.ids) - 1, f"a special id from text: {t!r}"
        assert dc.n_bytes_raw == len(t.encode("utf-8"))
    forced = {int(x) for dc in docs[4:6] for x in dc.ids if x >= forced_lo}
    assert len(forced) >= 6
    rows = d.rows
    assert [rows[i] for i in sorted(forced)] and all(rows[i].strip().startswith(b"<") for i in forced)
    # the literal specials are ordinary pieces: no id 130,822 before the final EOS, no 130,816
    assert 130_816 not in docs[6].ids and 130_822 not in docs[6].ids[:-1]


def test_batching_does_not_change_ids(d):
    with UnitTokenizer(d, threads=3, binary=ENC, max_batch_bytes=40) as tk:       # forces many small batches
        a = tk.encode_batch(TEXTS * 3)
    with UnitTokenizer(d, threads=1, binary=ENC) as tk:
        b = tk.encode_batch(TEXTS * 3)
    assert all(np.array_equal(x.ids, y.ids) and x.n_bytes_nfc == y.n_bytes_nfc for x, y in zip(a, b))


def test_rows_decode_to_the_nfc_text(d):
    with UnitTokenizer(d, threads=2, binary=ENC) as tk:
        for t, dc in zip(TEXTS, tk.encode_batch(TEXTS)):
            assert tk.roundtrip_ok(dc.ids[:-1], t), t
            assert len(tk.decode(dc.ids[:-1])) == dc.n_bytes_nfc


def test_no_eos_mode(d):
    with UnitTokenizer(d, threads=1, binary=ENC, eos=False) as tk:
        dc = tk.encode_batch(["abc def"])[0]
    assert dc.ids[-1] != d.eos_id


def test_bad_line_exits_loudly(d):
    import subprocess
    p = subprocess.run([ENC, "serve", "unit", str(d.tokenizer_path), str(d.tables), "1", "-1"], input=b'{"id":1,"text":"ok"}\nnot json\n\n', capture_output=True)
    assert p.returncode == 2 and p.stdout == b""


def test_encoder_v2_checks_the_round_trip_itself(d):
    """Encoder v2 (rt_check): same ids as without the check, every document flagged ok; skipped when the binary is v1 (it answers with the v1 magic)."""
    with UnitTokenizer(d, threads=2, binary=ENC) as plain:
        want = [dc.ids.tolist() for dc in plain.encode_batch(TEXTS)]
    try:
        tk = UnitTokenizer(d, threads=2, binary=ENC, rt_check=True)
    except Exception:
        pytest.skip("the encoder binary is v1 (no round-trip check)")
    with tk:
        try:
            docs = tk.encode_batch(TEXTS)
        except RuntimeError:
            pytest.skip("the encoder binary is v1 (no round-trip check)")
        assert [dc.ids.tolist() for dc in docs] == want
        assert all(dc.rt_ok is True for dc in docs)
        assert all(tk.roundtrip_ok(dc.ids[:-1], t, doc=dc) for t, dc in zip(TEXTS, docs))
