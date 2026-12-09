"""read_shards_strict.py: a good shard passes; every broken invariant fails with a nonzero exit; an empty folder fails."""
import hashlib
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import read_shards_strict as rs  # noqa: E402

D, EOS, V = rs.DICT, 130822, 1287967


def make(tmp, name="s-train-000000", docs=((5, 6, 7), (8, 1_287_966)), magic=rs.MAGIC, version=rs.VERSION, dict_hex=D, eos_last=True, bump_id=None, idx_ok=True, man_ok=True, raw_tokens=None, idx_override=None):
    toks, idx = [], [0]
    for d in docs:
        toks += list(d) + [EOS]
        idx.append(len(toks))
    if raw_tokens is not None:
        toks = list(raw_tokens)
    if not eos_last:
        toks = toks[:-1]
    if bump_id is not None:
        toks[0] = bump_id
    n = len(toks)
    head = np.zeros(rs.HEADER_INTS, dtype="<i4")
    head[0], head[1], head[2] = magic, version, n
    head[3:11] = np.frombuffer(bytes.fromhex(dict_hex), dtype="<i4")
    b = tmp / f"{name}.bin"
    b.write_bytes(head.tobytes() + np.array(toks, dtype="<u4").tobytes())
    ix = tmp / f"{name}.idx.npy"
    np.save(ix, idx_override if idx_override is not None else np.array(idx if idx_ok else idx[:-1], dtype=np.int64))
    man = {"dictionary_sha256": D, "payload_sha256": hashlib.sha256(b.read_bytes()).hexdigest(), "index_sha256": hashlib.sha256(ix.read_bytes()).hexdigest(), "token_count": n}
    if not man_ok:
        man["payload_sha256"] = "0" * 64
    (tmp / f"{name}.json").write_text(json.dumps(man))
    return tmp


def code(tmp):
    return rs.main([str(tmp)])


def test_a_good_shard_passes(tmp_path):
    assert code(make(tmp_path)) == 0


def test_an_empty_folder_fails(tmp_path):
    assert code(tmp_path) == 1


@pytest.mark.parametrize("kw", [dict(magic=1), dict(version=1), dict(dict_hex="ab" * 32), dict(eos_last=False), dict(bump_id=V), dict(bump_id=1288000), dict(idx_ok=False), dict(man_ok=False)])
def test_each_broken_invariant_fails(tmp_path, kw):
    assert code(make(tmp_path, **kw)) == 1


def test_id_just_below_the_dictionary_size_passes_and_the_size_itself_fails(tmp_path):
    assert code(make(tmp_path, bump_id=V - 1)) == 0
    other = tmp_path / "x"
    other.mkdir()
    assert code(make(other, bump_id=V)) == 1


def test_v2_ld005_misaligned_boundaries_internal_eos_and_wrong_index_types_fail(tmp_path):
    """V2-LD-005: tokens [1,EOS,2,3,EOS] with idx [0,3,5] has the right count, hash and ends but the first indexed document does not end on EOS."""
    cases = {
        "misaligned": dict(raw_tokens=[1, EOS, 2, 3, EOS], idx_override=np.array([0, 3, 5], dtype=np.int64)),
        "unsigned": dict(idx_override=np.array([0, 4, 7], dtype=np.uint64)),
        "float": dict(idx_override=np.array([0, 4, 7], dtype=np.float64)),
        "two_dimensional": dict(idx_override=np.array([[0, 4, 7]], dtype=np.int64)),
    }
    for name, kw in cases.items():
        d = tmp_path / name
        d.mkdir()
        assert code(make(d, **kw)) == 1, name
    ok = tmp_path / "ok"
    ok.mkdir()
    assert code(make(ok, raw_tokens=[1, EOS, 2, 3, EOS], idx_override=np.array([0, 2, 5], dtype=np.int64))) == 0
    empty = tmp_path / "empty"
    empty.mkdir()
    assert code(empty) == 1
