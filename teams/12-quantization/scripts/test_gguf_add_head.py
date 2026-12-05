"""CPU tests of gguf_add_head.py on a tiny synthetic GGUF (no model): python -m pytest teams/12-quantization/scripts/test_gguf_add_head.py -v"""
import sys
from pathlib import Path

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_add_head as ga  # noqa: E402

V, D = 12, 4


def make_gguf(path, with_bias=False):
    w = gguf.GGUFWriter(str(path), arch="granitemoe")
    w.add_name("tiny"); w.add_context_length(64); w.add_embedding_length(D); w.add_block_count(1)
    w.add_string("tokenizer.ggml.model", "gpt2"); w.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(V)])
    rng = np.random.default_rng(0)
    tensors = {"token_embd.weight": rng.standard_normal((V, D)).astype(np.float32), "output_norm.weight": rng.standard_normal(D).astype(np.float32),
               "output.weight": rng.standard_normal((V, D)).astype(np.float16)}
    if with_bias:
        tensors["output.bias"] = np.zeros(V, dtype=np.float32)
    for k, v in tensors.items():
        w.add_tensor(k, v)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return tensors


def read(path):
    r = gguf.GGUFReader(str(path), "r")
    return r, {t.name: t for t in r.tensors}


def test_the_bias_and_the_cap_are_added_and_everything_else_is_copied_unchanged(tmp_path):
    src, dst = tmp_path / "a.gguf", tmp_path / "b.gguf"
    orig = make_gguf(src)
    bias = np.linspace(-9, 0, V).astype(np.float32)
    info = ga.add_head(src, dst, bias, 15.0)
    r0, t0 = read(src); r1, t1 = read(dst)
    assert info["arch"] == "granitemoe" and info["tensors_copied"] == 3 and info["softcap"] == 15.0
    assert set(t1) == set(t0) | {"output.bias"}
    for name in t0:                                                        # every copied tensor is byte-identical
        assert bytes(t1[name].data.tobytes()) == bytes(t0[name].data.tobytes()) and t1[name].tensor_type == t0[name].tensor_type
    assert np.array_equal(np.asarray(t1["output.bias"].data, dtype=np.float32).reshape(-1), bias) and t1["output.bias"].tensor_type == gguf.GGMLQuantizationType.F32
    for key, f in r0.fields.items():                                       # every key is kept with its value
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        assert key in r1.fields and r1.fields[key].contents() == f.contents(), key
    assert r1.get_field("granitemoe.final_logit_softcapping").contents() == pytest.approx(15.0)
    assert r1.get_field("general.architecture").contents() == "granitemoe"


def test_no_cap_key_without_a_cap(tmp_path):
    src, dst = tmp_path / "a.gguf", tmp_path / "b.gguf"
    make_gguf(src); ga.add_head(src, dst, np.zeros(V, dtype=np.float32), None)
    assert read(dst)[0].get_field("granitemoe.final_logit_softcapping") is None and "output.bias" in read(dst)[1]


def test_a_bias_of_the_wrong_length_is_refused(tmp_path):
    src = tmp_path / "a.gguf"; make_gguf(src)
    with pytest.raises(SystemExit, match="tokens"):
        ga.add_head(src, tmp_path / "b.gguf", np.zeros(V + 1, dtype=np.float32), 15.0)


def test_a_gguf_that_already_has_a_bias_or_a_cap_is_refused(tmp_path):
    src = tmp_path / "a.gguf"; make_gguf(src, with_bias=True)
    with pytest.raises(SystemExit, match="already has an output.bias"):
        ga.add_head(src, tmp_path / "b.gguf", np.zeros(V, dtype=np.float32), 15.0)
    src2, dst2, dst3 = tmp_path / "c.gguf", tmp_path / "d.gguf", tmp_path / "e.gguf"
    make_gguf(src2); ga.add_head(src2, dst2, np.zeros(V, dtype=np.float32), 15.0)
    r, t = read(dst2)
    # a second cap on a file that has one is refused (the bias check fires first here, so the cap guard is checked on a file without bias)
    src4 = tmp_path / "f.gguf"; make_gguf(src4)
    import gguf as g
    w = g.GGUFWriter(str(tmp_path / "g.gguf"), arch="granitemoe"); w.add_float32("granitemoe.final_logit_softcapping", 30.0)
    for k, v in make_gguf(tmp_path / "h.gguf").items():
        w.add_tensor(k, v)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    with pytest.raises(SystemExit, match="already has granitemoe.final_logit_softcapping"):
        ga.add_head(tmp_path / "g.gguf", dst3, np.zeros(V, dtype=np.float32), 15.0)
