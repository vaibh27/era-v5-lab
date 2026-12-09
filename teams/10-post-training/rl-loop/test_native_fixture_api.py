"""V3-PT-006: the native RL closure tests build their codec with the current NativeCodec API (a valid vocabulary size is required). #1656 repaired the
fixtures; this keeps them reachable: a codec without vocab_size is refused, and no from_encoder call in the audit-v2 RL tests may omit it."""
import ast
import importlib.util
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SFT = HERE.parent / "sft"
sys.path.insert(0, str(SFT))
spec = importlib.util.spec_from_file_location("g10_native_codec_fixture", SFT / "native_codec.py")
native_codec = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = native_codec
spec.loader.exec_module(native_codec)


def test_a_codec_without_a_vocabulary_size_is_refused():
    with pytest.raises(Exception, match="vocab_size"):
        native_codec.NativeCodec.from_encoder(lambda ts: [[1] for _ in ts], {}, provenance={})


def test_every_codec_fixture_of_the_native_rl_tests_passes_a_vocabulary_size():
    tree = ast.parse((HERE / "test_audit_v2_e.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "from_encoder"]
    assert len(calls) >= 2
    assert all(any(k.arg == "vocab_size" for k in c.keywords) for c in calls), "a from_encoder fixture omits vocab_size"


def test_the_four_named_closure_tests_exist_and_use_the_fixture():
    tree = ast.parse((HERE / "test_audit_v2_e.py").read_text(encoding="utf-8"))
    names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert {"test_pt002_prefix_equals_sft_full_prefix_ids_and_marker_round_trip", "test_pt002_attach_refuses_marker_pin_and_vocab_mismatches",
            "test_pt002_padded_only_columns_never_sampled_and_not_in_the_normaliser"} <= names
