"""The KAS V2 fixture (fixtures/kas_v2) is self-consistent: the contract equations reproduce the reference numbers.

numpy only, so the module is marked no_kronecker and runs without kronecker_embeddings.
"""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "kas_v2"
pytestmark = pytest.mark.no_kronecker


@pytest.fixture(scope="module")
def checker():
    spec = importlib.util.spec_from_file_location("check_kas_v2_fixture", FIX / "check_kas_v2_fixture.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def fixture():
    meta = json.loads((FIX / "kas_v2_fixture.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((FIX / "kas_v2_fixture.npz").read_bytes()).hexdigest() == meta["npz_sha256"]
    return np.load(FIX / "kas_v2_fixture.npz", allow_pickle=False), meta


def test_fixture_shapes(fixture):
    z, meta = fixture
    V = len(meta["ids"])
    assert z["G"].shape == (256, 64) and z["Phi"].shape == (32, 32)
    assert z["K"].shape == (V, 2048) and z["M_pos"].shape == (V, 64, 32)
    assert z["W_proj"].shape == (2048, 32) and z["W_out"].shape == (32, 2048)
    assert z["beta"].shape == (33,) and z["unigram"].shape == (V,)
    assert z["tok_u"].shape == (V, 64) and z["tok_c"].shape == (64, 32)
    assert z["logits"].shape == z["logits_f32"].shape == z["logits_dropped"].shape == (8, V)


def test_fixture_covers_special_and_worst_pair_ids(fixture):
    _, meta = fixture
    for i in (36, 130725, 130726, 130727, 130822, 1214, 2420):
        assert i in meta["ids"]
    assert meta["tokenizer_sha256"].startswith("e6b93a93")


def test_contract_equations_reproduce_reference(checker, fixture):
    z, meta = fixture
    out = checker.run_checks(z, meta)
    assert out["pass"], out
    assert out["K_abs"] == 0.0 and out["M_pos_abs"] == 0.0
    assert out["logits_float64_abs"] < 1e-12


@pytest.fixture(scope="module")
def dropmask():
    info = json.loads((FIX / "kas_v2_dropmask.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((FIX / "kas_v2_dropmask.npz").read_bytes()).hexdigest() == info["npz_sha256"]
    return np.load(FIX / "kas_v2_dropmask.npz", allow_pickle=False), info


def test_pinned_keep_drops_no_row_and_dropmask_drops_some(fixture, dropmask):
    z, _ = fixture
    d, info = dropmask
    assert int((z["keep"] == 0).sum()) == 0  # why the second mask exists
    assert info["n_dropped"] == int((d["keep"] == 0).sum()) > 0
    assert 33 in info["dropped_ids"]  # the pinned b"!" row is among the dropped


def test_dropmask_reproduces_from_the_pinned_fixture(checker, fixture, dropmask):
    z, meta = fixture
    d, info = dropmask
    assert info["source_npz_sha256"] == meta["npz_sha256"]
    keep = (np.random.default_rng(info["seed"]).random(len(meta["ids"])) >= info["p"]).astype(np.uint8)
    assert np.array_equal(keep, d["keep"])
    out = checker.run_checks(z, meta, dropmask=d)
    assert out["pass"], out
    assert out["dropmask_rows_dropped"] == info["n_dropped"]
    assert out["logits_dropmask_abs"] < 1e-12
    # a dropped row loses exactly its correction term; kept rows are rescaled by 1/(1-p)
    ctx = z["h"] @ z["tok_c"].T
    drop = np.flatnonzero(d["keep"] == 0)
    assert np.abs(d["logits_dropped"][:, drop] - (z["logits"][:, drop] - ctx @ z["tok_u"][drop].T)).max() < 1e-12
