"""V6-PA-002: the evaluation readers take only the committed, pinned shard set and bind it to the run."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import shard_contract as sc  # noqa: E402
import test_val_bpb as base  # noqa: E402
from test_val_bpb import art, run, write_shards  # noqa: E402,F401

TOK = "a" * 64
DICT = "b" * 64
ENC = "c" * 64


def _head(token_count=10, sha=None):
    h = np.zeros(256, dtype="<i4")
    h[:3] = [sc.SHARD_MAGIC, sc.SHARD_VERSION, token_count]
    if sha:
        h[3:11] = np.frombuffer(bytes.fromhex(sha), dtype="<i4")
    return h


def _manifest(**kw):
    m = {"token_count": 10, "tokenizer_sha256": TOK, "eos_token_id": 5}
    m.update(kw)
    return m


def test_binding_accepts_a_stamped_shard():
    sc.check_binding("s", _manifest(), _head(sha=TOK), tokenizer_sha=TOK, eos_id=5, vocab=100)


def test_binding_refuses_a_missing_stamp_unless_flat():
    with pytest.raises(sc.ShardContractError, match="no tokenizer or dictionary stamp"):
        sc.check_binding("s", _manifest(), _head(), tokenizer_sha=TOK)
    sc.check_binding("s", _manifest(), _head(), tokenizer_sha=TOK, strict=False)


def test_binding_refuses_a_stamp_that_differs_from_the_manifest():
    with pytest.raises(sc.ShardContractError, match="header stamp"):
        sc.check_binding("s", _manifest(), _head(sha=DICT), tokenizer_sha=TOK)


def test_binding_refuses_wrong_eos_and_eos_outside_the_vocabulary():
    with pytest.raises(sc.ShardContractError, match="not the run's 7"):
        sc.check_binding("s", _manifest(), _head(sha=TOK), tokenizer_sha=TOK, eos_id=7)
    with pytest.raises(sc.ShardContractError, match="outside the vocabulary"):
        sc.check_binding("s", _manifest(), _head(sha=TOK), tokenizer_sha=TOK, vocab=5)


def test_binding_needs_the_runs_dictionary_and_encoder():
    m = _manifest(dictionary_sha256=DICT, encoder_sha256=ENC)
    with pytest.raises(sc.ShardContractError, match="give the run's dictionary sha256"):
        sc.check_binding("s", m, _head(sha=DICT), tokenizer_sha=TOK)
    sc.check_binding("s", m, _head(sha=DICT), tokenizer_sha=TOK, dictionary_sha=DICT, encoder_sha=ENC)
    with pytest.raises(sc.ShardContractError, match="dictionary"):
        sc.check_binding("s", m, _head(sha=DICT), tokenizer_sha=TOK, dictionary_sha="d" * 64)
    with pytest.raises(sc.ShardContractError, match="encoder"):
        sc.check_binding("s", m, _head(sha=DICT), tokenizer_sha=TOK, dictionary_sha=DICT, encoder_sha="e" * 64)


def _store(tmp_path, art):
    """A synced store: one done marker listing one validation shard; an unlisted retry manifest sits beside it."""
    store = tmp_path / "store"
    folder = store / "out" / "p1"
    write_shards(folder, art, texts_by_pack={"en-dclm": base.TEXTS["en-dclm"][:1]})
    outputs = []
    for f in sorted(folder.iterdir()):
        outputs.append({"key": f"out/p1/{f.name}", "bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()})
    (store / "done").mkdir()
    (store / "done" / "p1.json").write_text(json.dumps({"outputs": outputs}), encoding="utf-8")
    stray = json.loads(next(folder.glob("*.json")).read_text(encoding="utf-8"))
    stray["shard_id"] = "stray-validation-000009"
    (folder / "stray-validation-000009.json").write_text(json.dumps(stray), encoding="utf-8")
    return store


def test_a_committed_store_scores_only_what_the_done_markers_list(tmp_path, art):
    store = _store(tmp_path, art)
    cat = sc.discover(store)
    assert cat.mode == "committed"
    assert [p.name for p, _ in cat.items] == ["en-dclm-validation-000000.json"]
    assert cat.identity()["catalog_sha256"] == cat.digest and cat.identity()["manifests"] == 1


def test_a_flat_folder_is_refused_without_the_flag(tmp_path, art):
    write_shards(tmp_path / "flat", art)
    with pytest.raises(sc.ShardContractError, match="flat folder"):
        sc.discover(tmp_path / "flat")
    assert sc.discover(tmp_path / "flat", allow_flat=True).mode == "flat"


def test_a_pinned_list_scores_exactly_those_manifests(tmp_path, art):
    write_shards(tmp_path / "flat", art)
    first = sorted((tmp_path / "flat").glob("*.json"))[0]
    pin = tmp_path / "pin.json"
    pin.write_text(json.dumps([{"path": str(first), "sha256": hashlib.sha256(first.read_bytes()).hexdigest()}]), encoding="utf-8")
    cat = sc.discover(tmp_path / "flat", manifest_list=pin)
    assert cat.mode == "pinned" and [p for p, _ in cat.items] == [first]
    first.write_text(first.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(sc.ShardContractError, match="differs from the sha256"):
        sc.discover(tmp_path / "flat", manifest_list=pin)


def test_the_result_records_how_the_shards_were_chosen(tmp_path, art, monkeypatch):
    write_shards(tmp_path / "shards", art)
    doc = run(tmp_path, art, monkeypatch, "--shards", str(tmp_path / "shards"), "--allow-flat-shards")
    cat = doc["header"]["shard_catalog"]
    assert cat["selection"] == "flat" and len(cat["catalog_sha256"]) == 64 and cat["manifests"] >= 1


def test_scoring_a_flat_folder_without_the_flag_stops(tmp_path, art, monkeypatch):
    write_shards(tmp_path / "shards", art)
    with pytest.raises(SystemExit, match="shard set refused"):
        run(tmp_path, art, monkeypatch, "--shards", str(tmp_path / "shards"))


def test_the_independent_scorer_uses_the_same_contract(tmp_path, art):
    pytest.importorskip("torch")
    sys.path.insert(0, str(HERE.parents[1] / "harness_lab"))
    import verify_bpb_scorer as v
    store = _store(tmp_path, art)
    with pytest.raises(SystemExit, match="shard set refused"):
        v._load_shard_ids(tmp_path / "nowhere", art)
    write_shards(tmp_path / "flat", art)
    with pytest.raises(SystemExit, match="flat folder"):
        v._load_shard_ids(tmp_path / "flat", art)
    records, hashes, ident = v._load_shard_ids(tmp_path / "flat", art, allow_flat=True)
    assert records and ident["selection"] == "flat" and len(ident["catalog_sha256"]) == 64
    # a committed store whose shards carry no header stamp is refused by the same binding check
    with pytest.raises(sc.ShardContractError, match="no tokenizer or dictionary stamp"):
        v._load_shard_ids(store, art)
