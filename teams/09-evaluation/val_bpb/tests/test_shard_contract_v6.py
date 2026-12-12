"""V6-PA-002: the evaluation readers take only the committed, pinned shard set and bind it to the run."""
import hashlib
import json
import shutil
import subprocess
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
EOS = base.EOS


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


def _profile(**kw):
    kw.setdefault("eos_id", 5)
    return sc.Profile(TOK, vocab=100, **kw)


def test_binding_accepts_a_stamped_shard():
    sc.check_binding("s", _manifest(), _head(sha=TOK), _profile())


def test_binding_refuses_a_missing_stamp_unless_fixture():
    with pytest.raises(sc.ShardContractError, match="no tokenizer or dictionary stamp"):
        sc.check_binding("s", _manifest(), _head(), _profile())
    sc.check_binding("s", _manifest(), _head(), _profile(fixture=True))


def test_binding_refuses_a_stamp_that_differs_from_the_manifest():
    with pytest.raises(sc.ShardContractError, match="header stamp"):
        sc.check_binding("s", _manifest(), _head(sha=DICT), _profile())


def test_binding_refuses_wrong_eos_and_eos_outside_the_vocabulary():
    with pytest.raises(sc.ShardContractError, match="not the run's 7"):
        sc.check_binding("s", _manifest(), _head(sha=TOK), _profile(eos_id=7))
    with pytest.raises(sc.ShardContractError, match="outside the vocabulary"):
        sc.check_binding("s", _manifest(eos_token_id=500), _head(sha=TOK), _profile(eos_id=500))


def test_a_profile_needs_an_eos_and_both_native_pins():
    with pytest.raises(sc.ShardContractError, match="no EOS id"):
        sc.Profile(TOK, vocab=100)
    with pytest.raises(sc.ShardContractError, match="together"):
        sc.Profile(TOK, eos_id=5, dictionary_sha=DICT)
    with pytest.raises(sc.ShardContractError, match="together"):
        sc.Profile(TOK, eos_id=5, encoder_sha=ENC)


def test_native_binding_needs_the_runs_dictionary_and_encoder_and_a_manifest_that_declares_them():
    m = _manifest(dictionary_sha256=DICT, encoder_sha256=ENC)
    sc.check_binding("s", m, _head(sha=DICT), _profile(dictionary_sha=DICT, encoder_sha=ENC))
    with pytest.raises(sc.ShardContractError, match="not native"):
        sc.check_binding("s", m, _head(sha=DICT), _profile())
    with pytest.raises(sc.ShardContractError, match="dictionary"):
        sc.check_binding("s", m, _head(sha=DICT), _profile(dictionary_sha="d" * 64, encoder_sha=ENC))
    with pytest.raises(sc.ShardContractError, match="encoder"):
        sc.check_binding("s", m, _head(sha=DICT), _profile(dictionary_sha=DICT, encoder_sha="e" * 64))
    with pytest.raises(sc.ShardContractError, match="dictionary"):     # native profile, manifest declares nothing: native mode is not inferred from the keys
        sc.check_binding("s", _manifest(), _head(sha=TOK), _profile(dictionary_sha=DICT, encoder_sha=ENC))


def test_structure_checks_refuse_hidden_tokens_and_a_bad_index():
    j = {"token_count": 10, "doc_count": 2, "format": "brahmic_u32_v2+doc_index", "token_dtype": "uint32"}
    docs = {"n_tokens": [4, 6]}
    ok = np.array([0, 4, 10], dtype=np.int64)
    sc.check_structure("s", j, 1024 + 40, ok, docs)
    for idx, what in ((np.array([3, 4, 10]), "not 0 to"), (np.array([0, 4, 8]), "not 0 to"), (np.array([0, 0, 10]), "strictly increasing"),
                      (np.array([0, 7, 10]), "metadata n_tokens"), (np.array([0.0, 4.0, 10.0]), "1-D integer array"), (np.array([[0, 4, 10]]), "1-D integer array"),
                      (np.array([0, 10]), "1-D integer array")):
        with pytest.raises(sc.ShardContractError, match=what):
            sc.check_structure("s", j, 1024 + 40, idx, docs)
    with pytest.raises(sc.ShardContractError, match="payload has"):
        sc.check_structure("s", j, 1024 + 36, ok, docs)
    with pytest.raises(sc.ShardContractError, match="unsupported shard format"):
        sc.check_structure("s", dict(j, format="other"), 1024 + 40, ok, docs)
    with pytest.raises(sc.ShardContractError, match="the valid vocabulary"):
        sc.check_structure("s", j, 1024 + 40, ok, docs, vocab=5, tokens=np.array([1, 9], dtype=np.uint32))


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


def test_the_independent_scorer_uses_the_same_contract(tmp_path, art, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(art, "eos_id", EOS, raising=False)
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
        v._load_shard_ids(store, art, legacy_profile=True)


# ---- V7: both live entry points, native shards, one bounded real-Parquet run -----------------------------------------
def _native(tmp_path, art, mutate=None, name="native"):
    """Native shards of one pack: manifest declares the dictionary and encoder, the header carries the dictionary stamp. mutate(root, manifest, head, idx)
    may change them; every hash is refreshed after. Returns the folder and a pinned manifest list for it."""
    root = tmp_path / name
    write_shards(root, art, texts_by_pack={"en-dclm": base.TEXTS["en-dclm"][:2]})
    mpath = next(root.glob("*.json"))
    m = json.loads(mpath.read_text(encoding="utf-8"))
    m.update(dictionary_sha256=DICT, encoder_sha256=ENC)
    binp = root / m["payload_uri"]
    raw = bytearray(binp.read_bytes())
    head = np.frombuffer(bytes(raw[:1024]), dtype="<i4").copy()
    head[3:11] = np.frombuffer(bytes.fromhex(DICT), dtype="<i4")
    idxp = root / m["index_uri"]
    idx = np.load(idxp)
    if mutate:
        idx, head = mutate(m, head, idx) or (idx, head)
    raw[:1024] = head.tobytes()
    binp.write_bytes(bytes(raw))
    np.save(idxp, idx)
    for key in ("payload", "index"):
        m[f"{key}_sha256"] = hashlib.sha256((root / m[f"{key}_uri"]).read_bytes()).hexdigest()
    mpath.write_text(json.dumps(m), encoding="utf-8")
    pin = tmp_path / f"{name}.pin.json"
    pin.write_text(json.dumps([{"path": str(mpath), "sha256": hashlib.sha256(mpath.read_bytes()).hexdigest()}]), encoding="utf-8")
    return root, pin


def _both(tmp_path, art, monkeypatch, root, pin, dictionary=DICT, encoder=ENC, eos=EOS, shard_tokenizer=None):
    """Run the folder through val_bpb (the CLI path) and the scorer; return the two outcomes (None when it loaded).
    shard_tokenizer: the shards' own tokenizer sha256 (--shard-tokenizer-sha256), when given."""
    pytest.importorskip("torch")
    monkeypatch.setattr(art, "eos_id", eos, raising=False)
    sys.path.insert(0, str(HERE.parents[1] / "harness_lab"))
    import verify_bpb_scorer as v
    flags = []
    if dictionary:
        flags += ["--dictionary-sha256", dictionary]
    if encoder:
        flags += ["--encoder-sha256", encoder]
    if shard_tokenizer:
        flags += ["--shard-tokenizer-sha256", shard_tokenizer]
    out = []
    try:
        run(tmp_path, art, monkeypatch, "--shards", str(root), "--manifest-list", str(pin), "--legacy-eval-profile", *flags)
        out.append(None)
    except (SystemExit, ValueError) as e:
        out.append(e)
    try:
        v._load_shard_ids(root, art, manifest_list=pin, dictionary_sha=dictionary, encoder_sha=encoder, legacy_profile=True,
                          shard_tokenizer_sha=shard_tokenizer)
        out.append(None)
    except (SystemExit, ValueError) as e:
        out.append(e)
    return out


def test_v7_a_complete_correct_native_profile_loads_in_both_consumers(tmp_path, art, monkeypatch):
    root, pin = _native(tmp_path, art)
    assert _both(tmp_path, art, monkeypatch, root, pin) == [None, None]


@pytest.mark.parametrize("what,kw,mutate", [
    ("wrong dictionary", {"dictionary": "d" * 64}, None),
    ("wrong encoder", {"encoder": "e" * 64}, None),
    ("missing encoder pin", {"encoder": None}, None),
    ("missing dictionary pin", {"dictionary": None, "encoder": None}, None),
    ("wrong in-range EOS", {"eos": EOS - 1}, None),
    ("changed header stamp", {}, lambda m, h, i: (i, np.where(np.arange(256).reshape(h.shape) == 5, h + 1, h).astype("<i4"))),
    ("hidden prefix", {}, lambda m, h, i: (np.concatenate([[3], i[1:]]).astype(np.int64), h)),
    ("hidden suffix", {}, lambda m, h, i: (np.concatenate([i[:-1], [i[-1] - 2]]).astype(np.int64), h)),
    ("nonmonotone index", {}, lambda m, h, i: (np.array([0, 0, i[-1]], dtype=np.int64), h)),
    ("float index", {}, lambda m, h, i: (i.astype(np.float64), h)),
])
def test_v7_both_consumers_refuse_before_scoring(tmp_path, art, monkeypatch, what, kw, mutate):
    root, pin = _native(tmp_path, art, mutate)
    outcomes = _both(tmp_path, art, monkeypatch, root, pin, **kw)
    assert all(o is not None for o in outcomes), f"{what}: val_bpb and the scorer must both refuse, got {outcomes}"


def test_v7_a_manifest_list_cannot_name_an_orphan_under_a_committed_root(tmp_path, art):
    store = _store(tmp_path, art)
    stray = store / "out" / "p1" / "stray-validation-000009.json"
    pin = tmp_path / "pin.json"
    pin.write_text(json.dumps([{"path": str(stray), "sha256": hashlib.sha256(stray.read_bytes()).hexdigest()}]), encoding="utf-8")
    with pytest.raises(sc.ShardContractError, match="not in the committed set"):
        sc.discover(store, manifest_list=pin)
    good = store / "out" / "p1" / "en-dclm-validation-000000.json"
    pin.write_text(json.dumps([{"path": str(good), "sha256": hashlib.sha256(good.read_bytes()).hexdigest()}]), encoding="utf-8")
    assert sc.discover(store, manifest_list=pin).mode == "committed-subset"


def test_v7_duplicate_pins_are_refused(tmp_path, art):
    write_shards(tmp_path / "flat", art)
    first = sorted((tmp_path / "flat").glob("*.json"))[0]
    row = {"path": str(first), "sha256": hashlib.sha256(first.read_bytes()).hexdigest()}
    pin = tmp_path / "pin.json"
    pin.write_text(json.dumps([row, row]), encoding="utf-8")
    with pytest.raises(sc.ShardContractError, match="twice"):
        sc.discover(tmp_path / "flat", manifest_list=pin)


# ---- V8-PA-002: the evaluation profile is bound to the checkpoint -----------------------------------------------------
def _ckpt(tmp_path, art, name="checkpoint.pt"):
    import torch
    t5 = sc_val.Team5(base.REPO)
    __import__("importlib").import_module("week2.kas_v2")
    torch.manual_seed(0)
    model = t5.LanguageModel(base.TINY, art.bytes, art.lengths)
    p = tmp_path / name
    torch.save({"model": model.state_dict()}, p)
    return p


def _profile_file(tmp_path, art, ckpt, native=True, name="eval_profile.json", **over):
    kw = dict(checkpoint=ckpt, run_id="run-a", tokenizer_sha=art.tokenizer_sha, valid_vocab=len(art.lengths), eos_id=EOS,
              dictionary_sha=DICT if native else None, encoder_sha=ENC if native else None)
    kw.update(over)
    path = tmp_path / name
    path.write_text(json.dumps(sc.make_eval_profile(**kw)), encoding="utf-8")
    return path


import val_bpb as sc_val  # noqa: E402


def _scorer():
    sys.path.insert(0, str(HERE.parents[1] / "harness_lab"))
    import verify_bpb_scorer as v
    return v


def test_v8_no_profile_and_no_label_refuses_a_committed_store_in_both_readers(tmp_path, art, monkeypatch):
    root, pin = _native(tmp_path, art)
    monkeypatch.setattr(art, "eos_id", EOS, raising=False)
    with pytest.raises(SystemExit, match="no eval profile"):
        run(tmp_path, art, monkeypatch, "--shards", str(root), "--manifest-list", str(pin), "--dictionary-sha256", DICT, "--encoder-sha256", ENC)
    with pytest.raises(SystemExit, match="no eval profile"):
        _scorer()._load_shard_ids(root, art, manifest_list=pin, dictionary_sha=DICT, encoder_sha=ENC)


def test_v8_the_correct_profile_loads_in_both_readers_and_is_recorded(tmp_path, art, monkeypatch):
    root, pin = _native(tmp_path, art)
    monkeypatch.setattr(art, "eos_id", EOS, raising=False)
    ckpt = _ckpt(tmp_path, art)
    ep = _profile_file(tmp_path, art, ckpt)
    out = run(tmp_path, art, monkeypatch, "--shards", str(root), "--manifest-list", str(pin), "--dictionary-sha256", DICT, "--encoder-sha256", ENC,
              "--eval-profile", str(ep), weights=("--checkpoint", str(ckpt)))
    assert json.dumps(out).count("eval-profile:run-a") >= 1
    _, _, ident = _scorer()._load_shard_ids(root, art, manifest_list=pin, dictionary_sha=DICT, encoder_sha=ENC, eval_profile=ep, checkpoint=ckpt)
    assert ident["profile_source"] == "eval-profile:run-a"


def test_v8_a_profile_of_another_run_is_refused_in_both_readers(tmp_path, art, monkeypatch):
    root, pin = _native(tmp_path, art)
    monkeypatch.setattr(art, "eos_id", EOS, raising=False)
    mine = _ckpt(tmp_path, art)
    other = tmp_path / "other.pt"
    other.write_bytes(mine.read_bytes() + b"x")   # same shape, different bytes: another run's checkpoint
    foreign = _profile_file(tmp_path, art, other, name="foreign.json", run_id="run-b")
    with pytest.raises(SystemExit, match="names checkpoint"):
        run(tmp_path, art, monkeypatch, "--shards", str(root), "--manifest-list", str(pin), "--dictionary-sha256", DICT, "--encoder-sha256", ENC,
            "--eval-profile", str(foreign), weights=("--checkpoint", str(mine)))
    with pytest.raises(SystemExit, match="names checkpoint"):
        _scorer()._load_shard_ids(root, art, manifest_list=pin, dictionary_sha=DICT, encoder_sha=ENC, eval_profile=foreign, checkpoint=mine)


def test_v8_a_native_profile_with_omitted_pins_refuses_before_scoring(tmp_path, art, monkeypatch):
    root, pin = _native(tmp_path, art)
    monkeypatch.setattr(art, "eos_id", EOS, raising=False)
    ckpt = _ckpt(tmp_path, art)
    ep = _profile_file(tmp_path, art, ckpt)
    with pytest.raises(SystemExit, match="native"):
        run(tmp_path, art, monkeypatch, "--shards", str(root), "--manifest-list", str(pin), "--eval-profile", str(ep), weights=("--checkpoint", str(ckpt)))
    with pytest.raises(SystemExit, match="native"):
        _scorer()._load_shard_ids(root, art, manifest_list=pin, eval_profile=ep, checkpoint=ckpt)


def test_v8_a_profile_with_the_wrong_vocabulary_or_eos_is_refused(tmp_path, art, monkeypatch):
    monkeypatch.setattr(art, "eos_id", EOS, raising=False)
    ckpt = _ckpt(tmp_path, art)
    for over, match in (({"valid_vocab": len(art.lengths) + 1}, "valid vocabulary"), ({"eos_id": EOS - 1}, "EOS"), ({"tokenizer_sha": "f" * 64}, "tokenizer")):
        ep = sc.load_eval_profile(_profile_file(tmp_path, art, ckpt, **over), ckpt)
        with pytest.raises(sc.ShardContractError, match=match):
            sc.profile_from_eval(ep, art, DICT, ENC)


def test_v8_a_profile_needs_its_checkpoint_and_a_fixture_or_legacy_label_still_loads(tmp_path, art, monkeypatch):
    monkeypatch.setattr(art, "eos_id", EOS, raising=False)
    ckpt = _ckpt(tmp_path, art)
    ep = _profile_file(tmp_path, art, ckpt)
    with pytest.raises(sc.ShardContractError, match="give the checkpoint"):
        sc.resolve_profile(art, DICT, ENC, eval_profile=ep, checkpoint=None)
    assert sc.resolve_profile(art, None, None, fixture=True)[1] == "fixture"
    assert sc.resolve_profile(art, None, None, legacy=True)[1] == "legacy-unbound"


# ---- Native shards as Team 1's writer lays them out: manifest tokenizer_sha256 is the dictionary's p1536 file ---------
# shard_writer.py in dictionary mode records the dictionary's own tokenizer_p1536.json as tokenizer_sha256, while the scorers
# load the dictionary's tokenizer.json (another file, another sha256). On the real indic3 files the readers refused every
# shard until the run could name the shards' own tokenizer sha256 (logs/vocab_indic3_real_cpu.log).
P1536_FILE = "f" * 64


def test_a_native_profile_binds_the_shards_own_tokenizer_when_given():
    m = _manifest(tokenizer_sha256=P1536_FILE, dictionary_sha256=DICT, encoder_sha256=ENC)
    with pytest.raises(sc.ShardContractError, match="--shard-tokenizer-sha256"):     # the refusal names the flag
        sc.check_binding("s", m, _head(sha=DICT), _profile(dictionary_sha=DICT, encoder_sha=ENC))
    sc.check_binding("s", m, _head(sha=DICT), _profile(dictionary_sha=DICT, encoder_sha=ENC, shard_tokenizer_sha=P1536_FILE))
    with pytest.raises(sc.ShardContractError, match="pinned for this run"):
        sc.check_binding("s", m, _head(sha=DICT), _profile(dictionary_sha=DICT, encoder_sha=ENC, shard_tokenizer_sha="9" * 64))


def test_the_shards_own_tokenizer_is_for_native_profiles_only_and_changes_no_other_identity():
    with pytest.raises(sc.ShardContractError, match="native dictionary shards"):
        _profile(shard_tokenizer_sha=P1536_FILE)
    plain = _profile(dictionary_sha=DICT, encoder_sha=ENC).identity()
    assert "shard_tokenizer_sha256" not in plain
    d = {k: v for k, v in plain.items() if k != "profile_sha256"}
    assert plain["profile_sha256"] == hashlib.sha256(json.dumps(d, sort_keys=True).encode("utf-8")).hexdigest()
    pinned = _profile(dictionary_sha=DICT, encoder_sha=ENC, shard_tokenizer_sha=P1536_FILE).identity()
    assert pinned["shard_tokenizer_sha256"] == P1536_FILE and pinned["profile_sha256"] != plain["profile_sha256"]


def _writer_layout(m, head, idx):
    m["tokenizer_sha256"] = P1536_FILE


def test_both_consumers_score_writer_layout_shards_only_with_the_shards_own_tokenizer(tmp_path, art, monkeypatch):
    root, pin = _native(tmp_path, art, _writer_layout)
    refused = _both(tmp_path, art, monkeypatch, root, pin)
    assert all(o is not None and "--shard-tokenizer-sha256" in str(o) for o in refused), refused
    assert _both(tmp_path, art, monkeypatch, root, pin, shard_tokenizer=P1536_FILE) == [None, None]
    wrong = _both(tmp_path, art, monkeypatch, root, pin, shard_tokenizer="9" * 64)
    assert all(o is not None for o in wrong), wrong


def test_val_bpb_records_the_shards_own_tokenizer_in_the_profile(tmp_path, art, monkeypatch):
    root, pin = _native(tmp_path, art, _writer_layout)
    monkeypatch.setattr(art, "eos_id", EOS, raising=False)
    doc = run(tmp_path, art, monkeypatch, "--shards", str(root), "--manifest-list", str(pin), "--dictionary-sha256", DICT,
              "--encoder-sha256", ENC, "--shard-tokenizer-sha256", P1536_FILE, "--legacy-eval-profile")
    profile = doc["header"]["shard_catalog"]["profile"]
    assert profile["native"] and profile["shard_tokenizer_sha256"] == P1536_FILE


def test_the_eval_profile_field_is_optional_64_hex_and_native_only(tmp_path, art, monkeypatch):
    """shard_tokenizer_sha256 in the eval profile: a profile pinned before the field existed still loads; a value must be 64 hex; a base profile refuses it."""
    monkeypatch.setattr(art, "eos_id", EOS, raising=False)
    ckpt = _ckpt(tmp_path, art)
    old = _profile_file(tmp_path, art, ckpt, name="old.json")
    doc = json.loads(old.read_text(encoding="utf-8"))
    del doc["shard_tokenizer_sha256"]
    old.write_text(json.dumps(doc), encoding="utf-8")
    assert sc.profile_from_eval(sc.load_eval_profile(old, ckpt), art, DICT, ENC).shard_tokenizer_sha is None
    for bad in ("xyz", "f" * 63, ""):
        doc["shard_tokenizer_sha256"] = bad
        old.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(sc.ShardContractError, match="64-character hex"):
            sc.load_eval_profile(old, ckpt)
        with pytest.raises(sc.ShardContractError, match="64-character hex"):
            sc.make_eval_profile(ckpt, "run-a", art.tokenizer_sha, len(art.lengths), EOS, DICT, ENC, shard_tokenizer_sha=bad)
    base = _profile_file(tmp_path, art, ckpt, native=False, name="base.json")
    doc = json.loads(base.read_text(encoding="utf-8"))
    doc["shard_tokenizer_sha256"] = P1536_FILE   # by hand: make_eval_profile refuses it on a base profile too
    base.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(sc.ShardContractError, match="base profile"):
        sc.profile_from_eval(sc.load_eval_profile(base, ckpt), art)
    with pytest.raises(sc.ShardContractError, match="native dictionary shards"):
        sc.make_eval_profile(ckpt, "run-a", art.tokenizer_sha, len(art.lengths), EOS, shard_tokenizer_sha=P1536_FILE)
    assert sc.resolve_profile(art, DICT, ENC, legacy=True, shard_tokenizer_sha=P1536_FILE)[0].shard_tokenizer_sha == P1536_FILE


def _cli_profile(tmp_path, art, ckpt, shard_tokenizer, name):
    """An eval profile made the way a run pins one: shard_contract.py make-profile, with --shard-tokenizer-sha when given."""
    out = tmp_path / name
    cmd = [sys.executable, str(HERE.parent / "shard_contract.py"), "make-profile", "--checkpoint", str(ckpt), "--run-id", "run-a",
           "--tokenizer-sha", art.tokenizer_sha, "--valid-vocab", str(len(art.lengths)), "--eos-id", str(EOS),
           "--dictionary-sha", DICT, "--encoder-sha", ENC, "--out", str(out)]
    if shard_tokenizer:
        cmd += ["--shard-tokenizer-sha", shard_tokenizer]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out


def _both_with_profile(tmp_path, art, monkeypatch, root, pin, ep, ckpt, shard_tokenizer=None):
    """Run the folder through val_bpb (the CLI path) and the scorer with an eval profile; return the two outcomes (the val_bpb
    document, or True for the scorer, when it loaded; the error when it was refused)."""
    flags = ["--dictionary-sha256", DICT, "--encoder-sha256", ENC, "--eval-profile", str(ep)]
    if shard_tokenizer:
        flags += ["--shard-tokenizer-sha256", shard_tokenizer]
    out = []
    try:
        out.append(run(tmp_path, art, monkeypatch, "--shards", str(root), "--manifest-list", str(pin), *flags, weights=("--checkpoint", str(ckpt))))
    except (SystemExit, ValueError) as e:
        out.append(e)
    try:
        out.append(_scorer()._load_shard_ids(root, art, manifest_list=pin, dictionary_sha=DICT, encoder_sha=ENC, eval_profile=ep, checkpoint=ckpt,
                                             shard_tokenizer_sha=shard_tokenizer)[2])
    except (SystemExit, ValueError) as e:
        out.append(e)
    return out


def test_writer_layout_shards_load_with_an_eval_profile_that_pins_the_p1536_sha(tmp_path, art, monkeypatch):
    """TSAI on #1788: real-shaped shards (the manifest records the dictionary's tokenizer_p1536.json) load in both readers with an eval profile
    that pins that sha256, with no --shard-tokenizer-sha256, or with the same value."""
    root, pin = _native(tmp_path, art, _writer_layout)
    monkeypatch.setattr(art, "eos_id", EOS, raising=False)
    ckpt = _ckpt(tmp_path, art)
    ep = _cli_profile(tmp_path, art, ckpt, P1536_FILE, "pinned.json")
    assert json.loads(ep.read_text(encoding="utf-8"))["shard_tokenizer_sha256"] == P1536_FILE
    for given in (None, P1536_FILE):
        doc, ident = _both_with_profile(tmp_path, art, monkeypatch, root, pin, ep, ckpt, shard_tokenizer=given)
        assert isinstance(doc, dict) and isinstance(ident, dict), (given, doc, ident)
        for cat in (doc["header"]["shard_catalog"], ident):
            assert cat["profile_source"] == "eval-profile:run-a"
            assert cat["profile"]["native"] and cat["profile"]["shard_tokenizer_sha256"] == P1536_FILE


def test_a_wrong_shard_tokenizer_sha_is_refused_with_an_eval_profile(tmp_path, art, monkeypatch):
    """TSAI on #1788: with an eval profile, a shard tokenizer sha256 that is not the shards' is refused in both readers, before scoring."""
    root, pin = _native(tmp_path, art, _writer_layout)
    monkeypatch.setattr(art, "eos_id", EOS, raising=False)
    ckpt = _ckpt(tmp_path, art)
    pinned = _cli_profile(tmp_path, art, ckpt, P1536_FILE, "pinned.json")
    wrong = _cli_profile(tmp_path, art, ckpt, "9" * 64, "wrong.json")
    unpinned = _cli_profile(tmp_path, art, ckpt, None, "unpinned.json")
    for ep, given, match in ((pinned, "9" * 64, "not the eval profile's"),     # the caller's sha differs from the profile's
                             (wrong, None, "pinned for this run"),            # the profile pins a sha the shards do not record
                             (unpinned, P1536_FILE, "pins no shards' tokenizer"),   # the profile pins none: the flag cannot add one
                             (unpinned, None, "--shard-tokenizer-sha256")):  # nothing pinned: the binding refuses and names the fix
        outcomes = _both_with_profile(tmp_path, art, monkeypatch, root, pin, ep, ckpt, shard_tokenizer=given)
        assert all(isinstance(o, (SystemExit, ValueError)) and match in str(o) for o in outcomes), (ep.name, given, outcomes)
