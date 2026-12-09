"""PT-018: the identity checks inspect real artifacts, a padded-only id is refused, a missing pin is NOT_RUN, and verification writes nothing."""
import hashlib, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import run_checks as rc  # noqa: E402


def _run(cid, **kw):
    saved = dict(vars(rc.ARGS))
    try:
        for k, v in kw.items():
            setattr(rc.ARGS, k, v)
        return rc.CHECKS[cid]()
    finally:
        rc.ARGS.__dict__.clear(); rc.ARGS.__dict__.update(saved)


def _tiny_dictionary(d):
    """A small dictionary folder with a valid manifest (digest and per-file sha256); returns its dictionary_sha256."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "01-data-a" / "pipeline"))
    import tokenize_stage as ts  # noqa: PLC0415
    (d / "tables").mkdir(parents=True)
    files = {"tokenizer_p1536.json": b'{"added_tokens": []}', "tables/units_bytes.pkl": b"pickle-bytes" * 20, "tables/inv.u32": b"\x01\x00\x00\x00" * 16}
    for rel, b in files.items():
        (d / rel).write_bytes(b)
    m = {"dictionary_version": "t", "vocab_size": 1287967, "eos_token_id": 130822,
         "files": {rel: {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()} for rel, b in files.items()}}
    m["dictionary_sha256"] = ts.manifest_digest(m)
    (d / "MANIFEST.json").write_text(json.dumps(m))
    return m["dictionary_sha256"]


def _shards(tmp_path, ids):
    t = np.zeros(256, dtype="<i4").tobytes() + np.array(ids, dtype="<u4").tobytes()
    (tmp_path / "x-train-000000.bin").write_bytes(t)
    return str(tmp_path)


def test_a_padded_only_id_fails_valid_id_admission(tmp_path):
    assert _run("TOK-03", shards=_shards(tmp_path, [0, 5, 1287966]))[0] == "PASS"       # the last valid dictionary entry
    st, ev = _run("TOK-03", shards=_shards(tmp_path, [0, 5, 1287967]))                  # the first padded-only id
    assert st == "FAIL" and "1287967" in ev


def test_a_missing_pin_is_not_run_and_nothing_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "HERE", tmp_path)
    (tmp_path / "x").mkdir(); monkeypatch.setattr(rc, "HERE", tmp_path / "x")
    root = rc.HERE.parent / "chat-format"
    root.mkdir(parents=True, exist_ok=True)
    for n in ("render.py", "chat_template.jinja"):
        (root / n).write_text("a")
    st, ev = _run("TOK-01")
    assert st == "NOT_RUN" and not (rc.HERE / "protocol_pin.json").exists()
    st, _ = _run("TOK-01", init_pin=True)                                               # an explicit action writes the pin, and still does not pass
    assert st == "NOT_RUN" and (rc.HERE / "protocol_pin.json").exists()


def test_changed_dictionary_or_encoder_fails_and_matching_artifacts_pass(tmp_path, monkeypatch):
    work = tmp_path / "w"; (work / "ad").mkdir(parents=True); (work / "chat-format").mkdir()
    monkeypatch.setattr(rc, "HERE", work / "ad")
    h = hashlib.sha256()
    for n in ("render.py", "chat_template.jinja"):
        (work / "chat-format" / n).write_text(n); h.update(n.encode())
    enc = tmp_path / "enc"; enc.write_bytes(b"encoder-bytes")
    d = tmp_path / "dict"; dsha = _tiny_dictionary(d)
    pin = {"template_sha256": h.hexdigest(), "dictionary_sha256": dsha, "encoder_sha256": hashlib.sha256(b"encoder-bytes").hexdigest()}
    (rc.HERE / "protocol_pin.json").write_text(json.dumps(pin))
    assert _run("TOK-01", dict_dir=str(d), encoder=str(enc))[0] == "PASS"
    enc.write_bytes(b"another encoder")
    assert _run("TOK-01", dict_dir=str(d), encoder=str(enc)) == ("FAIL", "changed: ['encoder_sha256']")
    (d / "MANIFEST.json").write_text(json.dumps({"dictionary_sha256": "e" * 64}))
    assert "dictionary_sha256" in _run("TOK-01", dict_dir=str(d))[1]
    st, ev = _run("TOK-01")                                                              # no artifacts given: the pinned values only, and the text says so
    assert st == "NOT_RUN" and "not inspected" in ev
    pin["dictionary_sha256"] = ""; (rc.HERE / "protocol_pin.json").write_text(json.dumps(pin))
    (d / "MANIFEST.json").write_text(json.dumps({"dictionary_sha256": ""})); enc.write_bytes(b"encoder-bytes")
    assert _run("TOK-01", dict_dir=str(d), encoder=str(enc))[0] in ("NOT_RUN", "FAIL")  # an empty pinned hash never passes


def test_the_audit_samples_are_written_only_to_an_explicit_path(tmp_path):
    before = set(pathlib.Path(rc.HERE).iterdir())
    st, ev = _run("OPS-01")
    assert st == "PASS" and "nothing written" in ev and set(pathlib.Path(rc.HERE).iterdir()) == before
    out = tmp_path / "samples.md"
    assert _run("OPS-01", audit_out=str(out))[0] == "PASS" and out.read_text().startswith("# Rendered audit samples")


def test_a_table_changed_under_an_unchanged_manifest_fails_the_identity_check(tmp_path, monkeypatch):
    """PT-011: the manifest still claims the pinned digest, but a payload file differs (same size) or is gone: FAIL, not PASS."""
    work = tmp_path / "w"; (work / "ad").mkdir(parents=True); (work / "chat-format").mkdir()
    monkeypatch.setattr(rc, "HERE", work / "ad")
    h = hashlib.sha256()
    for n in ("render.py", "chat_template.jinja"):
        (work / "chat-format" / n).write_text(n); h.update(n.encode())
    enc = tmp_path / "enc"; enc.write_bytes(b"encoder-bytes")
    d = tmp_path / "dict"; dsha = _tiny_dictionary(d)
    (rc.HERE / "protocol_pin.json").write_text(json.dumps({"template_sha256": h.hexdigest(), "dictionary_sha256": dsha,
                                                           "encoder_sha256": hashlib.sha256(b"encoder-bytes").hexdigest()}))
    assert _run("TOK-01", dict_dir=str(d), encoder=str(enc))[0] == "PASS"
    (d / "tables" / "inv.u32").write_bytes(b"\x02\x00\x00\x00" * 16)
    st, ev = _run("TOK-01", dict_dir=str(d), encoder=str(enc))
    assert st == "FAIL" and "inv.u32" in ev
    (d / "tables" / "inv.u32").unlink()
    st, ev = _run("TOK-01", dict_dir=str(d), encoder=str(enc))
    assert st == "FAIL" and "inv.u32" in ev
