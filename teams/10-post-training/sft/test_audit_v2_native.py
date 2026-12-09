"""AUDIT-V2 native SFT closure: V2-PT-001 (one production ingress), PT-006 (heldout registry), PT-009 (chunk-bounded state, batched
encoding), PT-010 (record validation), PT-011 (dictionary payload verification). Stub encoder; the real-encoder CLI run is skipped
unless V5_DICT_DIR and V5_ENCODER are set."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent
sys.path.insert(0, str(TEAM / "chat-format"))
sys.path.insert(0, str(TEAM.parent / "01-data-a" / "pipeline"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


convert = _load("g10_convert_v2native", HERE / "convert.py")
convert.REVISIONS.update({convert.licence_row(s)["source"]: "1" * 40 for s in convert.ADAPTERS})
native = convert._native()                      # the module convert itself uses (one class for the monkeypatches below)
source_index = _load("g10_source_index_v2native", HERE / "source_index.py")
from splice_encode import LIVE_MARKERS  # noqa: E402

MK = {m: 1000 + i for i, m in enumerate(LIVE_MARKERS)}
VOCAB = 2048
PROV = {"dictionary_sha256": "d" * 64, "encoder_sha256": "e" * 64, "p1536_tokenizer_sha256": "t" * 64}
SET = "sft-code-commitpackft"


def ctx_encode(texts):
    out = []
    for t in texts:
        ids, i = [], 0
        while i < len(t):
            if t[i] == "\n" and i + 1 < len(t):
                ids.append(100 + ord(t[i + 1]) % 90)
                i += 2
            else:
                ids.append(5 + ord(t[i]) % 90)
                i += 1
        out.append(np.array(ids, dtype=np.uint32))
    return out


def stub_codec(encode_fn=ctx_encode):
    return native.NativeCodec.from_encoder(encode_fn, MK, provenance=dict(PROV), vocab_size=VOCAB)


def commit_rows(n):
    return [{"commit": f"c{i}", "instruction": f"Write add{i}(a, b).", "response": f"def add{i}(a, b):\n    return a + b + {i}\n"} for i in range(n)]


def run(rows, codec=None, **kw):
    codec = codec or stub_codec()
    kw.setdefault("max_len", 400)
    kw.setdefault("no_heldout_registry", True)
    return convert.convert(SET, rows, None, None, codec=codec, **kw)


TOOL_MSGS = [{"role": "user", "content": "weather in Pune?"},
             {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "id": "c1", "function": {"name": "get_weather", "arguments": {"city": "Pune"}}}]},
             {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
             {"role": "assistant", "content": "It is sunny."}]
CHAT_MSGS = [{"role": "user", "content": "first q"}, {"role": "assistant", "content": "EARLIER", "train": False},
             {"role": "user", "content": "second q"}, {"role": "assistant", "content": "TARGET"}]


def record_for(msgs, codec=None, rid="t/0"):
    codec = codec or stub_codec()
    effort, text, spans = convert.finish_row(msgs, [codec.count(s) for s in convert.prepare_row(msgs)])
    return native.build_record(rid, "t", codec, text, spans, msgs, effort)


def clone(rec):
    return json.loads(json.dumps(rec))


# ---------------------------------------------------------------- PT-009

class Msgs(list):
    """A weak-referenceable message list, so the test can count how many adapted rows are alive."""
    __hash__ = object.__hash__


def test_convert_keeps_one_chunk_of_message_state_and_encodes_each_chunk_in_one_call(monkeypatch):
    alive = weakref.WeakSet()
    adapter, *tail = convert.ADAPTERS[SET]

    def tracked(row):
        m = Msgs(adapter(row))
        alive.add(m)
        return m
    monkeypatch.setitem(convert.ADAPTERS, SET, (tracked, *tail))
    peak, calls = [0], [0]

    def encode(texts):
        calls[0] += 1
        peak[0] = max(peak[0], len(alive))
        return ctx_encode(texts)
    rows = commit_rows(3 * convert.CHUNK_ROWS)
    lines, manifest = run((r for r in rows), codec=stub_codec(encode))
    assert manifest["rows"] == len(rows)
    assert peak[0] <= convert.CHUNK_ROWS + 1, f"{peak[0]} adapted rows alive at once"
    assert calls[0] <= 2 * 3, f"{calls[0]} encoder calls for 3 chunks (one count call and one final call per chunk)"


@pytest.mark.parametrize("chunk", [1, 7, 33])
def test_chunk_size_changes_nothing_in_the_output_and_matches_row_by_row_encoding(monkeypatch, chunk):
    rows = commit_rows(70) + [{"commit": "skip", "instruction": "", "response": ""}]
    ref_lines, ref_manifest = run(rows)
    monkeypatch.setattr(convert, "CHUNK_ROWS", chunk)
    lines, manifest = run(rows)
    assert lines == ref_lines and manifest == ref_manifest
    codec = stub_codec()
    for line in lines:
        rec = json.loads(line)
        ids, mask, _ = codec.splicer.encode_with_layout(rec["text"], rec["train_spans"])      # the single-row path
        assert rec["input_ids"] == [int(x) for x in ids] and rec["loss_mask"] == [int(x) for x in mask]


# ---------------------------------------------------------------- PT-010

def test_good_chat_v4_and_tool_call_records_pass():
    for msgs in (CHAT_MSGS, TOOL_MSGS):
        rec = record_for(msgs)
        native.validate_record(rec, expect_codec=stub_codec().expectation())
        assert [t["role"] for t in rec["turns"]][-1] == "assistant"
    assert any(t["role"] == "tool" and not t["train"] for t in record_for(TOOL_MSGS)["turns"])


def _train_turn(rec):
    return [t for t in rec["turns"] if t["train"]][-1]


def _bad(rec, mutate, match):
    bad = clone(rec)
    mutate(bad)
    with pytest.raises(ValueError, match=match):
        native.validate_record(bad)


def test_every_tamper_of_the_audit_is_rejected():
    rec = record_for(TOOL_MSGS)
    t = _train_turn(rec)
    tool = next(x for x in rec["turns"] if x["role"] == "tool")
    _bad(rec, lambda r: r["input_ids"].__setitem__(3, -1), "vocabulary")                         # negative id
    _bad(rec, lambda r: r["input_ids"].__setitem__(3, VOCAB), "vocabulary")                      # padded-only id (>= valid vocabulary)
    _bad(rec, lambda r: r["input_ids"].__setitem__(3, True), "vocabulary|integer")
    _bad(rec, lambda r: r["input_ids"].__setitem__(3, 7.0), "vocabulary|integer")
    _bad(rec, lambda r: r["loss_mask"].__setitem__(t["start"], 1), "outside")                    # the assistant <|im_start|>
    _bad(rec, lambda r: r["loss_mask"].__setitem__(t["body"] - 1, 1), "outside")                 # the role header
    _bad(rec, lambda r: r["loss_mask"].__setitem__(t["body"], 0), "inside a trained")            # a hole in the target
    _bad(rec, lambda r: r["loss_mask"].__setitem__(tool["body"], 1), "outside")                  # observation text
    _bad(rec, lambda r: next(x for x in r["turns"] if x["role"] == "tool").update(train=True), "not an assistant|outside|inside a trained")
    _bad(rec, lambda r: next(x for x in r["turns"] if x["role"] == "user").update(train=True), "not an assistant")
    _bad(rec, lambda r: _train_turn(r).update(source_turn=99), "source turn")
    _bad(rec, lambda r: r["turns"][0].update(source_turn=0), "source turn|content_sha256")
    _bad(rec, lambda r: r["input_ids"].__setitem__(t["body"] + 1, 17), "content_sha256")         # a valid id, silently swapped
    _bad(rec, lambda r: r["input_ids"].__setitem__(t["end"] - 1, 17), "im_end")                   # the turn end is not the end marker
    _bad(rec, lambda r: r.update(schema="sft-record-v0"), "schema")
    _bad(rec, lambda r: r.pop("content_sha256"), "content_sha256")
    _bad(rec, lambda r: r["provenance"]["codec"].update(vocab_size=0), "vocab")
    _bad(rec, lambda r: r["provenance"]["codec"].pop("markers"), "markers")


def test_a_record_for_another_dictionary_or_encoder_is_rejected_by_the_consumer(tmp_path):
    codec = stub_codec()
    rec = record_for(CHAT_MSGS)
    path = tmp_path / "r.jsonl"
    native.write_records(path, [rec])
    assert native.read_records(path, expect_codec=codec.expectation()) == [rec]
    for key in ("dictionary_sha256", "encoder_sha256", "p1536_tokenizer_sha256", "vocab_size", "contract"):
        want = dict(codec.expectation(), **{key: "other" if key != "vocab_size" else 5})
        with pytest.raises(ValueError, match=key):
            native.read_records(path, expect_codec=want)
    with pytest.raises(ValueError, match="expect"):
        native.read_records(path, expect_codec={})                    # a consumer that pins nothing is a mistake, not a pass


def test_converter_rows_are_valid_native_records_and_travel_through_the_bench_loader(tmp_path):
    codec = stub_codec()
    lines, manifest = run(commit_rows(5), codec=codec)
    for line in lines:
        rec = json.loads(line)
        assert rec["schema"] == "sft-record-v1" and rec["provenance"]["codec"] == codec.provenance
        native.validate_record(rec, expect_codec=codec.expectation())
    path = tmp_path / "sft.jsonl"
    path.write_text("".join(lines), encoding="utf-8")
    assert len(native.read_records(path, expect_codec=codec.expectation())) == 5
    bad = json.loads(lines[0])
    bad["loss_mask"][0] = 1
    (tmp_path / "bad.jsonl").write_text(json.dumps(bad) + "\n")
    with pytest.raises(ValueError, match="outside"):
        native.read_records(tmp_path / "bad.jsonl")


def test_the_bench_trainer_loader_validates_native_records_and_the_pinned_codec(tmp_path):
    pytest.importorskip("torch")
    bench = _load("g10_bench_train_v2native", HERE / "bench" / "train.py")
    codec = stub_codec()
    lines, _ = run(commit_rows(3), codec=codec)
    path = tmp_path / "sft.jsonl"
    path.write_text("".join(lines), encoding="utf-8")
    rows, rejected = bench.load_train_rows(path, 4096, VOCAB, codec.expectation())
    assert len(rows) == 3 and rejected == {}
    with pytest.raises(SystemExit, match="dictionary_sha256"):
        bench.load_train_rows(path, 4096, VOCAB, dict(codec.expectation(), dictionary_sha256="other"))
    bad = json.loads(lines[0])
    bad["input_ids"][5] = VOCAB + 3                                  # an id only the padded head has
    (tmp_path / "bad.jsonl").write_text(json.dumps(bad) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="vocabulary"):
        bench.load_train_rows(tmp_path / "bad.jsonl", 4096, VOCAB + 10)


# ---------------------------------------------------------------- PT-011

def tiny_dictionary(d: Path):
    ts = pytest.importorskip("tokenize_stage")
    (d / "tables").mkdir(parents=True)
    files = {"tokenizer_p1536.json": json.dumps({"added_tokens": [{"id": 1000 + i, "content": m} for i, m in enumerate(LIVE_MARKERS)]}).encode(),
             "tables/units_bytes.pkl": b"pickle-bytes" * 20, "tables/inv.u32": b"\x01\x00\x00\x00" * 16}
    for rel, b in files.items():
        (d / rel).write_bytes(b)
    m = {"dictionary_version": "t", "vocab_size": 1287967, "eos_token_id": 130822,
         "files": {rel: {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()} for rel, b in files.items()}}
    m["dictionary_sha256"] = ts.manifest_digest(m)
    (d / "MANIFEST.json").write_text(json.dumps(m))
    return m


def test_changed_or_missing_table_bytes_with_an_unchanged_manifest_fail_before_any_encoder_is_touched(tmp_path):
    ts = pytest.importorskip("tokenize_stage")
    d = tmp_path / "dict"
    m = tiny_dictionary(d)
    assert native.verify_dictionary(d, expect_sha=m["dictionary_sha256"])["dictionary_sha256"] == m["dictionary_sha256"]
    with pytest.raises(ts.DictionaryError, match="expected"):
        native.verify_dictionary(d, expect_sha="0" * 64)
    (d / "tables" / "inv.u32").write_bytes(b"\x02\x00\x00\x00" * 16)                 # same size, other bytes
    with pytest.raises(ts.DictionaryError, match="differs"):
        native.verify_dictionary(d)
    with pytest.raises(ts.DictionaryError, match="differs"):
        native.NativeCodec.from_dirs(str(d), str(tmp_path / "no-such-encoder"))     # the dictionary is refused first
    (d / "tables" / "inv.u32").unlink()
    with pytest.raises(ts.DictionaryError, match="missing"):
        native.verify_dictionary(d)


def test_a_verified_dictionary_with_a_missing_encoder_is_refused_clearly(tmp_path):
    d = tmp_path / "dict"
    tiny_dictionary(d)
    with pytest.raises(FileNotFoundError, match="encoder"):
        native.NativeCodec.from_dirs(str(d), str(tmp_path / "no-such-encoder"))


def test_the_valid_vocabulary_bound_is_in_the_codec_provenance_not_the_padded_head():
    assert stub_codec().provenance["vocab_size"] == VOCAB
    with pytest.raises(ValueError, match="vocab_size"):
        native.NativeCodec.from_encoder(ctx_encode, MK, provenance=dict(PROV))          # a codec must declare its valid vocabulary


# ---------------------------------------------------------------- PT-006

PROBLEM = "Write add0(a, b)."


def keys_of(text):
    return ["pf:" + hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()[:20], "sha256:" + source_index.family_sha256(text)]


def test_the_converter_excludes_by_either_key_form_and_counts_it():
    pf, ocr2 = keys_of(PROBLEM)
    for key in (pf, ocr2):
        lines, manifest = run(commit_rows(4), heldout_families=[key], no_heldout_registry=False)
        assert manifest["rows_in"] == 4 and manifest["rows"] == 3
        assert manifest["skipped"] == {convert.HELDOUT_FAMILY_REASON: 1}
        assert manifest["heldout_registry"]["keys"] == 1 and manifest["heldout_registry"]["excluded"] == 1
        assert all(json.loads(x)["id"] != f"{SET}/0" for x in lines)


def test_the_ocr2_key_is_the_one_the_handoff_writes_for_the_same_problem():
    prep = (HERE / "prepare_ocr2.py").read_text(encoding="utf-8")
    assert '"sha256:" + ' in prep and "family_sha256" in prep       # the contract this converter matches against


def test_a_malformed_heldout_key_is_refused_before_any_row_is_read():
    def rows():
        raise AssertionError("rows were read")
        yield
    for bad in ("pf:123", "sha256:abc", "PF:" + "0" * 20, "family-1"):
        with pytest.raises(ValueError, match="problem family"):
            run(rows(), heldout_families=[bad], no_heldout_registry=False)


def test_the_codec_route_requires_a_registry_unless_the_opt_out_is_explicit():
    with pytest.raises(ValueError, match="heldout"):
        run(commit_rows(2), no_heldout_registry=False)
    with pytest.raises(ValueError, match="heldout"):
        run(commit_rows(2), heldout_families=[], no_heldout_registry=False)
    lines, manifest = run(commit_rows(2))                           # explicit opt-out
    assert manifest["heldout_registry"] == {"keys": 0, "sha256": None, "excluded": 0, "opt_out": True}


# ---------------------------------------------------------------- PT-001: the production command

def write_rows(path, n=3):
    path.write_text("".join(json.dumps(r) + "\n" for r in commit_rows(n)), encoding="utf-8")


def cli(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["convert.py", *argv])
    convert.main()


def base_args(tmp_path):
    write_rows(tmp_path / "in.jsonl")
    return ["--set", SET, "--input", str(tmp_path / "in.jsonl"), "--out", str(tmp_path / "out.jsonl"), "--max-len", "400"]


def test_the_cli_refuses_an_incomplete_native_route(monkeypatch, tmp_path, capsys):
    base = base_args(tmp_path)
    reg = tmp_path / "heldout.txt"
    reg.write_text(keys_of("another problem")[1] + "\n")
    cases = [
        (["--dictionary-dir", str(tmp_path), "--heldout-families", str(reg)], "--encoder"),
        (["--encoder", str(tmp_path / "enc"), "--heldout-families", str(reg)], "--dictionary-dir"),
        (["--dictionary-dir", str(tmp_path), "--encoder", str(tmp_path / "enc"), "--tokenizer", "t.json", "--heldout-families", str(reg)], "not both"),
        (["--dictionary-dir", str(tmp_path), "--encoder", str(tmp_path / "enc")], "heldout"),
    ]
    for extra, match in cases:
        with pytest.raises(SystemExit, match=match):
            cli(monkeypatch, base + extra)
    assert not (tmp_path / "out.jsonl").exists()


def test_the_cli_refuses_without_the_encoder_files_on_this_machine(monkeypatch, tmp_path):
    base = base_args(tmp_path)
    d = tmp_path / "dict"
    tiny_dictionary(d)
    reg = tmp_path / "heldout.txt"
    reg.write_text(keys_of("another problem")[1] + "\n")
    with pytest.raises(SystemExit, match="encoder"):
        cli(monkeypatch, base + ["--dictionary-dir", str(d), "--encoder", str(tmp_path / "no-such-encoder"), "--heldout-families", str(reg)])
    assert not (tmp_path / "out.jsonl").exists()


def test_the_cli_writes_valid_records_manifest_with_provenance_and_the_exclusion(monkeypatch, tmp_path):
    codec = stub_codec()
    seen = {}

    def fake_from_dirs(cls, dictionary_dir, encoder, threads=2, expect_sha=None):
        seen.update(dictionary_dir=dictionary_dir, encoder=encoder, expect_sha=expect_sha)
        return codec
    monkeypatch.setattr(native.NativeCodec, "from_dirs", classmethod(fake_from_dirs))
    base = base_args(tmp_path)
    reg = tmp_path / "heldout.txt"
    reg.write_text(keys_of(PROBLEM)[1] + "\n")
    (tmp_path / "enc").write_bytes(b"x")
    cli(monkeypatch, base + ["--dictionary-dir", str(tmp_path), "--encoder", str(tmp_path / "enc"), "--expect-dictionary-sha", "d" * 64,
                             "--heldout-families", str(reg)])
    assert seen["expect_sha"] == "d" * 64
    recs = native.read_records(tmp_path / "out.jsonl", expect_codec=codec.expectation())
    assert [r["id"] for r in recs] == [f"{SET}/1", f"{SET}/2"]
    m = json.loads((tmp_path / "out.jsonl.manifest.json").read_text())
    assert m["route"] == "native" and m["codec"] == codec.provenance
    assert m["heldout_registry"]["excluded"] == 1 and m["rows_in"] == 3 and m["rows"] == 2


def real_codec():
    d, enc = os.environ.get("V5_DICT_DIR"), os.environ.get("V5_ENCODER")
    if not d or not enc or not os.path.exists(enc) or not os.path.isdir(d):
        pytest.skip("real encoder/dictionary not available (set V5_DICT_DIR and V5_ENCODER)")
    return d, enc


def test_real_encoder_cli_run_persists_records_that_read_back_and_collate(tmp_path):
    import subprocess
    d, enc = real_codec()
    write_rows(tmp_path / "in.jsonl", 4)
    reg = tmp_path / "heldout.txt"
    reg.write_text(keys_of("not in the input")[1] + "\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.environ.get("PYTHONPATH", ""), str(TEAM.parent / "01-data-a" / "pipeline")]))
    code = ("import runpy,sys;from pathlib import Path;sys.path.insert(0,%r);"
            "import convert as c;c.REVISIONS.update({c.licence_row(s)['source']:'1'*40 for s in c.ADAPTERS});"
            "sys.argv=['convert.py']+%r;c.main()")
    args = ["--set", SET, "--input", str(tmp_path / "in.jsonl"), "--out", str(tmp_path / "out.jsonl"), "--max-len", "400",
            "--dictionary-dir", d, "--encoder", enc, "--heldout-families", str(reg)]
    subprocess.run([sys.executable, "-c", code % (str(HERE), args)], check=True, env=env)
    m = json.loads((tmp_path / "out.jsonl.manifest.json").read_text())
    recs = native.read_records(tmp_path / "out.jsonl", expect_codec={k: m["codec"][k] for k in ("dictionary_sha256", "encoder_sha256", "vocab_size")})
    assert len(recs) == 4 and m["codec"]["vocab_size"] == 1287967
    assert max(max(r["input_ids"]) for r in recs) < 1287967
    # the same persisted file through the bench trainer's loader, collator and one optimizer step on a model with the PADDED head width
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    bench = _load("g10_bench_train_realv2", HERE / "bench" / "train.py")
    rows, rejected = bench.load_train_rows(tmp_path / "out.jsonl", 4096, 1288064,
                                           {k: m["codec"][k] for k in ("dictionary_sha256", "encoder_sha256")})
    assert len(rows) == 4 and rejected == {}
    batch = bench.collate(rows, 0)
    assert int((batch.labels != bench.IGNORE).sum()) == sum(sum(r["loss_mask"][1:]) for r in rows)      # the shift happens once
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=1288064, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                                   num_key_value_heads=2, max_position_embeddings=1024, tie_word_embeddings=True)
    model = transformers.LlamaForCausalLM(cfg)
    before = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss, count = bench.accumulate(model, [batch], "cpu")
    assert np.isfinite(loss) and count > 0
    opt.step()
    assert not torch.equal(before, model.model.layers[0].self_attn.q_proj.weight)


def test_padded_only_head_columns_are_never_sampled_even_when_their_raw_logits_dominate():
    """PT-011 (sampler side): the head is padded past the valid vocabulary; the decoder cuts those columns. The checkpoint-level check
    (a real head and embedding of the pinned shape) needs the checkpoint and stays a residual."""
    torch = pytest.importorskip("torch")
    g5 = _load("g10_g5_decode_v2native", TEAM / "rl-loop" / "g5_decode.py")
    valid, padded = 10, 16
    logits = torch.zeros(2, padded)
    logits[:, valid:] = 100.0                                  # the padded columns dominate
    logits[:, 3] = 1.0
    lm = type("LM", (), {"head": staticmethod(lambda h: logits)})()
    gen = torch.Generator().manual_seed(0)
    for temperature in (0.0, 1.0):
        nxt = g5._next_token(lm, torch.zeros(2, 4), temperature, gen, valid_vocab=valid)
        assert bool((nxt < valid).all()), (temperature, nxt)
    assert bool((g5._next_token(lm, torch.zeros(2, 4), 0.0, gen, valid_vocab=None) >= valid).all())    # without the bound they would be chosen
