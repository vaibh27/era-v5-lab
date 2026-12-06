"""The shard writer and verify_shards.py with a dictionary of the production size (Capstone 6): about a million ordinary ids
above p1536's 131,072, with p1536's reserved block (130,725-131,071, EOS <|endoftext|> at 130,822) inside the vocabulary.

The dictionary is our own: a word-level tokenizer built here with the Rust `tokenizers` library (KE2's top-1M dictionary and
encoder are not public yet). It checks what the shard format and the checks must hold for any dictionary of that size:
ids above 65,535 and up to the last id are written as little-endian uint32 and read back the same, and a reserved block
inside the vocabulary needs --special-end, or every dictionary id above the block counts as reserved.

  python -m pytest teams/01-data-a/shards/tests/test_large_vocab.py -q
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("shard_writer", HERE.parent / "shard_writer.py")
sw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sw)
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import verify_shards as vs  # noqa: E402
from synthetic_run import make_run, sha  # noqa: E402
from dataio.loader import open_shard  # noqa: E402  (shard_writer put G6's folder on sys.path)

BASE_VOCAB = 131_072  # p1536's vocabulary: ordinary ids, then its reserved block
SPECIAL_START, EOS_ID = 130_725, 130_822  # p1536's first reserved id and its EOS
VOCAB = BASE_VOCAB + 1_000_000  # a top-1M dictionary above it
TOP = VOCAB - 1

DOCS = [  # every doc has ids above 65,535 (uint16 would wrap) and above the reserved block
    ("d1", f"w5 w70000 w{BASE_VOCAB} w600000 w{TOP}", "en"),
    ("d2", "w131500 w999999 w12 w65536", "en"),
    ("d3", f"w{TOP} w{TOP - 1} w{BASE_VOCAB + 1}", "en"),
]
RESERVED_DOC = ("d4", "w131500 r130900 w600000", "en")  # r130900: an ordinary-looking word on a reserved id


@pytest.fixture(scope="module")
def dictionary(tmp_path_factory):
    """Word-level: w<id> for every ordinary id, r<id> on the reserved block, <|endoftext|> (special) at the EOS id."""
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
    words = {(f"r{i}" if SPECIAL_START <= i < BASE_VOCAB else f"w{i}"): i for i in range(VOCAB)}
    del words[f"r{EOS_ID}"]
    words[vs.EOS_NAME] = EOS_ID
    tok = Tokenizer(models.WordLevel(words, unk_token="w0"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens([AddedToken(vs.EOS_NAME, special=True)])
    path = tmp_path_factory.mktemp("dict") / "tokenizer.json"
    tok.save(str(path))
    return path


def spec_argv(tok, special_end=BASE_VOCAB):
    return ["--vocab-size", str(VOCAB), "--eos-id", str(EOS_ID), "--tokenizer-sha256", sha(tok), "--special-start", str(SPECIAL_START),
            *(["--special-end", str(special_end)] if special_end is not None else [])]


def write(tmp_path, monkeypatch, tok, docs=DOCS, special_end=BASE_VOCAB):
    part = "x-pack/part-00000.parquet"
    rows = [{"doc_id": d, "text": t, "url": "", "lang_label": lang, "pack_id": "x-pack"} for d, t, lang in docs]
    run = make_run(tmp_path / "pipeline", monkeypatch, {("train", part): rows})
    out = tmp_path / "out"
    manifests = sw.main(["--input", str(run / "final" / "train" / part), "--manifest", str(run / "pipeline_manifest.json"),
                         "--tokenizer", str(tok), *spec_argv(tok, special_end), "--language", "mixed", "--script", "mixed",
                         "--domain", "web", "--lane", "english", "--dataset-version", "corpus-v1", "--out", str(out)])
    return run, out, manifests


def table(tmp_path):
    path = tmp_path / "table.json"
    path.write_text(json.dumps({"packs": {"x-pack": {"language": "mixed", "script": "mixed", "domain": "web", "lane": "english"}}}),
                    encoding="utf-8")
    return path


def test_a_top_1m_dictionary_is_written_and_verified(tmp_path, monkeypatch, dictionary):
    run, out, (m,) = write(tmp_path, monkeypatch, dictionary)
    assert m["doc_count"] == 3 and m["eos_token_id"] == EOS_ID and m["token_dtype"] == "uint32"
    tokens, idx = open_shard(out / m["payload_uri"]), np.load(out / m["index_uri"])
    want = [[5, 70000, BASE_VOCAB, 600000, TOP], [131500, 999999, 12, 65536], [TOP, TOP - 1, BASE_VOCAB + 1]]
    assert [tokens[idx[k]:idx[k + 1]].tolist() for k in range(3)] == [w + [EOS_ID] for w in want]
    assert int(tokens.max()) == TOP and m["payload_bytes"] == (out / m["payload_uri"]).stat().st_size
    assert vs.header_sha(np.fromfile(out / m["payload_uri"], dtype="<i4", count=256)) == sha(dictionary)
    problems, _ = vs.verify(out, run / "pipeline_manifest.json", dictionary, table(tmp_path), None,
                            spec=vs.make_spec(VOCAB, EOS_ID, sha(dictionary), SPECIAL_START, BASE_VOCAB))
    assert problems == []


def test_the_verifier_cli_takes_special_end(tmp_path, monkeypatch, dictionary):
    run, out, _ = write(tmp_path, monkeypatch, dictionary)
    argv = ["--out", str(out), "--manifest", str(run / "pipeline_manifest.json"), "--tokenizer", str(dictionary),
            "--pack-table", str(table(tmp_path)), *spec_argv(dictionary)]
    assert vs.main(argv) == 0


def test_without_special_end_every_dictionary_id_above_the_block_counts_as_reserved(tmp_path, monkeypatch, dictionary):
    """The block then runs to the end of the vocabulary: every doc with a dictionary id is left out as special, no shard."""
    with pytest.raises(sw.NoShard, match="3 row.s., 3 left out"):
        write(tmp_path, monkeypatch, dictionary, special_end=None)


def test_the_verifier_without_special_end_refuses_dictionary_ids(tmp_path, monkeypatch, dictionary):
    run, out, _ = write(tmp_path, monkeypatch, dictionary)
    problems, _ = vs.verify(out, run / "pipeline_manifest.json", dictionary, table(tmp_path), None,
                            spec=vs.make_spec(VOCAB, EOS_ID, sha(dictionary), SPECIAL_START))
    assert problems and any("special" in p for p in problems)


def test_a_reserved_id_inside_a_doc_is_still_left_out(tmp_path, monkeypatch, dictionary):
    _, out, (m,) = write(tmp_path, monkeypatch, dictionary, docs=DOCS + [RESERVED_DOC])
    assert m["doc_count"] == 3
    report = json.loads((out / m["quality_report_uri"]).read_text(encoding="utf-8"))
    assert "d4" in json.dumps(report)


@pytest.mark.parametrize("start, end", [(None, 131_072), (131_072, 131_072), (131_072, 130_000), (130_725, VOCAB + 1), (130_725, True)])
def test_a_bad_special_end_is_refused(start, end):
    with pytest.raises(ValueError, match="special end"):
        vs.make_spec(VOCAB, EOS_ID, "0" * 64, start, end)


def test_spec_argv_carries_special_end():
    s = vs.make_spec(VOCAB, EOS_ID, "0" * 64, SPECIAL_START, BASE_VOCAB)
    assert vs.spec_argv(s)[-2:] == ["--special-end", str(BASE_VOCAB)]
    assert "--special-end" not in vs.spec_argv(s._replace(special_end=None))
    assert vs.special_ids(type("T", (), {"get_added_tokens_decoder": lambda self: {}})(), s) == set(range(SPECIAL_START, BASE_VOCAB))


def test_write_payload_is_byte_for_byte_g6s_write_shard_below_131072(tmp_path):
    from dataio.prepare_fineweb import write_shard
    ids = np.array([0, 1, 65535, 65536, 130822, 131071], dtype=np.uint32)
    write_shard(tmp_path / "g6.bin", ids)
    sw.write_payload(tmp_path / "ours.bin", ids, BASE_VOCAB)
    assert (tmp_path / "g6.bin").read_bytes() == (tmp_path / "ours.bin").read_bytes()


@pytest.mark.parametrize("ids", [[], [VOCAB], [-1]])
def test_write_payload_refuses_ids_outside_the_vocabulary(tmp_path, ids):
    with pytest.raises(ValueError, match="token ids"):
        sw.write_payload(tmp_path / "x.bin", np.array(ids, dtype=np.int64), VOCAB)


def test_run_shards_passes_special_end_records_it_and_verifies(tmp_path, monkeypatch, dictionary):
    """run_shards.py gives the writer --special-end, records it in the settings, and its own check of the written folder
    passes. A summary from before special_end existed was made with the block running to the end of the vocabulary, so a
    rerun with another boundary into it is refused (Vijay's review of #1445, point 4)."""
    import run_shards as rs
    part = "x-pack/part-00000.parquet"
    rows = [{"doc_id": d, "text": t, "url": "", "lang_label": lang, "pack_id": "x-pack"} for d, t, lang in DOCS]
    run = make_run(tmp_path / "pipeline", monkeypatch, {("train", part): rows})
    argv = ["--input", str(run / "final"), "--manifest", str(run / "pipeline_manifest.json"), "--tokenizer", str(dictionary),
            *spec_argv(dictionary), "--pack-table", str(table(tmp_path)), "--dataset-version", "corpus-v1",
            "--out", str(tmp_path / "shards"), "--in-process"]
    assert rs.main(argv) == 0
    path = tmp_path / "shards" / "shards_summary.json"
    s = json.loads(path.read_text(encoding="utf-8"))
    assert s["verified"] is True and s["settings"]["special_end"] == BASE_VOCAB and s["settings"]["vocab_size"] == VOCAB
    assert s["parts"][f"train/{part}"]["docs"] == 3
    assert rs.main(argv) == 0  # a rerun with the same boundary is fine
    del s["settings"]["special_end"]
    path.write_text(json.dumps(s), encoding="utf-8")
    with pytest.raises(SystemExit, match="was made with"):
        rs.main(argv)


def test_a_special_end_at_the_vocab_size_is_the_same_as_none():
    s = vs.make_spec(VOCAB, EOS_ID, "0" * 64, SPECIAL_START, VOCAB)
    assert s.special_end is None and s == vs.make_spec(VOCAB, EOS_ID, "0" * 64, SPECIAL_START)
