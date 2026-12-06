"""The shard writer and verify_shards.py at the production vocabulary: 1,131,084 ids with TSAI's 12 forced rows (Lab 6).

The layout is TSAI's (lab G, 6 Dec 03:27; as Team 9's tests/test_val_bpb_vocab1m.py has it):
- p1536's 131,072 ids first, with the reserved block 130,725-131,071 and the EOS 130,822 where they are;
- then the dictionary's 1,000,000 ids;
- then the 12 forced rows at the end: <EMAIL>, <PHONE>, <ADDRESS>, <NAME>, <ID> and <SECRET>, then the same six with one
  leading space.

A forced row is the placeholder text of masked data. It is an ordinary id: a document that holds one is written, not left
out. KE2's dictionary and the encoder are not released yet, so the tokenizer here is our own, built with the Rust
`tokenizers` library in that layout:
- every ordinary word carries its leading space (" w5"), and the pieces are joined back with no separator (Fuse), so a
  document's text round-trips exactly;
- the forced rows are added tokens, matched leftmost and never merged with a neighbour, as TSAI's encoder rule says.

  python -m pytest teams/01-data-a/shards/tests/test_vocab_1131084.py -q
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

BASE_VOCAB, SPECIAL_START, EOS_ID = 131_072, 130_725, 130_822  # p1536
UNITS, FORCED_N = 1_000_000, 12
VOCAB = BASE_VOCAB + UNITS + FORCED_N  # 1,131,084
SIX = ["<EMAIL>", "<PHONE>", "<ADDRESS>", "<NAME>", "<ID>", "<SECRET>"]
FORCED = SIX + [" " + t for t in SIX]  # ids 1,131,072 .. 1,131,083, in this order
FORCED_ID = {t: VOCAB - FORCED_N + k for k, t in enumerate(FORCED)}
TOP_UNIT = VOCAB - FORCED_N - 1  # 1,131,071

DOCS = [  # every forced row in a document; dictionary ids above 65,535 and above the block, the last unit, the first unit
    ("m1", f" w5 w70000 w{BASE_VOCAB} <EMAIL> w{TOP_UNIT}", "en"),
    ("m2", f"<PHONE> w131500 w999999<ADDRESS> w12 <NAME>", "en"),
    ("m3", " w600000 <ID> w65536 <SECRET>", "en"),
    ("m4", "<EMAIL><PHONE> w7 <ADDRESS> w8<ID> w9<NAME><SECRET> <PHONE>", "en"),
    ("m5", " w42", "en"),
]


def build(path, forced_special=False):
    """The stand-in tokenizer.json in TSAI's layout (forced_special: the forced rows marked special, a release mistake)."""
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
    words = {(f" r{i}" if SPECIAL_START <= i < BASE_VOCAB else f" w{i}"): i for i in range(VOCAB - FORCED_N)}
    del words[f" r{EOS_ID}"]
    words[vs.EOS_NAME] = EOS_ID
    tok = Tokenizer(models.WordLevel(words, unk_token=" w0"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r" ?[^ ]+"), behavior="isolated")
    tok.decoder = decoders.Fuse()
    tok.add_special_tokens([AddedToken(vs.EOS_NAME, special=True)])
    added = tok.add_tokens([AddedToken(t, special=forced_special, normalized=False) for t in FORCED]) if not forced_special \
        else tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in FORCED])
    assert added == FORCED_N and tok.get_vocab_size(with_added_tokens=True) == VOCAB
    tok.save(str(path))
    placeholders(path).write_text(json.dumps({"forced_placeholders": FORCED}), encoding="utf-8")  # a dictionary's spec.json has this key
    return path


def placeholders(tok):
    """The file with the forced rows' strings (the dictionary's spec.json or MANIFEST.json) next to a stand-in tokenizer."""
    return Path(tok).with_name("spec.json")


@pytest.fixture(scope="module")
def dictionary(tmp_path_factory):
    return build(tmp_path_factory.mktemp("dict") / "tokenizer.json")


def spec_argv(tok, forced=FORCED_N, special_end=BASE_VOCAB):
    return ["--vocab-size", str(VOCAB), "--eos-id", str(EOS_ID), "--tokenizer-sha256", sha(tok), "--special-start", str(SPECIAL_START),
            *(["--special-end", str(special_end)] if special_end else []), *(["--forced-rows", str(forced), "--forced-start", str(VOCAB - FORCED_N), "--forced-placeholders", str(placeholders(tok))]
                                                      if forced else [])]


def the_spec(tok, forced=FORCED_N):
    return vs.make_spec(VOCAB, EOS_ID, sha(tok), SPECIAL_START, BASE_VOCAB, forced, VOCAB - FORCED_N if forced else None,
                        str(placeholders(tok)) if forced else None)


def rows_of(docs):
    return [{"doc_id": d, "text": t, "url": "", "lang_label": lang, "pack_id": "x-pack"} for d, t, lang in docs]


def write(tmp_path, monkeypatch, tok, docs=DOCS, **kw):
    part = "x-pack/part-00000.parquet"
    run = make_run(tmp_path / "pipeline", monkeypatch, {("train", part): rows_of(docs)})
    out = tmp_path / "out"
    manifests = sw.main(["--input", str(run / "final" / "train" / part), "--manifest", str(run / "pipeline_manifest.json"),
                         "--tokenizer", str(tok), *spec_argv(tok, **kw), "--language", "mixed", "--script", "mixed",
                         "--domain", "web", "--lane", "english", "--dataset-version", "corpus-v1", "--out", str(out)])
    return run, out, manifests


def table(tmp_path):
    path = tmp_path / "table.json"
    path.write_text(json.dumps({"packs": {"x-pack": {"language": "mixed", "script": "mixed", "domain": "web", "lane": "english"}}}),
                    encoding="utf-8")
    return path


def test_the_stand_in_has_the_production_layout(dictionary):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(dictionary))
    assert tok.get_vocab_size(with_added_tokens=True) == 1_131_084 and tok.id_to_token(EOS_ID) == vs.EOS_NAME
    assert [tok.decode([i]) for i in range(VOCAB - FORCED_N, VOCAB)] == FORCED
    assert vs.forced_row_problems(tok, the_spec(dictionary)) == []


def test_every_forced_row_is_written_and_the_shard_verifies(tmp_path, monkeypatch, dictionary):
    run, out, (m,) = write(tmp_path, monkeypatch, dictionary)
    assert m["doc_count"] == len(DOCS) and m["eos_token_id"] == EOS_ID
    tokens, idx = open_shard(out / m["payload_uri"]), np.load(out / m["index_uri"])
    docs = [tokens[idx[k]:idx[k + 1]].tolist() for k in range(len(DOCS))]
    assert docs[0] == [5, 70000, BASE_VOCAB, FORCED_ID[" <EMAIL>"], TOP_UNIT, EOS_ID]
    assert docs[1] == [FORCED_ID["<PHONE>"], 131500, 999999, FORCED_ID["<ADDRESS>"], 12, FORCED_ID[" <NAME>"], EOS_ID]
    assert set(tokens.tolist()) >= set(FORCED_ID.values()) and int(tokens.max()) == VOCAB - 1
    problems, _ = vs.verify(out, run / "pipeline_manifest.json", dictionary, table(tmp_path), None, spec=the_spec(dictionary))
    assert problems == []
    argv = ["--out", str(out), "--manifest", str(run / "pipeline_manifest.json"), "--tokenizer", str(dictionary),
            "--pack-table", str(table(tmp_path)), *spec_argv(dictionary)]
    assert vs.main(argv) == 0


def test_forced_rows_marked_special_are_refused_before_anything_is_written(tmp_path, monkeypatch):
    """The release mistake the check is for: with the rows special, every masked document would be left out."""
    tok = build(tmp_path / "special.json", forced_special=True)
    with pytest.raises(SystemExit, match="forced row 1131072 '<EMAIL>' is marked special"):
        write(tmp_path / "a", monkeypatch, tok)
    _, out, (m,) = write(tmp_path / "b", monkeypatch, tok, forced=0)  # without --forced-rows: only the unmasked m5 is written
    report = json.loads((out / m["quality_report_uri"]).read_text(encoding="utf-8"))
    assert m["doc_count"] == 1 and all(d in json.dumps(report) for d in ("m1", "m2", "m3", "m4"))
    assert any("marked special" in p for p in vs.forced_row_problems(__import__("tokenizers").Tokenizer.from_file(str(tok)),
                                                                     the_spec(tok)))


class FakeTok:
    """Only what forced_row_problems uses: added tokens, decode, encode."""
    def __init__(self, rows, special=(), encode=None):
        self.rows, self.special, self._encode = rows, set(special), encode or {}

    def get_added_tokens_decoder(self):
        return {i: type("T", (), {"special": i in self.special})() for i in self.rows}

    def decode(self, ids, skip_special_tokens=False):
        return self.rows[ids[0]]

    def encode(self, text, add_special_tokens=False):
        ids = self._encode.get(text, [i for i, t in self.rows.items() if t == text])
        return type("E", (), {"ids": ids})()


@pytest.mark.parametrize("fake, message", [
    (FakeTok({1131082: "<ID>", 1131083: ""}), "forced row 1131083 decodes to no text"),
    (FakeTok({1131082: "<ID>", 1131083: " <SECRET>"}, encode={" <SECRET>": [131071, 1131080]}), "does not encode back to itself"),
    (FakeTok({1131082: "<ID>", 1131083: " <SECRET>"}, special={1131082}), "forced row 1131082 '<ID>' is marked special"),
])
def test_forced_row_problems_names_each_broken_row(fake, message, tmp_path):
    (tmp_path / "spec.json").write_text(json.dumps({"forced_placeholders": ["<ID>", " <SECRET>"]}), encoding="utf-8")
    s = vs.make_spec(VOCAB, EOS_ID, "0" * 64, SPECIAL_START, BASE_VOCAB, 2, VOCAB - 2, str(tmp_path / "spec.json"))
    assert any(message in p for p in vs.forced_row_problems(fake, s))


@pytest.mark.parametrize("start, forced, special_end", [(VOCAB - 12, 12, None), (EOS_ID - 5, 12, BASE_VOCAB), (SPECIAL_START - 3, 12, BASE_VOCAB),
                                                       (BASE_VOCAB - 1, 12, BASE_VOCAB), (-1, 12, BASE_VOCAB), (True, 12, BASE_VOCAB),
                                                       (VOCAB - 11, 12, BASE_VOCAB), (VOCAB, 1, BASE_VOCAB), (VOCAB - 12, -1, BASE_VOCAB),
                                                       (VOCAB - 12, True, BASE_VOCAB)])
def test_forced_rows_may_not_overlap_the_eos_or_the_reserved_block_or_leave_the_vocabulary(start, forced, special_end):
    """Without a special_end the reserved block runs to the end of the vocabulary, so it holds the last ids."""
    with pytest.raises(ValueError, match="forced rows"):
        vs.make_spec(VOCAB, EOS_ID, "0" * 64, SPECIAL_START, special_end, forced, start, "never-read.json")


def test_spec_argv_carries_forced_rows(dictionary):
    s = the_spec(dictionary)
    assert vs.spec_argv(s)[-6:] == ["--forced-rows", "12", "--forced-start", str(VOCAB - 12), "--forced-placeholders", str(placeholders(dictionary))]
    argv = vs.spec_argv(s._replace(forced_rows=0, forced_start=None, forced_file=None))
    assert not {"--forced-rows", "--forced-start", "--forced-placeholders"} & set(argv)
    assert vs.make_spec(VOCAB, EOS_ID, "0" * 64, SPECIAL_START, BASE_VOCAB).forced_rows == 0


def test_ids_past_the_last_forced_row_are_refused(tmp_path):
    sw.write_payload(tmp_path / "ok.bin", np.array([0, VOCAB - 1], dtype=np.uint32), VOCAB)
    with pytest.raises(ValueError, match="token ids"):
        sw.write_payload(tmp_path / "x.bin", np.array([VOCAB], dtype=np.uint32), VOCAB)


def test_run_shards_records_forced_rows_and_refuses_another_count_on_resume(tmp_path, monkeypatch, dictionary):
    import run_shards as rs
    part = "x-pack/part-00000.parquet"
    run = make_run(tmp_path / "pipeline", monkeypatch, {("train", part): rows_of(DOCS)})
    argv = ["--input", str(run / "final"), "--manifest", str(run / "pipeline_manifest.json"), "--tokenizer", str(dictionary),
            *spec_argv(dictionary), "--pack-table", str(table(tmp_path)), "--dataset-version", "corpus-v1",
            "--out", str(tmp_path / "shards"), "--in-process"]
    assert rs.main(argv) == 0
    path = tmp_path / "shards" / "shards_summary.json"
    s = json.loads(path.read_text(encoding="utf-8"))
    assert s["verified"] is True and s["settings"]["forced_rows"] == 12 and s["settings"]["vocab_size"] == VOCAB
    assert s["settings"]["forced_start"] == VOCAB - 12 and s["settings"]["forced_placeholders_sha256"] == vs.forced_placeholders_sha256(the_spec(dictionary))
    assert s["parts"][f"train/{part}"]["docs"] == len(DOCS) and sum(s["parts"][f"train/{part}"]["left_out"].values()) == 0
    del s["settings"]["forced_rows"]  # a summary from before forced rows: written with none
    path.write_text(json.dumps(s), encoding="utf-8")
    with pytest.raises(SystemExit, match="was made with"):
        rs.main(argv)
