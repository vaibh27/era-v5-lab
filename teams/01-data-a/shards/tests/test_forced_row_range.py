"""The forced rows of the final dictionary (indic3, #1510) are an explicit range, not "the last N ids".

On indic3 the 12 forced rows are ids 1,131,072 to 1,131,083 and 156,883 Indic rows come after them (V = 1,287,967), so
"--forced-rows 12" alone (the last 12 ids) would test Indic rows. TSAI's ruling on #1519: the writer and the verifier take the
first id and the count, both required and without a default, and a test fails when the range points at Indic rows.
Here the strings of the rows come from the dictionary's own forced_placeholders list (--forced-placeholders: its spec.json or
MANIFEST.json), so a check can tell a placeholder from any other row.

Most tests use a fake tokenizer that has only what forced_row_problems reads. The end-to-end ones use a full-size stand-in
(Rust `tokenizers`, our own, in indic3's layout: every row a word with its leading space, joined back with no separator), because
the release is not public yet.

  python -m pytest teams/01-data-a/shards/tests/test_forced_row_range.py -q
"""
import argparse
import importlib.util
import json
import re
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
UNITS, FORCED_N, EXTRA = 1_000_000, 12, 156_883
FORCED_START = BASE_VOCAB + UNITS  # 1,131,072
INDIC_START = FORCED_START + FORCED_N  # 1,131,084
VOCAB = INDIC_START + EXTRA  # 1,287,967
SIX = ["<EMAIL>", "<PHONE>", "<ADDRESS>", "<NAME>", "<ID>", "<SECRET>"]
FORCED = SIX + [" " + t for t in SIX]
FORCED_ID = {t: FORCED_START + k for k, t in enumerate(FORCED)}


def spec_file(folder, words=FORCED, name="spec.json", **extra):
    """A file shaped like the dictionary's spec.json or MANIFEST.json: it has the key forced_placeholders (and others)."""
    path = Path(folder) / name
    path.write_text(json.dumps({"dictionary_version": "stand-in", **extra, "forced_placeholders": list(words)}), encoding="utf-8")
    return path


def indic3_spec(folder, start=FORCED_START, rows=FORCED_N, words=FORCED):
    return vs.make_spec(VOCAB, EOS_ID, "0" * 64, SPECIAL_START, BASE_VOCAB, rows, start, str(spec_file(folder, words)))


class FakeTok:
    """Only what forced_row_problems reads, in indic3's layout: ordinary rows, the 12 forced rows, then Indic rows."""
    def __init__(self):
        self.rows = {i: f" w{i}" for i in range(FORCED_START - 40, FORCED_START)}
        self.rows.update({FORCED_START + k: t for k, t in enumerate(FORCED)})
        self.rows.update({INDIC_START + k: f" इ{k}" for k in range(EXTRA)})

    def get_added_tokens_decoder(self):
        return {}

    def decode(self, ids, skip_special_tokens=False):
        return self.rows.get(ids[0], "")

    def encode(self, text, add_special_tokens=False):
        return type("E", (), {"ids": [i for i, t in self.rows.items() if t == text][:1]})()


# --- the check: the range must point at the dictionary's placeholders ---------------------------------------------------------
def test_the_right_range_has_no_problems(tmp_path):
    assert vs.forced_row_problems(FakeTok(), indic3_spec(tmp_path)) == []


@pytest.mark.parametrize("start, what", [(VOCAB - FORCED_N, "the last 12 ids, which is what --forced-rows 12 alone meant in #1505: Indic rows"),
                                         (FORCED_START + 1, "one row too far: every row would hold its neighbour's text"),
                                         (FORCED_START - FORCED_N, "the 12 rows before the forced rows (dictionary units)")])
def test_a_range_that_points_at_other_rows_names_every_row(tmp_path, start, what):
    problems = vs.forced_row_problems(FakeTok(), indic3_spec(tmp_path, start=start))
    assert len(problems) == FORCED_N, what
    assert all("the dictionary's forced_placeholders has" in p or "decodes to no text" in p for p in problems), problems
    assert any(f"forced row {start} " in p for p in problems)


def test_the_indic_range_names_the_first_placeholder_it_should_hold(tmp_path):
    first = vs.forced_row_problems(FakeTok(), indic3_spec(tmp_path, start=VOCAB - FORCED_N))[0]
    assert first == f"forced row {VOCAB - FORCED_N} decodes to ' इ{EXTRA - FORCED_N}', the dictionary's forced_placeholders has '<EMAIL>'"


def test_the_strings_come_from_the_dictionary_not_from_the_code(tmp_path):
    """Another list of the same length is another dictionary: its rows must hold those strings."""
    other = [f"<{c}>" for c in "ABCDEFGHIJKL"]
    problems = vs.forced_row_problems(FakeTok(), indic3_spec(tmp_path, words=other))
    assert len(problems) == FORCED_N and "forced_placeholders has '<A>'" in problems[0]


def test_a_manifest_shaped_file_works_like_a_spec_file(tmp_path):
    path = spec_file(tmp_path, name="MANIFEST.json", vocab_size=VOCAB, eos_token_id=EOS_ID, files={})
    s = vs.make_spec(VOCAB, EOS_ID, "0" * 64, SPECIAL_START, BASE_VOCAB, FORCED_N, FORCED_START, str(path))
    assert vs.forced_row_problems(FakeTok(), s) == []


# --- the spec: first id, count and strings are given together ---------------------------------------------------------------
@pytest.mark.parametrize("kw, message", [
    ({"forced_rows": 12}, "forced rows 12: they need the first id"),
    ({"forced_rows": 12, "forced_start": FORCED_START}, "forced rows 12: they need the first id"),
    ({"forced_rows": 12, "forced_file": "x.json"}, "forced rows 12: they need the first id"),
    ({"forced_start": FORCED_START}, "given without --forced-rows"),
    ({"forced_file": "x.json"}, "given without --forced-rows"),
    ({"forced_rows": 12, "forced_start": VOCAB - 11, "forced_file": "x.json"}, "is not inside the vocabulary"),
    ({"forced_rows": 12, "forced_start": -1, "forced_file": "x.json"}, "is not inside the vocabulary"),
    ({"forced_rows": 12, "forced_start": True, "forced_file": "x.json"}, "is not inside the vocabulary"),
    ({"forced_rows": 12, "forced_start": EOS_ID - 5, "forced_file": "x.json"}, f"overlap the EOS {EOS_ID}"),
    ({"forced_rows": 12, "forced_start": SPECIAL_START - 3, "forced_file": "x.json"}, "overlap the EOS 130822 or the reserved block"),
    ({"forced_rows": -1, "forced_start": FORCED_START, "forced_file": "x.json"}, "is not a whole number"),
])
def test_the_range_has_no_default_and_the_three_come_together(kw, message):
    with pytest.raises(ValueError, match=re.escape(message) if "(" in message else message):
        vs.make_spec(VOCAB, EOS_ID, "0" * 64, SPECIAL_START, BASE_VOCAB, **kw)


def test_the_list_must_have_as_many_strings_as_there_are_rows(tmp_path):
    with pytest.raises(ValueError, match="forced rows 6: .*spec.json lists 12 forced_placeholders"):
        indic3_spec(tmp_path, rows=6)


@pytest.mark.parametrize("text, message", [("not json", "forced rows: .*bad.json"), ("[1, 2]", "is not a list of distinct non-empty strings"),
                                           ('{"forced_placeholders": "<EMAIL>"}', "is not a list of distinct"),
                                           ('{"forced_placeholders": []}', "is not a list of distinct"),
                                           ('{"forced_placeholders": ["<A>", ""]}', "is not a list of distinct"),
                                           ('{"forced_placeholders": ["<A>", "<A>"]}', "is not a list of distinct"),
                                           ('{"forced_placeholders": ["<A>", 5]}', "is not a list of distinct"),
                                           ('{"other": 1}', "is not a list of distinct")])
def test_the_placeholder_file_must_hold_a_list_of_strings(tmp_path, text, message):
    (tmp_path / "bad.json").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        vs.make_spec(VOCAB, EOS_ID, "0" * 64, SPECIAL_START, BASE_VOCAB, 2, FORCED_START, str(tmp_path / "bad.json"))
    with pytest.raises(ValueError, match="forced rows: .*missing.json"):
        vs.make_spec(VOCAB, EOS_ID, "0" * 64, SPECIAL_START, BASE_VOCAB, 2, FORCED_START, str(tmp_path / "missing.json"))


def test_a_run_without_forced_rows_gives_none_of_the_three(tmp_path):
    s = vs.make_spec(BASE_VOCAB, EOS_ID, "0" * 64, SPECIAL_START)
    assert (s.forced_rows, s.forced_start, s.forced_file) == (0, None, None) and vs.forced_placeholders_sha256(s) is None
    assert not {"--forced-rows", "--forced-start", "--forced-placeholders"} & set(vs.spec_argv(s))
    assert vs.forced_row_problems(FakeTok(), s) == []


def test_spec_argv_and_the_command_line_give_the_same_spec(tmp_path):
    s = indic3_spec(tmp_path)
    ap = argparse.ArgumentParser()
    vs.add_spec_arguments(ap)
    assert vs.spec_from_args(ap.parse_args(vs.spec_argv(s))) == s
    assert vs.spec_argv(s)[-6:] == ["--forced-rows", "12", "--forced-start", str(FORCED_START), "--forced-placeholders", s.forced_file]


def test_a_run_records_the_strings_not_the_path_of_the_file(tmp_path):
    for d in "abc":
        (tmp_path / d).mkdir()
    one, same, other = (indic3_spec(tmp_path / "a"), indic3_spec(tmp_path / "b"),
                        indic3_spec(tmp_path / "c", words=FORCED[1:2] + FORCED[:1] + FORCED[2:]))
    assert vs.forced_placeholders_sha256(one) == vs.forced_placeholders_sha256(same) != vs.forced_placeholders_sha256(other)


@pytest.mark.parametrize("rows", [False, 0.0, 1.0, "", "12", [], [12], None, -1])
@pytest.mark.parametrize("start, file", [(None, None), (FORCED_START, "x.json")])
def test_forced_rows_must_be_a_whole_number_and_a_falsy_value_does_not_switch_the_checks_off(rows, start, file):
    """`forced_rows or 0` once turned False, 0.0, "" and [] into "no forced rows" before any check ran."""
    with pytest.raises(ValueError, match="forced rows .* is not a whole number, 0 or more"):
        vs.make_spec(VOCAB, EOS_ID, "0" * 64, SPECIAL_START, BASE_VOCAB, rows, start, file)


def test_zero_and_the_default_are_no_forced_rows():
    for s in (vs.make_spec(VOCAB, EOS_ID, "0" * 64, SPECIAL_START, BASE_VOCAB), vs.make_spec(VOCAB, EOS_ID, "0" * 64, SPECIAL_START, BASE_VOCAB, 0)):
        assert (s.forced_rows, s.forced_start, s.forced_file, s.forced_words) == (0, None, None, ())


@pytest.mark.parametrize("file", ["", "   ", 5, 1.5, [], b"spec.json"])
@pytest.mark.parametrize("rows, start", [(0, None), (FORCED_N, FORCED_START)])
def test_an_empty_or_odd_placeholders_path_is_refused_not_ignored(rows, start, file):
    with pytest.raises(ValueError, match="the placeholders file .* is not a path"):
        vs.make_spec(VOCAB, EOS_ID, "0" * 64, SPECIAL_START, BASE_VOCAB, rows, start, file)


def test_the_command_line_refuses_an_empty_placeholders_path():
    ap = argparse.ArgumentParser()
    vs.add_spec_arguments(ap)
    a = ap.parse_args(["--vocab-size", str(VOCAB), "--eos-id", str(EOS_ID), "--tokenizer-sha256", "0" * 64, "--forced-rows", "12",
                       "--forced-start", str(FORCED_START), "--forced-placeholders", ""])
    with pytest.raises(SystemExit, match="is not a path"):
        vs.spec_from_args(a)


def test_the_spec_keeps_the_strings_it_read_whatever_the_file_does_afterwards(tmp_path):
    """The strings are read once, in make_spec: the check and the recorded sha256 are the ones of that list."""
    s = indic3_spec(tmp_path)
    before = (vs.forced_placeholders_sha256(s), vs.forced_row_problems(FakeTok(), s))
    assert s.forced_words == tuple(FORCED) and before[1] == []
    path = Path(s.forced_file)
    path.write_text(json.dumps({"forced_placeholders": FORCED[:5]}), encoding="utf-8")  # shortened
    assert (vs.forced_placeholders_sha256(s), vs.forced_row_problems(FakeTok(), s)) == before
    path.write_text(json.dumps({"forced_placeholders": [f"<{c}>" for c in "ABCDEFGHIJKL"]}), encoding="utf-8")  # another list of the same length
    assert (vs.forced_placeholders_sha256(s), vs.forced_row_problems(FakeTok(), s)) == before
    path.unlink()  # gone
    assert (vs.forced_placeholders_sha256(s), vs.forced_row_problems(FakeTok(), s)) == before


def test_a_spec_with_other_strings_than_rows_says_so_and_does_not_skip_rows(tmp_path):
    s = indic3_spec(tmp_path)
    short = vs.forced_row_problems(FakeTok(), s._replace(forced_words=s.forced_words[:5]))
    assert short == ["forced rows: the spec has 12 forced rows and 5 placeholder strings"]
    longer = vs.forced_row_problems(FakeTok(), s._replace(forced_words=s.forced_words + ("<X>",)))
    assert longer == ["forced rows: the spec has 12 forced rows and 13 placeholder strings"]


# --- the standalone verifier compares the summary's settings with its spec ----------------------------------------------------
def recorded(spec_, **change):
    """The settings run_shards.py records for a spec (the keys settings_problems compares), with some changed."""
    return {"settings": {"vocab_size": spec_.vocab_size, "eos_id": spec_.eos_id, "special_start": spec_.special_start,
                         "special_end": spec_.special_end, "forced_rows": spec_.forced_rows, "forced_start": spec_.forced_start,
                         "forced_placeholders_sha256": vs.forced_placeholders_sha256(spec_), "tokenizer_sha256": spec_.tokenizer_sha256,
                         **change}}


def test_settings_that_are_the_specs_give_no_problems(tmp_path):
    s = indic3_spec(tmp_path)
    assert vs.settings_problems(recorded(s), s) == []


@pytest.mark.parametrize("key, value", [("vocab_size", VOCAB - 1), ("eos_id", EOS_ID + 1), ("special_start", SPECIAL_START + 1), ("special_end", None),
                                        ("forced_rows", 6), ("forced_start", FORCED_START + 1), ("forced_placeholders_sha256", "0" * 64),
                                        ("tokenizer_sha256", "1" * 64)])
def test_each_recorded_setting_that_differs_is_named(tmp_path, key, value):
    s = indic3_spec(tmp_path)
    assert vs.settings_problems(recorded(s, **{key: value}), s) == [
        f"the summary's {key} is {value!r}, the spec given says {getattr(s, key) if hasattr(s, key) else vs.forced_placeholders_sha256(s)!r}"]


def test_the_summary_may_not_record_a_setting_it_was_written_before(tmp_path):
    """A summary from before forced rows, special_end or the vocabulary size existed is not refused for what it never recorded."""
    s = indic3_spec(tmp_path)
    old = recorded(s)
    for key in ("forced_rows", "forced_start", "forced_placeholders_sha256", "special_end", "vocab_size", "eos_id", "special_start", "tokenizer_sha256"):
        del old["settings"][key]
    assert vs.settings_problems(old, s) == []
    assert vs.settings_problems({"settings": {"forced_rows": FORCED_N}}, s) == []  # a summary of #1505: the count only, as the last ids


@pytest.mark.parametrize("summary", [None, {}, {"settings": None}, {"settings": []}, {"settings": "x"}, [], "x"])
def test_no_summary_or_no_settings_is_nothing_to_compare(tmp_path, summary):
    assert vs.settings_problems(summary, indic3_spec(tmp_path)) == []


def test_a_run_without_forced_rows_records_none_and_the_spec_has_none():
    s = vs.make_spec(BASE_VOCAB, EOS_ID, "0" * 64, SPECIAL_START)
    assert vs.settings_problems(recorded(s), s) == []
    other = vs.make_spec(BASE_VOCAB, EOS_ID, "0" * 64, SPECIAL_START)._replace(forced_rows=3, forced_start=9)
    assert [p.split(" is ")[0] for p in vs.settings_problems(recorded(s), other)] == [
        "the summary's forced_rows", "the summary's forced_start", "the summary's forced_placeholders_sha256"]


# --- end to end, at the full size of the final dictionary (V = 1,287,967) ------------------------------------------------------
def build_indic3(path):
    """The stand-in tokenizer.json in indic3's layout: ids 0 to 1,131,071 ordinary (the reserved block 130,725 to 131,071 and the
    EOS 130,822 where they are), the 12 forced rows, then 156,883 Indic rows. Each row is a word with its leading space (the forced
    rows too, in both forms), so a document's text round-trips exactly."""
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
    words = {(f" r{i}" if SPECIAL_START <= i < BASE_VOCAB else f" w{i}"): i for i in range(FORCED_START)}
    del words[f" r{EOS_ID}"]
    words[vs.EOS_NAME] = EOS_ID
    words.update({t: FORCED_ID[t] for t in FORCED})
    words.update({f" इ{k}": INDIC_START + k for k in range(EXTRA)})
    tok = Tokenizer(models.WordLevel(words, unk_token=" w0"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r" ?[^ ]+"), behavior="isolated")
    tok.decoder = decoders.Fuse()
    tok.add_special_tokens([AddedToken(vs.EOS_NAME, special=True)])
    assert tok.get_vocab_size(with_added_tokens=True) == VOCAB and tok.token_to_id(" <EMAIL>") == FORCED_ID[" <EMAIL>"]
    tok.save(str(path))
    spec_file(Path(path).parent)
    return path


@pytest.fixture(scope="module")
def indic3(tmp_path_factory):
    return build_indic3(tmp_path_factory.mktemp("indic3") / "tokenizer.json")


DOCS = [  # forced rows in both forms, the first and the last Indic row, the first unit and the last unit
    ("m1", " w5 <EMAIL> w1131071", "en"),
    ("m2", "<PHONE> w131072 <ADDRESS> w12 <NAME>", "en"),
    ("m3", " इ0 w600000 <ID> इ156882 <SECRET>", "hi"),
    ("m4", " w42", "en"),
]
IDS = [[5, FORCED_ID[" <EMAIL>"], 1_131_071], [FORCED_ID["<PHONE>"], BASE_VOCAB, FORCED_ID[" <ADDRESS>"], 12, FORCED_ID[" <NAME>"]],
       [INDIC_START, 600_000, FORCED_ID[" <ID>"], VOCAB - 1, FORCED_ID[" <SECRET>"]], [42]]


def forced_args(tok, start=FORCED_START, rows=FORCED_N, file=True):
    return ["--forced-rows", str(rows), "--forced-start", str(start), "--forced-placeholders", str(Path(tok).with_name("spec.json"))] if file else []


def spec_argv(tok, forced=None):
    return ["--vocab-size", str(VOCAB), "--eos-id", str(EOS_ID), "--tokenizer-sha256", sha(tok), "--special-start", str(SPECIAL_START),
            "--special-end", str(BASE_VOCAB), *(forced_args(tok) if forced is None else forced)]


def the_spec(tok, start=FORCED_START):
    return vs.make_spec(VOCAB, EOS_ID, sha(tok), SPECIAL_START, BASE_VOCAB, FORCED_N, start, str(Path(tok).with_name("spec.json")))


def rows_of(docs):
    return [{"doc_id": d, "text": t, "url": "", "lang_label": lang, "pack_id": "x-pack"} for d, t, lang in docs]


def table(tmp_path):
    path = tmp_path / "table.json"
    path.write_text(json.dumps({"packs": {"x-pack": {"language": "mixed", "script": "mixed", "domain": "web", "lane": "english"}}}), encoding="utf-8")
    return path


def write(tmp_path, monkeypatch, tok, forced=None):
    part = "x-pack/part-00000.parquet"
    run = make_run(tmp_path / "pipeline", monkeypatch, {("train", part): rows_of(DOCS)})
    out = tmp_path / "out"
    manifests = sw.main(["--input", str(run / "final" / "train" / part), "--manifest", str(run / "pipeline_manifest.json"),
                         "--tokenizer", str(tok), *spec_argv(tok, forced), "--language", "mixed", "--script", "mixed",
                         "--domain", "web", "--lane", "english", "--dataset-version", "corpus-v1", "--out", str(out)])
    return run, out, manifests


def test_the_stand_in_has_indic3s_layout(indic3):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(indic3))
    assert tok.get_vocab_size(with_added_tokens=True) == 1_287_967 and tok.id_to_token(EOS_ID) == vs.EOS_NAME
    assert [tok.decode([i]) for i in range(FORCED_START, INDIC_START)] == FORCED and tok.decode([VOCAB - 1]) == f" इ{EXTRA - 1}"
    assert vs.forced_row_problems(tok, the_spec(indic3)) == []
    assert len(vs.forced_row_problems(tok, the_spec(indic3, start=VOCAB - FORCED_N))) == FORCED_N  # the ruling's test, on the full-size layout


def test_forced_rows_in_the_middle_of_the_vocabulary_are_written_and_the_shard_verifies(tmp_path, monkeypatch, indic3):
    run, out, (m,) = write(tmp_path, monkeypatch, indic3)
    assert m["doc_count"] == len(DOCS) and m["eos_token_id"] == EOS_ID
    tokens, idx = open_shard(out / m["payload_uri"]), np.load(out / m["index_uri"])
    assert [tokens[idx[k]:idx[k + 1]].tolist() for k in range(len(DOCS))] == [ids + [EOS_ID] for ids in IDS]
    assert int(tokens.max()) == VOCAB - 1
    problems, _ = vs.verify(out, run / "pipeline_manifest.json", indic3, table(tmp_path), None, spec=the_spec(indic3))
    assert problems == []
    argv = ["--out", str(out), "--manifest", str(run / "pipeline_manifest.json"), "--tokenizer", str(indic3),
            "--pack-table", str(table(tmp_path)), *spec_argv(indic3)]
    assert vs.main(argv) == 0


def test_the_verifier_names_the_rows_when_it_is_given_the_indic_range(tmp_path, monkeypatch, indic3):
    """The shards are fine; a check run with --forced-rows 12 at the last 12 ids (the old meaning) would not be a valid gate."""
    run, out, _ = write(tmp_path, monkeypatch, indic3)
    problems, _ = vs.verify(out, run / "pipeline_manifest.json", indic3, table(tmp_path), None, spec=the_spec(indic3, start=VOCAB - FORCED_N))
    assert len(problems) == FORCED_N and all("the dictionary's forced_placeholders has" in p for p in problems)
    assert vs.main(["--out", str(out), "--manifest", str(run / "pipeline_manifest.json"), "--tokenizer", str(indic3),
                    "--pack-table", str(table(tmp_path)), *spec_argv(indic3, forced_args(indic3, start=VOCAB - FORCED_N))]) == 1


def test_the_writer_refuses_the_indic_range_before_anything_is_written(tmp_path, monkeypatch, indic3):
    with pytest.raises(SystemExit, match=f"forced row {VOCAB - FORCED_N} decodes to .*forced_placeholders has '<EMAIL>'"):
        write(tmp_path, monkeypatch, indic3, forced_args(indic3, start=VOCAB - FORCED_N))
    assert not list((tmp_path / "out").glob("*.bin")) if (tmp_path / "out").exists() else True


@pytest.mark.parametrize("forced, message", [(["--forced-rows", "12"], "forced rows 12: they need the first id"),
                                             (["--forced-rows", "12", "--forced-start", str(FORCED_START)], "forced rows 12: they need the first id"),
                                             (["--forced-start", str(FORCED_START)], "given without --forced-rows")])
def test_the_writer_refuses_forced_rows_without_the_whole_range(tmp_path, monkeypatch, indic3, forced, message):
    with pytest.raises(SystemExit, match=message):
        write(tmp_path, monkeypatch, indic3, forced)


def test_run_shards_records_the_range_and_refuses_another_list_on_resume(tmp_path, monkeypatch, indic3):
    import run_shards as rs
    part = "x-pack/part-00000.parquet"
    run = make_run(tmp_path / "pipeline", monkeypatch, {("train", part): rows_of(DOCS)})
    argv = ["--input", str(run / "final"), "--manifest", str(run / "pipeline_manifest.json"), "--tokenizer", str(indic3),
            *spec_argv(indic3), "--pack-table", str(table(tmp_path)), "--dataset-version", "corpus-v1",
            "--out", str(tmp_path / "shards"), "--in-process"]
    assert rs.main(argv) == 0
    s = json.loads((tmp_path / "shards" / "shards_summary.json").read_text(encoding="utf-8"))
    assert s["verified"] is True and s["settings"]["forced_rows"] == FORCED_N and s["settings"]["forced_start"] == FORCED_START
    assert s["settings"]["forced_placeholders_sha256"] == vs.forced_placeholders_sha256(the_spec(indic3))
    assert rs.main(argv) == 0  # the same range and the same list: the rerun is accepted
    manifest = run / "pipeline_manifest.json"
    summary = json.loads((tmp_path / "shards" / "shards_summary.json").read_text(encoding="utf-8"))
    ok, _ = vs.verify(tmp_path / "shards", manifest, indic3, table(tmp_path), summary, spec=the_spec(indic3))
    assert ok == []  # the standalone verifier, with the spec the run had
    other_start, _ = vs.verify(tmp_path / "shards", manifest, indic3, table(tmp_path), summary, spec=the_spec(indic3, start=FORCED_START + 1))
    assert f"the summary's forced_start is {FORCED_START}, the spec given says {FORCED_START + 1}" in other_start
    swapped_spec = vs.make_spec(VOCAB, EOS_ID, sha(indic3), SPECIAL_START, BASE_VOCAB, FORCED_N, FORCED_START,
                                str(spec_file(tmp_path, FORCED[1:2] + FORCED[:1] + FORCED[2:], name="swapped_for_verify.json")))
    other_list, _ = vs.verify(tmp_path / "shards", manifest, indic3, table(tmp_path), summary, spec=swapped_spec)
    assert any(p.startswith("the summary's forced_placeholders_sha256 is ") for p in other_list)
    swapped = spec_file(tmp_path, FORCED[1:2] + FORCED[:1] + FORCED[2:], name="swapped.json")  # same count, another list
    other = argv[:argv.index("--forced-placeholders") + 1] + [str(swapped)] + argv[argv.index("--forced-placeholders") + 2:]
    with pytest.raises(SystemExit, match="was made with"):
        rs.main(other)
    moved = [str(FORCED_START + 1) if a == str(FORCED_START) else a for a in argv]  # another start
    with pytest.raises(SystemExit, match="was made with"):
        rs.main(moved)
