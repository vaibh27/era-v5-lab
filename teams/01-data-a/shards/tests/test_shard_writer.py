"""Tests for shard_writer.py on made-up docs (English, Hindi, Malayalam, Tamil, code), put through a synthetic pipeline run
(synthetic_run.py) so the writer reads what run_pipeline.py writes. They use the baseline BrahmicTokenizer-131K that G6 pins
(fetched once by G6's tokenizer.py), since p1536's tokenizer.json is not in the repo; with p1536 the same checks run on the real
file. The vocabulary size, EOS id and sha256 the writer needs are the test's own input (spec_args), and a made-up tokenizer of 1000 ids
proves that none of them is wired into the code.

  python -m pytest teams/01-data-a/shards/tests/test_shard_writer.py
"""
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("shard_writer", HERE.parent / "shard_writer.py")
sw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sw)
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import verify_shards as vs  # noqa: E402
from synthetic_run import CLEAN_SHA, make_run, raw_sha, sha  # noqa: E402
from dataio.loader import open_shard  # noqa: E402  (shard_writer put G6's folder on sys.path)
from dataio.tokenizer import BrahmicTokenizer  # noqa: E402

BASE = BrahmicTokenizer().path  # the pinned baseline, downloaded and checked by G6's code on first use


def spec_args(tokenizer, vocab_size, eos_id, special_start=None, sha256=None):
    """The writer's four spec arguments for a tokenizer file. The values are the test's input, not the writer's."""
    return ["--vocab-size", str(vocab_size), "--eos-id", str(eos_id), "--tokenizer-sha256", sha256 or sha(tokenizer),
            *(["--special-start", str(special_start)] if special_start is not None else [])]


BASE_SPEC = (131_072, 130_822, 130_725)  # G6's baseline: its vocabulary, a reserved id as EOS, G3's first reserved id
MALAYALAM_OLD_CHILLU = "അവന്‍"  # n + virama + ZWJ: the old chillu spelling
DOCS = [
    ("en1", "The water cycle moves water between the sea, the air and the land.\n", "en"),
    ("hi1", "पानी समुद्र, हवा और ज़मीन के बीच घूमता है।\n", "hi"),
    ("ml1", f"{MALAYALAM_OLD_CHILLU} വന്നു. മഴ പെയ്തു.\n", "ml"),
    ("ta1", "நீர் கடல், காற்று, நிலம் இடையே சுற்றுகிறது.\n", "ta"),
    ("go1", "package main\n\nfunc area(r float64) float64 {\n\treturn 3.14159 * r * r\n}\n", "code"),
]


def rows_of(docs, pack):
    return [{"doc_id": d, "text": text, "url": "", "lang_label": lang, "pack_id": pack} for d, text, lang in docs]


def run_of(folder, monkeypatch, docs, pack="x-pack", removed_rows=(), f2_drop=()):
    """A synthetic pipeline run over one train part of `docs`. Returns (run folder, part name)."""
    part = f"{pack}/part-00000.parquet"
    removed = [("train", part, row) for row in removed_rows]
    return make_run(folder, monkeypatch, {("train", part): rows_of(docs, pack)}, removed=removed, f2_drop=f2_drop), part


def shards(run, part, out, *extra, tokenizer=BASE, split="train", spec=None):
    """Every manifest the writer returns, in shard order (it rolls over at --tokens). spec: the spec arguments (default: the baseline's)."""
    return sw.main(["--input", str(run / "final" / split / part), "--manifest", str(run / "pipeline_manifest.json"),
                    "--tokenizer", str(tokenizer), *(spec if spec is not None else spec_args(tokenizer, *BASE_SPEC)),
                    "--language", "mixed", "--script", "mixed", "--lane", "test", "--out", str(out), *extra])


def shard(run, part, out, *extra, tokenizer=BASE, split="train", spec=None):
    """The manifest of a part that fits in one shard."""
    (m,) = shards(run, part, out, *extra, tokenizer=tokenizer, split=split, spec=spec)
    return m


def write(tmp_path, monkeypatch, docs, *extra, tokenizer=BASE, spec=None):
    run, part = run_of(tmp_path / "pipeline", monkeypatch, docs)
    out = tmp_path / "out"
    m = shard(run, part, out, "--domain", "web", *extra, tokenizer=tokenizer, spec=spec)
    return m, out, json.loads(next(out.glob("*.quality_report.json")).read_text(encoding="utf-8"))


def test_a_shard_of_five_languages_is_written_and_checked(tmp_path, monkeypatch):
    m, out, q = write(tmp_path, monkeypatch, DOCS, "--any-tokenizer")
    assert m["dataset_version"] == "test" and m["eos_token_id"] == 130822 and m["doc_count"] == 5
    assert q["left_out"] == {"secret": 0, "empty": 0, "special": 0, "roundtrip": 0, "oversize": 0}
    tokens, idx = open_shard(out / m["payload_uri"]), np.load(out / m["index_uri"])
    assert len(tokens) == m["token_count"] == idx[-1] and len(idx) == 6
    assert (tokens == 130822).sum() == 5 and (tokens[idx[1:] - 1] == 130822).all()
    meta = pq.read_table(out / m["sample_metadata_uri"]).to_pylist()
    assert [r["doc_id"] for r in meta] == [d for d, _, _ in DOCS] and [r["input_row"] for r in meta] == list(range(5))
    tok = sw.Tokenizer.from_file(str(BASE))
    for k, (_, text, _) in enumerate(DOCS):  # the Malayalam ZWJ spelling survives: the baseline has no normalizer
        assert tok.decode(tokens[idx[k]:idx[k + 1] - 1].tolist(), skip_special_tokens=False) == text


def test_a_literal_special_string_in_the_text_leaves_the_doc_out(tmp_path, monkeypatch):
    docs = DOCS[:1] + [("im", "x = '<|im_start|>user'\n", "code"), ("eot", "a <|end_of_text|> b\n", "en")] + DOCS[1:2]
    m, out, q = write(tmp_path, monkeypatch, docs, "--any-tokenizer")
    assert q["left_out_docs"]["special"] == [{"doc_id": "im", "ids": [129994]}, {"doc_id": "eot", "ids": [36]}]
    assert m["doc_count"] == 2


def test_an_empty_doc_is_left_out(tmp_path, monkeypatch):
    m, _, q = write(tmp_path, monkeypatch, [("empty", "", "en")] + DOCS[:1], "--any-tokenizer")
    assert q["left_out_docs"]["empty"] == ["empty"] and m["doc_count"] == 1


# the formats added to the backstop (Google, GitHub fine-grained, Stripe live and restricted, Slack webhook, JWT); built at run time, so no key is in this file
HARDENED_KEYS = {
    "google": "AIza" + "a" * 35,
    "github_fine_grained": "github_pat_" + "a" * 40,
    "stripe_live": "sk_live_" + "a" * 24,
    "stripe_restricted": "rk_live_" + "a" * 24,
    "slack_webhook": "https://hooks.slack.com/services/T" + "A" * 9 + "/B" + "A" * 9 + "/" + "a" * 24,
    "jwt": "eyJ" + "a" * 10 + ".eyJ" + "a" * 10 + "." + "a" * 10,
}


def test_key_backstop_leaves_out_credentials_without_matching_email(tmp_path, monkeypatch):
    mail = "someone.name" + "@" + "gmail.com"  # built at run time: pr-guard scans the added lines for addresses
    keys = [
        "AKIA" + "A" * 16,
        "ghp_" + "a" * 30,
        "sk-" + "a" * 20,
        "xoxb-" + "a" * 10,
        "-----BEGIN " + "RSA PRIVATE KEY-----",
        *HARDENED_KEYS.values(),
    ]
    key_docs = [(f"key{i}", key, "code") for i, key in enumerate(keys)]
    docs = [("mail", f"write to {mail} today\n", "en"), *key_docs] + DOCS[:1]
    m, out, q = write(tmp_path, monkeypatch, docs, "--any-tokenizer")
    assert m["doc_count"] == 2 and q["left_out"]["secret"] == len(keys)
    assert q["left_out_docs"]["secret"] == [doc_id for doc_id, _, _ in key_docs]
    assert [r["doc_id"] for r in pq.read_table(out / m["sample_metadata_uri"]).to_pylist()] == ["mail", "en1"]
    tokens, idx = open_shard(out / m["payload_uri"]), np.load(out / m["index_uri"])
    assert sw.Tokenizer.from_file(str(BASE)).decode(tokens[idx[0]:idx[1] - 1].tolist(), skip_special_tokens=False) == f"write to {mail} today\n"


@pytest.mark.parametrize("name", sorted(HARDENED_KEYS))
def test_the_hardened_formats_match_inside_a_text_and_the_old_five_stay_case_insensitive(name):
    key = HARDENED_KEYS[name]
    assert sw.KEY_PATTERN.search(f"config = '{key}'\nmore text") and sw.KEY_PATTERN.search(key)
    assert sw.KEY_PATTERN.search("AKIA" + "a" * 16) and sw.KEY_PATTERN.search("GHP_" + "a" * 30)  # the old five stay case-insensitive


@pytest.mark.parametrize("text", [
    "AIza" + "a" * 34,                                                  # one character short
    "aiza" + "a" * 35,                                                  # the new formats are case-exact
    "github_pat_" + "a" * 39,
    "sk_live_" + "a" * 15,
    "task_live_" + "a" * 24,                                            # not at a word boundary
    "https://hooks.slack.com/services/T" + "A" * 9 + "/B" + "A" * 9,    # no secret part
    "eyJ" + "a" * 10 + ".eyJ" + "a" * 10,                               # two parts only
    "eyJ" + "a" * 10 + ".abc." + "a" * 10,                              # the payload is not a JSON object
    "Authorization: Bearer <token>, sk_live_<your key>, see hooks.slack.com/services",
])
def test_text_that_only_names_a_credential_format_is_not_left_out(text):
    assert not sw.KEY_PATTERN.search(text)


def test_rollover_loses_repeats_and_splits_no_doc_and_leaves_out_one_longer_than_a_shard(tmp_path, monkeypatch):
    tok = sw.Tokenizer.from_file(str(BASE))
    n = {d: len(tok.encode(t, add_special_tokens=False).ids) + 1 for d, t, _ in DOCS}
    big = max(n, key=n.get)
    limit = max(v for d, v in n.items() if d != big)  # every doc fits alone except the longest
    run, part = run_of(tmp_path / "pipeline", monkeypatch, DOCS)
    out = tmp_path / "out"
    ms = shards(run, part, out, "--domain", "web", "--any-tokenizer", "--tokens", str(limit), "--index", "7")
    assert len(ms) > 1 and [m["shard_id"] for m in ms] == [f"x-pack-train-{k:06d}" for k in range(7, 7 + len(ms))]
    reports = [json.loads((out / m["quality_report_uri"]).read_text(encoding="utf-8")) for m in ms]
    placed = []
    for m in ms:
        meta = pq.read_table(out / m["sample_metadata_uri"]).to_pylist()
        idx = np.load(out / m["index_uri"])
        assert m["token_count"] <= limit and np.diff(idx).tolist() == [n[r["doc_id"]] for r in meta]  # each doc whole
        placed += [r["doc_id"] for r in meta]
    assert placed == [d for d, _, _ in DOCS if d != big]  # every other row once, in order
    assert [x for q in reports for x in q["left_out_docs"]["oversize"]] == [{"doc_id": big, "n_tokens": n[big]}]
    assert [q["first_row"] for q in reports] == [0] + [q["rows_read"] for q in reports[:-1]] and reports[-1]["rows_read"] == len(DOCS)


def test_reading_the_part_in_small_batches_gives_the_same_shards(tmp_path, monkeypatch):
    """The part is read BATCH rows at a time: the row numbers, left-out docs and rollovers must not depend on where the
    batches end. 19 docs (address-like, special-string and empty ones among them) with a limit that forces several shards."""
    mail = "someone.name" + "@" + "gmail.com"
    docs = [(f"{d}-{k}", text, lang) for k in range(3) for d, text, lang in DOCS]
    docs[4:4] = [("mail", f"write to {mail} today\n", "en"), ("im", "x = '<|im_start|>user'\n", "code"), ("empty", "", "en"),
                 ("mail2", f"{mail}\n", "en")]
    run, part = run_of(tmp_path / "pipeline", monkeypatch, docs)
    args = ("--domain", "web", "--any-tokenizer", "--tokens", "60")
    ms = shards(run, part, tmp_path / "whole", *args)
    monkeypatch.setattr(sw, "BATCH", 2)
    small = shards(run, part, tmp_path / "small", *args)
    assert len(ms) > 2 and [m["shard_id"] for m in ms] == [m["shard_id"] for m in small]
    names = sorted(p.name for p in (tmp_path / "whole").iterdir())
    assert names == sorted(p.name for p in (tmp_path / "small").iterdir())
    for name in names:
        assert (tmp_path / "whole" / name).read_bytes() == (tmp_path / "small" / name).read_bytes(), name
    q = json.loads((tmp_path / "whole" / ms[1]["quality_report_uri"]).read_text(encoding="utf-8"))   # the shard whose rows they are in
    placed = [r["doc_id"] for m in ms for r in pq.read_table(tmp_path / "whole" / m["sample_metadata_uri"]).to_pylist()]
    assert "mail" in placed and "mail2" in placed and "im" not in placed and "empty" not in placed  # addresses stay, the others go
    assert q["left_out_docs"]["empty"] == ["empty"] and q["left_out_docs"]["special"] and q["left_out_docs"]["secret"] == []


def test_the_round_trip_compares_with_the_normalized_text(tmp_path, monkeypatch):
    """A tokenizer with an NFC normalizer: a decomposed é comes back composed, and the doc is kept."""
    spec_ = json.loads(Path(BASE).read_text(encoding="utf-8"))
    spec_["normalizer"] = {"type": "Sequence", "normalizers": [{"type": "NFC"}]}  # a Sequence, as in C3: it tests falsy
    nfc = tmp_path / "nfc_tokenizer.json"
    nfc.write_text(json.dumps(spec_), encoding="utf-8")
    m, out, q = write(tmp_path, monkeypatch, [("cafe", "café au lait\n", "en")], "--any-tokenizer", tokenizer=nfc)
    assert q["left_out"]["roundtrip"] == 0 and m["doc_count"] == 1
    ids = open_shard(out / m["payload_uri"]).tolist()[:-1]
    assert sw.Tokenizer.from_file(str(nfc)).decode(ids) == "café au lait\n"


def test_a_tokenizer_other_than_the_sha256_given_is_refused(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="given with --tokenizer-sha256"):
        write(tmp_path, monkeypatch, DOCS, "--dataset-version", "sample", spec=spec_args(BASE, *BASE_SPEC, sha256="0" * 64))


def test_dataset_version_is_required_and_test_runs_stay_test(tmp_path, monkeypatch):
    """The manifest's dataset_version comes from --dataset-version (as on main, theschoolofai/era-v5-lab#621): never
    guessed, never "test" for a real run, always "test" for an --any-tokenizer one. Each refusal comes before anything
    is written."""
    for i, (extra, message) in enumerate((((), "--dataset-version is required"),
                                          (("--dataset-version", "test"), "only for --any-tokenizer"),
                                          (("--any-tokenizer", "--dataset-version", "corpus-v1"), "leave out --dataset-version"))):
        with pytest.raises(SystemExit, match=message):
            write(tmp_path / f"case{i}", monkeypatch, DOCS, *extra)
        assert not (tmp_path / f"case{i}" / "out").exists()
    m, _, _ = write(tmp_path / "t", monkeypatch, DOCS, "--any-tokenizer", "--dataset-version", "test")
    assert m["dataset_version"] == "test"


P1536 = HERE.parents[2] / "03-tokenizer" / "release" / "tokenizer.json"  # G3's frozen p1536, in the repo since T03 R1


@pytest.mark.skipif(not P1536.is_file(), reason="G3's release/tokenizer.json is not in this checkout")
def test_the_dataset_version_given_is_the_manifests(tmp_path, monkeypatch):
    """A real run (no --any-tokenizer) writes the release it is given. A real run needs a tokenizer whose EOS is named
    `<|endoftext|>`, which G6's baseline is not, so p1536 (in the repo) is the tokenizer here."""
    m, _, _ = write(tmp_path, monkeypatch, DOCS, "--dataset-version", "corpus-v1", tokenizer=P1536, spec=spec_args(P1536, 131_072, 130_822, 130_725))
    assert m["dataset_version"] == "corpus-v1" and m["tokenizer_sha256"] == sha(P1536)




@pytest.mark.skipif(not P1536.is_file(), reason="G3's release/tokenizer.json is not in this checkout")
def test_the_production_tokenizer_is_written_and_checked_with_the_production_values(tmp_path, monkeypatch):
    """R1 at the production config, as a real run (no --any-tokenizer): p1536's vocabulary size, EOS id, first reserved id and sha256
    are given as arguments (the test's input), the shards are written with `<|endoftext|>` 130822 after each doc, and
    verify_shards.verify() finds no problem. The same file with one byte added is refused."""
    sha_p1536 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
    spec = spec_args(P1536, 131_072, 130_822, 130_725)
    assert spec[spec.index("--tokenizer-sha256") + 1] == sha_p1536  # the file in the repo is the frozen one
    run, part = run_of(tmp_path / "pipeline", monkeypatch, DOCS)
    out = tmp_path / "out"
    m = shard(run, part, out, "--domain", "web", "--lane", "english", "--dataset-version", "sample", tokenizer=P1536, spec=spec)
    assert m["dataset_version"] == "sample" and m["eos_token_id"] == 130_822 and m["tokenizer_sha256"] == sha_p1536 and m["doc_count"] == len(DOCS)
    tokens, idx = open_shard(out / m["payload_uri"]), np.load(out / m["index_uri"])
    assert int(tokens.max()) <= 130_822 and (tokens[idx[1:] - 1] == 130_822).all() and (tokens == 130_822).sum() == len(DOCS)
    assert "EOS `<|endoftext|>` id 130822" in (out / f"{m['shard_id']}.dump.md").read_text(encoding="utf-8")
    table = tmp_path / "table.json"
    table.write_text(json.dumps({"packs": {"x-pack": {"language": "mixed", "script": "mixed", "domain": "web", "lane": "english"}}}), encoding="utf-8")
    problems, _ = vs.verify(out, run / "pipeline_manifest.json", P1536, table, None, spec=vs.make_spec(131_072, 130_822, sha_p1536, 130_725))
    assert problems == []
    other = tmp_path / "other.json"
    other.write_bytes(P1536.read_bytes() + b"\n")
    with pytest.raises(SystemExit, match="given with --tokenizer-sha256"):
        shards(run, part, tmp_path / "refused", "--domain", "web", "--dataset-version", "sample", tokenizer=other, spec=spec)


def test_g6s_header_is_1024_bytes():
    assert sys.modules["dataio.loader"].HEADER_BYTES == 1024


def test_no_tokenizer_value_is_wired_into_the_writer_or_the_checker():
    """R1: the vocabulary size, the EOS id, the special block and the tokenizer's sha256 are arguments, so none of them (nor
    a module constant for it) is in the code. The one fixed thing is the EOS token's name, vs.EOS_NAME, defined once in
    verify_shards.py. Comments and docstrings are included in what is searched."""
    assert vs.EOS_NAME == "<|endoftext|>"
    for name in ("shard_writer.py", "verify_shards.py"):
        text = (HERE.parent / name).read_text(encoding="utf-8")
        assert not re.findall(r"131_?072|130_?822|130_?725|\b[0-9a-f]{64}\b", text), name
        assert text.count('"<|endoftext|>"') == (1 if name == "verify_shards.py" else 0), name   # the one definition of EOS_NAME
        assert not re.findall(r"^(VOCAB|EOS_ID|EOS|SPECIAL_BLOCK|TOKENIZER_SHA256)\b", text, re.M), name
    assert not any(hasattr(sw, n) for n in ("VOCAB", "EOS_ID", "EOS", "SPECIAL_BLOCK", "TOKENIZER_SHA256"))
    assert not any(hasattr(vs, n) for n in ("VOCAB", "EOS_ID", "EOS", "SPECIAL_BLOCK"))


@pytest.mark.parametrize("drop", ["--vocab-size", "--eos-id", "--tokenizer-sha256"])
def test_the_spec_arguments_are_required(tmp_path, monkeypatch, drop, capsys):
    run, part = run_of(tmp_path / "pipeline", monkeypatch, DOCS)
    args = spec_args(BASE, *BASE_SPEC)
    k = args.index(drop)
    del args[k:k + 2]
    with pytest.raises(SystemExit) as e:
        shards(run, part, tmp_path / "out", "--any-tokenizer", spec=args)
    assert e.value.code == 2 and drop in capsys.readouterr().err


def tiny_tokenizer(path, vocab=1000, eos=vs.EOS_NAME):
    """A word-level tokenizer of `vocab` ids: w0..w{vocab-2}, then the EOS (a special token, named `eos`) as the last id. No relation
    to the production tokenizer: a config the code has never seen."""
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
    words = {f"w{i}": i for i in range(vocab - 1)} | {eos: vocab - 1}
    tok = Tokenizer(models.WordLevel(words, unk_token="w0"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens([AddedToken(eos, special=True)])
    tok.save(str(path))
    return path


TINY_DOCS = [("t1", "w1 w2 w3", "en"), ("t2", "w10 w20 w30 w40", "en"), ("t3", "w7", "en")]


def tiny_table(path):
    path.write_text(json.dumps({"packs": {"x-pack": {"language": "mixed", "script": "mixed", "domain": "web", "lane": "english"}}}), encoding="utf-8")
    return path


def tiny_shard(tmp_path, monkeypatch):
    """(tokenizer, run folder, shard folder, manifest) of TINY_DOCS written with vocabulary 1000 and EOS 999 (a real run: no --any-tokenizer)."""
    tok = tiny_tokenizer(tmp_path / "tiny.json")
    run, part = run_of(tmp_path / "pipeline", monkeypatch, TINY_DOCS)
    out = tmp_path / "out"
    return tok, run, out, shard(run, part, out, "--domain", "web", "--lane", "english", "--dataset-version", "tiny", tokenizer=tok, spec=spec_args(tok, 1000, 999))


def test_a_made_up_config_is_written_and_checked_with_the_given_values(tmp_path, monkeypatch):
    """vocabulary 1000, EOS 999: the writer and verify_shards.verify() hold to the arguments, with no production value in sight."""
    tok, run, out, m = tiny_shard(tmp_path, monkeypatch)
    assert m["eos_token_id"] == 999 and m["tokenizer_sha256"] == sha(tok) and m["doc_count"] == 3 and m["dataset_version"] == "tiny"
    tokens, idx = open_shard(out / m["payload_uri"]), np.load(out / m["index_uri"])
    assert int(tokens.max()) == 999 and (tokens == 999).sum() == 3 and (tokens[idx[1:] - 1] == 999).all()
    assert f"EOS `{vs.EOS_NAME}` id 999" in (out / f"{m['shard_id']}.dump.md").read_text(encoding="utf-8")
    spec = vs.make_spec(1000, 999, sha(tok))
    problems, _ = vs.verify(out, run / "pipeline_manifest.json", tok, tiny_table(tmp_path / "table.json"), None, spec=spec)
    assert problems == []


def test_the_header_holds_the_tokenizer_sha256_in_slots_3_to_10(tmp_path, monkeypatch):
    """R5: the writer puts the tokenizer file's sha256 (the manifest's tokenizer_sha256) into header slots 3-10 of the .bin G6's
    write_shard() wrote. The header stays version 2, slots 11-255 stay zero, G6's open_shard still reads the shard, and the
    manifest's payload_sha256 is the sha256 of the file with the sha256 in it."""
    tok, run, out, m = tiny_shard(tmp_path, monkeypatch)
    raw = (out / m["payload_uri"]).read_bytes()
    header = np.frombuffer(raw[:vs.HEADER_BYTES], dtype="<i4")
    assert header[:3].tolist() == [vs.MAGIC, vs.VERSION, m["token_count"]]
    assert raw[12:44] == bytes.fromhex(sha(tok)) and vs.header_sha(header) == m["tokenizer_sha256"] == sha(tok)
    assert not header[11:].any() and m["payload_sha256"] == sha(out / m["payload_uri"])
    assert len(open_shard(out / m["payload_uri"])) == m["token_count"]
    assert f"the tokenizer's sha256 `{sha(tok)[:12]}…` (slots 3-10)" in (out / f"{m['shard_id']}.dump.md").read_text(encoding="utf-8")


def test_an_any_tokenizer_shard_carries_its_files_own_sha256(tmp_path, monkeypatch):
    """--any-tokenizer with another --tokenizer-sha256 (tests only): the header has the file's real sha256, as the manifest does."""
    tok = tiny_tokenizer(tmp_path / "tiny.json")
    run, part = run_of(tmp_path / "pipeline", monkeypatch, TINY_DOCS)
    m = shard(run, part, tmp_path / "out", "--domain", "web", "--any-tokenizer", tokenizer=tok, spec=spec_args(tok, 1000, 999, sha256="0" * 64))
    header = np.fromfile(tmp_path / "out" / m["payload_uri"], dtype="<i4", count=256)
    assert vs.header_sha(header) == m["tokenizer_sha256"] == sha(tok)


def test_header_sha_reads_back_what_was_written_and_none_for_zeros():
    header = np.zeros(256, dtype="<i4")
    assert vs.header_sha(header) is None  # G6's write_shard() alone, or a shard written before R5
    digest = hashlib.sha256(b"any tokenizer file").hexdigest()
    header[vs.SHA_SLOTS] = np.frombuffer(bytes.fromhex(digest), dtype="<i4")
    assert vs.header_sha(header) == digest and vs.SHA_SLOTS == slice(3, 11)


@pytest.mark.parametrize("wrong, what", [(dict(vocab_size=1001), "vocabulary of 1000"), (dict(eos_id=998), "eos_token_id is 999"),
                                         (dict(tokenizer_sha256="0" * 64), "sha256")])
def test_the_checker_names_a_spec_the_shards_do_not_have(tmp_path, monkeypatch, wrong, what):
    tok, run, out, _ = tiny_shard(tmp_path, monkeypatch)
    spec = vs.make_spec(**{"vocab_size": 1000, "eos_id": 999, "tokenizer_sha256": sha(tok)} | wrong)
    problems, _ = vs.verify(out, run / "pipeline_manifest.json", tok, tiny_table(tmp_path / "table.json"), None, spec=spec)
    assert any(what in x for x in problems), problems


def test_the_checker_names_an_eos_that_is_not_called_endoftext_in_a_real_run_shard(tmp_path, monkeypatch):
    """verify() holds a shard that is not dataset_version "test" to EOS_NAME at the EOS id, as the writer does. The same shard
    checked against a tokenizer whose EOS has another name is a problem (its sha256 differs too, so the spec is the other file's)."""
    tok, run, out, m = tiny_shard(tmp_path, monkeypatch)
    assert m["dataset_version"] == "tiny"
    other = tiny_tokenizer(tmp_path / "other.json", eos="<eos>")
    spec = vs.make_spec(1000, 999, sha(other))
    problems, _ = vs.verify(out, run / "pipeline_manifest.json", other, tiny_table(tmp_path / "table.json"), None, spec=spec)
    assert any("the token at the EOS id 999 is '<eos>', not '<|endoftext|>'" in x for x in problems), problems


def test_the_checker_leaves_a_test_shard_alone(tmp_path, monkeypatch):
    """A shard written with --any-tokenizer (dataset_version "test") may have an EOS with another name: verify() finds no problem."""
    other = tiny_tokenizer(tmp_path / "other.json", eos="<eos>")
    run, part = run_of(tmp_path / "pipeline", monkeypatch, TINY_DOCS)
    out = tmp_path / "out"
    m = shard(run, part, out, "--domain", "web", "--lane", "english", "--any-tokenizer", tokenizer=other, spec=spec_args(other, 1000, 999))
    assert m["dataset_version"] == "test"
    spec = vs.make_spec(1000, 999, sha(other))
    problems, _ = vs.verify(out, run / "pipeline_manifest.json", other, tiny_table(tmp_path / "table.json"), None, spec=spec)
    assert problems == []


def test_the_writer_refuses_a_tokenizer_that_is_not_the_one_given(tmp_path, monkeypatch):
    tok = tiny_tokenizer(tmp_path / "tiny.json")
    run, part = run_of(tmp_path / "pipeline", monkeypatch, TINY_DOCS)
    with pytest.raises(SystemExit, match="given with --tokenizer-sha256"):
        shards(run, part, tmp_path / "a", "--domain", "web", "--dataset-version", "tiny", tokenizer=tok, spec=spec_args(tok, 1000, 999, sha256="0" * 64))
    with pytest.raises(SystemExit, match="given with --vocab-size"):
        shards(run, part, tmp_path / "b", "--domain", "web", "--dataset-version", "tiny", tokenizer=tok, spec=spec_args(tok, 1001, 999))
    with pytest.raises(SystemExit, match="EOS id 1000 is not an id below the vocab size 1000"):
        shards(run, part, tmp_path / "c", "--domain", "web", "--dataset-version", "tiny", tokenizer=tok, spec=spec_args(tok, 1000, 1000))
    shards(run, part, tmp_path / "d", "--domain", "web", "--any-tokenizer", tokenizer=tok, spec=spec_args(tok, 1000, 999, sha256="0" * 64))  # tests only: sha not held to


def test_the_token_at_the_eos_id_must_be_named_endoftext(tmp_path, monkeypatch):
    """TSAI's R1 review: a token at the EOS id is not enough, its name is `<|endoftext|>` (vs.EOS_NAME). A tokenizer whose EOS has
    another name, and an EOS id that points at another token, are refused before anything is written; --any-tokenizer is the test escape."""
    run, part = run_of(tmp_path / "pipeline", monkeypatch, TINY_DOCS)
    named = tiny_tokenizer(tmp_path / "named.json")
    other = tiny_tokenizer(tmp_path / "other.json", eos="<eos>")
    for tok, eos_id, got in ((other, 999, "'<eos>'"), (named, 998, "'w998'")):
        out = tmp_path / f"refused-{eos_id}-{got[1:4]}"
        with pytest.raises(SystemExit, match=rf"the token at the EOS id {eos_id} is {got}, not '<\|endoftext\|>'"):
            shards(run, part, out, "--domain", "web", "--dataset-version", "tiny", tokenizer=tok, spec=spec_args(tok, 1000, eos_id))
        assert not out.exists() or not list(out.glob("*.bin"))
    m = shards(run, part, tmp_path / "any", "--domain", "web", "--any-tokenizer", tokenizer=other, spec=spec_args(other, 1000, 999))[0]
    assert m["eos_token_id"] == 999 and m["dataset_version"] == "test"
    assert shards(run, part, tmp_path / "ok", "--domain", "web", "--dataset-version", "tiny", tokenizer=named, spec=spec_args(named, 1000, 999))


def test_special_start_leaves_out_a_doc_with_an_id_in_the_reserved_block(tmp_path, monkeypatch):
    """--special-start 990: ids 990..999 may not occur in a doc. Without it, w995 is an ordinary word."""
    tok = tiny_tokenizer(tmp_path / "tiny.json")
    docs = [("ok", "w1 w2", "en"), ("reserved", "w3 w995", "en"), ("literal", f"w4 {vs.EOS_NAME} w5", "en")]
    m, _, q = write(tmp_path, monkeypatch, docs, "--any-tokenizer", tokenizer=tok, spec=spec_args(tok, 1000, 999, special_start=990))
    assert m["doc_count"] == 1 and q["left_out_docs"]["special"] == [{"doc_id": "reserved", "ids": [995]}, {"doc_id": "literal", "ids": [999]}]
    m, _, q = write(tmp_path / "plain", monkeypatch, docs, "--any-tokenizer", tokenizer=tok, spec=spec_args(tok, 1000, 999))
    assert m["doc_count"] == 2 and q["left_out_docs"]["special"] == [{"doc_id": "literal", "ids": [999]}]


def test_the_manifest_records_the_pipeline_run(tmp_path, monkeypatch):
    run, part = run_of(tmp_path / "pipeline", monkeypatch, DOCS, removed_rows=[1], f2_drop=["ta1"])  # dedup: hi1, F2: ta1
    out = tmp_path / "out"
    m = shard(run, part, out, "--any-tokenizer", "--domain", "web")
    assert (m["shard_id"], m["split"], m["pack_id"], m["domain"], m["doc_count"]) == ("x-pack-train-000000", "train", "x-pack", "web", 3)
    q = json.loads((out / "x-pack-train-000000.quality_report.json").read_text(encoding="utf-8"))["upstream"]
    assert q["counts"] == {"cleaned": 5, "removed_by_dedup": 1, "dropped_by_f2": 1, "final": 3}
    assert q["removed_by_dedup"] == [{"doc_id": "hi1", "row_in_part": 1, "group_id": "G000001", "priority_rule": 4}]
    assert q["dropped_by_f2"] == [{"doc_id": "ta1", "items": ["fake:1"], "offset": 0}]
    assert q["input_part"] == f"train/{part}" and q["raw_input_sha256"] == raw_sha("train", part)
    cp = json.loads((out / "cleaning_pipeline.json").read_text(encoding="utf-8"))
    assert cp["clean_py_sha256"] == CLEAN_SHA and cp["f2_set_sha256"] == m["decontam_set_sha256"]
    assert cp["dedup"]["remove_list_sha256"] == sha(tmp_path / "pipeline" / "dedup" / "remove_list.csv") and cp["dedup"]["remove_list_rows"] == 1
    assert sorted(cp["dedup"]) == ["code_sha256", "overlap", "remove_list_rows", "remove_list_sha256", "settings"]
    assert cp["dedup"]["settings"]["pack_order"] == ["code-go", "en-dclm"] and cp["dedup"]["overlap"]["k"] == 5
    assert sorted(cp) == ["clean_py_sha256", "dedup", "f2_set_sha256"]  # the processing only: no link to the run log
    assert q["run_id"] == "test-run"
    assert m["cleaning_pipeline_sha256"] == sha(out / "cleaning_pipeline.json")
    assert m["inputs_sha256"] == hashlib.sha256(f"{raw_sha('train', part)} train/{part}\n".encode()).hexdigest()
    meta = pq.read_table(out / m["sample_metadata_uri"]).to_pylist()
    assert [(r["doc_id"], r["input_part"], r["input_row"]) for r in meta] == [(d, f"train/{part}", k) for k, d in enumerate(["en1", "ml1", "go1"])]
    assert "dedup (1 of this part's 5 docs removed)" in (out / "x-pack-train-000000.dump.md").read_text(encoding="utf-8")


def test_a_part_that_changed_after_f2_is_refused(tmp_path, monkeypatch):
    run, part = run_of(tmp_path / "pipeline", monkeypatch, DOCS)
    f = run / "final" / "train" / part
    pq.write_table(pq.read_table(f).slice(0, 2), f)
    with pytest.raises(SystemExit, match="changed after F2"):
        shard(run, part, tmp_path / "out", "--any-tokenizer", "--domain", "web")
    assert not (tmp_path / "out").exists()


def test_a_heldout_part_gives_a_validation_shard(tmp_path, monkeypatch):
    part = "x-pack/part-00000.parquet"
    run = make_run(tmp_path / "pipeline", monkeypatch, {("train", part): rows_of(DOCS, "x-pack"), ("heldout", part): rows_of(DOCS[:2], "x-pack")})
    out = tmp_path / "out"
    m = shard(run, part, out, "--any-tokenizer", "--domain", "web", split="heldout")
    assert m["split"] == "validation" and m["shard_id"] == "x-pack-validation-000000" and m["doc_count"] == 2
    assert m["inputs_sha256"] == hashlib.sha256(f"{raw_sha('heldout', part)} heldout/{part}\n".encode()).hexdigest()
    meta = pq.read_table(out / m["sample_metadata_uri"]).to_pylist()
    assert [(r["doc_id"], r["input_part"]) for r in meta] == [("en1", f"heldout/{part}"), ("hi1", f"heldout/{part}")]
    t = shard(run, part, out, "--any-tokenizer", "--domain", "web")  # the train part of the same pack, into the same folder
    assert t["shard_id"] == "x-pack-train-000000" and t["split"] == "train"


SLICE_DOCS = [(f"d{i:02d}", f"Document {i} says the water cycle moves water between the sea and the land.\n", "en") for i in range(40)]


def heldout_run(tmp_path, monkeypatch):
    """A run with a one-doc train part and a 40-doc heldout part of x-pack. Returns (run folder, part name)."""
    part = "x-pack/part-00000.parquet"
    return make_run(tmp_path / "pipeline", monkeypatch, {("train", part): rows_of(DOCS[:1], "x-pack"),
                                                         ("heldout", part): rows_of(SLICE_DOCS, "x-pack")}), part


def test_a_validation_slice_keeps_the_docs_its_seed_and_fraction_choose_and_another_seed_a_slice_of_similar_size(tmp_path, monkeypatch):
    run, part = heldout_run(tmp_path, monkeypatch)
    every = [d for d, _, _ in SLICE_DOCS]
    kept = {}
    for seed in (7, 8):
        out = tmp_path / f"out{seed}"
        m = shard(run, part, out, "--any-tokenizer", "--domain", "web", "--validation-fraction", "0.5", "--validation-seed", str(seed),
                  split="heldout")
        want = [d for d in every if sw.in_slice(seed, "x-pack", d, 0.5)]
        assert 0 < len(want) < len(every) and m["doc_count"] == len(want) and m["split"] == "validation"
        assert pq.read_table(out / m["sample_metadata_uri"]).column("doc_id").to_pylist() == want  # in row order
        q = json.loads((out / m["quality_report_uri"]).read_text(encoding="utf-8"))
        assert q["left_out"]["not_in_slice"] == len(every) - len(want)
        assert "not_in_slice" not in q["left_out_docs"]  # counted, not listed: reconcile recomputes them
        assert q["validation_slice"] == {"fraction": 0.5, "seed": seed, "rule": sw.SLICE_RULE}
        assert "outside the validation slice (fraction 0.5, seed " in (out / f"{m['shard_id']}.dump.md").read_text(encoding="utf-8")
        kept[seed] = want
    assert kept[7] != kept[8]  # another seed, another slice
    tol = 3 * (len(every) * 0.5 * 0.5) ** 0.5  # 3 standard deviations of a 40-doc slice at fraction 0.5: about 9.5 docs
    assert all(abs(len(k) - 0.5 * len(every)) <= tol for k in kept.values())  # of similar size: 17 and 18 of 40
    assert abs(len(kept[7]) - len(kept[8])) <= tol


def test_a_slice_is_decided_doc_by_doc_and_grows_with_its_fraction():
    ids = [f"{i:016x}" for i in range(2000)]
    small = {d for d in ids if sw.in_slice(1, "p", d, 0.1)}
    big = {d for d in ids if sw.in_slice(1, "p", d, 0.3)}
    assert small <= big and 150 < len(small) < 250 and 500 < len(big) < 700
    assert all(sw.in_slice(1, "p", d, 1) for d in ids)
    assert {d for d in ids if sw.in_slice(2, "p", d, 0.1)} != small and {d for d in ids if sw.in_slice(1, "q", d, 0.1)} != small


def test_without_a_fraction_a_validation_shard_has_every_held_out_doc(tmp_path, monkeypatch):
    run, part = heldout_run(tmp_path, monkeypatch)
    out = tmp_path / "out"
    m = shard(run, part, out, "--any-tokenizer", "--domain", "web", split="heldout")
    q = json.loads((out / m["quality_report_uri"]).read_text(encoding="utf-8"))
    assert m["doc_count"] == 40 and "not_in_slice" not in q["left_out"] and "validation_slice" not in q


def test_a_train_part_is_never_sliced_and_a_fraction_must_be_in_0_1(tmp_path, monkeypatch):
    run, part = heldout_run(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="train part"):
        shard(run, part, tmp_path / "out", "--any-tokenizer", "--domain", "web", "--validation-fraction", "0.5")
    for fraction in ("0", "1.5", "-0.1"):
        with pytest.raises(SystemExit, match="validation-fraction is"):
            shard(run, part, tmp_path / "out", "--any-tokenizer", "--domain", "web", "--validation-fraction", fraction, split="heldout")


def test_the_metadata_counts_the_utf8_bytes_of_the_normalized_and_the_stored_text(tmp_path, monkeypatch):
    """n_bytes is the bytes the tokens decode to (the tokenizer's normalized text), n_raw_bytes the stored text's: they differ
    when the normalizer changes the text. A copy of the baseline tokenizer with an NFKC normalizer folds the ligature."""
    spec = json.loads(Path(BASE).read_text(encoding="utf-8"))
    spec["normalizer"] = {"type": "NFKC"}
    folding = tmp_path / "tokenizer.json"
    folding.write_text(json.dumps(spec), encoding="utf-8")
    docs = [("kn1", "ನಮಸ್ಕಾರ\n", "kn"), ("lig", "\ufb01ne\n", "en"), ("en1", "plain\n", "en")]
    run, part = run_of(tmp_path / "pipeline", monkeypatch, docs)
    out = tmp_path / "out"
    m = shard(run, part, out, "--any-tokenizer", "--domain", "web", tokenizer=folding)
    meta = {r["doc_id"]: r for r in pq.read_table(out / m["sample_metadata_uri"]).to_pylist()}
    assert (meta["kn1"]["n_chars"], meta["kn1"]["n_bytes"], meta["kn1"]["n_raw_bytes"]) == (8, 22, 22)  # 7 Kannada chars, 21 bytes, newline
    assert (meta["lig"]["n_chars"], meta["lig"]["n_bytes"], meta["lig"]["n_raw_bytes"]) == (4, 5, 6)   # U+FB01 (3 bytes) becomes "fi"
    assert (meta["en1"]["n_bytes"], meta["en1"]["n_raw_bytes"]) == (6, 6)


def test_an_out_folder_with_other_processing_is_refused(tmp_path, monkeypatch):
    write(tmp_path, monkeypatch, DOCS, "--any-tokenizer")
    other, part = run_of(tmp_path / "other", monkeypatch, DOCS, removed_rows=[1])  # a different remove list
    with pytest.raises(SystemExit, match="other processing"):
        shard(other, part, tmp_path / "out", "--any-tokenizer", "--domain", "web")


def test_a_second_shard_of_the_same_run_may_share_the_out_folder(tmp_path, monkeypatch):
    run, part = run_of(tmp_path / "pipeline", monkeypatch, DOCS)
    out = tmp_path / "out"
    shard(run, part, out, "--any-tokenizer", "--domain", "web")
    m = shard(run, part, out, "--any-tokenizer", "--domain", "web", "--index", "1")
    assert m["shard_id"] == "x-pack-train-000001"


def test_the_domain_defaults_to_cleans_family_of_the_pack(tmp_path, monkeypatch):
    run, part = run_of(tmp_path / "pipeline", monkeypatch, DOCS[:1], pack="code-go")
    assert shard(run, part, tmp_path / "out", "--any-tokenizer")["domain"] == "code"


def test_a_pack_clean_has_no_family_for_needs_a_domain(tmp_path, monkeypatch):
    run, part = run_of(tmp_path / "pipeline", monkeypatch, DOCS[:1])
    with pytest.raises(SystemExit, match="give --domain"):
        shard(run, part, tmp_path / "out", "--any-tokenizer")


def test_without_the_runs_cleaning_pipeline_file_nothing_is_written(tmp_path, monkeypatch):
    run, part = run_of(tmp_path / "pipeline", monkeypatch, DOCS)
    (run / "cleaning_pipeline.json").unlink()
    with pytest.raises(SystemExit, match="cleaning_pipeline.json not found: run_pipeline.py's shard stage writes it"):
        shard(run, part, tmp_path / "out", "--any-tokenizer", "--domain", "web")
    assert not (tmp_path / "out").exists()


def test_an_edited_cleaning_pipeline_file_is_refused(tmp_path, monkeypatch):
    run, part = run_of(tmp_path / "pipeline", monkeypatch, DOCS)
    f = run / "cleaning_pipeline.json"
    record = json.loads(f.read_text(encoding="utf-8"))
    record["clean_py_sha256"] = "0" * 64
    f.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SystemExit, match="is not what .* give now"):
        shard(run, part, tmp_path / "out", "--any-tokenizer", "--domain", "web")
    assert not (tmp_path / "out").exists()


def test_the_shard_folder_gets_the_runs_file_byte_for_byte(tmp_path, monkeypatch):
    run, part = run_of(tmp_path / "pipeline", monkeypatch, DOCS)
    m = shard(run, part, tmp_path / "out", "--any-tokenizer", "--domain", "web")
    assert (tmp_path / "out" / "cleaning_pipeline.json").read_bytes() == (run / "cleaning_pipeline.json").read_bytes()
    assert m["cleaning_pipeline_sha256"] == sha(run / "cleaning_pipeline.json")


def test_the_licence_goes_into_the_manifest_with_where_it_is_recorded(tmp_path, monkeypatch):
    m, out, _ = write(tmp_path, monkeypatch, DOCS, "--any-tokenizer", "--license", "apache-2.0", "--license-source", "licence_table.md at fb7d5e6")
    on_disk = json.loads((out / f"{m['shard_id']}.json").read_text(encoding="utf-8"))
    assert (on_disk["license"], on_disk["license_source"]) == ("apache-2.0", "licence_table.md at fb7d5e6")
    keys = list(on_disk)
    assert keys[keys.index("capability_lane"):][:4] == ["capability_lane", "license", "license_source", "split"]


def test_without_a_licence_the_manifest_has_no_licence_fields(tmp_path, monkeypatch):
    m, _, _ = write(tmp_path, monkeypatch, DOCS, "--any-tokenizer")
    assert "license" not in m and "license_source" not in m


@pytest.mark.parametrize("extra", [("--license", "apache-2.0"), ("--license-source", "licence_table.md at fb7d5e6")])
def test_a_licence_and_where_it_is_recorded_go_together(tmp_path, monkeypatch, extra):
    with pytest.raises(SystemExit, match="--license and --license-source go together"):
        write(tmp_path, monkeypatch, DOCS, "--any-tokenizer", *extra)


def test_a_doc_over_max_doc_bytes_is_left_out_before_it_reaches_the_encoder_and_recorded(tmp_path, monkeypatch):
    """V2-PA-005: the byte policy is decided on the text, before encoding, and the doc is listed with its n_bytes (never cut)."""
    big_text = "word " * 400                      # 2000 bytes
    docs = DOCS + [("big1", big_text, "en"), ("sec1", "key AKIA" + "ABCDEFGHIJKLMNOP" + " " * 3000, "en"), ("emp1", "", "en")]
    seen = []
    real = sw.Tokenizer.encode_batch_fast

    def spy(self, texts, *a, **kw):
        seen.extend(texts)
        return real(self, texts, *a, **kw)
    monkeypatch.setattr(sw.Tokenizer, "encode_batch_fast", spy)
    m, out, q = write(tmp_path, monkeypatch, docs, "--any-tokenizer", "--max-doc-bytes", "1000")
    assert big_text not in seen and "" not in seen and not any("AKIA" in t for t in seen)   # rejected, secret and empty: none reached the encoder
    assert q["left_out_docs"]["oversize"] == [{"doc_id": "big1", "n_bytes": 2000}]
    assert q["left_out_docs"]["secret"] == ["sec1"] and q["left_out_docs"]["empty"] == ["emp1"]
    assert m["doc_count"] == 5


def test_a_doc_just_under_max_doc_bytes_is_admitted_whole_and_exact(tmp_path, monkeypatch):
    text = "word " * 200                          # 1000 bytes: not over the limit of 1000
    m, out, q = write(tmp_path, monkeypatch, DOCS + [("edge", text, "en")], "--any-tokenizer", "--max-doc-bytes", "1000")
    assert q["left_out_docs"]["oversize"] == [] and m["doc_count"] == 6


def test_max_doc_bytes_counts_utf8_bytes_not_characters(tmp_path, monkeypatch):
    text = "पानी " * 100                          # 500 characters, 1400 bytes in UTF-8
    assert len(text) < 1000 < len(text.encode("utf-8"))
    m, out, q = write(tmp_path, monkeypatch, DOCS + [("hi-big", text, "hi")], "--any-tokenizer", "--max-doc-bytes", "1000")
    assert q["left_out_docs"]["oversize"] == [{"doc_id": "hi-big", "n_bytes": len(text.encode("utf-8"))}]


def test_v3_pa002_a_doc_can_fit_the_token_cap_and_still_exceed_the_byte_budget(tmp_path, monkeypatch):
    """V3-PA-002: the byte budget is its own reason. A 2000-byte text of about 400 tokens fits a shard of 2**26 tokens and is left out by bytes alone."""
    big = "word " * 400
    m, out, q = write(tmp_path, monkeypatch, DOCS + [("big1", big, "en")], "--any-tokenizer", "--max-doc-bytes", "1000")
    assert q["left_out_docs"]["oversize"] == [{"doc_id": "big1", "n_bytes": 2000}]
    assert q["oversize_by_reason"] == {"max_doc_bytes": 1, "shard_tokens": 0}
    assert q["policy"] == {"max_doc_bytes": 1000, "tokens_per_shard": 2 ** 26}
    assert "over the byte budget (--max-doc-bytes 1,000)" in (out / f"{m['shard_id']}.dump.md").read_text(encoding="utf-8")
    assert "1 over the byte budget, 0 longer" not in (out / f"{m['shard_id']}.dump.md").read_text(encoding="utf-8")


def test_v3_pa002_a_doc_over_the_token_cap_is_counted_apart_from_the_byte_budget(tmp_path, monkeypatch):
    m, out, q = write(tmp_path, monkeypatch, DOCS + [("long", "word " * 400, "en")], "--any-tokenizer", "--tokens", "100")
    assert [e["doc_id"] for e in q["left_out_docs"]["oversize"]] == ["long"] and "n_tokens" in q["left_out_docs"]["oversize"][0]
    assert q["oversize_by_reason"] == {"max_doc_bytes": 0, "shard_tokens": 1} and q["policy"]["max_doc_bytes"] == sw.DEFAULT_MAX_DOC_BYTES


def test_v3_pa002_the_help_does_not_claim_that_nothing_a_shard_could_hold_is_dropped():
    src = Path(sw.__file__).read_text(encoding="utf-8")
    assert "drops nothing a shard could hold" not in src and "NOT implied by --tokens" in src


def test_v3_pa003_the_encoder_gets_bounded_sub_batches_and_the_shard_is_the_same(tmp_path, monkeypatch):
    """V3-PA-003: the writer used to hold the ids of every row it had read (256) at once. It now encodes sub-batches of about ENCODE_BATCH_BYTES,
    never splitting a document, and the shard is byte for byte the one made with a single batch."""
    docs = DOCS + [(f"e{i}", f"word {i} " * 30, "en") for i in range(12)]
    calls = []
    real = sw.Tokenizer.encode_batch_fast

    def spy(self, texts, *a, **kw):
        calls.append([len(t) for t in texts])
        return real(self, texts, *a, **kw)
    monkeypatch.setattr(sw.Tokenizer, "encode_batch_fast", spy)
    m1, out1, _ = write(tmp_path / "one", monkeypatch, docs, "--any-tokenizer")
    one_call_rows = max(len(c) for c in calls)
    assert len(calls) == 1 and one_call_rows == len(docs)
    calls.clear()
    monkeypatch.setattr(sw, "ENCODE_BATCH_BYTES", 600)
    m2, out2, _ = write(tmp_path / "small", monkeypatch, docs, "--any-tokenizer")
    assert len(calls) > 3 and sum(len(c) for c in calls) == len(docs)                       # every document encoded once, none split
    assert all(sum(c) <= 600 or len(c) == 1 for c in calls), calls                          # each call within the budget, or one document alone
    assert m1["payload_sha256"] == m2["payload_sha256"] and m1["doc_count"] == m2["doc_count"] == len(docs)
    assert (out1 / m1["index_uri"]).read_bytes() == (out2 / m2["index_uri"]).read_bytes()


def test_v3_pa003_left_out_rows_between_sub_batches_keep_their_places(tmp_path, monkeypatch):
    monkeypatch.setattr(sw, "ENCODE_BATCH_BYTES", 200)
    docs = [("a", "alpha beta " * 10, "en"), ("sec", "key AKIA" + "ABCDEFGHIJKLMNOP", "en"), ("b", "gamma " * 40, "en"), ("emp", "", "en"), ("c", "delta " * 20, "en")]
    m, out, q = write(tmp_path, monkeypatch, docs, "--any-tokenizer")
    meta = pq.read_table(out / m["sample_metadata_uri"]).to_pylist()
    assert [r["doc_id"] for r in meta] == ["a", "b", "c"] and [r["input_row"] for r in meta] == [0, 2, 4]
    assert q["left_out_docs"]["secret"] == ["sec"] and q["left_out_docs"]["empty"] == ["emp"]


def test_v3_pa003_rows_per_batch_follows_the_bytes_of_the_text_column(tmp_path):
    rng = np.random.default_rng(0)
    p = tmp_path / "x.parquet"
    pq.write_table(pa.table({"text": [rng.bytes(100_000).hex() for _ in range(8)], "doc_id": [str(i) for i in range(8)]}), p, row_group_size=4)
    pf = pq.ParquetFile(p)
    avg = sum(pf.metadata.row_group(i).column(0).total_uncompressed_size for i in range(2)) // 8       # the text column is the first
    assert avg >= 200_000
    assert sw.rows_per_batch(pf, budget=3 * avg + 5) == 3 and sw.rows_per_batch(pf, budget=1) == 1 and sw.rows_per_batch(pf, budget=10 ** 12) == sw.BATCH
    small = tmp_path / "s.parquet"
    pq.write_table(pa.table({"text": [rng.bytes(50).hex() for _ in range(1000)]}), small)
    assert sw.rows_per_batch(pq.ParquetFile(small)) == sw.BATCH


# ---- V4-PA-001: the read-side batch is bounded by the densest row group and by the bytes actually read ----------------------------------
def test_v4_pa001_the_densest_row_group_decides_not_the_file_mean(tmp_path):
    p = tmp_path / "skew.parquet"
    long_rows = ["x" * 100_000] * 4                                     # one row group of long rows ...
    short_rows = ["y" * 10] * 400                                       # ... and one of short rows: the file mean is tiny
    pq.write_table(pa.table({"text": long_rows + short_rows, "doc_id": [str(i) for i in range(404)]}), p, row_group_size=4)
    pf = pq.ParquetFile(p)
    mean = sum(pf.metadata.row_group(i).column(0).total_uncompressed_size for i in range(pf.metadata.num_row_groups)) // 404
    budget = 1_000_000
    assert min(sw.BATCH, budget // max(mean, 1)) == sw.BATCH            # the old rule: 256 rows, up to 256 x 100 KB in one batch
    n = sw.rows_per_batch(pf, budget)
    dens = max(pf.metadata.row_group(i).column(0).total_uncompressed_size / pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups))
    assert n < sw.BATCH and n * dens <= budget


def test_v4_pa001_a_skewed_batch_is_cut_by_bytes_in_order_and_a_lone_long_row_stays_whole():
    rows = ["a" * 10] * 50 + ["B" * 5000] + ["c" * 10] * 50
    batch = pa.record_batch([pa.array(rows), pa.array([str(i) for i in range(len(rows))])], names=["text", "doc_id"])
    cuts = list(sw.bounded_batches([batch], budget=300))
    got = [t for b in cuts for t in b.column("text").to_pylist()]
    assert got == rows and [i for b in cuts for i in b.column("doc_id").to_pylist()] == [str(i) for i in range(len(rows))]
    assert all(sum(len(t) for t in b.column("text").to_pylist()) <= 300 or b.num_rows == 1 for b in cuts)
    assert any(b.num_rows == 1 and len(b.column("text")[0].as_py()) == 5000 for b in cuts)


def test_v4_pa001_byte_batches_never_under_count_utf8():
    texts = ["\U0001d518" * 100, "ab", "\U0001d518" * 100, "ह" * 50]            # astral (4 bytes a character) and Devanagari (3)
    for batch in sw.byte_batches(texts, list(range(len(texts))), 450):
        assert sum(len(texts[k].encode("utf-8")) for k in batch) <= 450 or len(batch) == 1


def test_v4_pa001_the_shard_is_byte_identical_whatever_the_read_budget(tmp_path, monkeypatch):
    docs = DOCS + [("long", "lorem ipsum dolor " * 400, "en")] + [(f"e{i}", f"word {i} " * 12, "en") for i in range(20)]
    m1, out1, _ = write(tmp_path / "wide", monkeypatch, docs, "--any-tokenizer")
    monkeypatch.setattr(sw, "BATCH_TEXT_BYTES", 400)
    m2, out2, _ = write(tmp_path / "tight", monkeypatch, docs, "--any-tokenizer")
    assert m1["payload_sha256"] == m2["payload_sha256"] and m1["index_sha256"] == m2["index_sha256"] and m1["doc_count"] == m2["doc_count"]
    assert (out1 / m1["index_uri"]).read_bytes() == (out2 / m2["index_uri"]).read_bytes()
