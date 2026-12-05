"""Tests for f2_part.py: F2 per part, batched, with G9's fingerprint set v3.2 pinned.

Two kinds of set:
  - a made-up set, built in a temporary folder with G9's own builder (fpset.write_benchmark, write_index) from made-up
    words. Its docs share runs of words with its items, so every kind of hit is checked: grams of each run length,
    whole short texts, a gram that two items hold, a ref in two benchmarks, a canary, ZWNJ inside a word;
  - the real v3.2 set, cut to one benchmark (gsm8k) so it loads in seconds, except the last test, which runs the command
    alone on the whole set. Its flagged docs carry G9's lab canary, taken from G9's code at run time.
The reference is always G9's code, unchanged: fpset.Fingerprints.check, and spec_v1/run_f2.py's run_file. No benchmark
text is in this file.

  python -B -m pytest -p no:cacheprovider teams/01-data-a/pipeline/tests/test_f2_part.py -q
"""
import hashlib
import json
import multiprocessing as mp
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
np = pytest.importorskip("numpy")
import pyarrow.parquet as pq

from conftest import PIPELINE
import f2_part
import f2_pool

F2_PART = PIPELINE / "f2_part.py"
SETS = PIPELINE.parents[1] / "09-evaluation" / "fingerprints"
V3_SHA = "db85c9a070ced3efe6ef9d798ca32be3133671de516083c2adef0d6106b89150"
V32_SHA = "6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c"
FPSET = f2_part.g9()  # G9's fpset.py, the reference
LAB_CANARY = FPSET.LAB_CANARY
BENCH = ("gsm8k",)
METHODS = [m for m in ("spawn", "fork") if m in mp.get_all_start_methods() and not (m == "fork" and sys.platform == "darwin")]
ZWNJ = "‌"


# ---------- a made-up set, built with G9's builder ----------

def made_up_words(rng, k):
    """k made-up words: Latin syllables, some capitalised, some Devanagari letters, some digits."""
    out = []
    for _ in range(k):
        r = rng.random()
        if r < 0.15:
            out.append("".join(rng.choice("कखगचजटडतदनपबमयरलवसह") + rng.choice(["", "ा", "ि", "ी", "ु", "े"]) for _ in range(2)))
        elif r < 0.2:
            out.append(str(rng.randint(0, 999)))
        else:
            w = "".join(rng.choice("bcdfghjklmnprstvz") + rng.choice("aeiou") for _ in range(rng.randint(1, 3)))
            out.append(w.capitalize() if rng.random() < 0.2 else w)
    return out


def build_set(folder):
    """Two made-up benchmarks. Returns (set_sha256, items: ref -> its words, the made-up canary)."""
    rng = random.Random(20261203)
    norm = FPSET.norms.get("g9-v2")
    canary = "made-up-canary:" + "".join(rng.choice("0123456789abcdef") for _ in range(24))
    shared = " ".join(made_up_words(rng, 16))  # held by an item of each benchmark
    items_a, items_b, words = [], [], {}
    for i in range(40):
        prose = " ".join(made_up_words(rng, rng.choice([9, 11, 15, 30, 60])))  # 9 and 11 words: whole short texts
        code = " ".join(made_up_words(rng, 25)) if i % 5 == 0 else None
        texts = {"prose": [prose], "code": [code] if code else []}
        if i == 3:
            texts["prose"].append(shared)
        items_a.append((f"made_a:test:{i}", texts))
        words[f"made_a:test:{i}"] = prose.split()
    for i in range(10):
        prose = " ".join(made_up_words(rng, 20))
        if i == 0:
            prose = shared
        if i == 1:  # ZWNJ inside a word: g9-v2 matches the word without it
            prose = "क" + ZWNJ + "ष " + prose
        ref = "made_a:test:7" if i == 2 else f"made_b:test:{i}"  # one ref in both benchmarks: G9 counts it as one item
        items_b.append((ref, {"prose": [prose], "code": []}))
        words.setdefault(ref, prose.split())

    def with_canary(items):
        for it in items:
            yield it
        canaries.add(canary)

    canaries = set()
    FPSET.write_benchmark(folder, "made_a", items_a, {"prose": 13, "code": 20},
                          meta={"name": "Made-up A", "tags": ["english"]}, norm=norm)
    FPSET.write_benchmark(folder, "made_b", with_canary(items_b), {"prose": 13, "code": 20},
                          meta={"name": "Made-up B", "tags": ["english"]}, canaries=canaries, norm=norm)
    return FPSET.write_index(folder, norm=norm, version="made-up"), words, canary


@pytest.fixture(scope="module")
def made_up(tmp_path_factory):
    folder = tmp_path_factory.mktemp("set")
    set_sha, words, canary = build_set(folder)
    return folder, set_sha, words, canary


def made_up_docs(words, canary, n=600, seed=5):
    """Docs of made-up words, with runs copied from the items, at random places and lengths (some too short to match)."""
    rng = random.Random(seed)
    refs = sorted(words)
    docs = [None, "", "   ", LAB_CANARY, f"x {canary} y"]
    for _ in range(n):
        parts = [" ".join(made_up_words(rng, rng.randint(0, 40)))]
        for _ in range(rng.randint(0, 3)):
            w = words[rng.choice(refs)]
            k = rng.choice([5, 8, 9, 11, 12, 13, 14, 20, len(w)])
            s = rng.randint(0, max(len(w) - k, 0))
            span = " ".join(w[s:s + k])
            if rng.random() < 0.2:
                span = span.upper()
            if rng.random() < 0.1:
                span = span + " " + span  # the same grams twice
            parts.append(span)
            parts.append(" ".join(made_up_words(rng, rng.randint(0, 10))))
        docs.append(", ".join(parts) if rng.random() < 0.5 else " ".join(parts))
    return docs


def test_the_arrays_hold_g9s_table(made_up):
    folder, _, _, _ = made_up
    ref, mine = FPSET.Fingerprints(folder), f2_part.Fingerprints(folder)
    assert mine.lengths == list(ref.owner) and mine.refs == ref.refs and mine.size == ref.size
    assert mine.canaries == ref.canaries and mine.set_sha256 == ref.set_sha256
    for n, table in ref.owner.items():
        keys = mine.keys[n]
        assert np.unique(keys).tolist() == sorted(table) and (np.diff(keys.astype(object)) >= 0).all()
        for h, o in table.items():
            a, b = np.searchsorted(keys, np.uint64(h)), np.searchsorted(keys, np.uint64(h), side="right")
            assert sorted(mine.items[n][a:b].tolist()) == sorted(o if isinstance(o, tuple) else (o,))


def test_every_doc_gets_g9s_answer(made_up):
    folder, _, words, canary = made_up
    ref, mine = FPSET.Fingerprints(folder), f2_part.Fingerprints(folder)
    docs = made_up_docs(words, canary)
    want = [ref.check(t or "") for t in docs]
    assert sum(f for f, _ in want) > 100 and sum(not f for f, _ in want) > 100  # both kinds, plenty of each
    assert {h["item"].split(":")[-1] for _, hs in want for h in hs} >= {"canary"}
    flagged, errors, hits = mine.check_batch(docs)
    assert not errors
    assert flagged.tolist() == [f for f, _ in want]
    assert hits == {i: hs for i, (f, hs) in enumerate(want) if f}
    assert [mine.check(t) for t in docs[1:]] == want[1:]  # one at a time too (None is "" in run_f2.py)


@pytest.mark.parametrize("size", [1, 7, 64])
def test_the_answer_does_not_depend_on_the_batch(made_up, size):
    folder, _, words, canary = made_up
    mine = f2_part.Fingerprints(folder)
    docs = made_up_docs(words, canary, n=200, seed=size)
    whole = mine.check_batch(docs)
    flags, hits = [], {}
    for s in range(0, len(docs), size):  # a run of words split over two docs of a batch must not match
        f, _, h = mine.check_batch(docs[s:s + size])
        flags += f.tolist()
        hits.update({s + i: v for i, v in h.items()})
    assert flags == whole[0].tolist() and hits == whole[2]


@pytest.mark.parametrize("words", [1, 13, 500])
def test_the_answer_does_not_depend_on_the_chunks(made_up, monkeypatch, words):
    """A batch is hashed in chunks of about CHUNK_WORDS words; a chunk boundary never splits a doc's grams."""
    folder, _, words_of, canary = made_up
    mine = f2_part.Fingerprints(folder)
    docs = made_up_docs(words_of, canary, n=200, seed=words)
    whole = mine.check_batch(docs)
    monkeypatch.setattr(f2_part, "CHUNK_WORDS", words)
    small = mine.check_batch(docs)
    assert small[0].tolist() == whole[0].tolist() and small[2] == whole[2] and whole[0].sum() > 50


def test_every_hash_of_the_set_passes_the_filter(made_up):
    folder, _, _, _ = made_up
    mine = f2_part.Fingerprints(folder)
    shift = np.uint64(64 - f2_part.FILTER_BITS)
    for n in mine.lengths:
        top = mine.keys[n] >> shift
        bits = (mine.filter[(top >> np.uint64(3)).astype(np.int64)] >> (top & np.uint64(7)).astype(np.uint8)) & 1
        assert bits.all()


def test_a_run_across_two_docs_is_not_a_match(made_up):
    folder, _, words, _ = made_up
    mine = f2_part.Fingerprints(folder)
    w = next(w for w in words.values() if len(w) >= 30)
    one = " ".join(w[:20])
    assert mine.check(one)[0]
    halves = [" ".join(w[:6]), " ".join(w[6:12])]  # 12 words in all, each doc too short alone
    assert mine.check_batch(halves)[0].tolist() == [False, False]


def write_part(path, docs):
    rows = [{"doc_id": f"d{i:05d}", "text": t, "pack_id": "made-up"} for i, t in enumerate(docs)]
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def test_run_file_writes_what_run_f2_writes(tmp_path, made_up):
    """Over 2,000 docs, so three row groups: the same Parquet bytes, the same report but for the code's sha256."""
    folder, _, words, canary = made_up
    docs = made_up_docs(words, canary, n=2300, seed=11)
    src = tmp_path / "in" / "part-00000.parquet"
    write_part(src, docs)
    run_f2 = f2_pool.load_run_f2()  # spec_v1/run_f2.py, unchanged
    want = run_f2.run_file(src, tmp_path / "ref" / src.name, FPSET.Fingerprints(folder), "ref")
    got = f2_part.run_file(src, tmp_path / "mine" / src.name, f2_part.Fingerprints(folder), "mine")
    assert (tmp_path / "mine" / src.name).read_bytes() == (tmp_path / "ref" / src.name).read_bytes()
    assert want["dropped_by_f2"] > 1000 and want["kept"] > 900  # plenty of both, over three row groups
    drop = ("seconds", "run_f2_py_sha256", "output_sha256")
    assert {k: v for k, v in got.items() if k not in drop} == {k: v for k, v in want.items() if k not in drop}
    assert got["output_sha256"] == want["output_sha256"] == f2_part.sha256(tmp_path / "ref" / src.name)


def test_check_part_keeps_what_run_file_keeps(tmp_path, made_up):
    folder, _, words, canary = made_up
    fp = f2_part.Fingerprints(folder)
    docs = made_up_docs(words, canary, n=1500, seed=13)
    src = tmp_path / "part.parquet"
    write_part(src, docs)
    report = f2_part.run_file(src, tmp_path / "out" / src.name, fp, "x")
    for batch in (f2_part.BATCH, 333):
        kept, mem = f2_part.check_part(pq.read_table(src), fp, batch=batch, pinned=False)
        assert kept.equals(pq.read_table(tmp_path / "out" / src.name)) and mem["set_version"] == "made-up"
        assert {k: mem[k] for k in ("set_sha256", "rows", "kept", "dropped_by_f2", "errors", "dropped")} == \
               {k: report[k] for k in ("set_sha256", "rows", "kept", "dropped_by_f2", "errors", "dropped")}


def test_check_part_refuses_a_set_that_is_not_the_whole_pin(made_up):
    table = pa.Table.from_pylist([{"doc_id": "a", "text": "plain made-up text"}])
    with pytest.raises(ValueError, match="not the whole pinned v32"):
        f2_part.check_part(table, f2_part.Fingerprints(made_up[0]))  # another set
    partial = f2_part.fingerprints(BENCH)  # v3.2 itself, but one benchmark of 39
    with pytest.raises(ValueError, match="1 of 39 benchmarks"):
        f2_part.check_part(table, partial)
    kept, report = f2_part.check_part(table, partial, pinned=False)
    assert (report["set_version"], report["set_sha256"], kept.num_rows) == ("v32", V32_SHA, 1)


def test_a_string_view_column_gets_the_same_answers(made_up):
    """A string_view text column (polars writes them) is cast for the canary pass; the answers do not change."""
    folder, _, words, canary = made_up
    mine = f2_part.Fingerprints(folder)
    docs = made_up_docs(words, canary, n=200, seed=37)
    want = mine.check_batch(docs)
    got = mine.check_batch(pa.array(docs, pa.string_view()))
    assert got[0].tolist() == want[0].tolist() and got[2] == want[2] and want[0].sum() > 50
    table = pa.table({"doc_id": [f"d{i}" for i in range(len(docs))], "text": pa.array(docs, pa.string_view())})
    kept, report = f2_part.check_part(table, mine, pinned=False)
    assert report["dropped_by_f2"] == int(want[0].sum()) and kept.num_rows == len(docs) - int(want[0].sum())
    assert kept.schema.field("text").type == pa.large_string()  # pyarrow cannot filter string_view rows


def test_a_changed_normalizer_file_turns_the_token_cache_off(made_up, monkeypatch, capsys):
    """The token cache copies the loop of G9's g9-v2 words. If either normalizer file changes, G9's own
    words_with_offsets is used, and the answers stay G9's."""
    folder, _, words, canary = made_up
    monkeypatch.setitem(f2_part.NORMALIZE_SHA256, "normalize.py", "0" * 64)
    mine = f2_part.Fingerprints(folder)
    assert mine.words == mine.norm.words_with_offsets and "normalize.py has changed" in mine.words_note
    assert "G9's own words_with_offsets is used" in capsys.readouterr().err
    ref = FPSET.Fingerprints(folder)
    docs = made_up_docs(words, canary, n=200, seed=41)
    flagged, _, hits = mine.check_batch(docs)
    want = [ref.check(t or "") for t in docs]
    assert flagged.tolist() == [f for f, _ in want] and hits == {i: hs for i, (f, hs) in enumerate(want) if f}
    monkeypatch.undo()
    assert f2_part.Fingerprints(folder).words_note == "token cache"


def test_the_set_is_checked_by_team_9s_verify_set(made_up, monkeypatch):
    folder = made_up[0]
    calls, real = [], FPSET.verify_set
    monkeypatch.setattr(FPSET, "verify_set", lambda d, expect_sha256=None: calls.append((Path(d), expect_sha256)) or
                        real(d, expect_sha256=expect_sha256))
    f2_part.Fingerprints(folder)
    f2_part.Fingerprints(SETS / "v32", list(BENCH), expect_sha256=V32_SHA)
    assert calls == [(folder, None), (SETS / "v32", V32_SHA)]
    with pytest.raises(ValueError, match="not the pinned"):
        f2_part.Fingerprints(folder, expect_sha256=V32_SHA)


def test_the_pins_of_both_teams_must_agree(monkeypatch):
    mod = f2_pool.load_run_f2(F2_PART)  # a fresh load, with its own fpset and its own cache
    monkeypatch.setitem(mod.g9().PINS, "v32", "0" * 64)
    with pytest.raises(ValueError, match="the two teams' pins must agree"):
        mod.fingerprints(BENCH)


# ---------- named boundaries, on a set of one item ----------

@pytest.fixture(scope="module")
def boundary(tmp_path_factory):
    """One made-up item: 30 prose words (run length 13) and 30 code tokens (run length 20). The words are 4 to 6
    letters, so no build-time gram filter applies, and none contains x or q, so the padding words below never match."""
    rng = random.Random(77)

    def words(k):
        return ["".join(rng.choice("bcdfghjklmnprstvz") + rng.choice("aeiou") for _ in range(rng.randint(2, 3)))
                for _ in range(k)]

    prose, code = words(30), words(30)
    folder = tmp_path_factory.mktemp("boundary")
    norm = FPSET.norms.get("g9-v2")
    FPSET.write_benchmark(folder, "bound", [("bound:test:0", {"prose": [" ".join(prose)], "code": [" ".join(code)]})],
                          {"prose": 13, "code": 20}, meta={"name": "Boundary", "tags": ["english"]}, norm=norm)
    FPSET.write_index(folder, norm=norm, version="boundary")
    return f2_part.Fingerprints(folder), FPSET.Fingerprints(folder), prose, code


@pytest.mark.parametrize("length,flagged", [(13, True), (12, False)])
def test_a_run_of_prose_words_is_flagged_from_13_words(boundary, length, flagged):
    mine, ref, prose, _ = boundary
    text = "xq yq " + " ".join(prose[5:5 + length]) + " yq xq"
    assert mine.check(text)[0] is flagged and mine.check(text) == ref.check(text)


def test_one_word_changed_in_a_run_of_13_is_not_flagged(boundary):
    mine, ref, prose, _ = boundary
    run = prose[5:18]
    assert mine.check(" ".join(run))[0]
    run[6] = "xqxq"
    assert mine.check(" ".join(run)) == ref.check(" ".join(run)) == (False, [])


@pytest.mark.parametrize("length,flagged", [(20, True), (19, False)])
def test_a_run_of_code_tokens_is_flagged_from_20_tokens(boundary, length, flagged):
    mine, ref, _, code = boundary
    text = "xq " + " ".join(code[3:3 + length]) + " yq"
    assert mine.check(text)[0] is flagged and mine.check(text) == ref.check(text)


# ---------- reusing a part done before ----------

@pytest.fixture
def one_part(tmp_path, made_up):
    folder, _, words, canary = made_up
    src = tmp_path / "in" / "part-00000.parquet"
    write_part(src, made_up_docs(words, canary, n=300, seed=29))
    return f2_part.Fingerprints(folder), src, tmp_path / "out" / src.name


def run_part(one_part, code, capsys):
    """run_file on the part with this code sha256: (the report, what it printed to stderr)."""
    fp, src, dst = one_part
    report = f2_part.run_file(src, dst, fp, code)
    return report, capsys.readouterr().err


def report_of(dst):
    return json.loads(dst.with_name(dst.name + ".f2.json").read_text(encoding="utf-8"))


def test_a_part_done_before_by_the_same_code_is_reused(one_part, capsys):
    _, _, dst = one_part
    first, _ = run_part(one_part, "code-a", capsys)
    written = dst.stat().st_mtime_ns
    again, err = run_part(one_part, "code-a", capsys)
    assert "done before, skipped" in err and again == first and dst.stat().st_mtime_ns == written


def test_a_part_written_by_other_code_is_done_again(one_part, capsys):
    _, _, dst = one_part
    first, _ = run_part(one_part, "code-a", capsys)
    again, err = run_part(one_part, "code-b", capsys)
    assert "not reused (written by other code)" in err
    assert again["run_f2_py_sha256"] == "code-b" and report_of(dst) == again
    same = lambda r: {k: v for k, v in r.items() if k not in ("seconds", "run_f2_py_sha256")}
    assert same(again) == same(first)


@pytest.mark.parametrize("damage", ["one byte changed", "cut short", "removed"])
def test_a_damaged_output_is_done_again(one_part, capsys, damage):
    _, _, dst = one_part
    first, _ = run_part(one_part, "code-a", capsys)
    good = dst.read_bytes()
    if damage == "one byte changed":
        changed = bytearray(good)
        changed[len(changed) // 2] ^= 0xFF
        dst.write_bytes(bytes(changed))
    elif damage == "cut short":
        dst.write_bytes(good[:len(good) // 2])
    else:
        dst.unlink()
    again, err = run_part(one_part, "code-a", capsys)
    why = "no output" if damage == "removed" else "the output's sha256 is not the report's"
    assert f"not reused ({why})" in err
    assert dst.read_bytes() == good and again["output_sha256"] == first["output_sha256"] and report_of(dst) == again


@pytest.mark.parametrize("text", ["{ not json", "[]", ""])
def test_an_unreadable_report_is_done_again(one_part, capsys, text):
    _, _, dst = one_part
    first, _ = run_part(one_part, "code-a", capsys)
    good = dst.read_bytes()
    dst.with_name(dst.name + ".f2.json").write_text(text, encoding="utf-8")
    again, err = run_part(one_part, "code-a", capsys)
    assert "not reused (the report cannot be read)" in err
    assert dst.read_bytes() == good and report_of(dst) == again and again["dropped"] == first["dropped"]


def test_another_input_or_set_is_done_again(one_part, capsys, made_up):
    fp, src, dst = one_part
    run_part(one_part, "code-a", capsys)
    report = report_of(dst)
    report["set_sha256"] = "0" * 64
    dst.with_name(dst.name + ".f2.json").write_text(json.dumps(report), encoding="utf-8")
    _, err = run_part(one_part, "code-a", capsys)
    assert "not reused (another fingerprint set)" in err
    write_part(src, made_up_docs(made_up[2], made_up[3], n=120, seed=31))
    again, err = run_part(one_part, "code-a", capsys)
    assert "not reused (another input)" in err and again["rows"] == 125 and report_of(dst) == again


def test_a_doc_whose_check_raises_is_kept_out_and_reported_as_run_f2_does(tmp_path, made_up, monkeypatch):
    folder, _, words, canary = made_up

    def raising(real):
        def words_with_offsets(text):
            if "RAISE-ME" in text:
                raise RuntimeError("made-up failure")
            return real(text)
        return words_with_offsets

    ref, mine = FPSET.Fingerprints(folder), f2_part.Fingerprints(folder)
    monkeypatch.setattr(ref.norm, "words_with_offsets", raising(ref.norm.words_with_offsets))
    monkeypatch.setattr(mine, "words", raising(mine.words))
    docs = made_up_docs(words, canary, n=300, seed=17)
    docs[10] = "RAISE-ME " + LAB_CANARY  # would be flagged, but G9 raises first
    docs[20] = "RAISE-ME plain"
    src = tmp_path / "part.parquet"
    write_part(src, docs)
    run_f2 = f2_pool.load_run_f2()
    want = run_f2.run_file(src, tmp_path / "ref" / src.name, ref, "c")
    got = f2_part.run_file(src, tmp_path / "mine" / src.name, mine, "c")
    assert got["errors"] == want["errors"] == [["d00010", "RuntimeError"], ["d00020", "RuntimeError"]]
    assert got["dropped"] == want["dropped"] and got["kept"] == want["kept"]
    assert (tmp_path / "mine" / src.name).read_bytes() == (tmp_path / "ref" / src.name).read_bytes()
    with pytest.raises(RuntimeError):
        mine.check("RAISE-ME")


TRICKY = [
    "½ ﬁ Ⅻ ² x²", "co­operate zero​width ﻿bom", "क्‍ष क‌ष ‌ ‍", "தமிழ் বাংলা ગુજરાતી",
    "İstanbul STRASSE straße ǅ", "١٢٣ ४५६ 7_8 a_b __init__", "́alone é é", "emoji 🙂 x🙂y", "https://ex.am/p?q=1&r=2",
    "don't l'été", "‪embedded‬ ⁦isolate⁩", "", "   ", "a" * 300, "word " * 50,
]


def test_the_cached_words_are_g9s_words(made_up):
    """f2_part caches each raw token's words for g9-v2: the (word, offset) pairs must be the normalizer's, exactly."""
    folder, _, words, canary = made_up
    mine = f2_part.Fingerprints(folder)
    assert mine.words is not mine.norm.words_with_offsets  # the cached path is in use
    texts = TRICKY + [" ".join(TRICKY)] + [t for t in made_up_docs(words, canary, n=300, seed=23) if t]
    for t in texts + texts:  # twice: the second time from the cache
        assert mine.words(t) == mine.norm.words_with_offsets(t)


def test_a_changed_set_file_is_refused(tmp_path, made_up):
    folder, _, _, _ = made_up
    copy = tmp_path / "copy"
    shutil.copytree(folder, copy)
    tsv = next(copy.glob("made_a/n13-*.tsv"))
    tsv.write_bytes(tsv.read_bytes() + b"\n")  # one byte more: SHA256SUMS no longer matches
    with pytest.raises(ValueError, match="does not match SHA256SUMS"):
        f2_part.Fingerprints(copy)


# ---------- the real set, v3.2 ----------

def set_sha256(folder):
    """As fpset.py and run_f2.py compute it."""
    return hashlib.sha256((folder / "SHA256SUMS").read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def test_the_pin_is_v32():
    mod = f2_pool.load_run_f2(F2_PART)  # as f2_pool.py loads a --script
    assert (mod.SET, mod.SET_SHA256) == (f2_part.SET, f2_part.SET_SHA256) == ("v32", V32_SHA)
    assert set_sha256(SETS / "v32") == V32_SHA
    assert json.loads((SETS / "v32" / "MANIFEST.json").read_text(encoding="utf-8"))["set_sha256"] == V32_SHA
    f2_pool.check_pin(mod)  # the pool's check before any worker starts


def test_the_pin_is_team_9s_production_pin():
    """Team 9's fpset.py names the production F2 set and its pin (R3, #1307): both teams check against the same hash."""
    assert FPSET.PRODUCTION_VERSION == f2_part.SET and FPSET.PINS[f2_part.SET] == f2_part.SET_SHA256


@pytest.mark.parametrize("other", ["v3", "v31"])
def test_another_set_is_refused(monkeypatch, other):
    monkeypatch.setenv("F2_FINGERPRINTS", str(SETS / other))
    mod = f2_pool.load_run_f2(F2_PART)  # a fresh load: fingerprints() is cached per load
    with pytest.raises(f2_pool.Stop, match=f"not the pinned {V32_SHA}"):
        f2_pool.check_pin(mod)
    with pytest.raises(ValueError, match=f"not the pinned {V32_SHA}"):
        mod.fingerprints(BENCH)


def docs(pack, n, flagged=()):
    return [{"doc_id": f"{pack}-{i}", "text": (f"text {i} {LAB_CANARY} more" if i in flagged else f"plain text {i} of {pack}"),
             "pack_id": pack} for i in range(n)]


@pytest.fixture
def deduped(tmp_path):
    """<deduped>/train with 2 packs and 4 parts of different sizes, three flagged docs."""
    root = tmp_path / "deduped" / "train"
    parts = {"code-go/part-00000.parquet": docs("code-go", 40, {3}), "code-go/part-00001.parquet": docs("code-go", 7),
             "en-dclm/part-00000.parquet": docs("en-dclm", 120, {0, 99}), "en-dclm/part-00001.parquet": docs("en-dclm", 1)}
    for rel, rows in parts.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), root / rel)
    return root


def snapshot(folder):
    """{relative path: bytes} for the Parquet parts, and {relative path: report without seconds and code sha256}."""
    parts, reports = {}, {}
    for f in sorted(folder.rglob("*")):
        rel = f.relative_to(folder).as_posix()
        if f.suffix == ".parquet":
            parts[rel] = f.read_bytes()
        elif f.name.endswith(".f2.json"):
            r = json.loads(f.read_text(encoding="utf-8"))
            r.pop("seconds")
            r.pop("run_f2_py_sha256")
            reports[rel] = r
    return parts, reports


def g9_at_v32():
    """spec_v1/run_f2.py with its pin set to v3.2 in memory: G9's own check on the same set."""
    mod = f2_pool.load_run_f2()
    mod.SET, mod.SET_SHA256 = "v32", V32_SHA
    return mod


@pytest.mark.parametrize("workers,method", [(1, None)] + [(3, m) for m in METHODS])
def test_the_pool_with_f2_part_writes_what_run_f2_writes_with_v32(tmp_path, deduped, workers, method):
    ref = g9_at_v32()
    fp = ref.fingerprints(BENCH)
    for f in sorted(deduped.rglob("*.parquet")):
        ref.run_file(f, tmp_path / "ref" / f.relative_to(deduped), fp, "ref")
    summary, pool = f2_pool.run([deduped], tmp_path / "pool", workers=workers, start=method, benchmarks=BENCH,
                                script=F2_PART, log=lambda m: None)
    assert snapshot(tmp_path / "pool") == snapshot(tmp_path / "ref")
    assert (summary["rows"], summary["kept"], summary["dropped_by_f2"], summary["errors"]) == (168, 165, 3, 0)
    assert (summary["set_sha256"], summary["run_f2_py_sha256"]) == (V32_SHA, f2_part.sha256(F2_PART))
    assert pool["start_method"] == (method or "in-process")


def run_alone(deduped, out, *extra, **env):
    return subprocess.run([sys.executable, "-I", "-B", str(F2_PART), "--inputs", str(deduped), "--out", str(out), *extra],
                          capture_output=True, text=True, env={**os.environ, **env})


def test_alone_it_refuses_overlap_before_loading(deduped):
    p = run_alone(deduped, deduped / "final")
    assert p.returncode == 1 and "overlap" in p.stderr and not (deduped / "final").exists()


def test_alone_it_refuses_another_set_before_writing(tmp_path, deduped):
    p = run_alone(deduped, tmp_path / "out", F2_FINGERPRINTS=str(SETS / "v3"))
    assert p.returncode == 1 and f"not the pinned {V32_SHA}" in p.stderr and not (tmp_path / "out").exists()


def test_alone_it_runs_f2_on_the_whole_v32_set(tmp_path, deduped):
    """The command as run_pipeline.py runs it without the pool: the whole v3.2 set."""
    p = run_alone(deduped, tmp_path / "out")
    assert p.returncode == 0, p.stderr[-2000:]
    summary = json.loads((tmp_path / "out" / "f2_summary.json").read_text(encoding="utf-8"))
    assert (summary["rows"], summary["kept"], summary["dropped_by_f2"], summary["errors"]) == (168, 165, 3, 0)
    assert (summary["set_sha256"], summary["run_f2_py_sha256"]) == (V32_SHA, f2_part.sha256(F2_PART))
    kept = set(pq.read_table(tmp_path / "out" / "en-dclm" / "part-00000.parquet").column("doc_id").to_pylist())
    assert kept == {f"en-dclm-{i}" for i in range(120)} - {"en-dclm-0", "en-dclm-99"}
    assert LAB_CANARY not in (tmp_path / "out" / "f2_summary.json").read_text(encoding="utf-8")


def test_alone_with_workers_writes_what_one_process_writes(tmp_path, deduped):
    """--workers 2 starts f2_pool's workers (spawn on macOS and Windows, fork on Linux); each must import f2_pool."""
    one, two = run_alone(deduped, tmp_path / "one"), run_alone(deduped, tmp_path / "two", "--workers", "2")
    assert one.returncode == 0 and two.returncode == 0, two.stderr[-2000:]
    assert json.loads(two.stdout)["pool"]["workers"] == 2
    assert snapshot(tmp_path / "two") == snapshot(tmp_path / "one")
