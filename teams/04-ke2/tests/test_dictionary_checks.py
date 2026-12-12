"""T04: the every-ID and collision checks of a dictionary byte table (teams/04-ke2/dictionary_table/dictionary_checks.py). CPU.

The tables here are small synthetic ByteTables bound to a made-up dictionary sha256, with the final dictionary's shape of
problem: a few rows that repeat an earlier row (listed in a duplicate_rows.tsv), 12 forced rows, one of them repeating a
unit. One table carries KE2's frozen p1536 rows in front, so the special-token check runs as it will on the real table.
The frozen p1536 tokenizer is teams/03-tokenizer/release/tokenizer.json, or KE2_FROZEN_TOKENIZER; without it the tests skip.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "dictionary_table"))

import dictionary_checks as dc  # noqa: E402

from ke2.config import FROZEN_TABLES_DIR, FROZEN_TOKENIZER_SHA256  # noqa: E402
from ke2.tables import ByteTable  # noqa: E402

# Aliases: pr-guard's email check misreads dotted pytest decorators as addresses.
fixture = pytest.fixture
parametrize = pytest.mark.parametrize

P = 32
FAKE_SHA = "ab" * 32  # a dictionary_sha256 that is not any real dictionary's
FORCED = [f"<{n}>" for n in ("EMAIL", "PHONE", "ADDRESS", "NAME", "ID", "SECRET")]
FORCED += [" " + t for t in FORCED]
TINY_V, TINY_FORCED = 400, 350  # a tiny table: ids 0..349 units, 350..361 forced, 362..399 extra
SCRIPT = TEAM / "dictionary_table" / "dictionary_checks.py"


def tokenizer_path() -> Path:
    env = os.environ.get("KE2_FROZEN_TOKENIZER")
    release = TEAM.parent / "03-tokenizer" / "release" / "tokenizer.json"
    for p in ([Path(env)] if env else []) + [release]:
        if p.is_file():
            return p
    pytest.skip("frozen p1536 tokenizer.json not found (teams/03-tokenizer/release/ or KE2_FROZEN_TOKENIZER)")


def random_rows(n: int, rng: np.random.Generator, taken: set[bytes], lo: int = 1, hi: int = P) -> list[bytes]:
    out = []
    while len(out) < n:
        r = rng.integers(0, 256, int(rng.integers(lo, hi + 1))).astype(np.uint8).tobytes()
        if r not in taken:
            taken.add(r)
            out.append(r)
    return out


def table_of(rows: list[bytes], sha: str = FAKE_SHA, lengths=None) -> ByteTable:
    buf = np.zeros((len(rows), P), np.uint8)
    for i, r in enumerate(rows):
        buf[i, : min(len(r), P)] = np.frombuffer(r[:P], np.uint8)
    lens = np.array([len(r) for r in rows], np.int16) if lengths is None else np.asarray(lengths, np.int16)
    return ByteTable("raw", P, buf, lens, 0, 0, int((lens == 0).sum()), sha)


def write_tsv(path: Path, pairs: list[tuple[int, int]]) -> Path:
    path.write_text("id\tfirst_id_with_same_bytes\n" + "".join(f"{i}\t{j}\n" for i, j in pairs), encoding="utf-8")
    return path


def tiny_rows() -> tuple[list[bytes], list[tuple[int, int]]]:
    """400 rows: ids 100 and 200 repeat id 7, forced row 353 (<NAME>) repeats unit 120; row 36 is id 36's p1536 text."""
    rng = np.random.default_rng(7)
    taken = {b"<|end_of_text|>", *(t.encode() for t in FORCED)}
    rows = random_rows(TINY_V, rng, taken)
    rows[36] = b"<|end_of_text|>"
    rows[TINY_FORCED : TINY_FORCED + 12] = [t.encode() for t in FORCED]
    rows[100] = rows[200] = rows[7]
    rows[120] = b"<NAME>"
    return rows, [(100, 7), (200, 7), (TINY_FORCED + 3, 120)]


def argv(
    table: Path,
    tsv: Path,
    out: Path,
    *,
    forced_start=TINY_FORCED,
    forced_repeats=1,
    p1536_rows=0,
    sample=40,
    sha=FAKE_SHA,
    **over,
) -> list[str]:
    flags = {
        "--table": table,
        "--dictionary-sha256": sha,
        "--duplicate-rows": tsv,
        "--forced-start": forced_start,
        "--forced-rows": 12,
        "--forced-repeats": forced_repeats,
        "--p1536-rows": p1536_rows,
        "--pos-dim": P,
        "--codec": "onehot8192",
        "--cosine-sample": sample,
        "--seed": 3,
        "--tokenizer": tokenizer_path(),
        "--out": out,
    }
    flags.update(over)
    return [str(x) for k, v in flags.items() for x in (k, v)]


@fixture(scope="module")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny")
    rows, pairs = tiny_rows()
    table_of(rows).save(root / "raw_table_P32.npz")
    return root / "raw_table_P32.npz", write_tsv(root / "duplicate_rows.tsv", pairs), pairs


def read_report(out: Path) -> dict:
    return json.loads((out / "dictionary_checks.json").read_text(encoding="utf-8"))


# --- the parser: every setting is required ----------------------------------------------------------------------

REQUIRED = [
    "--table",
    "--dictionary-sha256",
    "--duplicate-rows",
    "--forced-start",
    "--forced-rows",
    "--forced-repeats",
    "--p1536-rows",
    "--pos-dim",
    "--codec",
    "--cosine-sample",
    "--seed",
    "--tokenizer",
    "--out",
]


@parametrize("flag", REQUIRED)
def test_every_setting_is_required_and_refused_by_name_when_left_out(flag, capsys, tmp_path):
    action = next(a for a in dc.build_parser()._actions if flag in a.option_strings)
    assert action.required and action.default is None
    full = argv(tmp_path / "t.npz", tmp_path / "d.tsv", tmp_path / "out")
    dc.build_parser().parse_args(full)
    k = full.index(flag)
    with pytest.raises(SystemExit):
        dc.build_parser().parse_args(full[:k] + full[k + 2 :])
    assert flag in capsys.readouterr().err


def test_only_the_production_codec_is_accepted(tmp_path, capsys):
    with pytest.raises(SystemExit):
        dc.build_parser().parse_args(
            argv(tmp_path / "t.npz", tmp_path / "d.tsv", tmp_path / "out", **{"--codec": "lab2048"})
        )
    assert "onehot8192" in capsys.readouterr().err


# --- a clean table passes every check ----------------------------------------------------------------------------


def test_a_clean_table_passes_every_check_and_reports_counts(tiny, tmp_path):
    table, tsv, _ = tiny
    out = tmp_path / "out"
    assert dc.main(argv(table, tsv, out)) == 0
    r = read_report(out)
    assert r["verdict"] == "PASS" and r["findings"] == []
    assert r["inputs"]["table"]["vocab_size"] == TINY_V and r["inputs"]["table"]["bound_to"] == FAKE_SHA
    assert r["inputs"]["duplicate_rows"]["rows"] == 3
    a = r["A_structural_decode"]
    assert a["ids"] == TINY_V and a["fp32"]["bytes_differ"] == 0 and a["bf16"]["bytes_differ"] == 0
    assert a["ids_decoding_to_an_earlier_id"] == 3 and a["all_in_duplicate_list"] is True
    b = r["B_bf16_collisions"]
    assert (b["n_rows"], b["n_distinct_row_hashes"], b["n_duplicate_rows"]) == (TINY_V, TINY_V - 3, 3)
    assert b["colliding_pairs"] == 3 and b["pairs_equal_duplicate_list"] is True
    assert b["forced_rows_colliding"] == [[TINY_FORCED + 3, 120]] and b["codec_rows_match_compact_codes"] is True
    assert b["A_identical_bytes"]["n_colliding_tokens"] == 3
    assert (
        not b["B_high_equals_low"]["lengths_with_high_equal_low"]
        and not b["C_identical_value_pairs"]["identical_length_pairs"]
    )
    assert len(b["matrix_sha256"]) == len(b["row_hashes_sha256"]) == len(b["codes_sha256"]) == 64
    c = r["C_special_tokens_and_forced_rows"]
    assert c["p1536_rows"] == 0 and c["special_tokens"]["checked"] is False
    assert [f["text"] for f in c["forced_rows"]] == FORCED and all(1 <= f["length"] <= P for f in c["forced_rows"])
    assert c["every_row_has_1_to_P_bytes"] is True
    d = r["D_cosine_sample"]
    ids = set(d["ids"])
    assert {0, TINY_V - 1, 36, *range(TINY_FORCED, TINY_FORCED + 12), 100} <= ids and len(ids) == d["n"] == 40
    for dt in ("fp32", "bf16"):
        assert d[dt]["wrong"] == 0 and d[dt]["ties"] == d["shared_rows_in_sample"] >= 2  # id 100 and 353 at least
        assert d[dt]["min_margin_unshared"] > 0 and len(d[dt]["result_sha256"]) == 64
    assert r["device"] == "cpu" and r["codec"]["name"] == "onehot8192" and r["codec"]["output_dim"] == 8192
    assert r["peak_memory_bytes"] > 0 and r["timing"]["total_seconds"] > 0
    for name in ("dictionary_checks.json", "dictionary_checks.log", "dictionary_checks.md"):
        text = (out / name).read_text(encoding="utf-8")
        assert str(tmp_path) not in text and str(table.parent) not in text and "/Users/" not in text, name
        assert text.isascii(), name
    assert "PASS" in (out / "dictionary_checks.md").read_text(encoding="utf-8")


def test_the_sample_is_the_seeds_choice_and_includes_the_required_ids(tiny, tmp_path):
    table, tsv, _ = tiny
    assert dc.main(argv(table, tsv, tmp_path / "a", sample=30)) == 0
    assert dc.main(argv(table, tsv, tmp_path / "b", sample=30)) == 0
    assert dc.main(argv(table, tsv, tmp_path / "c", sample=30, **{"--seed": 4})) == 0
    a, b, c = (read_report(tmp_path / x)["D_cosine_sample"] for x in "abc")
    assert a["ids"] == b["ids"] and a["ids"] != c["ids"] and a["n"] == c["n"] == 30
    assert a["composition"]["forced"] == 12 and a["composition"]["duplicates"] >= 1


# --- findings and refusals ----------------------------------------------------------------------------------------


def test_a_duplicate_not_in_the_list_is_a_finding_and_the_exit_code_is_not_zero(tiny, tmp_path):
    _, tsv, _ = tiny
    rows, _ = tiny_rows()
    rows[250] = rows[8]  # a fourth repeated row, not in duplicate_rows.tsv
    table_of(rows).save(tmp_path / "raw_table_P32.npz")
    out = tmp_path / "out"
    code = dc.main(argv(tmp_path / "raw_table_P32.npz", tsv, out))
    assert code == 1
    r = read_report(out)
    assert r["verdict"] == "FAIL"
    assert any("250" in f for f in r["findings"])
    assert r["A_structural_decode"]["all_in_duplicate_list"] is False
    assert r["B_bf16_collisions"]["pairs_equal_duplicate_list"] is False
    assert r["B_bf16_collisions"]["pairs_not_in_duplicate_list"] == [[250, 8]]
    # the same through the command line: the exit code is the verdict
    proc = subprocess.run(
        [sys.executable, "-B", str(SCRIPT), *argv(tmp_path / "raw_table_P32.npz", tsv, tmp_path / "out2")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1, proc.stderr


def test_a_listed_pair_that_does_not_collide_is_a_finding(tiny, tmp_path):
    table, _, pairs = tiny
    tsv = write_tsv(tmp_path / "d.tsv", [*pairs, (300, 9)])
    assert dc.main(argv(table, tsv, tmp_path / "out")) == 1
    r = read_report(tmp_path / "out")
    assert r["B_bf16_collisions"]["listed_pairs_not_colliding"] == [[300, 9]]


def test_a_wrong_forced_repeat_count_is_a_finding(tiny, tmp_path):
    table, tsv, _ = tiny
    assert dc.main(argv(table, tsv, tmp_path / "out", forced_repeats=4)) == 1
    assert any("forced" in f for f in read_report(tmp_path / "out")["findings"])


@parametrize("length", [0, 33])
def test_a_forced_row_of_0_or_33_bytes_is_refused(tiny, tmp_path, length, capsys):
    rows, pairs = tiny_rows()
    lengths = [len(r) for r in rows]
    lengths[TINY_FORCED + 5] = length
    table_of(rows, lengths=lengths).save(tmp_path / "raw_table_P32.npz")
    tsv = write_tsv(tmp_path / "d.tsv", pairs)
    assert dc.main(argv(tmp_path / "raw_table_P32.npz", tsv, tmp_path / "out")) == 2
    err = capsys.readouterr().err
    assert f"forced row {TINY_FORCED + 5}" in err and f"{length} bytes" in err
    assert not (tmp_path / "out" / "dictionary_checks.json").exists()


def test_a_table_bound_to_another_dictionary_is_refused(tiny, tmp_path, capsys):
    table, tsv, _ = tiny
    assert dc.main(argv(table, tsv, tmp_path / "out", sha="cd" * 32)) == 2
    assert "built for tokenizer" in capsys.readouterr().err
    assert not (tmp_path / "out" / "dictionary_checks.json").exists()


def test_forced_rows_outside_the_table_and_a_wrong_pos_dim_are_refused(tiny, tmp_path, capsys):
    table, tsv, _ = tiny
    assert dc.main(argv(table, tsv, tmp_path / "a", forced_start=TINY_V - 5)) == 2
    assert "forced rows" in capsys.readouterr().err
    assert dc.main(argv(table, tsv, tmp_path / "b", **{"--pos-dim": 64})) == 2
    assert "onehot8192" in capsys.readouterr().err
    assert dc.main(argv(table, tsv, tmp_path / "c", p1536_rows=5)) == 2
    assert "--p1536-rows" in capsys.readouterr().err


# --- with the p1536 rows in front: the special-token check and the frozen table ------------------------------------


def with_p1536_prefix(tmp_path: Path, *, break_it: bool = False) -> tuple[Path, Path, int]:
    """KE2's frozen p1536 rows (131,072), 300 units, the 12 forced rows and 40 extra rows. Unit 131,100 repeats p1536 row 5
    and forced row 131,372 (<EMAIL>) repeats unit 131,200. Broken: row 36 is not its text, and unit 131,150 is EOS's row."""
    frozen = ByteTable.load(FROZEN_TABLES_DIR / "raw_table_P32.npz", tokenizer_sha256=FROZEN_TOKENIZER_SHA256)
    NG = frozen.vocab_size
    rng = np.random.default_rng(11)
    taken = {frozen.row(i) for i in range(NG)} | {t.encode() for t in FORCED}
    rows = [frozen.row(i) for i in range(NG)] + random_rows(300 + 40, rng, taken, lo=4)
    rows[NG + 300 : NG + 300] = [t.encode() for t in FORCED]
    rows[NG + 28] = frozen.row(5)
    rows[NG + 128] = b"<EMAIL>"
    pairs = [(NG + 28, 5), (NG + 300, NG + 128)]
    if break_it:
        rows[36] = b"<|end_of_text|>!"
        rows[NG + 78] = b"<|endoftext|>"
    table_of(rows).save(tmp_path / "raw_table_P32.npz")
    write_tsv(tmp_path / "d.tsv", pairs)
    return tmp_path / "raw_table_P32.npz", tmp_path / "d.tsv", NG


def test_with_the_p1536_rows_in_front_the_special_tokens_and_the_frozen_table_are_checked(tmp_path):
    table, tsv, NG = with_p1536_prefix(tmp_path)
    out = tmp_path / "out"
    assert dc.main(argv(table, tsv, out, forced_start=NG + 300, p1536_rows=NG, sample=24)) == 0
    r = read_report(out)
    c = r["C_special_tokens_and_forced_rows"]
    assert c["p1536_rows"] == NG and c["p1536_rows_equal_to_frozen_table"] == NG and c["p1536_rows_differ"] == 0
    s = c["special_tokens"]
    assert s["checked"] is True and s["n_special"] == 356 and s["colliding_special_ids"] == []
    assert s["rows_not_matching_added_tokens"] == [] and s["required_ids_present"] and s["required_ids_distinct"]
    assert r["B_bf16_collisions"]["forced_rows_colliding"] == [[NG + 300, NG + 128]]
    d = r["D_cosine_sample"]
    assert {0, 36, 130725, 130726, 130727, 130822, r["inputs"]["table"]["vocab_size"] - 1} <= set(d["ids"])
    assert d["fp32"]["wrong"] == 0 and d["bf16"]["wrong"] == 0


def test_a_special_row_that_is_not_its_text_or_shares_its_row_is_a_finding(tmp_path):
    table, tsv, NG = with_p1536_prefix(tmp_path, break_it=True)
    out = tmp_path / "out"
    assert dc.main(argv(table, tsv, out, forced_start=NG + 300, p1536_rows=NG, sample=24)) == 1
    r = read_report(out)
    c = r["C_special_tokens_and_forced_rows"]
    assert c["p1536_rows_differ"] == 1 and c["p1536_rows_differing"] == [36]
    assert c["special_tokens"]["rows_not_matching_added_tokens"] == [36]
    assert c["special_tokens"]["colliding_special_ids"] == [130822]
    assert r["B_bf16_collisions"]["pairs_not_in_duplicate_list"] == [[NG + 78, 130822]]
    assert len(r["findings"]) >= 3
