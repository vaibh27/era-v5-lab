"""table_args.py: the byte table flags the Team 9 scorers share (#1528's plain byte table folder).

    python -m pytest -q teams/09-evaluation/harness_lab/tests/test_table_args.py
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import table_args  # noqa: E402


def parse(*argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--byte-table", type=Path)
    table_args.add_table_args(parser)
    return parser.parse_args(["--byte-table", "t", *argv])


def test_no_flag_gives_no_keyword_so_an_npz_call_is_unchanged():
    a = parse()
    assert (a.duplicate_rows, a.pos_dim) == (None, None)  # no default (TSAI's rule of 6 Dec)
    assert table_args.table_kwargs(a) == {} and table_args.table_argv(a) == []


def test_both_flags_pass_through():
    a = parse("--duplicate-rows", "docs/duplicate_rows.tsv", "--pos-dim", "32")
    assert table_args.table_kwargs(a) == {"duplicate_rows": Path("docs/duplicate_rows.tsv"), "pos_dim": 32}
    assert table_args.table_argv(a) == ["--duplicate-rows", str(Path("docs/duplicate_rows.tsv")), "--pos-dim", "32"]


def test_one_flag_passes_alone_so_team5_artifacts_names_the_missing_one():
    assert table_args.table_kwargs(parse("--pos-dim", "32")) == {"pos_dim": 32}
    assert table_args.table_argv(parse("--duplicate-rows", "d.tsv")) == ["--duplicate-rows", "d.tsv"]


def test_a_namespace_without_the_fields_still_works():
    """Callers that build their own arguments (in_run_eval/lab_factory.py, tests) need not know the new fields."""
    a = SimpleNamespace(byte_table=Path("t.npz"))
    assert table_args.table_kwargs(a) == {} and table_args.table_argv(a) == []


def test_pos_dim_must_be_a_number():
    with pytest.raises(SystemExit):
        parse("--pos-dim", "wide")
