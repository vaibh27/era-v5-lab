"""The byte table arguments every Team 9 scorer shares, for Team 5's Artifacts (#1528).

--byte-table is Team 4's raw table (.npz, p1536) or a folder with a dictionary's plain byte table (the final dictionary,
#1510: byte_table_lengths.u8, byte_table_bytes.bin, byte_table_offsets.u32). A folder needs its duplicate_rows.tsv and
the head's bytes per row; neither has a default (TSAI's rule of 6 Dec: values are given at run time). Team 5's Artifacts
checks the pairing (a folder needs both, a .npz takes neither), so the scorers pass on only what was given and leave the
check, and its message, to Artifacts.
"""
from __future__ import annotations

import argparse
from pathlib import Path

BYTE_TABLE_HELP = ("Team 4's raw table (.npz; p1536: teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz), or a "
                   "folder with a dictionary's plain byte table (the final dictionary, #1510), read with "
                   "--duplicate-rows and --pos-dim")
DUPLICATE_ROWS_HELP = ("with a plain byte table folder: its duplicate_rows.tsv (#1510's docs/duplicate_rows.tsv); "
                       "no default")
POS_DIM_HELP = ("with a plain byte table folder: the head's bytes per row, the model's ke_max_pos; no default")


def add_table_args(parser: argparse.ArgumentParser) -> None:
    """--duplicate-rows and --pos-dim, next to a scorer's own --byte-table."""
    parser.add_argument("--duplicate-rows", type=Path, help=DUPLICATE_ROWS_HELP)
    parser.add_argument("--pos-dim", type=int, help=POS_DIM_HELP)


def table_kwargs(args) -> dict:
    """The keywords for Team 5's Artifacts: only those given, so a .npz call is the same call as before."""
    given = {"duplicate_rows": getattr(args, "duplicate_rows", None), "pos_dim": getattr(args, "pos_dim", None)}
    return {key: value for key, value in given.items() if value is not None}


def table_argv(args) -> list[str]:
    """The same two flags for a scorer started as its own process, only those given."""
    argv = []
    if getattr(args, "duplicate_rows", None) is not None:
        argv += ["--duplicate-rows", str(args.duplicate_rows)]
    if getattr(args, "pos_dim", None) is not None:
        argv += ["--pos-dim", str(args.pos_dim)]
    return argv
