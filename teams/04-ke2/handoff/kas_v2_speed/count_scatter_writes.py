"""Computed, not measured: how many writes the KAS backward's scatter needs per token, for a fused kernel's design.

TSAI's fused kernel (1 Dec) scatters each vocab row's logit gradient into the cell-table gradient with fp32 atomics,
one add per (row, byte position): sum(L) = 1,033,989 adds per token on p1536. TSAI sorts the vocab by length, then by
bytes. If a kernel first sums, inside its row tile, the rows that hit the same cell (byte position p, byte b), it needs
one write per distinct (tile, cell) pair instead. This script counts those pairs on Team 4's p1536 table:

  distinct    every row of the tile with the same cell merged (a sort or a small table inside the tile)
  runs        only neighbouring rows with the same cell merged (a segmented sum over the sorted rows)
  id order    the same counts without the sort, for comparison

The merged partial sums can then be added per cell in a fixed order, so the result has the same bits every run.

  python -I teams/04-ke2/handoff/kas_v2_speed/count_scatter_writes.py [--out results/scatter_writes_p1536.json]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]


def load_table(lab: Path):
    spec = importlib.util.spec_from_file_location("team6_kas_v2", lab / "teams/06-performance/models/kas_v2.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["team6_kas_v2"] = mod
    spec.loader.exec_module(mod)
    rows, lengths = mod.load_kas_table(131072)
    return rows.numpy().astype(np.int64), lengths.numpy()


def count(B, L, tile, sort):
    V = len(L)
    order = np.lexsort((*(B[:, p] for p in range(B.shape[1] - 1, -1, -1)), L)) if sort else np.arange(V)
    Bs, Ls, t = B[order], L[order], np.arange(V) // tile
    distinct = runs = 0
    for p in range(B.shape[1]):
        valid = Ls > p
        cell = np.where(valid, p * 256 + Bs[:, p], -1)
        distinct += len(np.unique((t * 8192 + cell)[valid]))
        new = np.ones(V, bool)
        new[1:] = (cell[1:] != cell[:-1]) | (t[1:] != t[:-1])
        runs += int((new & valid).sum())
    return distinct, runs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lab", type=Path, default=REPO)
    ap.add_argument("--tiles", default="32,64,128")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    B, L = load_table(a.lab.resolve())
    total = int(L.sum())
    cells = np.concatenate([p * 256 + B[p < L, p] for p in range(B.shape[1])])
    per_cell = np.bincount(cells, minlength=8192)
    rep = {
        "what": "writes per token for the KAS backward scatter, by row tile, p1536 (computed, not measured)",
        "V": len(L),
        "sum_L": total,
        "mean_L": round(total / len(L), 3),
        "cells_used": int(np.count_nonzero(per_cell)),
        "cells": 8192,
        "rows_per_used_cell": {"median": int(np.median(per_cell[per_cell > 0])), "max": int(per_cell.max())},
        "tiles": {},
    }
    print(f"V {rep['V']}, sum L {total:,}; cells used {rep['cells_used']:,} of 8,192")
    for tile in (int(x) for x in a.tiles.split(",")):
        d_s, r_s = count(B, L, tile, True)
        d_i, r_i = count(B, L, tile, False)
        rep["tiles"][tile] = {
            "sorted_length_then_bytes": {"distinct": d_s, "runs": r_s},
            "id_order": {"distinct": d_i, "runs": r_i},
            "fewer_writes_than_sum_L": {"sorted_distinct": round(total / d_s, 2), "sorted_runs": round(total / r_s, 2)},
        }
        print(
            f"row tile {tile:>3}, sorted: distinct {d_s:,} ({total / d_s:.2f}x fewer), runs {r_s:,} "
            f"({total / r_s:.2f}x); id order: distinct {d_i:,}, runs {r_i:,}"
        )
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
