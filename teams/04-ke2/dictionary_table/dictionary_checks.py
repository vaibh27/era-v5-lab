#!/usr/bin/env python3
"""Every-ID and collision checks of KE2's byte table for a dictionary (T04, 9 Dec 2026).

    python teams/04-ke2/dictionary_table/dictionary_checks.py --table <raw_table_P32.npz> --dictionary-sha256 <hex>
        --duplicate-rows <duplicate_rows.tsv> --forced-start <id> --forced-rows <n> --forced-repeats <n>
        --p1536-rows <0 or 131072> --pos-dim 32 --codec onehot8192 --cosine-sample <n> --seed <n>
        --tokenizer <frozen p1536 tokenizer.json> --out <folder>

The table is the one build_dictionary_table.py (#1515) writes for the final dictionary v5p-top1m-indic3-forced6-2026-12-06
(#1510: 1,287,967 rows, ids 0..131,071 the p1536 tokenizer unchanged, then learned units, 12 forced rows, then more rows);
it is loaded with ByteTable.load(path, tokenizer_sha256=<--dictionary-sha256>) and refused for any other dictionary. Every
setting is on the command line; nothing has a default (TSAI's rule, 6 Dec).

The codec is onehot8192, the production KAS codec (G = I(256), Phi = I(32), D = 8,192): the upstream float32
kronecker_codec, and the same cast to bfloat16, as tests/test_every_id.py and the frozen bf16 codes (#499) use them.

A  Structural decode on every id, fp32 and bf16 (Theorem 2, src/proofs/decode_theorems.py): each row's code decodes to the
   row's own bytes. The ids whose bytes are an earlier id's decode to those bytes too, so a decoder choosing an id would
   pick the first id: these ids, with their first id, must be exactly the duplicate list (#1510's duplicate_rows.tsv).
B  bf16 collisions on every id: the (V, 8192) bf16 matrix is rebuilt in row chunks from the compact per-length codes and
   the table (ke2.bf16_codes, never held in memory; every row checked against the codec's own bf16 output), each row is
   hashed, and the pairs (id, first id with the same row hash) must be exactly the duplicate list. The forced rows among
   them must be --forced-repeats many (4 on the final dictionary: <EMAIL>, <NAME>, " <EMAIL>" and " <NAME>" repeat a
   learned unit, dictionary_table/README.md). Checks A, B and C of src/check_bf16_collisions.py run on the codes
   (identical bytes, high == low at a length, two lengths with one (high, low) pair).
C  Special tokens and forced rows: with --p1536-rows 131072, ids 0..131,071 must be KE2's frozen p1536 table row for row,
   and the p1536 special-token check of src/check_bf16_collisions.py runs on them: the frozen tokenizer's 356 special ids
   are Team 3's manifest's, each special row is its added_tokens text, ids 36 and 130,822 (EOS) are present and distinct,
   and no special row equals any other row of the whole table. With --p1536-rows 0 (a table without the p1536 prefix,
   the tests) this check is recorded as not run. The forced rows are at --forced-start .. + --forced-rows - 1, each of
   1 to P bytes (refused otherwise); every row of the table has 1 to P bytes.
D  Cosine decoder (src/decode_ref.py: float64, exhaustive over all V candidates per query) on a sample of --cosine-sample
   ids drawn with --seed: always id 0, the largest id, the special-role ids 36, 130725, 130726, 130727 and 130822 when
   the table has them, every forced row and a slice of the duplicate ids; then random ids. Each decodes to its own id or,
   for a row another id shares, to the first id with that row (a tie, margin 0, goes to the lowest id). The smallest
   margin over the unshared sample ids is reported. The cosine decode is a sample because it is quadratic in V (every
   query against 1.29 M candidates); the structural decode in A covers every id in O(V).

Written to --out: dictionary_checks.json (counts, hashes and findings; never the table, never a local path),
dictionary_checks.log and dictionary_checks.md. Exit 0 only if every check passes; 1 with findings; 2 when an input is
refused before the checks run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent
for _p in (TEAM / "src", TEAM / "src" / "proofs"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_dictionary_table import read_duplicate_rows, sha256_file  # noqa: E402
from decode_theorems import THETA, decode_structural_batch  # noqa: E402

from check_bf16_collisions import (  # noqa: E402
    FROZEN_SOURCE,
    check_a_identical_bytes,
    check_against_manifest,
    check_b_high_equals_low,
    check_c_length_pairs,
    length_table,
    manifest_special_tokens,
    row_hash_check,
    special_rows_match,
)
from decode_ref import CodeTable, decode  # noqa: E402
from ke2.bf16_codes import bits_to_float, codec_bf16_bits, codes_for_table, stream_rows  # noqa: E402
from ke2.config import CHAR_DIM, EOS_ID, FROZEN_TABLES_DIR, FROZEN_TOKENIZER_SHA256, UPSTREAM_CODEC_COMMIT  # noqa: E402
from ke2.tables import ByteTable, TableContractError  # noqa: E402
from ke2.tokenizer import TokenizerIdentityError, load_tokenizer  # noqa: E402
from ke2.upstream import ensure_kronecker_embeddings  # noqa: E402

log = logging.getLogger("dictionary_checks")

NG = 131_072  # p1536 rows, ids 0..131,071, unchanged in the dictionary
ROLE_IDS = (36, 130725, 130726, 130727, EOS_ID)  # <|end_of_text|>, bos, pad, unk, eos (tests/test_every_id.py)
CODECS = {"onehot8192": 8192}  # the production codec and its D = char_dim * pos_dim
CHUNK_ROWS = 2048  # ids per code chunk: 2048 x 8192 float64 is 128 MiB
COSINE_CHUNK = 64  # sample ids encoded at once for the cosine decoder
FIRST = 50  # how many ids a finding lists


class CheckError(ValueError):
    """An input is refused before the checks run: nothing but the log is written."""


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", type=Path, required=True, help="raw_table_P32.npz of build_dictionary_table.py")
    ap.add_argument("--dictionary-sha256", required=True, help="the dictionary_sha256 the table is bound to")
    ap.add_argument("--duplicate-rows", type=Path, required=True, help="#1510's docs/duplicate_rows.tsv")
    ap.add_argument(
        "--forced-start", type=int, required=True, help="id of the first forced row (1131072 on the final dictionary)"
    )
    ap.add_argument("--forced-rows", type=int, required=True, help="number of forced rows (12)")
    ap.add_argument(
        "--forced-repeats",
        type=int,
        required=True,
        help="forced rows expected to repeat an earlier row (4 on the final dictionary)",
    )
    ap.add_argument(
        "--p1536-rows",
        type=int,
        required=True,
        help="131072: ids 0..131071 are the p1536 tokenizer, checked against KE2's frozen table and for its "
        "special tokens; 0: a table without that prefix (the special-token check is recorded as not run)",
    )
    ap.add_argument("--pos-dim", type=int, required=True, help="P of the table (32)")
    ap.add_argument("--codec", choices=sorted(CODECS), required=True, help="the production codec: onehot8192")
    ap.add_argument(
        "--cosine-sample",
        type=int,
        required=True,
        help="ids for the cosine decoder (the structural decode runs on every id)",
    )
    ap.add_argument("--seed", type=int, required=True, help="seed of the cosine sample")
    ap.add_argument("--tokenizer", type=Path, required=True, help="the frozen p1536 tokenizer.json (special tokens)")
    ap.add_argument("--out", type=Path, required=True, help="folder for dictionary_checks.{json,log,md}")
    return ap


def peak_memory_bytes() -> int:
    """The process's peak memory, as stand_in_check.py measures it."""
    if sys.platform == "win32":  # pragma: no cover - the checks ran on macOS and Linux
        return 0
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def chunks(n: int, size: int):
    for s in range(0, n, size):
        yield s, min(s + size, n)


def fp32_codes(table: ByteTable, ids: np.ndarray) -> np.ndarray:
    """The production codec's float32 code of each id (upstream kronecker_codec), as a numpy array."""
    import torch
    from kronecker_embeddings.codec import kronecker_codec

    out = kronecker_codec(
        torch.from_numpy(np.ascontiguousarray(table.bytes[ids])),
        torch.from_numpy(table.lengths[ids].astype(np.int64)),
        char_dim=CHAR_DIM,
        pos_dim=table.pos_dim,
    )
    return out.numpy()


def bf16_codes(table: ByteTable, ids: np.ndarray) -> np.ndarray:
    """The same code cast to bfloat16, widened exactly to float64."""
    return bits_to_float(codec_bf16_bits(table.bytes[ids], table.lengths[ids], table.pos_dim, CHAR_DIM))


def first_ids(table: ByteTable) -> np.ndarray:
    """first[i]: the first id whose bytes are id i's (i itself for a row no earlier id has)."""
    first = np.arange(table.vocab_size, dtype=np.int64)
    seen: dict[bytes, int] = {}
    for i in range(table.vocab_size):
        first[i] = seen.setdefault(table.row(i), i)
    return first


def pairs_of(first: np.ndarray) -> list[tuple[int, int]]:
    """(id, first id) for every id whose row an earlier id has, in id order."""
    ids = np.flatnonzero(first != np.arange(len(first)))
    return [(int(i), int(first[i])) for i in ids]


def compare_pairs(got: list[tuple[int, int]], listed: list[tuple[int, int]]) -> tuple[list[list[int]], list[list[int]]]:
    """(pairs found but not listed, pairs listed but not found), each in id order, at most FIRST of each."""
    g, li = set(got), set(listed)
    return [list(p) for p in sorted(g - li)[:FIRST]], [list(p) for p in sorted(li - g)[:FIRST]]


# --- A: structural decode on every id ------------------------------------------------------------------------------


def structural_decode(table: ByteTable, first: np.ndarray, listed: list[tuple[int, int]]) -> dict:
    V, P = table.vocab_size, table.pos_dim
    res: dict = {"ids": V, "theta": THETA}
    for dtype, encode in (("fp32", fp32_codes), ("bf16", bf16_codes)):
        differ, invalid = [], 0
        for s, e in chunks(V, CHUNK_ROWS):
            ids = np.arange(s, e)
            got = decode_structural_batch(encode(table, ids), P)
            for i, b in zip(ids.tolist(), got, strict=True):
                if b is None:
                    invalid += 1
                    differ.append(i)
                elif b != table.row(i):
                    differ.append(i)
            if s % (CHUNK_ROWS * 64) == 0:
                log.info("A %s: %d of %d ids decoded, %d differ", dtype, e, V, len(differ))
        res[dtype] = {"bytes_differ": len(differ), "invalid_patterns": invalid, "first_ids_differing": differ[:FIRST]}
        log.info("A %s: %d ids, %d decode to other bytes", dtype, V, len(differ))
    got_pairs = pairs_of(first)
    extra, missing = compare_pairs(got_pairs, listed)
    res.update(
        {
            "ids_decoding_to_an_earlier_id": len(got_pairs),
            "all_in_duplicate_list": not extra and not missing,
            "not_in_duplicate_list": extra,
            "listed_but_own_row": missing,
        }
    )
    return res


# --- B: bf16 collisions on every id ----------------------------------------------------------------------------------


def bf16_collisions(
    table: ByteTable, listed: list[tuple[int, int]], forced: range, forced_repeats: int
) -> tuple[dict, dict]:
    """The report of B, and the row-hash groups (inverse, counts) that C and D read."""
    codes = codes_for_table(table)
    res = stream_rows(codes, table, chunk_rows=CHUNK_ROWS, verify_codec=True)  # raises if a codec row differs
    codes.matrix_sha256, codes.row_hashes_sha256 = res.matrix_sha256, res.row_hashes_sha256
    keys = np.ascontiguousarray(res.row_digests).view(np.dtype((np.void, 32))).ravel()
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    order = np.argsort(inverse, kind="stable")  # ids grouped by row hash, ascending id within a group
    starts = np.flatnonzero(np.r_[True, inverse[order][1:] != inverse[order][:-1]])
    group_first = np.empty(len(counts), np.int64)
    group_first[inverse[order][starts]] = order[starts]
    first = group_first[inverse]
    got_pairs = pairs_of(first)
    extra, missing = compare_pairs(got_pairs, listed)
    forced_colliding = [[i, j] for i, j in got_pairs if i in forced]
    present = {int(L) for L in np.unique(table.lengths)}
    report = {
        "codes_sha256": codes.sha256(),
        "matrix_sha256": res.matrix_sha256,
        "row_hashes_sha256": res.row_hashes_sha256,
        "n_rows": table.vocab_size,
        "n_distinct_row_hashes": len(counts),
        "n_duplicate_rows": int(table.vocab_size - len(counts)),
        "colliding_pairs": len(got_pairs),
        "pairs_equal_duplicate_list": not extra and not missing,
        "pairs_not_in_duplicate_list": extra,
        "listed_pairs_not_colliding": missing,
        "forced_rows_colliding": forced_colliding,
        "forced_repeats_expected": forced_repeats,
        "codec_rows_match_compact_codes": True,
        "A_identical_bytes": check_a_identical_bytes(table),
        "B_high_equals_low": check_b_high_equals_low(codes, present),
        "C_identical_value_pairs": check_c_length_pairs(codes),
        "per_length": length_table(codes, table.lengths),
    }
    log.info(
        "B: %d rows, %d distinct row hashes, %d colliding pairs (duplicate list %d), %d forced rows among them",
        table.vocab_size,
        len(counts),
        len(got_pairs),
        len(listed),
        len(forced_colliding),
    )
    return report, {"inverse": inverse, "counts": counts, "digests": res.row_digests}


# --- C: special tokens and forced rows -----------------------------------------------------------------------------


def special_and_forced(table: ByteTable, tb, groups: dict, p1536_rows: int, forced: range) -> dict:
    P = table.pos_dim
    lengths = table.lengths.astype(np.int64)
    res: dict = {
        "p1536_rows": p1536_rows,
        "forced_rows": [
            {
                "id": i,
                "length": int(lengths[i]),
                "bytes_hex": table.row(i).hex(" "),
                "text": table.row(i).decode("utf-8", "replace"),
            }
            for i in forced
        ],
        "every_row_has_1_to_P_bytes": bool(((lengths >= 1) & (lengths <= P)).all()),
        "row_length_counts": {str(L): int(c) for L, c in enumerate(np.bincount(lengths, minlength=P + 1)) if c},
    }
    if p1536_rows == 0:
        res["special_tokens"] = {"checked": False, "why": "--p1536-rows 0: the table has no p1536 prefix"}
        res.update({"p1536_rows_equal_to_frozen_table": 0, "p1536_rows_differ": 0, "p1536_rows_differing": []})
        return res
    frozen = ByteTable.load(FROZEN_TABLES_DIR / f"raw_table_P{P}.npz", tokenizer_sha256=FROZEN_TOKENIZER_SHA256)
    same = (table.bytes[:NG] == frozen.bytes).all(axis=1) & (table.lengths[:NG] == frozen.lengths)
    differing = np.flatnonzero(~same)
    _rows, spec = row_hash_check(tb, groups["digests"], source=FROZEN_SOURCE)
    spec["rows_not_matching_added_tokens"] = special_rows_match(tb, table)
    spec["checked"] = True
    spec["n_special_ids_in_the_p1536_rows"] = sum(i < NG for i in tb.special_ids)
    res.update(
        {
            "frozen_table_sha256": frozen.sha256(),
            "p1536_rows_equal_to_frozen_table": int(same.sum()),
            "p1536_rows_differ": len(differing),
            "p1536_rows_differing": differing[:FIRST].tolist(),
            "special_tokens": spec,
        }
    )
    log.info(
        "C: p1536 rows equal to the frozen table %d of %d; %d special ids, %d not their text, %d sharing a row",
        int(same.sum()),
        NG,
        spec["n_special"],
        len(spec["rows_not_matching_added_tokens"]),
        spec["n_special_token_collisions"],
    )
    return res


# --- D: the cosine decoder on a sample ------------------------------------------------------------------------------


def sample_ids(V: int, n: int, seed: int, forced: range, listed: list[tuple[int, int]]) -> tuple[np.ndarray, dict]:
    """n distinct ids: the required ones, a slice of the duplicate ids, then random ids from the seed."""
    required = [0, V - 1, *(r for r in ROLE_IDS if r < V), *forced]
    chosen = list(dict.fromkeys(required))
    composition = {"required": len(chosen), "forced": len(forced), "role_ids": sum(r < V for r in ROLE_IDS)}
    taken = set(chosen)
    dup_ids = [i for i, _ in listed if i not in taken]
    room = max(0, n - len(chosen))
    take = min(len(dup_ids), max(1, n // 8)) if room else 0
    step = max(1, len(dup_ids) // take) if take else 1
    dup_slice = dup_ids[::step][:take]
    chosen += dup_slice
    composition["duplicates"] = len(dup_slice)
    rng = np.random.default_rng(seed)
    taken = set(chosen)
    randoms = [int(i) for i in rng.permutation(V) if int(i) not in taken][: max(0, n - len(chosen))]
    composition["random"] = len(randoms)
    ids = np.array(chosen + randoms, dtype=np.int64)
    return ids, composition


def cosine_sample(table: ByteTable, first: np.ndarray, groups: dict, ids: np.ndarray, composition: dict) -> dict:
    code_table = CodeTable.from_byte_table(table)
    expected = first[ids]
    shared = groups["counts"][groups["inverse"][ids]] > 1  # the row is another id's too: a tie is expected
    res: dict = {
        "n": len(ids),
        "ids": ids.tolist(),
        "composition": composition,
        "ids_sha256": hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
        "shared_rows_in_sample": int(shared.sum()),
        "candidates": table.vocab_size,
    }
    for dtype, encode in (("fp32", lambda t, i: fp32_codes(t, i).astype(np.float64)), ("bf16", bf16_codes)):
        decoded = np.empty(len(ids), np.int64)
        margins = np.empty(len(ids), np.float64)
        h = hashlib.sha256()
        for s, e in chunks(len(ids), COSINE_CHUNK):
            r = decode(encode(table, ids[s:e]), code_table)
            decoded[s:e], margins[s:e] = r.token_ids, r.margins
            h.update(r.sha256().encode())
        wrong = ids[decoded != expected]
        bytes_wrong = [
            int(i) for i, d in zip(ids.tolist(), decoded.tolist(), strict=True) if table.row(d) != table.row(i)
        ]
        unshared = ~shared
        k = int(np.argmin(np.where(unshared, margins, np.inf))) if unshared.any() else -1
        res[dtype] = {
            "wrong": len(wrong),
            "first_wrong_ids": wrong[:FIRST].tolist(),
            "bytes_wrong": len(bytes_wrong),
            "ties": int((margins == 0).sum()),
            "ties_are_the_shared_rows": bool(((margins == 0) == shared).all()),
            "min_margin_unshared": float(margins[k]) if k >= 0 else None,
            "min_margin_unshared_id": int(ids[k]) if k >= 0 else None,
            "median_margin_unshared": float(np.median(margins[unshared])) if unshared.any() else None,
            "result_sha256": h.hexdigest(),
        }
        log.info(
            "D %s: %d ids against %d candidates, %d wrong, %d ties, smallest unshared margin %.6g (id %s)",
            dtype,
            len(ids),
            table.vocab_size,
            len(wrong),
            res[dtype]["ties"],
            res[dtype]["min_margin_unshared"] or 0.0,
            res[dtype]["min_margin_unshared_id"],
        )
    return res


# --- findings ---------------------------------------------------------------------------------------------------------


def findings_of(a: dict, b: dict, c: dict, d: dict, forced_repeats: int) -> list[str]:
    f = []
    for dtype in ("fp32", "bf16"):
        if a[dtype]["bytes_differ"]:
            f.append(
                f"A {dtype}: {a[dtype]['bytes_differ']} ids decode to other bytes, first {a[dtype]['first_ids_differing'][:10]}"
            )
    if not a["all_in_duplicate_list"]:
        f.append(
            f"A: ids decoding to an earlier id are not the duplicate list: not listed {a['not_in_duplicate_list'][:10]}, "
            f"listed but own row {a['listed_but_own_row'][:10]}"
        )
    if not b["pairs_equal_duplicate_list"]:
        f.append(
            f"B: bf16 row collisions are not the duplicate list: not listed {b['pairs_not_in_duplicate_list'][:10]}, "
            f"listed but not colliding {b['listed_pairs_not_colliding'][:10]}"
        )
    if len(b["forced_rows_colliding"]) != forced_repeats:
        f.append(
            f"B: {len(b['forced_rows_colliding'])} forced rows repeat an earlier row, --forced-repeats says {forced_repeats}: "
            f"{b['forced_rows_colliding']}"
        )
    if b["A_identical_bytes"]["n_colliding_tokens"] != b["n_duplicate_rows"]:
        f.append("B: the identical-bytes count and the duplicate row-hash count differ")
    hl = b["B_high_equals_low"]
    if hl["lengths_with_high_equal_low"] or hl["lengths_with_high_not_above_low"] or hl["L0_tokens_in_vocab"]:
        f.append("B: high == low (or high <= low) at a length that occurs")
    if b["C_identical_value_pairs"]["identical_length_pairs"]:
        f.append("B: two lengths share one bf16 (high, low) pair")
    if not c["every_row_has_1_to_P_bytes"]:
        f.append("C: a row has 0 bytes or more than P")
    if c["p1536_rows_differ"]:
        f.append(
            f"C: {c['p1536_rows_differ']} of the p1536 rows differ from KE2's frozen table, first {c['p1536_rows_differing'][:10]}"
        )
    s = c["special_tokens"]
    if s["checked"]:
        if not (s["required_ids_present"] and s["required_ids_distinct"] and s["eos"]["matches_tokenizer"]):
            f.append("C: ids 36 / 130822 missing, not special, or not distinct")
        if s["rows_not_matching_added_tokens"]:
            f.append(
                f"C: special rows that are not their added_tokens text: {s['rows_not_matching_added_tokens'][:10]}"
            )
        if s["colliding_special_ids"]:
            f.append(f"C: special rows shared with another id: {s['colliding_special_ids'][:10]}")
    for dtype in ("fp32", "bf16"):
        if d[dtype]["wrong"] or d[dtype]["bytes_wrong"]:
            f.append(
                f"D {dtype}: {d[dtype]['wrong']} sample ids decode to another id, first {d[dtype]['first_wrong_ids'][:10]}"
            )
        if not d[dtype]["ties_are_the_shared_rows"]:
            f.append(f"D {dtype}: a tie (margin 0) at an id whose row no other id has, or no tie at a shared row")
    return f


# --- the run ----------------------------------------------------------------------------------------------------------


def check_inputs(a: argparse.Namespace):
    """Load and refuse: the table and its binding, the codec's P, the forced rows, the tokenizer and the duplicate list."""
    if CHAR_DIM * a.pos_dim != CODECS[a.codec]:
        raise CheckError(
            f"{a.codec} is D = {CODECS[a.codec]:,} = {CHAR_DIM} x {CODECS[a.codec] // CHAR_DIM}: --pos-dim must be "
            f"{CODECS[a.codec] // CHAR_DIM}, not {a.pos_dim}"
        )
    if a.p1536_rows not in (0, NG):
        raise CheckError(
            f"--p1536-rows must be {NG} (the dictionary) or 0 (a table without the p1536 prefix), not {a.p1536_rows}"
        )
    if a.forced_rows < 1 or a.forced_start < 0 or a.forced_repeats < 0 or a.cosine_sample < 1:
        raise CheckError(
            "--forced-rows and --cosine-sample must be at least 1; --forced-start and --forced-repeats at least 0"
        )
    try:
        table = ByteTable.load(a.table, tokenizer_sha256=a.dictionary_sha256)
    except (TableContractError, OSError, KeyError, ValueError) as err:
        raise CheckError(f"{a.table.name}: {str(err).replace(str(a.table), a.table.name)}") from None
    if table.kind != "raw" or table.pos_dim != a.pos_dim:
        raise CheckError(f"{a.table.name}: need the raw table at P = {a.pos_dim}, got {table.kind} P = {table.pos_dim}")
    V = table.vocab_size
    if a.p1536_rows > V:
        raise CheckError(f"{a.table.name} has {V:,} rows, fewer than the {a.p1536_rows:,} p1536 rows")
    forced = range(a.forced_start, a.forced_start + a.forced_rows)
    if forced.stop > V:
        raise CheckError(f"forced rows {forced.start:,}..{forced.stop - 1:,} are not all in a table of {V:,} rows")
    lengths = table.lengths.astype(np.int64)
    for i in forced:
        if not 1 <= lengths[i] <= a.pos_dim:
            raise CheckError(f"forced row {i} has {lengths[i]} bytes; every row must have 1 to {a.pos_dim}")
    bad = np.flatnonzero((lengths < 1) | (lengths > a.pos_dim))
    if len(bad):
        raise CheckError(f"row {bad[0]} has {lengths[bad[0]]} bytes; every row must have 1 to {a.pos_dim}")
    try:
        tb = load_tokenizer(str(a.tokenizer), expected_sha256=FROZEN_TOKENIZER_SHA256)
        check_against_manifest(tb, manifest_special_tokens())
    except (TokenizerIdentityError, OSError, ValueError, SystemExit) as err:
        raise CheckError(f"{a.tokenizer.name}: {err}") from None
    try:
        listed = read_duplicate_rows(a.duplicate_rows)
    except (OSError, ValueError) as err:
        raise CheckError(f"{a.duplicate_rows.name}: {err}") from None
    if any(not 0 <= j < i < V for i, j in listed):
        raise CheckError(f"{a.duplicate_rows.name}: an entry is not (id, earlier id) within {V:,} rows")
    return table, tb, forced, listed


def run(a: argparse.Namespace) -> dict:
    t0, wall0 = time.perf_counter(), time.time()
    ensure_kronecker_embeddings()
    table, tb, forced, listed = check_inputs(a)
    V = table.vocab_size
    log.info(
        "table %s: %s rows, P = %d, bound to dictionary %s...; duplicate list %d rows; forced rows %d..%d; codec %s",
        a.table.name,
        f"{V:,}",
        table.pos_dim,
        a.dictionary_sha256[:12],
        len(listed),
        forced.start,
        forced.stop - 1,
        a.codec,
    )
    timing: dict[str, float] = {}
    t = time.perf_counter()
    first = first_ids(table)
    a_rep = structural_decode(table, first, listed)
    timing["A_structural_decode"] = round(time.perf_counter() - t, 1)
    t = time.perf_counter()
    b_rep, groups = bf16_collisions(table, listed, forced, a.forced_repeats)
    timing["B_bf16_collisions"] = round(time.perf_counter() - t, 1)
    t = time.perf_counter()
    c_rep = special_and_forced(table, tb, groups, a.p1536_rows, forced)
    timing["C_special_tokens_and_forced_rows"] = round(time.perf_counter() - t, 1)
    t = time.perf_counter()
    ids, composition = sample_ids(V, a.cosine_sample, a.seed, forced, listed)
    d_rep = cosine_sample(table, first, groups, ids, composition)
    timing["D_cosine_sample"] = round(time.perf_counter() - t, 1)
    timing["total_seconds"] = round(time.perf_counter() - t0, 1)
    findings = findings_of(a_rep, b_rep, c_rep, d_rep, a.forced_repeats)
    import torch

    return {
        "check": "KE2 dictionary byte table: structural decode on every id, bf16 collisions on every id, special tokens and "
        "forced rows, cosine decoder on a sample",
        "verdict": "PASS" if not findings else "FAIL",
        "findings": findings,
        "settings": {
            "table": a.table.name,
            "dictionary_sha256": a.dictionary_sha256,
            "duplicate_rows": a.duplicate_rows.name,
            "forced_start": a.forced_start,
            "forced_rows": a.forced_rows,
            "forced_repeats": a.forced_repeats,
            "p1536_rows": a.p1536_rows,
            "pos_dim": a.pos_dim,
            "codec": a.codec,
            "cosine_sample": a.cosine_sample,
            "seed": a.seed,
            "tokenizer": a.tokenizer.name,
        },
        "inputs": {
            "table": {
                "file": a.table.name,
                "file_sha256": sha256_file(a.table),
                "content_sha256": table.sha256(),
                "kind": table.kind,
                "pos_dim": table.pos_dim,
                "vocab_size": V,
                "bound_to": table.tokenizer_sha256,
            },
            "duplicate_rows": {
                "file": a.duplicate_rows.name,
                "sha256": sha256_file(a.duplicate_rows),
                "rows": len(listed),
            },
            "tokenizer": {"file": a.tokenizer.name, "sha256": tb.sha256, "special_ids": len(tb.special_ids)},
        },
        "codec": {
            "name": a.codec,
            "char_dim": CHAR_DIM,
            "pos_dim": a.pos_dim,
            "output_dim": CODECS[a.codec],
            "fp32": "kronecker_embeddings.codec.kronecker_codec (float32)",
            "bf16": "the same cast to bfloat16",
            "upstream_commit": UPSTREAM_CODEC_COMMIT,
        },
        "A_structural_decode": a_rep,
        "B_bf16_collisions": b_rep,
        "C_special_tokens_and_forced_rows": c_rep,
        "D_cosine_sample": d_rep,
        "timing": timing,
        "peak_memory_bytes": peak_memory_bytes(),
        "device": "cpu",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "code_sha256": {n: sha256_file(HERE / n) for n in ("dictionary_checks.py", "build_dictionary_table.py")},
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(wall0)),
    }


def margin(x: dict) -> str:
    m = x["min_margin_unshared"]
    return "n/a (every sample row is shared)" if m is None else f"{m:.6g} (id {x['min_margin_unshared_id']})"


def markdown(r: dict) -> str:
    a, b, c, d, i = (
        r[k]
        for k in (
            "A_structural_decode",
            "B_bf16_collisions",
            "C_special_tokens_and_forced_rows",
            "D_cosine_sample",
            "inputs",
        )
    )
    s = c["special_tokens"]
    V = i["table"]["vocab_size"]
    special = (
        f"{s['n_special']} special ids: {len(s['rows_not_matching_added_tokens'])} not their text, "
        f"{s['n_special_token_collisions']} sharing a row; ids 36 and {EOS_ID} present {s['required_ids_present']}, "
        f"distinct {s['required_ids_distinct']}"
        if s["checked"]
        else "not run (--p1536-rows 0)"
    )
    lines = [
        f"# Dictionary byte table checks: {r['verdict']}",
        "",
        "Generated by `teams/04-ke2/dictionary_table/dictionary_checks.py`; do not edit by hand.",
        "",
        f"Table `{i['table']['file']}`: {V:,} rows, P = {i['table']['pos_dim']}, content sha256 `{i['table']['content_sha256']}`, "
        f"bound to dictionary `{i['table']['bound_to']}`. Duplicate list `{i['duplicate_rows']['file']}` "
        f"({i['duplicate_rows']['rows']:,} rows, sha256 `{i['duplicate_rows']['sha256']}`). Codec {r['codec']['name']} "
        f"(D = {r['codec']['output_dim']:,}). Device {r['device']}.",
        "",
        "| Check | Result |",
        "|---|---|",
        f"| A structural decode, fp32, all {V:,} ids | {a['fp32']['bytes_differ']} decode to other bytes |",
        f"| A structural decode, bf16, all {V:,} ids | {a['bf16']['bytes_differ']} decode to other bytes |",
        f"| A ids decoding to an earlier id | {a['ids_decoding_to_an_earlier_id']:,}; equal to the duplicate list: {a['all_in_duplicate_list']} |",
        f"| B bf16 row hashes | {b['n_distinct_row_hashes']:,} distinct of {b['n_rows']:,}; {b['colliding_pairs']:,} colliding pairs; "
        f"equal to the duplicate list: {b['pairs_equal_duplicate_list']} |",
        f"| B forced rows repeating an earlier row | {len(b['forced_rows_colliding'])} (expected {b['forced_repeats_expected']}): "
        f"{b['forced_rows_colliding']} |",
        f"| B checks A/B/C of check_bf16_collisions.py | identical bytes {b['A_identical_bytes']['n_colliding_tokens']:,}; lengths with "
        f"high == low {len(b['B_high_equals_low']['lengths_with_high_equal_low'])}; length pairs with one (high, low) "
        f"{len(b['C_identical_value_pairs']['identical_length_pairs'])} |",
        f"| C p1536 rows against the frozen table | {c['p1536_rows_equal_to_frozen_table']:,} equal, {c['p1536_rows_differ']} differ "
        f"(--p1536-rows {c['p1536_rows']:,}) |",
        f"| C special tokens | {special} |",
        f"| C forced rows | {len(c['forced_rows'])} at ids {c['forced_rows'][0]['id']:,}..{c['forced_rows'][-1]['id']:,}, "
        f"{min(f['length'] for f in c['forced_rows'])} to {max(f['length'] for f in c['forced_rows'])} bytes; every row 1 to P bytes: "
        f"{c['every_row_has_1_to_P_bytes']} |",
        f"| D cosine decoder, fp32, {d['n']:,} sample ids against all {d['candidates']:,} | {d['fp32']['wrong']} wrong; "
        f"{d['fp32']['ties']} ties (shared rows in the sample {d['shared_rows_in_sample']}); smallest unshared margin "
        f"{margin(d['fp32'])} |",
        f"| D cosine decoder, bf16, {d['n']:,} sample ids | {d['bf16']['wrong']} wrong; {d['bf16']['ties']} ties; smallest unshared "
        f"margin {margin(d['bf16'])} |",
        "",
        "## Findings",
        "",
        *([f"- {f}" for f in r["findings"]] or ["None."]),
        "",
        "## Hashes",
        "",
        "| What | SHA-256 |",
        "|---|---|",
        f"| table content | `{i['table']['content_sha256']}` |",
        f"| compact bf16 codes | `{b['codes_sha256']}` |",
        f"| bf16 matrix, row-major bytes | `{b['matrix_sha256']}` |",
        f"| per-row hash list | `{b['row_hashes_sha256']}` |",
        f"| cosine sample ids | `{d['ids_sha256']}` |",
        f"| cosine results fp32 / bf16 | `{d['fp32']['result_sha256']}` / `{d['bf16']['result_sha256']}` |",
        "",
        "## Run",
        "",
        "Seconds: "
        + ", ".join(f"{k} {v}" for k, v in r["timing"].items())
        + f". Peak memory {r['peak_memory_bytes'] / 2**20:,.0f} MiB. "
        f"Python {r['python']}, numpy {r['numpy']}, torch {r['torch']}, {r['device']}.",
        "",
        "The cosine decode is a sample because it is quadratic in V (each query is scored against every candidate); the "
        "structural decode in A is O(V) and covers every id, fp32 and bf16.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    for h in list(log.handlers):
        log.removeHandler(h)
    log.setLevel(logging.INFO)
    log.propagate = False
    handlers = [
        logging.FileHandler(a.out / "dictionary_checks.log", mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stderr),
    ]
    for h in handlers:
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        log.addHandler(h)
    try:
        try:
            r = run(a)
        except CheckError as err:
            log.error("refused: %s", err)
            print(f"dictionary_checks: {err}", file=sys.stderr)
            return 2
        (a.out / "dictionary_checks.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
        (a.out / "dictionary_checks.md").write_text(markdown(r), encoding="utf-8", newline="\n")
        for f in r["findings"]:
            log.error("FINDING %s", f)
        log.info(
            "%s; %s s, peak %.0f MiB; wrote dictionary_checks.json, .log and .md",
            r["verdict"],
            r["timing"]["total_seconds"],
            r["peak_memory_bytes"] / 2**20,
        )
        return 0 if r["verdict"] == "PASS" else 1
    finally:
        for h in handlers:
            h.close()
            log.removeHandler(h)


if __name__ == "__main__":
    sys.exit(main())
