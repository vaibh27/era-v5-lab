"""The .txt converter on a small public sample of IndicCorpV2, with the byte-for-byte round trip (T04, 6 Dec 2026).

    python -B teams/04-ke2/txt_pieces/sample_check.py --json teams/04-ke2/txt_pieces/results/sample_check_indiccorpv2.json

1. The whole of ind-doi-indiccorp, the smallest IndicCorpV2 pack: data/dg.txt, 1,417,459 bytes. Every piece of 65,536 bytes
   (22 pieces, so 21 boundaries) is converted with txt_to_part.convert() from HTTP range requests at the pinned URL, as a
   worker would. Then:
   - the round trip: the parts' rows (each text at its stream_offset, newline bytes elsewhere) rebuild the file, and its
     sha256 must be the source list's;
   - the rules: the file, downloaded whole and checked against that sha256, gives txt_pieces.expected_documents() at the
     same piece size; every one of those lines must be in the parts at its stream_offset, and the rows must be those
     documents, one row per distinct line of a piece (txt_to_part.one_row_per_line), in order (doc_id, text,
     stream_offset, piece, file, offset, repeats);
   - the pieces tile the file: each piece's owned bytes start where the one before ends.
2. ind-hi-indiccorp at its two joints, with pieces of 1,000,000 bytes: the last piece of hi-1 with the first of hi-2, and the
   last of hi-2 with the first of hi-3. For each pair, the parts' rows rebuild the two pieces' owned bytes, which must equal
   the same stream bytes fetched again; the line over the joint must be one document (2,728 and 3,034 bytes, as #1462
   measured), in the earlier piece's part.

The parts are written to a temporary folder that is deleted at the end. Counts, offsets and sha256 only: no text is kept.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from itertools import pairwise
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import txt_pieces as tp  # noqa: E402
import txt_to_part as tt  # noqa: E402

DOI, DOI_PIECE = "ind-doi-indiccorp", 65_536
HI, HI_PIECE = "ind-hi-indiccorp", 1_000_000
JOINT_LINE_BYTES = {"data/hi-1.txt | data/hi-2.txt": 2_728, "data/hi-2.txt | data/hi-3.txt": 3_034}  # #1462's results


class Counting:
    """tt.fetch_range, counting the range requests' bytes."""

    def __init__(self):
        self.calls, self.bytes = 0, 0

    def __call__(self, url, start, end, size, **kw):
        data = tt.fetch_range(url, start, end, size, **kw)
        self.calls, self.bytes = self.calls + 1, self.bytes + len(data)
        return data


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def part_rows(folder: Path, claim: dict) -> list[dict]:
    return pq.read_table(folder / claim["part"]).to_pylist()


def offsets_and_texts(rows: list[dict]) -> list[tuple[int, str]]:
    """(stream_offset, text) of every line the rows hold (each row's own place and its repeats), in stream order."""
    out = []
    for r in rows:
        meta = json.loads(r["meta"])
        out += [(off, r["text"]) for off in (meta["stream_offset"], *meta["repeats"])]
    return sorted(out)


def piece_summary(claim: dict) -> dict:
    p = claim["piece"]
    return {"part": p["part"], "range": [p["start"], p["end"]], "piece_sha256": p["sha256"], "owned": p["owned"],
            "owned_sha256": p["owned_sha256"], "rows": claim["rows"], "lines": p["lines"], "blank_lines": p["blank_lines"],
            "non_empty_lines": p["non_empty_lines"], "repeated_lines": p["repeated_lines"],
            "part_sha256": claim["sha256"], "part_bytes": claim["bytes"], "bytes_fetched_around": p["bytes_fetched_around"]}


def check_doi(tmp: Path, fetch: Counting) -> dict:
    files = tt.pack_files(DOI)
    assert len(files) == 1
    row = files[0]
    claims, rows = [], []
    for pid in tt.part_ids(DOI, piece_bytes=DOI_PIECE):
        folder = tmp / pid
        claim = tt.convert(pid, folder, piece_bytes=DOI_PIECE, fetch=fetch)
        claims.append(claim)
        rows += part_rows(folder, claim)
    size = row["bytes"]
    rebuilt = tt.rebuild(offsets_and_texts(rows), 0, size, size)
    whole = tt.fetch_range(row["url"], 0, size, size)  # the file once more, whole, for the rules
    want = tp.expected_documents({row["path"]: whole}, piece_bytes=DOI_PIECE)
    by_piece: dict[str, list[dict]] = {}
    for d in want:
        by_piece.setdefault(d["piece"], []).append(d)
    want_rows = [d for docs in by_piece.values() for d in tt.one_row_per_line(docs)]  # one row per distinct line a piece holds
    got = [(r["doc_id"], r["text"], json.loads(r["meta"])) for r in rows]
    owned = [c["piece"]["owned"] for c in claims]
    out = {
        "pack": DOI, "file": row["path"], "file_bytes": size, "file_sha256_source_list": row["sha256"],
        "piece_bytes": DOI_PIECE, "parts": len(claims), "rows": len(rows),
        "non_empty_lines": len(want), "repeated_lines": sum(c["piece"]["repeated_lines"] for c in claims),
        "blank_lines": sum(c["piece"]["blank_lines"] for c in claims),
        "pieces_owning_no_line": sum(c["rows"] == 0 for c in claims),
        "round_trip_sha256": sha(rebuilt),
        "round_trip_equals_source_list_sha256": sha(rebuilt) == row["sha256"],
        "downloaded_whole_sha256_equals_source_list": sha(whole) == row["sha256"],
        "every_line_at_its_place": offsets_and_texts(rows) == [(d["stream_offset"], d["text"]) for d in want],
        "rows_equal_expected_documents": got == [(d["doc_id"], d["text"], {"stream_offset": d["stream_offset"],
                                                  "piece": d["piece"], "file": d["file"], "offset": d["offset"],
                                                  "repeats": d["repeats"]}) for d in want_rows],
        "pieces_tile_the_file": owned[0][0] == 0 and owned[-1][1] == size and all(
            x[1] == y[0] for x, y in pairwise(owned)),
        "piece_sha256_equals_the_file_bytes": all(c["piece"]["sha256"] == sha(whole[c["piece"]["start"]:c["piece"]["end"]])
                                                  for c in claims),
        "pieces": [piece_summary(c) for c in claims],
    }
    out["pass"] = all(out[k] for k in ("round_trip_equals_source_list_sha256", "downloaded_whole_sha256_equals_source_list",
                                        "every_line_at_its_place", "rows_equal_expected_documents", "pieces_tile_the_file",
                                        "piece_sha256_equals_the_file_bytes"))
    return out


def check_joint(tmp: Path, fetch: Counting, k: int) -> dict:
    """The joint between file k - 1 and file k of the hi pack."""
    files = tt.pack_files(HI)
    before, after = files[k - 1], files[k]
    last = (before["bytes"] - 1) // HI_PIECE
    pids = [tt.part_id(HI, before["path"], last), tt.part_id(HI, after["path"], 0)]
    claims, rows = [], []
    for pid in pids:
        folder = tmp / pid
        claim = tt.convert(pid, folder, piece_bytes=HI_PIECE, fetch=fetch)
        claims.append(claim)
        rows.append(part_rows(folder, claim))
    (a, b), (b2, c) = claims[0]["piece"]["owned"], claims[1]["piece"]["owned"]
    starts = [0]
    for f in files:
        starts.append(starts[-1] + f["bytes"])
    joint = starts[k]
    stream_end = starts[-1]
    rebuilt = tt.rebuild(offsets_and_texts(rows[0] + rows[1]), a, c, stream_end)
    again = (tt.fetch_range(before["url"], a - starts[k - 1], before["bytes"], before["bytes"])
             + tt.fetch_range(after["url"], 0, c - joint, after["bytes"]))  # the same stream bytes, fetched again
    over = [(off, len(t.encode())) for off, t in offsets_and_texts(rows[0]) if off < joint <= off + len(t.encode())]
    name = f"{before['path']} | {after['path']}"
    out = {
        "joint": name, "joint_stream_offset": joint, "piece_bytes": HI_PIECE, "parts": pids,
        "owned": [[a, b], [b2, c]], "rows": [len(r) for r in rows],
        "pieces_meet": b == b2,
        "round_trip_equals_bytes_fetched_again": rebuilt == again, "round_trip_sha256": sha(rebuilt),
        "line_over_the_joint": {"stream_offset": over[0][0], "bytes": over[0][1]} if len(over) == 1 else over,
        "line_over_the_joint_is_one_document_of_1462s_length": len(over) == 1 and over[0][1] == JOINT_LINE_BYTES[name],
        "next_part_starts_after_it": bool(over) and all(off >= b2 for off, _ in offsets_and_texts(rows[1])),
        "pieces": [piece_summary(c) for c in claims],
    }
    out["pass"] = all(out[k] for k in ("pieces_meet", "round_trip_equals_bytes_fetched_again",
                                        "line_over_the_joint_is_one_document_of_1462s_length", "next_part_starts_after_it"))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", required=True, help="where to write the results")
    a = ap.parse_args(argv)
    t0, fetch = time.perf_counter(), Counting()
    with tempfile.TemporaryDirectory(prefix="t04-txt-sample-") as tmp:
        doi = check_doi(Path(tmp) / "doi", fetch)
        print(f"{DOI}: {doi['parts']} parts, {doi['rows']:,} rows, {doi['blank_lines']:,} blank lines dropped; round trip "
              f"sha256 {doi['round_trip_sha256'][:12]} = source list: {doi['round_trip_equals_source_list_sha256']}; "
              f"rows = expected_documents: {doi['rows_equal_expected_documents']}; pieces tile the file: "
              f"{doi['pieces_tile_the_file']}", flush=True)
        joints = [check_joint(Path(tmp) / f"hi{k}", fetch, k) for k in (1, 2)]
        for j in joints:
            print(f"{j['joint']}: parts {j['parts']}, rows {j['rows']}; pieces meet {j['pieces_meet']}; round trip = bytes "
                  f"fetched again {j['round_trip_equals_bytes_fetched_again']}; line over the joint "
                  f"{j['line_over_the_joint']}", flush=True)
    ok = doi["pass"] and all(j["pass"] for j in joints)
    out = {
        "check": "the .txt converter (txt_to_part.py) on a small public sample of IndicCorpV2, with the byte-for-byte round trip",
        "verdict": "PASS" if ok else "FAIL",
        "source_list": {"path": tt.SOURCE_FILES.relative_to(tt.LAB).as_posix(), "sha256": tt.sha256_file(tt.SOURCE_FILES)},
        "code_sha256": {n: tt.sha256_file(HERE / n) for n in ("txt_pieces.py", "txt_to_part.py", "sample_check.py")},
        "doi_whole_pack": doi,
        "hi_joints": joints,
        "range_requests_by_the_converter": fetch.calls,
        "bytes_fetched_by_the_converter": fetch.bytes,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"verdict {out['verdict']}; {fetch.calls} range requests by the converter, {fetch.bytes:,} bytes; {out['seconds']} s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
