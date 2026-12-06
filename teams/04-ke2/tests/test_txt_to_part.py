"""T04: the .txt converter, teams/04-ke2/txt_pieces/txt_to_part.py. CPU; no network except a server on 127.0.0.1.

The pack here is made in the test with the shapes of IndicCorpV2 (T04 task 3, #1444): Devanagari, Gurmukhi and 4-byte
characters, a blank line after every line, a line of spaces only, and one file cut into hi-1/hi-2/hi-3 by byte count,
inside a line and inside a character.
"""

from __future__ import annotations

import csv
import functools
import hashlib
import http.server
import importlib.util
import json
import re
import sys
import threading
from itertools import pairwise
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

TEAM = Path(__file__).resolve().parents[1]
LAB = TEAM.parents[1]
sys.path.insert(0, str(TEAM / "txt_pieces"))

import txt_pieces as tp  # noqa: E402
import txt_to_part as tt  # noqa: E402

pytestmark = pytest.mark.no_kronecker

PACK = "ind-hi-indiccorp"
LINES = [
    "भारत एक विशाल देश है।",
    "ਪੰਜਾਬੀ ਭਾਸ਼ਾ ਗੁਰਮੁਖੀ ਲਿਪੀ ਵਿੱਚ ਲਿਖੀ ਜਾਂਦੀ ਹੈ।",
    "Mixed text 123 with an emoji 🙂 and ह at the end ह",
    "   ",  # spaces only: kept (TSAI ruling on #1462)
    "सम्झौता अनुगुळ సాంఘిక",
    "x",
    "ह" * 40,  # 120 bytes: longer than the small pieces below, so some pieces own no line
    "नमस्ते ह दुनिया",
]
TEXT = "".join(line + "\n\n" for line in LINES).encode()
CUTS = [100, 333]  # both inside a line; 333 is inside a character


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hi_files(data: bytes = TEXT, cuts=CUTS) -> dict[str, bytes]:
    """One file cut into data/hi-1.txt, data/hi-2.txt, ... at the given byte offsets, as IndicCorpV2's hi files are."""
    bounds = [0, *cuts, len(data)]
    return {f"data/hi-{k + 1}.txt": data[a:b] for k, (a, b) in enumerate(pairwise(bounds))}


def make_pack(tmp_path: Path, files: dict[str, bytes], url: str = "", sizes: dict[str, int] | None = None):
    """The files in a raw folder (as stream_v1 names them) and a source list with their rows; returns (raw, source list)."""
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    sl = tmp_path / "source_list_v1_files.csv"
    with open(sl, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lane", "pack_id", "hub_id", "revision", "path", "bytes", "sha256", "url"])
        for path, data in files.items():
            (raw / Path(path).name).write_bytes(data)
            w.writerow(["indic", PACK, "ai4bharat/IndicCorpV2", "2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f", path,
                        (sizes or {}).get(path, len(data)), sha(data), f"{url}/{path}" if url else ""])
    return raw, sl


def convert_all(sl: Path, out: Path, piece_bytes: int, raw: Path | None = None, fetch=tt.fetch_range):
    """Every part of the pack, in stream order: [(part id, claim, out folder)]."""
    done = []
    for pid in tt.part_ids(PACK, sl, piece_bytes):
        folder = out / pid
        done.append((pid, tt.convert(pid, folder, raw, sl, piece_bytes, fetch=fetch), folder))
    return done


def rows(folder: Path, claim: dict) -> list[dict]:
    return pq.read_table(folder / claim["part"]).to_pylist()


def places(part_rows: list[dict]) -> list[tuple[int, str]]:
    """(stream_offset, text) of every line the rows hold, each row's own place and its repeats, in stream order."""
    out = []
    for r in part_rows:
        meta = json.loads(r["meta"])
        out += [(off, r["text"]) for off in (meta["stream_offset"], *meta["repeats"])]
    return sorted(out)


def test_part_ids_name_the_piece_and_pass_stream_v1s_checks():
    assert tt.parse_part("ind-hi-indiccorp--data__hi-1.txt--p00208") == ("ind-hi-indiccorp", "data/hi-1.txt", 208)
    assert tt.part_id("ind-doi-indiccorp", "data/dg.txt", 0) == "ind-doi-indiccorp--data__dg.txt--p00000"
    for bad in ("ind-hi-indiccorp--data__hi-1.txt--p208", "ind-hi-indiccorp--data__hi-1.txt", "data__hi-1.txt--p00001",
                "ind-hi-indiccorp--data/hi-1.txt--p00001", "ind-hi-indiccorp--data__hi-1.parquet--p00001",
                "ind-hi-indiccorp--data__hi-1.txt--p0000x", "ind-hi-indiccorp--data__hi-1.txt--p٠٠٠٠١"):
        with pytest.raises(ValueError, match="expected <pack>--"):
            tt.parse_part(bad)
    ids = tt.part_ids(PACK)  # the real source list: hi-1, hi-2, hi-3 of 26,661,096,882 bytes each
    assert len(ids) == 3 * 209 and ids[0] == "ind-hi-indiccorp--data__hi-1.txt--p00000"
    assert ids[208] == "ind-hi-indiccorp--data__hi-1.txt--p00208" and ids[209] == "ind-hi-indiccorp--data__hi-2.txt--p00000"
    assert [tt.parse_part(p)[1:] for p in ids[:2]] == [("data/hi-1.txt", 0), ("data/hi-1.txt", 1)]
    assert sum(len(tt.part_ids(p)) for p in ("ind-pa-indiccorp", "ind-ne-indiccorp", "ind-as-indiccorp", "ind-gom-indiccorp",
                                              "ind-mai-indiccorp", "ind-doi-indiccorp", "ind-brx-indiccorp")) == 837 - 627
    spec = importlib.util.spec_from_file_location("stream_v1", LAB / "teams/02-data-b/pipeline/stream_v1.py")
    stream_v1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stream_v1)
    queue = [{"part": p, "worker": "shared", "files": []} for p in ids]
    stream_v1.check_part_ids(queue)  # file names, each once
    assert {stream_v1._pack_of(p) for p in ids} == {PACK}  # the pack the store guard checks
    stream_v1.check_worker_class(queue, "shared", "/x/corpus/shared/", known={PACK: "shared"})


@pytest.mark.parametrize("piece_bytes", [7, 50, 64, 97, 333, len(TEXT)])
def test_the_parts_hold_the_documents_of_the_rules_row_for_row(tmp_path, piece_bytes):
    files = hi_files()
    raw, sl = make_pack(tmp_path, files)
    got = [r for _, claim, folder in convert_all(sl, tmp_path / "out", piece_bytes, raw) for r in rows(folder, claim)]
    want = tp.expected_documents(files, piece_bytes=piece_bytes)
    assert [r["text"] for r in got] == LINES  # every line once, in order; blank lines dropped; spaces-only kept
    assert [(r["doc_id"], r["text"], json.loads(r["meta"])) for r in got] == [
        (d["doc_id"], d["text"], {"stream_offset": d["stream_offset"], "piece": d["piece"], "file": d["file"],
                                  "offset": d["offset"], "repeats": []}) for d in want]  # no line twice in TEXT
    assert {(r["pack_id"], r["source"], r["lang_label"], r["url"]) for r in got} == {
        (PACK, "ai4bharat/IndicCorpV2 | hin_Deva", "hin_Deva", None)}


@pytest.mark.parametrize("piece_bytes", [7, 50, 64, 333])
def test_the_round_trip_rebuilds_every_file_byte_for_byte(tmp_path, piece_bytes):
    """All parts' rows give the pack's stream back, and each file's sha256 is the source list's. The owned bytes of the
    pieces, in order, tile the stream: nothing missing, nothing read twice."""
    files = hi_files()
    raw, sl = make_pack(tmp_path, files)
    done = convert_all(sl, tmp_path / "out", piece_bytes, raw)
    total = sum(len(v) for v in files.values())
    stream = tt.rebuild(places([r for _, c, f in done for r in rows(f, c)]), 0, total, total)
    assert stream == b"".join(files.values())
    at = 0
    for data in files.values():
        assert sha(stream[at:at + len(data)]) == sha(data)
        at += len(data)
    owned = [c["piece"]["owned"] for _, c, _ in done]
    assert owned[0][0] == 0 and owned[-1][1] == total and all(x[1] == y[0] for x, y in pairwise(owned))
    for _, c, _ in done:
        a, b = c["piece"]["owned"]
        assert c["piece"]["owned_sha256"] == sha(TEXT[a:b])
    assert sum(c["piece"]["documents"] for _, c, _ in done) == len(LINES)
    assert sum(c["piece"]["lines"] for _, c, _ in done) == TEXT.count(b"\n")
    if piece_bytes == 7:
        assert any(c["rows"] == 0 and c["piece"]["owned"][0] == c["piece"]["owned"][1] for _, c, _ in done)  # inside a line


@pytest.mark.parametrize("piece_bytes", [5, 12, 40, 1000])
def test_a_line_repeated_in_a_piece_is_one_row_with_its_repeats(tmp_path, piece_bytes):
    """IndicCorpV2 repeats some short lines word for word. Under the week-1 rule they have one doc_id, and clean_job.py
    refuses a part with a doc_id twice: one row per distinct line in each part, every copy's place kept."""
    data = "न\n\nb\n\nन\n\ncc\n\nन\n\nb\n\nन".encode()  # न four times (the last without a newline), b twice
    files = {"data/hi-1.txt": data[:9], "data/hi-2.txt": data[9:]}
    raw, sl = make_pack(tmp_path, files)
    done = convert_all(sl, tmp_path / "out", piece_bytes, raw)
    want = tp.expected_documents(files, piece_bytes=piece_bytes)
    for _, c, f in done:
        ids = [r["doc_id"] for r in rows(f, c)]
        assert len(ids) == len(set(ids))  # what clean_job.py checks
        assert c["piece"]["repeated_lines"] == c["piece"]["non_empty_lines"] - c["rows"]
    got = places([r for _, c, f in done for r in rows(f, c)])
    assert got == [(d["stream_offset"], d["text"]) for d in want]  # every line, at its place
    assert tt.rebuild(got, 0, len(data), len(data)) == data
    if piece_bytes == 1000:  # one piece per file: hi-1 holds न twice, hi-2 holds न twice and b once more
        (_, c1, f1), (_, c2, f2) = done
        assert [(r["text"], json.loads(r["meta"])["repeats"]) for r in rows(f1, c1)] == [("न", [8]), ("b", [])]
        assert [(r["text"], json.loads(r["meta"])["repeats"]) for r in rows(f2, c2)] == [
            ("cc", []), ("न", [len(data) - 3]), ("b", [])]
        assert (c1["piece"]["repeated_lines"], c2["piece"]["repeated_lines"]) == (1, 1)


@pytest.mark.parametrize("piece_bytes", [3, 9, 20, 64, 1000])
def test_the_repeats_are_counted(tmp_path, piece_bytes):
    """TSAI on #1511: the claim counts the repeated lines. Counted here from the lines themselves (a line is a repeat when
    the same text started earlier in the same piece), it must equal the claim's repeated_lines and the number of offsets
    in the rows' meta.repeats, piece by piece and for every piece size."""
    lines = ["क", "ख", "क", "ग", "क", "ख", "घ", "क"] * 3
    data = "".join(t + "\n\n" for t in lines).encode()  # 5 bytes a line
    files = {"data/hi-1.txt": data[:31], "data/hi-2.txt": data[31:]}  # cut inside the 7th line's character
    raw, sl = make_pack(tmp_path, files)
    done = convert_all(sl, tmp_path / "out", piece_bytes, raw)
    by_piece: dict[str, list[str]] = {}
    for d in tp.expected_documents(files, piece_bytes=piece_bytes):
        by_piece.setdefault(d["piece"], []).append(d["text"])
    for _, c, f in done:
        p, texts = c["piece"], by_piece.get(c["piece"]["id"], [])
        in_meta = sum(len(json.loads(r["meta"])["repeats"]) for r in rows(f, c))
        assert p["repeated_lines"] == len(texts) - len(set(texts)) == in_meta, p["id"]
        assert (p["non_empty_lines"], p["documents"], c["rows"]) == (len(texts), len(set(texts)), len(set(texts)))
    total = sum(c["piece"]["repeated_lines"] for _, c, _ in done)
    if piece_bytes == 1000:  # one piece per file: hi-1 holds lines 1 to 7 (क 3 times, ख 2), hi-2 the other 17
        assert [c["piece"]["repeated_lines"] for _, c, _ in done] == [3, 17 - 4] and total == 16


def test_the_claim_is_part_claim_v1_with_the_hash_of_the_piece_as_downloaded(tmp_path):
    files = hi_files()
    raw, sl = make_pack(tmp_path, files)
    pid = "ind-hi-indiccorp--data__hi-2.txt--p00003"
    claim = tt.convert(pid, tmp_path / "out", raw, sl, piece_bytes=50)
    part = tmp_path / "out" / claim["part"]
    assert claim["part"] == "train/ind-hi-indiccorp/part-hi-2-p00003.parquet"
    assert (claim["schema"], claim["sha256"], claim["bytes"], claim["rows"]) == (
        "part-claim-v1", sha(part.read_bytes()), part.stat().st_size, pq.ParquetFile(part).metadata.num_rows)
    p = claim["piece"]
    hi2 = files["data/hi-2.txt"]
    assert (p["id"], p["file"], p["start"], p["end"], p["piece_bytes"]) == ("data/hi-2.txt:00003", "data/hi-2.txt", 150, 200, 50)
    assert p["sha256"] == sha(hi2[150:200])  # TSAI ruling on #1462: a hash per piece after download
    assert claim["piece_sha256"] == p["sha256"]  # top level, for clean_job.py to keep in the part manifest (TSAI, #1511)
    assert (p["stream_start"], p["stream_end"]) == (100 + 150, 100 + 200)
    assert p["file_sha256"] == sha(hi2) and p["file_bytes"] == len(hi2)
    assert set(p["code_sha256"]) == {"txt_pieces.py", "txt_to_part.py"}
    assert json.loads((tmp_path / "out" / "claim.json").read_text(encoding="utf-8")) == claim


def test_team1_clean_job_accepts_the_claim(tmp_path):
    """clean_job.py --claim reads the claim with claimed(): it must take this one, with the part's split and pack."""
    try:
        spec = importlib.util.spec_from_file_location("clean_job", LAB / "teams/01-data-a/pipeline/clean_job.py")
        clean_job = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(clean_job)
    except Exception as err:  # Team 1's environment (tree-sitter and the rest) is not installed here
        pytest.skip(f"clean_job.py does not import here: {type(err).__name__}: {err}")
    raw, sl = make_pack(tmp_path, hi_files())
    claim = tt.convert("ind-hi-indiccorp--data__hi-1.txt--p00000", tmp_path / "out", raw, sl, piece_bytes=64)
    data, kept = clean_job.claimed(tmp_path / "out" / "claim.json")
    assert data["shards"] == [{"path": claim["part"], "split": "train", "pack_id": PACK, "rows": claim["rows"],
                               "bytes": claim["bytes"], "sha256": claim["sha256"]}]
    assert kept == {k: claim[k] for k in ("schema", "part", "sha256", "bytes", "rows", "piece_sha256")}  # TSAI, #1511


def test_the_same_piece_gives_the_same_bytes(tmp_path):
    """A worker killed and started again converts the piece again: the part and the claim must not change."""
    raw, sl = make_pack(tmp_path, hi_files())
    pid = "ind-hi-indiccorp--data__hi-1.txt--p00001"
    one = tt.convert(pid, tmp_path / "a", raw, sl, piece_bytes=64)
    two = tt.convert(pid, tmp_path / "b", raw, sl, piece_bytes=64)
    assert one == two and (tmp_path / "a" / one["part"]).read_bytes() == (tmp_path / "b" / two["part"]).read_bytes()


def test_the_last_piece_of_hi1_reads_into_hi2_and_the_first_piece_of_hi2_skips_that_line(tmp_path):
    files = hi_files()
    raw, sl = make_pack(tmp_path, files)
    joint = TEXT.rindex(b"\n", 0, 100) + 1  # the start of the line that the cut at byte 100 runs through
    assert 50 <= joint < 100  # so at 50-byte pieces the last piece of hi-1, [50, 100), owns that line
    last = tt.convert("ind-hi-indiccorp--data__hi-1.txt--p00001", tmp_path / "a", raw, sl, piece_bytes=50)
    first = tt.convert("ind-hi-indiccorp--data__hi-2.txt--p00000", tmp_path / "b", raw, sl, piece_bytes=50)
    a, b = last["piece"]["owned"]
    assert a <= joint < 100 < b and first["piece"]["owned"][0] == b  # it reads into hi-2; hi-2's first piece starts after
    texts = [r["text"] for r in rows(tmp_path / "a", last)]
    assert TEXT[joint:TEXT.index(b"\n", joint)].decode() in texts
    assert all(json.loads(r["meta"])["stream_offset"] >= b for r in rows(tmp_path / "b", first))


def test_a_line_that_is_not_utf8_stops_the_piece_and_leaves_nothing(tmp_path, capsys):
    raw, sl = make_pack(tmp_path, {"data/hi-1.txt": b"ok\n\nbad \xff line\n\nfine\n"})
    out = tmp_path / "out"
    code = tt.main(["--part", "ind-hi-indiccorp--data__hi-1.txt--p00000", "--out", str(out), "--in", str(raw),
                    "--source-list", str(sl)])
    assert code == 1
    assert "data/hi-1.txt: the line at byte 4 is not valid UTF-8" in capsys.readouterr().err
    assert not any(p.is_file() for p in out.rglob("*"))


def test_the_round_trip_stops_a_part_that_lost_a_document(tmp_path, monkeypatch):
    """A converter that drops one document, or splits a line in two, is caught before the claim is written."""
    raw, sl = make_pack(tmp_path, hi_files())
    real = tp.documents
    monkeypatch.setattr(tt.tp, "documents", lambda *a, **k: real(*a, **k)[1:])
    with pytest.raises(ValueError, match="does not rebuild the piece's bytes"):
        tt.convert("ind-hi-indiccorp--data__hi-1.txt--p00000", tmp_path / "out", raw, sl, piece_bytes=64)
    assert not any(p.is_file() for p in (tmp_path / "out").rglob("*"))
    with pytest.raises(ValueError, match="overlaps"):
        tt.rebuild([(0, "abc"), (3, "def")], 0, 7, 7)  # one line read as two documents: same bytes, caught
    with pytest.raises(ValueError, match="holds a newline"):
        tt.rebuild([(0, "a\nb")], 0, 4, 4)


# ---- range requests against a server on 127.0.0.1 ------------------------------------------------------------------------
class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, files: dict[str, bytes]):
        super().__init__(("127.0.0.1", 0), Handler)
        self.files, self.seen = files, []
        self.drop_after = 0  # cut the next body longer than this after this many bytes (once)
        self.faults = []  # answers for the next requests, in order: "503", or "reset" (close before any answer)
        self.ignore_range = False
        self.size_says = None  # the size the Content-Range names, if not the file's


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        data = self.server.files.get(self.path.lstrip("/"))
        if data is None:
            self.send_error(404)
            return
        rng = self.headers.get("Range")
        self.server.seen.append(rng)
        if self.server.faults:
            fault = self.server.faults.pop(0)
            if fault == "503":
                self.send_error(503)
            self.close_connection = True  # "reset": no answer at all
            return
        if rng is None or self.server.ignore_range:
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        a, b = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", rng).groups())
        body = data[a:b + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {a}-{b}/{self.server.size_says or len(data)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.server.drop_after and len(body) > self.server.drop_after:
            self.wfile.write(body[:self.server.drop_after])
            self.server.drop_after = 0
            self.close_connection = True
            return
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    srv = Server({})
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv
    srv.shutdown()
    srv.server_close()


NO_WAIT = functools.partial(tt.fetch_range, sleep=lambda s: None)


def test_range_requests_with_a_dropped_connection_give_the_same_parts(tmp_path, server):
    files = hi_files()
    server.files = dict(files)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    raw, sl = make_pack(tmp_path, files, url=url)
    local = convert_all(sl, tmp_path / "local", 64, raw)
    server.faults = ["503", "reset"]  # the first request gets a 503, the second no answer: each is asked again
    server.drop_after = 10  # the first body longer than 10 bytes stops after 10 bytes; the download continues from there
    remote = convert_all(sl, tmp_path / "remote", 64, None, fetch=NO_WAIT)
    assert server.faults == [] and server.drop_after == 0
    assert all(r is not None for r in server.seen)  # only range requests, never the whole file
    for (pid, c1, f1), (_, c2, f2) in zip(local, remote, strict=True):
        assert (f1 / c1["part"]).read_bytes() == (f2 / c2["part"]).read_bytes(), pid
        assert c2["piece"]["read_from"].startswith("HTTP range requests") and c1["piece"]["read_from"] == "local copy"
        assert {k: v for k, v in c1["piece"].items() if k not in ("read_from", "bytes_fetched_around")} == {
            k: v for k, v in c2["piece"].items() if k not in ("read_from", "bytes_fetched_around")}


def test_a_server_that_ignores_range_or_names_another_size_stops_the_download(tmp_path, server):
    files = hi_files()
    server.files = dict(files)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    _, sl = make_pack(tmp_path, files, url=url)
    pid = "ind-hi-indiccorp--data__hi-1.txt--p00000"
    server.ignore_range = True
    with pytest.raises(tt.FetchError, match="got HTTP 200, not 206"):
        tt.convert(pid, tmp_path / "a", None, sl, piece_bytes=64, fetch=NO_WAIT)
    server.ignore_range, server.size_says = False, 10**9
    with pytest.raises(tt.FetchError, match=r"Content-Range 'bytes 0-63/1000000000', expected 'bytes 0-63/100'"):
        tt.convert(pid, tmp_path / "b", None, sl, piece_bytes=64, fetch=NO_WAIT)
    assert not any(p.is_file() for p in tmp_path.glob("[ab]/**/*"))


def test_main_lists_the_parts_and_prints_the_claim(tmp_path, capsys):
    raw, sl = make_pack(tmp_path, hi_files())
    assert tt.main(["--list-parts", PACK, "--source-list", str(sl), "--piece-bytes", "200"]) == 0
    assert capsys.readouterr().out.split() == ["ind-hi-indiccorp--data__hi-1.txt--p00000",
                                               "ind-hi-indiccorp--data__hi-2.txt--p00000",
                                               "ind-hi-indiccorp--data__hi-2.txt--p00001",
                                               "ind-hi-indiccorp--data__hi-3.txt--p00000"]
    assert tt.main(["--part", "ind-hi-indiccorp--data__hi-3.txt--p00000", "--out", str(tmp_path / "o"), "--in", str(raw),
                    "--source-list", str(sl), "--piece-bytes", "200"]) == 0
    assert json.loads(capsys.readouterr().out)["piece"]["file"] == "data/hi-3.txt"
    with pytest.raises(SystemExit):
        tt.main(["--part", "ind-hi-indiccorp--data__hi-3.txt--p00000"])  # no --out
