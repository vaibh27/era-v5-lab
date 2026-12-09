"""CPU tests for range_read.py and the three scripts that read through it, with a stand-in server (no network).

    python3 -I -B -m pytest -q -p no:cacheprovider teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/test_range_read.py
"""
import http.client
import importlib.util
import json
import re
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import range_read as rr  # noqa: E402


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


zw, ns, nc = load("zwsp_contexts"), load("nepali_sample"), load("nepali_nnbsp_context")
IC_HUB, IC_REV = "ai4bharat/IndicCorpV2", "2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f"
FW_HUB, FW_REV, FW_PATH = ns.FW2
MiB = 2**20


class Virtual:
    """size bytes of a repeated pattern, with single bytes replaced at given offsets (a large file, built on demand)."""

    def __init__(self, pattern, size, patch=None):
        self.pattern, self.size, self.patch = pattern, size, patch or {}

    def __len__(self):
        return self.size

    def __getitem__(self, s):
        start, stop = s.start, min(s.stop, self.size)
        if stop <= start:
            return b""
        off, n = start % len(self.pattern), stop - start
        out = bytearray((self.pattern * ((off + n) // len(self.pattern) + 1))[off:off + n])
        for at, b in self.patch.items():
            if start <= at < stop:
                out[at - start] = b
        return bytes(out)


class Resp:
    """An answer read in blocks. `cut`: the connection closes after that many bytes (IncompleteRead); `reset`: the
    connection is reset after that many bytes (ConnectionResetError)."""

    def __init__(self, status, headers, body, cut=None, reset=None):
        self.status, self.headers, self.body, self.cut, self.reset = status, headers, body, cut, reset
        self.pos, self.reads = 0, []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n=-1):
        stop = len(self.body) if n is None or n < 0 else self.pos + n
        self.reads.append(n)
        for at, err in ((self.cut, "cut"), (self.reset, "reset")):
            if at is not None and stop > at:
                part, self.pos = self.body[self.pos:at], at
                if err == "cut":
                    raise http.client.IncompleteRead(part, len(self.body) - at)
                self.body = self.body[:at]          # what comes before the reset arrives; the rest never does
                if part:
                    return part
                raise ConnectionResetError("connection reset by peer")
        part, self.pos = self.body[self.pos:stop], min(stop, len(self.body))
        return part


class Server:
    """Answers Range requests from files {url: bytes or Virtual}. `claim` overrides the size a file is said to have;
    `faults` are used one a request, in order, before normal answers: each is (start, end, true answer) -> answer."""

    def __init__(self, files, claim=None, faults=()):
        self.files, self.claim, self.faults, self.calls = files, claim or {}, list(faults), []

    def __call__(self, req, timeout=None):
        start, end = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", req.get_header("Range")).groups())
        self.calls.append((req.full_url, start, end))
        data = self.files[req.full_url]
        body = bytes(data[start:end + 1])
        size = self.claim.get(req.full_url, len(data))
        answer = Resp(206, {"Content-Range": f"bytes {start}-{start + len(body) - 1}/{size}"}, body)
        return self.faults.pop(0)(start, end, answer) if self.faults else answer


def url(hub, rev, path):
    return f"https://huggingface.co/datasets/{hub}/resolve/{rev}/{path}"


@pytest.fixture
def listed(tmp_path, monkeypatch):
    """Writes a source list of (hub, revision, path, bytes) rows and points range_read at it."""
    def write(*rows):
        p = tmp_path / "source_list.csv"
        p.write_text("lane,pack_id,hub_id,revision,path,bytes,sha256,url\n"
                     + "".join(f"indic,x,{h},{r},{q},{b},,\n" for h, r, q, b in rows), encoding="utf-8")
        monkeypatch.setattr(rr, "SOURCE_LIST", p)
    return write


def ranges(server, cap=64 * MiB):
    return rr.Ranges(cap, open_url=server, sleep=lambda s: None)


def ne_file(listed, data, path="data/ne.txt"):
    listed((IC_HUB, IC_REV, path, len(data)))
    return rr.HubFile(IC_HUB, IC_REV, path), {url(IC_HUB, IC_REV, path): data}


# range_read: size, short reads, loud failures

def test_the_size_comes_from_the_source_list():
    f = rr.HubFile(IC_HUB, IC_REV, "data/ne.txt")                  # the repository's own source list
    assert (f.size, f.name) == (14773136386, "ai4bharat/IndicCorpV2@2d7285e6/data/ne.txt")
    with pytest.raises(rr.ReadError, match=r"data/none\.txt: the source list gives \[\] as its bytes"):
        rr.HubFile(IC_HUB, IC_REV, "data/none.txt")


def test_a_range_is_read_whole(listed):
    data = bytes(range(256)) * 40
    f, files = ne_file(listed, data)
    r = ranges(Server(files))
    assert r.get(f, 100, 5099) == data[100:5100]
    assert r.get(f, 10_000, 99_999) == data[10_000:]                # cut at the end of the file
    assert (r.requests, r.retries, r.fetched) == (2, 0, 5000 + len(data) - 10_000)


def test_a_short_read_is_asked_again_for_the_rest(listed):
    data = bytes(range(256)) * 40
    f, files = ne_file(listed, data)
    server = Server(files, faults=[lambda s, e, a: Resp(206, a.headers, a.body, cut=1234)])
    r = ranges(server)
    assert r.get(f, 100, 5099) == data[100:5100]
    assert [c[1:] for c in server.calls] == [(100, 5099), (1334, 5099)]    # the second asks from the missing byte
    assert (r.requests, r.retries, r.fetched) == (2, 1, 5000)


def test_bytes_before_a_reset_are_kept_and_counted(listed):
    data = bytes(range(256)) * 40
    f, files = ne_file(listed, data)
    server = Server(files, faults=[lambda s, e, a: Resp(206, a.headers, a.body, reset=700)])
    r = ranges(server)
    assert r.get(f, 0, 2999) == data[:3000]
    assert [c[1:] for c in server.calls] == [(0, 2999), (700, 2999)]
    assert (r.requests, r.retries, r.fetched) == (2, 1, 3000)


def test_a_longer_answer_stops_at_one_byte_past(listed):
    data = bytes(range(256)) * 4096                                  # 1 MiB
    f, files = ne_file(listed, data)
    longer = lambda s, e, a: Resp(206, a.headers, data[s:])          # noqa: E731  the rest of the file, not 10 bytes
    r = ranges(Server(files, faults=[longer]))
    with pytest.raises(rr.ReadError, match=r"the server sent more than the 10 bytes of 0-9"):
        r.get(f, 0, 9)
    assert r.fetched == 11                                           # not the whole answer


def test_a_content_range_that_ends_past_the_range_asked_stops_the_run(listed):
    data = bytes(range(256)) * 40
    f, files = ne_file(listed, data)
    past = lambda s, e, a: Resp(206, {"Content-Range": f"bytes {s}-{e + 10}/{len(data)}"}, data[s:e + 11])  # noqa: E731
    r = ranges(Server(files, faults=[past]))
    with pytest.raises(rr.ReadError, match=r"data/ne\.txt: the server sent bytes 100-209, not inside the 100-199 asked"):
        r.get(f, 100, 199)
    assert (r.requests, r.fetched) == (1, 0)                         # not asked again, and no byte of it read


def test_a_content_range_that_ends_before_it_starts_stops_the_run(listed):
    data = bytes(range(256)) * 40
    f, files = ne_file(listed, data)
    backwards = lambda s, e, a: Resp(206, {"Content-Range": f"bytes {s}-{s - 1}/{len(data)}"}, b"")  # noqa: E731
    r = ranges(Server(files, faults=[backwards]))
    with pytest.raises(rr.ReadError, match=r"the server sent bytes 100-99, not inside the 100-199 asked"):
        r.get(f, 100, 199)
    assert r.requests == 1


def test_a_content_range_that_ends_early_is_a_short_read_asked_again(listed):
    data = bytes(range(256)) * 40
    f, files = ne_file(listed, data)
    early = lambda s, e, a: Resp(206, {"Content-Range": f"bytes {s}-{s + 99}/{len(data)}"}, data[s:s + 100])  # noqa: E731
    server = Server(files, faults=[early])
    r = ranges(server)
    assert r.get(f, 100, 1099) == data[100:1100]
    assert [c[1:] for c in server.calls] == [(100, 1099), (200, 1099)]    # the second asks from the byte after its end
    assert (r.requests, r.retries, r.fetched) == (2, 1, 1000)


def test_a_body_longer_than_its_content_range_stops_at_one_byte_past(listed):
    data = bytes(range(256)) * 40
    f, files = ne_file(listed, data)
    longer = lambda s, e, a: Resp(206, {"Content-Range": f"bytes {s}-{s + 99}/{len(data)}"}, data[s:e + 1])  # noqa: E731
    r = ranges(Server(files, faults=[longer]))
    with pytest.raises(rr.ReadError, match=r"the server sent more than the 100 bytes of 100-199"):
        r.get(f, 100, 1099)
    assert r.fetched == 101                                          # its Content-Range's bytes and the one byte past


def test_reads_take_blocks(listed, monkeypatch):
    monkeypatch.setattr(rr, "BLOCK", 1000)
    data = bytes(range(256)) * 40
    f, files = ne_file(listed, data)
    seen = []

    def watch(s, e, a):
        seen.append(a)
        return a
    r = ranges(Server(files, faults=[watch]))
    assert r.get(f, 0, 2499) == data[:2500]
    assert seen[0].reads == [1000, 1000, 501, 1]                      # the last asks for one byte past and gets none


def test_a_network_error_is_asked_again(listed):
    data = bytes(range(256)) * 40
    f, files = ne_file(listed, data)

    def reset(s, e, a):
        raise ConnectionResetError("connection reset by peer")
    r = ranges(Server(files, faults=[reset]))
    assert r.get(f, 0, 999) == data[:1000] and (r.requests, r.retries, r.fetched) == (2, 1, 1000)


def test_a_range_still_short_fails_loudly_with_its_byte(listed):
    data = bytes(range(256)) * 40
    f, files = ne_file(listed, data)
    short = lambda s, e, a: Resp(206, {"Content-Range": f"bytes {s}-{s + 9}/{len(data)}"}, a.body[:10])  # noqa: E731
    r = ranges(Server(files, faults=[short] * rr.TRIES))
    with pytest.raises(rr.ReadError, match=r"IndicCorpV2@2d7285e6/data/ne\.txt: short read at byte 130: 30 of the "
                                           r"1000 bytes of 100-1099 after 3 requests"):
        r.get(f, 100, 1099)
    assert r.requests == rr.TRIES


def test_a_size_unlike_the_source_list_stops_the_run_at_once(listed):
    data = bytes(1000)
    f, files = ne_file(listed, data)
    r = ranges(Server(files, claim={f.url: 999}))
    with pytest.raises(rr.ReadError, match=r"data/ne\.txt: the server has 999 bytes for this file, the source list 1000"):
        r.get(f, 0, 99)
    assert r.requests == 1                                           # not asked again


def test_a_server_that_ignores_the_range_stops_the_run(listed):
    data = bytes(1000)
    f, files = ne_file(listed, data)
    whole = lambda s, e, a: Resp(200, {"Content-Length": str(len(data))}, data)  # noqa: E731
    with pytest.raises(rr.ReadError, match=r"answered 200 without the byte range 100-199"):
        ranges(Server(files, faults=[whole])).get(f, 100, 199)
    assert ranges(Server(files, faults=[whole])).get(f, 0, 999) == data          # the whole file, sent whole


def test_the_download_cap(listed):
    f, files = ne_file(listed, bytes(1000))
    server = Server(files)
    with pytest.raises(rr.ReadError, match="download cap of 100 bytes"):
        ranges(server, cap=100).get(f, 0, 999)
    assert server.calls == []


def test_window_lines_keep_whole_lines_only(listed):
    data = "first\n\nab\ncd\n\n  \nef\nlast".encode()
    f, _ = ne_file(listed, data)
    assert rr.window_lines(f, 0, data[:12]).to_pylist() == ["first", "ab"]          # starts the file: line 1 kept
    assert rr.window_lines(f, 3, data[3:16]).to_pylist() == ["ab", "cd"]            # cut lines at both ends left out
    assert rr.window_lines(f, 8, data[8:]).to_pylist() == ["cd", "ef", "last"]      # ends the file: last line kept


def test_a_line_that_is_not_utf8_fails_with_its_byte(listed):
    bad = 43 * 23                       # the first byte of a line (the pattern is 23 bytes)
    data = Virtual("\u0928\u092e\u0938\u094d\u0924\u0947\u0964\n\n".encode(), 4096, patch={bad: 0xFF})
    f, _ = ne_file(listed, data)
    with pytest.raises(rr.ReadError, match=rf"data/ne\.txt: not UTF-8 at byte {bad}$"):
        rr.window_lines(f, 500, data[500:2000])


def test_a_window_with_no_whole_line_fails(listed):
    data = b"x" * 5000 + b"\n" + b"y" * 5000
    f, _ = ne_file(listed, data)
    with pytest.raises(rr.ReadError, match=r"no whole line in the 1000 bytes from byte 100"):
        rr.window_lines(f, 100, data[100:1100])
    with pytest.raises(rr.ReadError, match=r"no whole line in the 2000 bytes from byte 4000"):
        rr.window_lines(f, 4000, data[4000:6000])                                   # one newline: no line ends inside


def test_a_window_inside_a_long_line_is_read_on_and_listed(listed):
    data = b"a\n" + b"x" * 3000 + b"\nshort\nlast\n" + b"y" * 5000
    f, files = ne_file(listed, data)
    r = ranges(Server(files))
    lines, raw = rr.window(r, f, 100, 1000)                         # 1000 and 2000 bytes hold no whole line
    assert lines.to_pylist() == ["short", "last"] and raw == data[100:3100]
    assert r.read_on == [{"file": f.name, "start": 100, "bytes": 3000}]
    lines, raw = rr.window(r, f, 0, 1000)                           # a window that holds one is not read on
    assert lines.to_pylist() == ["a"] and len(raw) == 1000 and len(r.read_on) == 1


def test_a_window_with_no_whole_line_in_most_bytes_fails(listed, monkeypatch):
    monkeypatch.setattr(rr, "MOST", 2000)
    f, files = ne_file(listed, b"x" * 9000 + b"\n")
    with pytest.raises(rr.ReadError, match=r"data/ne\.txt: no whole line in the 2000 bytes from byte 100"):
        rr.window(ranges(Server(files)), f, 100, 1000)


def test_parquet_strings_that_are_not_utf8_fail_with_their_row_group(listed):
    f, _ = ne_file(listed, bytes(10))
    bad = pa.array([b"ok", b"\xff\xfe"], pa.binary()).view(pa.string())
    with pytest.raises(rr.ReadError, match=r"data/ne\.txt: row group 3: .*UTF-?8"):
        rr.valid_utf8(f, "row group 3", bad)
    good = pa.array(["ok"])
    assert rr.valid_utf8(f, "row group 0", good) is good


# the three scripts read through range_read, and fail loudly

def reference_docs(data, spans):
    """The non-blank lines wholly inside each span, by plain Python (the windows the scripts read)."""
    docs = []
    for start, end in spans:
        lines = bytes(data[start:end + 1]).split(b"\n")
        lines = lines[1:] if start else lines
        lines = lines[:-1] if end < len(data) - 1 else lines
        docs += [x.decode() for x in lines if x.decode().strip()]
    return docs


def eight(size):
    step = size // 8
    return [(k * step, k * step + MiB - 1) for k in range(8)]


def test_zwsp_contexts_counts_through_the_reader(listed, tmp_path, monkeypatch, capsys):
    ne = Virtual("\u0915\u094d\u200b\u0937 \u0916\n\n".encode(), 9 * MiB + 123)         # over 8 MiB: eight 1 MiB ranges
    dg = ("\u0921\u094d\u200b\u0917\n\n" * 50).encode()                             # small: read whole
    listed((IC_HUB, IC_REV, "data/ne.txt", len(ne)), (IC_HUB, IC_REV, "data/dg.txt", len(dg)))
    monkeypatch.setattr(zw, "INDICCORP", {"ind-ne-indiccorp": "data/ne.txt", "ind-doi-indiccorp": "data/dg.txt"})
    server = Server({url(IC_HUB, IC_REV, "data/ne.txt"): ne, url(IC_HUB, IC_REV, "data/dg.txt"): dg})
    (tmp_path / "v0").mkdir()
    assert zw.main([str(tmp_path / "v0"), str(tmp_path / "out.json")], ranges=ranges(server)) == 0
    got = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["indiccorp_samples"]
    n = len(reference_docs(ne, eight(len(ne))))
    assert (got["ind-ne-indiccorp"]["lines"], got["ind-ne-indiccorp"]["zwsp"]) == (n, n)
    assert got["ind-ne-indiccorp"]["after_virama"] == n and got["ind-ne-indiccorp"]["bytes_read"] == 8 * MiB
    assert (got["ind-doi-indiccorp"]["lines"], got["ind-doi-indiccorp"]["after_virama"]) == (50, 50)


def test_zwsp_contexts_fails_loudly_and_writes_nothing(listed, tmp_path, monkeypatch, capsys):
    size = 9 * MiB + 123
    bad_at = 18 * ((eight(size)[3][0] + 5000) // 18)      # in the fourth range, the first byte of a line (18 bytes)
    ne = Virtual("\u0915\u094d\u200b\u0937 \u0916\n\n".encode(), size, patch={bad_at: 0xFF})
    listed((IC_HUB, IC_REV, "data/ne.txt", size))
    monkeypatch.setattr(zw, "INDICCORP", {"ind-ne-indiccorp": "data/ne.txt"})
    (tmp_path / "v0").mkdir()
    rc = zw.main([str(tmp_path / "v0"), str(tmp_path / "out.json")],
                 ranges=ranges(Server({url(IC_HUB, IC_REV, "data/ne.txt"): ne})))
    assert rc == 1 and not (tmp_path / "out.json").exists()
    assert capsys.readouterr().err.strip() == f"FAILED {IC_HUB}@{IC_REV[:8]}/data/ne.txt: not UTF-8 at byte {bad_at}"


def fw2_parquet(tmp_path):
    pq.write_table(pa.table({"text": ["\u0915 \u0964", "\u0916\u202f\u0964", "\u0917\u0964", "\u0918"]}), tmp_path / "fw2.parquet", row_group_size=2)
    return (tmp_path / "fw2.parquet").read_bytes()


def test_nepali_sample_counts_through_the_reader(listed, tmp_path):
    fw = fw2_parquet(tmp_path)
    ne = Virtual("\u0915\u202f\u0964 \u0916 \u0964\n\n".encode(), 9 * MiB + 77)
    listed((FW_HUB, FW_REV, FW_PATH, len(fw)), (IC_HUB, IC_REV, "data/ne.txt", len(ne)))
    server = Server({url(FW_HUB, FW_REV, FW_PATH): fw, url(IC_HUB, IC_REV, "data/ne.txt"): ne})
    assert ns.main([str(tmp_path / "out.json")], ranges=ranges(server, cap=ns.CAP)) == 0
    got = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    f = got["ind-ne-fw2"]
    assert (f["row_groups_read"], f["docs"], f["nnbsp"]) == ([0, 1], 4, 1)
    assert (f["danda_after_letter_space"], f["danda_after_letter_nnbsp"], f["danda_after_letter_none"]) == (1, 1, 1)
    n = len(reference_docs(ne, eight(len(ne))))
    i = got["ind-ne-indiccorp"]
    assert (i["docs"], i["danda_after_letter_nnbsp"], i["danda_after_letter_space"]) == (n, n, n)
    assert got["meta"]["range_retries"] == 0


def test_nepali_sample_fails_loudly_on_a_size_unlike_the_list(listed, tmp_path, capsys):
    fw = fw2_parquet(tmp_path)
    listed((FW_HUB, FW_REV, FW_PATH, len(fw)), (IC_HUB, IC_REV, "data/ne.txt", 9 * MiB))
    server = Server({url(FW_HUB, FW_REV, FW_PATH): fw, url(IC_HUB, IC_REV, "data/ne.txt"): Virtual(b"a\n", 9 * MiB)},
                    claim={url(IC_HUB, IC_REV, "data/ne.txt"): 9 * MiB + 1})
    assert ns.main([str(tmp_path / "out.json")], ranges=ranges(server, cap=ns.CAP)) == 1
    assert not (tmp_path / "out.json").exists()
    assert capsys.readouterr().err.strip() == (f"FAILED {IC_HUB}@{IC_REV[:8]}/data/ne.txt: the server has "
                                               f"{9 * MiB + 1} bytes for this file, the source list {9 * MiB}")


def test_nepali_nnbsp_context_counts_through_the_reader(listed, capsys):
    ne = Virtual("\u0915\u202f\u0964 \u0916\u202f?\n\n".encode(), 9 * MiB + 5)
    f, files = ne_file(listed, ne)
    assert nc.main(ranges=ranges(Server(files))) == 0
    out = capsys.readouterr().out.splitlines()
    n = len(reference_docs(ne, eight(len(ne))))
    assert json.loads(out[0]) == {"docs": n, "nnbsp_followed_by": {"U+0964": n, "U+003F": n}, "letter_then_nnbsp": 2 * n}
    assert json.loads(out[1])["range_requests"] == 8


def test_nepali_nnbsp_context_fails_loudly_on_a_short_read(listed, capsys):
    ne = Virtual("\u0915\u202f\u0964\n\n".encode(), 9 * MiB + 5)
    f, files = ne_file(listed, ne)
    short = lambda s, e, a: Resp(206, {"Content-Range": f"bytes {s}-{s + 99}/{len(ne)}"}, a.body[:100])  # noqa: E731
    assert nc.main(ranges=ranges(Server(files, faults=[short] * rr.TRIES))) == 1
    assert capsys.readouterr().err.strip() == (f"FAILED {f.name}: short read at byte 300: 300 of the {MiB} bytes of "
                                               f"0-{MiB - 1} after 3 requests")
