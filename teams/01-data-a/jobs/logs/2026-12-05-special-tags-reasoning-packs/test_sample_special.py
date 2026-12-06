"""CPU tests for sample_special.py, with a local stand-in for the Hub file system (no network).

    python -m pytest -q teams/01-data-a/jobs/logs/2026-12-05-special-tags-reasoning-packs/test_sample_special.py
"""
import importlib.util, json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("sample_special", Path(__file__).with_name("sample_special.py"))
ss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ss)

HUB, REV = "org/repo", "a" * 40
LINES = [{"text": "def f(): pass", "evaluation": "<think>ok</think> fine", "old_text": "x"},
         {"text": "", "evaluation": "<think>ok</think>", "old_text": "y <|endoftext|>"},
         {"text": None, "evaluation": "<think>", "old_text": "z"},
         {"evaluation": "<think>", "old_text": "w"},
         {"text": "print(1)", "evaluation": "plain", "old_text": "v", "size": 0}]


class FakeFS:
    """Opens datasets/<hub>@<rev>/<path> under a local folder; `deny` paths raise a 403, `flaky` paths fail once."""
    def __init__(self, root, deny=(), flaky=()):
        self.root, self.deny, self.flaky, self.opens = Path(root), set(deny), set(flaky), []

    def open(self, p, mode="rb", block_size=None):
        self.opens.append(p)
        name = p.split("/", 3)[3]
        if name in self.deny:
            raise OSError("403 Client Error. (Request ID: Root=1-abc;Parent=def)")
        if name in self.flaky:
            self.flaky.discard(name)
            raise OSError("Connection reset (Request ID: Root=1-xyz)")
        return open(self.root / p, mode)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    d = tmp_path / "hub" / "datasets" / f"{HUB}@{REV}"
    d.mkdir(parents=True)
    (d / "a.jsonl").write_text("".join(json.dumps(r) + "\n" for r in LINES), encoding="utf-8")
    (d / "b.jsonl").write_text(json.dumps(LINES[0]) + "\n", encoding="utf-8")
    files = {"p": [(HUB, REV, "a.jsonl", 1), (HUB, REV, "b.jsonl", 1)]}
    monkeypatch.setattr(ss, "plan", lambda packs, k: {p: files.get(p, []) for p in packs})
    return tmp_path


def run(tmp, fs, *extra):
    ev = tmp / "evidence.json"
    assert ss.main(["--out", str(tmp / "out"), "--packs", "p", "--evidence", str(ev), *extra], fs=fs) == 0
    return json.loads(ev.read_text(encoding="utf-8"))


def test_literal_counts_fields_and_converter_field(setup):
    ev = run(setup, FakeFS(setup / "hub"), "--field", "p=text")
    s = ev["packs"]["p"]
    assert (s["docs"], s["docs_with_special"]) == (6, 5)
    assert s["per_tag"] == {"</think>": 3, "<think>": 5, "<|endoftext|>": 1}
    assert s["docs_with_think_or_tool_call"] == 5
    assert s["fields"]["text"] == {"nonempty": 3, "empty": 1, "null": 1, "missing": 1, "docs_with_special": 0}
    assert s["fields"]["size"] == {"nonempty": 1, "empty": 0, "null": 0, "missing": 5, "docs_with_special": 0}
    assert s["fields"]["evaluation"]["docs_with_special"] == 5 and s["fields"]["old_text"]["docs_with_special"] == 1
    assert s["converter_field_counts"] == {"docs": 6, "nonempty": 3, "empty_null_or_missing": 3, "docs_with_special": 0}


def test_encoding_check_is_separate_and_capped(setup):
    ev = run(setup, FakeFS(setup / "hub"), "--encode-max", "2")
    s, a = ev["packs"]["p"], next(r for r in ev["files"] if r["path"] == "a.jsonl")
    assert a["affected_docs"] == [1, 2, 3, 4] and a["docs_with_special"] == 4
    assert (a["encoding_checked"], a["encoding_confirmed"]) == (2, 2)
    assert a["encoded"][0]["special_ids"] == {"evaluation": [128512, 128601]}
    assert a["encoded"][1]["special_ids"]["old_text"] == [130822]
    assert (s["encoding_checked"], s["docs_with_special"]) == (3, 5)


def test_cache_reused_only_when_key_matches(setup):
    fs = FakeFS(setup / "hub")
    run(setup, fs)
    assert len(fs.opens) == 2
    run(setup, fs)
    assert len(fs.opens) == 2                       # same key: both reused
    run(setup, fs, "--docs", "3")
    assert len(fs.opens) == 4                       # sample size changed: both read again
    f = setup / "out" / "p__a.jsonl.json"
    rec = json.loads(f.read_text(encoding="utf-8"))
    rec["key"]["tokenizer_sha256"] = "0" * 64
    f.write_text(json.dumps(rec), encoding="utf-8")
    run(setup, fs, "--docs", "3")
    assert len(fs.opens) == 5                       # tokenizer changed for one file: that file read again


def test_failures_retried_and_evidence_reproducible(setup, monkeypatch):
    monkeypatch.setattr(ss.time, "sleep", lambda s: None)
    ev1 = run(setup, FakeFS(setup / "hub", deny={"b.jsonl"}, flaky={"a.jsonl"}))
    b = next(r for r in ev1["files"] if r["path"] == "b.jsonl")
    assert b["status"] == "no access" and "Request ID" not in b["error"]
    assert ev1["packs"]["p"]["not_read"] == {"b.jsonl": "no access"}
    assert next(r for r in ev1["files"] if r["path"] == "a.jsonl")["status"] == "read"   # network error retried
    first = (setup / "evidence.json").read_bytes()
    run(setup, FakeFS(setup / "hub", deny={"b.jsonl"}))
    assert (setup / "evidence.json").read_bytes() == first          # same inputs, same evidence bytes
    ev3 = run(setup, FakeFS(setup / "hub"))                           # access granted: the cached refusal is retried
    assert ev3["packs"]["p"]["files_read"] == 2 and "seconds" not in json.dumps(ev3["files"])


def test_parquet_nulls_and_empty(setup, monkeypatch):
    import pyarrow as pa, pyarrow.parquet as pq
    d = setup / "hub" / "datasets" / f"{HUB}@{REV}"
    pq.write_table(pa.table({"text": ["a <tool_call>", "", None, "b"]}), d / "c.parquet")
    monkeypatch.setattr(ss, "plan", lambda packs, k: {"p": [(HUB, REV, "c.parquet", 1)]})
    s = run(setup, FakeFS(setup / "hub"))["packs"]["p"]
    assert s["fields"]["text"] == {"nonempty": 2, "empty": 1, "null": 1, "missing": 0, "docs_with_special": 1}
    assert s["per_tag"] == {"<tool_call>": 1} and s["encoding_confirmed"] == 1


# .txt and .json.gz readers, and loud failures (TSAI on #1450, 5 Dec 2026)

def use(monkeypatch, *names):
    monkeypatch.setattr(ss, "plan", lambda packs, k: {"p": [(HUB, REV, n, 1) for n in names]})


def test_parquet_all_fields_counts_nested_reasoning_once(setup, monkeypatch):
    import pyarrow as pa, pyarrow.parquet as pq
    d = setup / "hub" / "datasets" / f"{HUB}@{REV}"
    pq.write_table(pa.table({"text": ["plain", "<think>"],
                             "messages": [[{"content": "<tool_call>"}], [{"content": "</think>"}]]}),
                   d / "multi.parquet")
    monkeypatch.setattr(ss, "plan", lambda packs, k: {"p": [(HUB, REV, "multi.parquet", 1)]})
    fs = FakeFS(setup / "hub")
    default = run(setup, fs)["packs"]["p"]
    assert default["docs_with_think_or_tool_call"] == 1
    assert "messages" not in default["fields"]
    evidence = run(setup, fs, "--all-parquet-fields")
    assert len(fs.opens) == 2  # The field selection is part of the cache key.
    assert evidence["files"][0]["key"]["all_parquet_fields"] is True
    counted = evidence["packs"]["p"]
    assert counted["docs_with_think_or_tool_call"] == counted["docs_with_special"] == 2
    assert counted["fields"]["messages"]["docs_with_special"] == 2


def run_rc(tmp, fs, *extra):
    """main's exit code and the evidence, for runs that may fail."""
    ev = tmp / "evidence.json"
    rc = ss.main(["--out", str(tmp / "out"), "--packs", "p", "--evidence", str(ev), *extra], fs=fs)
    return rc, json.loads(ev.read_text(encoding="utf-8"))


def write_txt(setup, name, n, tagged=()):
    """n documents, each a line "dNN " + 7 characters, then a blank line: 13 bytes a document, so window starts are
    known. A tagged document's 7 characters are <think>."""
    body = "".join(f"d{i:02d} {'<think>' if i in tagged else 'xxxxxxx'}\n\n" for i in range(n))
    (setup / "hub" / "datasets" / f"{HUB}@{REV}" / name).write_bytes(body.encode("utf-8"))


def test_txt_windows_spread_over_the_file(setup, monkeypatch):
    write_txt(setup, "d.txt", 16, tagged={1, 2, 5, 6, 13})      # windows start at documents 0, 4, 8 and 12
    use(monkeypatch, "d.txt")
    s = run(setup, FakeFS(setup / "hub"), "--docs", "2")["packs"]["p"]
    assert (s["docs"], s["docs_with_special"], s["per_tag"]) == (8, 3, {"<think>": 3})   # documents 1, 5 and 13
    rec = json.loads((setup / "out" / "p__d.txt.json").read_text(encoding="utf-8"))
    assert rec["affected_docs"] == [2, 4, 8] and rec["key"]["txt_windows"] == 4
    assert s["fields"]["text"]["nonempty"] == 8


def test_txt_window_inside_a_line_leaves_it_to_the_window_before(setup, monkeypatch):
    write_txt(setup, "d.txt", 15, tagged={3, 4, 12})           # windows start inside documents 3, 7 and 11
    use(monkeypatch, "d.txt")
    s = run(setup, FakeFS(setup / "hub"), "--docs", "1")["packs"]["p"]
    assert (s["docs"], s["docs_with_special"]) == (4, 2)        # documents 0, 4, 8 and 12; 3 is not read


def test_txt_windows_do_not_overlap(setup, monkeypatch):
    write_txt(setup, "d.txt", 16, tagged={4, 7})
    use(monkeypatch, "d.txt")
    s = run(setup, FakeFS(setup / "hub"), "--docs", "100")["packs"]["p"]
    assert (s["docs"], s["docs_with_special"]) == (16, 2)       # every document once


def test_json_gz_reads_as_its_jsonl(setup, monkeypatch):
    import gzip
    d = setup / "hub" / "datasets" / f"{HUB}@{REV}"
    (d / "e.json.gz").write_bytes(gzip.compress((d / "a.jsonl").read_bytes()))
    use(monkeypatch, "a.jsonl")
    plain = run(setup, FakeFS(setup / "hub"))["packs"]["p"]
    use(monkeypatch, "e.json.gz")
    gz = run(setup, FakeFS(setup / "hub"))["packs"]["p"]
    assert (gz["docs"], gz["docs_with_special"]) == (5, 4)
    assert gz["per_tag"] == plain["per_tag"] == {"</think>": 2, "<think>": 4, "<|endoftext|>": 1}
    assert gz["fields"] == plain["fields"]


def test_a_line_that_is_not_json_fails_loudly(setup, monkeypatch, capsys):
    d = setup / "hub" / "datasets" / f"{HUB}@{REV}"
    (d / "bad.jsonl").write_text(json.dumps(LINES[0]) + "\nnot json\n" + json.dumps(LINES[1]) + "\n", encoding="utf-8")
    use(monkeypatch, "bad.jsonl")
    fs = FakeFS(setup / "hub")
    rc, ev = run_rc(setup, fs)
    rec = ev["files"][0]
    assert rc == 1 and rec["status"] == "error" and rec["error"].startswith("ParseError: line 2: not JSON")
    assert ev["packs"]["p"]["not_read"] == {"bad.jsonl": "error"} and len(fs.opens) == 1   # not retried
    assert "FAILED p bad.jsonl: ParseError: line 2" in capsys.readouterr().err


def test_a_txt_line_that_is_not_utf8_fails_loudly(setup, monkeypatch):
    (setup / "hub" / "datasets" / f"{HUB}@{REV}" / "d.txt").write_bytes(b"d00 xxxxxxx\n\n\xff\xfe bad\n\n")
    use(monkeypatch, "d.txt")
    rc, ev = run_rc(setup, FakeFS(setup / "hub"))
    assert rc == 1 and ev["files"][0]["error"] == "ParseError: byte 13: not UTF-8"


def test_a_format_without_a_reader_fails_loudly(setup, monkeypatch):
    use(monkeypatch, "x.jsonl.bz2")
    fs = FakeFS(setup / "hub")
    rc, ev = run_rc(setup, fs)
    assert rc == 1 and ev["files"][0]["error"] == "ParseError: no reader for this format (x.jsonl.bz2)"
    assert fs.opens == []                                       # not opened, not read as JSON lines


def test_jsonl_zst_reads_as_its_jsonl(setup, monkeypatch):
    import pyarrow as pa
    d = setup / "hub" / "datasets" / f"{HUB}@{REV}"
    sink = pa.BufferOutputStream()
    with pa.CompressedOutputStream(sink, "zstd") as z:
        z.write((d / "a.jsonl").read_bytes())
    (d / "h.jsonl.zst").write_bytes(sink.getvalue().to_pybytes())
    use(monkeypatch, "a.jsonl")
    plain = run(setup, FakeFS(setup / "hub"))["packs"]["p"]
    use(monkeypatch, "h.jsonl.zst")
    zst = run(setup, FakeFS(setup / "hub"))["packs"]["p"]
    assert (zst["docs"], zst["docs_with_special"]) == (5, 4)
    assert zst["per_tag"] == plain["per_tag"] and zst["fields"] == plain["fields"]


def test_a_file_off_the_hub_is_opened_by_its_url(setup, monkeypatch):
    d = setup / "hub" / "datasets" / f"{HUB}@{REV}"
    monkeypatch.setitem(ss.OFF_HUB, (HUB, "h.jsonl"), "https://example.org/h.jsonl")
    calls = []
    monkeypatch.setattr(ss, "open_url", lambda url, size: calls.append((url, size)) or open(d / "a.jsonl", "rb"))
    monkeypatch.setattr(ss, "plan", lambda packs, k: {"p": [(HUB, REV, "h.jsonl", 123)]})
    fs = FakeFS(setup / "hub")
    evidence = run(setup, fs)
    s = evidence["packs"]["p"]
    assert len(evidence["files"][0]["key"]["off_hub_url_sha256"]) == 64
    assert "https://example.org/h.jsonl" not in json.dumps(evidence)
    assert calls == [("https://example.org/h.jsonl", 123)] and fs.opens == []   # the URL, with the list's bytes
    assert (s["docs"], s["docs_with_special"]) == (5, 4)


def test_the_plan_sends_hplt_to_its_url_and_hub_packs_to_the_hub(monkeypatch):
    monkeypatch.setattr(ss, "SUPPLY", Path(__file__).resolve().parents[5] / "teams" / "02-data-b" / "supply")
    monkeypatch.setattr(ss, "OFF_HUB", {})
    files = ss.plan(["ind-hi-hplt", "ind-pa-indiccorp"], 4)
    hplt = files["ind-hi-hplt"]
    assert len(hplt) == 4 and all(path.endswith(".jsonl.zst") for _, _, path, _ in hplt)
    assert all(ss.OFF_HUB[(hub, path)].startswith("https://data.hplt-project.org/") for hub, _, path, _ in hplt)
    assert all((hub, path) not in ss.OFF_HUB for hub, _, path, _ in files["ind-pa-indiccorp"])


def test_results_of_the_old_format_are_read_again(setup):
    assert ss.FORMAT == 5
    fs = FakeFS(setup / "hub")
    run(setup, fs)
    f = setup / "out" / "p__a.jsonl.json"
    rec = json.loads(f.read_text(encoding="utf-8"))
    rec["key"]["format"] = 4
    f.write_text(json.dumps(rec), encoding="utf-8")
    run(setup, fs)
    assert len(fs.opens) == 3                                   # a.jsonl read again, b.jsonl reused
