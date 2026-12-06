"""first_1t_sizing.py: unique documents per lane from the one-read caps, on made-up tables.

  python3 -B -m pytest teams/01-data-a/dedup/tests/test_first_1t_sizing.py -q
"""
import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import first_1t_sizing as fs  # noqa: E402


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


@pytest.fixture
def tables(tmp_path):
    lanes = write(tmp_path / "lanes.csv", [
        {"lane": "real web text", "language": "", "demand_b": "200", "one_read_cap_b": "100"},
        {"lane": "real code", "language": "", "demand_b": "50", "one_read_cap_b": "10"},
        {"lane": "Indic", "language": "", "demand_b": "9", "one_read_cap_b": "6"},
        {"lane": "Indic", "language": "hi", "demand_b": "9", "one_read_cap_b": "6"}])
    sources = write(tmp_path / "sources.csv", [
        {"pack_id": "en-a", "lane": "real web text", "language": "", "inventory_b": "300"},
        {"pack_id": "en-b", "lane": "real web text", "language": "", "inventory_b": "100"},
        {"pack_id": "ind-hi-a", "lane": "Indic", "language": "hi", "inventory_b": "20"},
        {"pack_id": "code-x", "lane": "real code", "language": "", "inventory_b": ""}])
    supply = write(tmp_path / "supply.csv", [
        {"part": "English real", "pack_id": "en-a", "tokens_p1536": "3e11", "tokens_per_doc": "1,000"},
        {"part": "English real", "pack_id": "en-b", "tokens_p1536": "1e11", "tokens_per_doc": "500"},
        {"part": "Indic", "pack_id": "ind-hi-a", "tokens_p1536": "2e10", "tokens_per_doc": "800"},
        {"part": "code", "pack_id": "code-x", "tokens_p1536": "1e10", "tokens_per_doc": "2,000"}])
    return lanes, sources, supply


def test_documents_are_the_one_read_cap_over_token_weighted_tokens_per_document(tables):
    rows = {(r["lane"], r["language"]): r for r in fs.sizing(*(fs.read_csv(p) for p in tables))}
    # web: 300B at 1,000 and 100B at 500 per doc -> 400B over 0.5B docs = 800 tokens per doc
    assert rows[("real web text", "")]["tokens_per_doc"] == pytest.approx(800)
    assert rows[("real web text", "")]["docs"] == pytest.approx(100e9 / 800)
    assert rows[("real web text", "")]["docs_if_all_unique"] == pytest.approx(200e9 / 800)
    # a lane with no inventory pack that has a tokens-per-document size falls back to the supply list's part
    assert rows[("real code", "")]["tokens_per_doc"] == pytest.approx(2000)
    assert "supply list part 'code'" in rows[("real code", "")]["basis"]
    # Indic is counted per language; its total row is not counted twice
    assert ("Indic", "") not in rows and rows[("Indic", "hi")]["docs"] == pytest.approx(6e9 / 800)


def test_the_report_names_its_inputs_and_flags_what_does_not_fit_one_worker(tables, capsys):
    lanes, sources, supply = tables
    assert fs.main(["--lanes", str(lanes), "--sources", str(sources), "--supply", str(supply)]) == 0
    out = capsys.readouterr().out
    assert out.count("sha256 ") == 3
    web = next(line for line in out.splitlines() if line.startswith("real web text"))
    assert " no " in web  # 125 M documents > 40 M
    hi = next(line for line in out.splitlines() if line.startswith("Indic"))
    assert " yes " in hi
    assert "documents 138 M" in out  # web 125 M + code 5 M + hi 7.5 M


def test_the_sizes_are_21x6_and_without_the_duplicated_part():
    # #1487: 2,420 of 1,409,779 documents in pairs; 21x6 band pairs and candidates (the code-heavy upper end / 9.4)
    assert fs.IN_PAIRS == pytest.approx(2420 / 1409779, abs=1e-4)
    assert (fs.BAND_PAIRS, fs.CANDIDATES) == (0.31, (0.035, 0.23))
    assert fs.DEDUP_KB == 3.0   # measured: 3,018 B per document in a pair, the pairs included


def test_the_r2b_table_gives_each_lane_its_disk_memory_and_hours(tables, capsys):
    rows = fs.sizing(*(fs.read_csv(p) for p in tables))
    text = fs.r2b(rows, workers=4)
    lines = text.splitlines()
    # 137.5 M documents -> 7 buckets of at most 20 M
    assert "137 M documents, 7 buckets" in lines[0] or "138 M documents, 7 buckets" in lines[0]
    web = next(x for x in lines if x.startswith("real web text")).split()
    n = 125e6
    assert float(web[3]) == pytest.approx(n / 1e6, abs=0.1)                     # documents, M
    assert float(web[4]) == pytest.approx(n * 5.9e3 / 1e9, abs=1)                # signature files, low end, GB
    assert float(web[7]) == pytest.approx(n * (16 + 0.31 * 16) / 1e9, abs=0.1)   # scratch, GB (21x6 band pairs)
    assert float(web[9]) == pytest.approx(n * 0.0017 * 3e3 / 1e9, abs=0.1)      # dedup step, GB (3 KB a document)
    one, many = float(web[10]), float(web[13])
    assert many == pytest.approx(one / 4, abs=0.02)
    assert next(x for x in lines if x.startswith("all lanes"))
    assert fs.main(["--lanes", str(tables[0]), "--sources", str(tables[1]), "--supply", str(tables[2]),
                    "--workers", "4"]) == 0
    assert "R2b (global_dedup_sharded.py)" in capsys.readouterr().out
