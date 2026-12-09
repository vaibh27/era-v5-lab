"""Tests of count_look_alikes.py on small Parquet files built here.

Run: python -m pytest teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/f1_007 -q
"""
import importlib.util
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
AT = "@"
spec = importlib.util.spec_from_file_location("count_look_alikes", HERE / "count_look_alikes.py")
count = importlib.util.module_from_spec(spec)
spec.loader.exec_module(count)


def write(path, pack, texts):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"pack_id": [pack] * len(texts), "text": texts, "doc_id": [str(i) for i in range(len(texts))]}), path)


def test_only_addresses_at_the_three_names_and_under_them_count(tmp_path):
    write(tmp_path / "a.parquet", "cadj-commits", [
        f"mail me{AT}test.com and you{AT}Email.com",
        f"git{AT}ci.domain.com, x{AT}mydomain.com, y{AT}example.com, z{AT}host.test",
        f"no address at test.com here, and logo{AT}2x.png",
    ])
    rows, packs = count.count_file(tmp_path / "a.parquet")
    assert rows == 3
    assert packs == {"cadj-commits": {"documents": 2, "addresses": 3, "test.com": 1, "email.com": 1, "domain.com": 1}}


def test_main_counts_each_set_by_pack(tmp_path, capsys):
    write(tmp_path / "one/p1.parquet", "en-dclm", [f"a{AT}test.com", "plain"])
    write(tmp_path / "one/sub/p2.parquet", "code-java", [f"b{AT}domain.com c{AT}domain.com"])
    write(tmp_path / "two/p.parquet", "en-dclm", ["plain"])
    count.main([f"one={tmp_path / 'one'}", f"two={tmp_path / 'two'}", "--out", str(tmp_path / "out.json")])
    report = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    one, two = report["sets"]["one"], report["sets"]["two"]
    assert (one["files"], one["documents_read"], one["total"]["documents"], one["total"]["addresses"]) == (2, 3, 2, 3)
    assert one["packs"]["code-java"] == {"documents": 1, "addresses": 2, "domain.com": 2}
    assert (two["documents_read"], two["total"], two["packs"]) == (1, {}, {})
    assert "one: 2 files, 3 documents read" in capsys.readouterr().out
