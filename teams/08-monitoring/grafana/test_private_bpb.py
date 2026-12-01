"""Check private BPB panel layout and ClickHouse queries."""

import json
import math
from pathlib import Path
import sys
import uuid

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clickhouse"))
from load_jsonl import ch_Exec, ensure_schema  # noqa: E402


def panels():
    """Read the private dashboard panels."""
    dashboard = json.loads((Path(__file__).parent / "private_v1.json").read_text(encoding="utf-8"))
    return dashboard["panels"]


def test_bpb_panel_layout_and_ids():
    """Keep BPB in the training row and the slice chart below aggregate BPB."""
    items = panels()
    ids = [p["id"] for p in items]
    assert len(ids) == len(set(ids))
    by_id = {p["id"]: p for p in items}
    assert ids.index(1) + 1 == ids.index(44)
    assert by_id[1]["gridPos"]["y"] == 0
    assert by_id[44]["gridPos"]["y"] == 1
    assert by_id[2]["gridPos"]["y"] == 9
    assert ids.index(25) + 1 == ids.index(45)
    assert by_id[45]["gridPos"]["y"] == by_id[25]["gridPos"]["y"] + by_id[25]["gridPos"]["h"]
    assert ids.index(45) + 1 == ids.index(46)
    assert by_id[46]["gridPos"]["y"] == by_id[45]["gridPos"]["y"] + by_id[45]["gridPos"]["h"]


def test_private_dashboard_no_gridpos_overlaps():
    """Every pair of panels in private_v1.json must have non-overlapping gridPos within 24 columns."""
    items = panels()
    for i, a in enumerate(items):
        ga = a["gridPos"]
        assert ga["x"] >= 0 and ga["w"] > 0 and ga["h"] > 0
        assert ga["x"] + ga["w"] <= 24, f"panel {a['id']} exceeds 24 columns: {ga}"
        ax0, ay0, ax1, ay1 = ga["x"], ga["y"], ga["x"] + ga["w"], ga["y"] + ga["h"]
        for b in items[i + 1:]:
            gb = b["gridPos"]
            bx0, by0, bx1, by1 = gb["x"], gb["y"], gb["x"] + gb["w"], gb["y"] + gb["h"]
            assert ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0, (
                f"panels {a['id']} and {b['id']} overlap: {ga} vs {gb}"
            )


def _ch_available():
    """Return whether the configured ClickHouse server responds."""
    try:
        return "1" in ch_Exec("SELECT 1")
    except Exception:
        return False


@pytest.mark.skipif(not _ch_available(), reason="ClickHouse is unavailable")
def test_bpb_queries_against_clickhouse():
    """Exercise multi-rank and missing-data paths in the actual panel SQL."""
    ensure_schema()
    run_id = "pytest_bpb_" + uuid.uuid4().hex
    records = []

    def add(step, rank, name, value):
        records.append({"run_id": run_id, "step": step, "rank": rank, "time": "2026-11-28 00:00:00.000", "name": name, "value": value})

    for step, rank, loss, tokens, byte_count in [(1, 0, 2, 3, 4), (1, 1, 4, 2, 6), (2, 0, 2, 3, 4), (2, 1, 4, 2, 0), (3, 0, 2, 3, 4)]:
        for name, value in (("train/ce_loss", loss), ("train/scored_tokens", tokens), ("train/utf8_bytes", byte_count)):
            add(step, rank, name, value)
    add(3, 1, "train/ce_loss", 4)
    add(3, 1, "train/scored_tokens", 2)
    for name, value in (("val/slices/en/bpb", 1.25), ("val/slices/hi/nll_nats", 6), ("val/slices/hi/utf8_bytes", 4), ("val/slices/ta/nll_nats", 6), ("val/slices/ta/utf8_bytes", 0)):
        add(10, 0, name, value)
    for name, value in (("three_group_bpb", 8), ("groups/english_bpb", 7), ("groups/code_bpb", 6), ("groups/indic_mean_bpb", 5)):
        add(20, 0, "val/" + name, value)
    for name, value in (("groups/english_bpb", 1), ("groups/code_bpb", 4), ("groups/indic_mean_bpb", 2)):
        add(23, 0, "val/" + name, value)
    indic = ("hi", "bn", "ta", "te", "kn", "ml", "mr", "gu", "pa", "or", "as")
    for step in (21, 22):
        for name, value in (("en", 1), ("code", 4)) + tuple((name, 2) for name in indic if step == 21 or name != "as"):
            add(step, 0, f"val/slices/{name}/bpb", value)
    data = "\n".join(json.dumps(row) for row in records).encode()
    by_id = {p["id"]: p for p in panels()}
    try:
        ch_Exec("INSERT INTO metrics_raw FORMAT JSONEachRow", data=data)
        def query(panel_id):
            sql = by_id[panel_id]["targets"][0]["rawSql"].replace("$run", "'" + run_id + "'")
            return [json.loads(line) for line in ch_Exec(sql + " FORMAT JSONEachRow").splitlines()]

        train = {int(row["step"]): row["value"] for row in query(44)}
        assert train[1] == pytest.approx(14 / (10 * math.log(2)))
        assert train[2] is None
        assert train[3] is None
        validation = {row["series"].split()[-1]: row["value"] for row in query(45) if int(row["step"]) == 10}
        assert validation["en"] == pytest.approx(1.25)
        assert validation["hi"] == pytest.approx(6 / (4 * math.log(2)))
        assert validation["ta"] is None
        groups = {(int(row["step"]), row["series"].removeprefix(run_id + " ")): row["value"] for row in query(46)}
        assert [groups[20, name] for name in ("three-group", "english", "code", "indic mean")] == [8, 7, 6, 5]
        assert [groups[21, name] for name in ("three-group", "english", "code", "indic mean")] == pytest.approx([7 / 3, 1, 4, 2])
        assert groups[22, "indic mean"] is None
        assert groups[22, "three-group"] is None
        assert groups[23, "three-group"] == pytest.approx(7 / 3)
    finally:
        ch_Exec(f"ALTER TABLE metrics_raw DELETE WHERE run_id = '{run_id}' SETTINGS mutations_sync = 1")
