"""V4-PT-006: the published table keeps each row's own level and linked proof, and is rebuilt deterministically."""
import csv, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import build_table as bt  # noqa: E402
import run_checks as rc  # noqa: E402


def _w(p, rows, cols=("check_id", "status", "evidence", "evidence_level", "linked_proof")):
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in rows: w.writerow(r)


def _checklist(p, ids):
    _w(p, [(i, f"req {i}") for i in ids], ("check_id", "requirement"))


def test_levels_and_linked_proofs_reach_the_table_and_the_build_is_byte_identical(tmp_path):
    cl = tmp_path / "cl.csv"; _checklist(cl, ["SFT-01", "TOK-02", "X-1"])
    a = tmp_path / "a.csv"
    _w(a, [("SFT-01", "PASS", "helper only", "helper", "small-model-cpu: sft/t.py::test_x"), ("TOK-02", "PASS", "8 shards", "persisted-shards", ""),
           ("X-1", "PASS", "e", "", "")])
    o1, o2 = tmp_path / "o1.csv", tmp_path / "o2.csv"
    bt.main([str(cl), str(o1), str(a)]); bt.main([str(cl), str(o2), str(a)])
    assert o1.read_bytes() == o2.read_bytes()
    t = {r["check_id"]: r for r in csv.DictReader(open(o1))}
    assert t["SFT-01"]["evidence_level"] == "helper" and t["SFT-01"]["linked_proof"].startswith("small-model-cpu:")
    assert t["TOK-02"]["evidence_level"] == "persisted-shards"
    assert t["X-1"]["evidence_level"] == "helper"      # a source without a level is never promoted


def test_fail_wins_and_is_not_rewritten_to_not_run(tmp_path):
    cl = tmp_path / "cl.csv"; _checklist(cl, ["RL-04"])
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    _w(a, [("RL-04", "FAIL", "8 failed", "helper", "")]); _w(b, [("RL-04", "NOT_RUN", "no docker", "helper", "")])
    assert bt.build(cl, [a, b])[0]["status"] == "FAIL"


def test_table_rows_match_the_runner_levels_for_every_check(tmp_path):
    cl = tmp_path / "cl.csv"; _checklist(cl, rc.ALL_IDS)
    a = tmp_path / "a.csv"
    _w(a, [(c, "PASS", "e", rc.evidence_columns(c)["evidence_level"], rc.evidence_columns(c)["linked_proof"]) for c in rc.ALL_IDS])
    for r in bt.build(cl, [a]):
        cols = rc.evidence_columns(r["check_id"])
        assert (r["evidence_level"], r["linked_proof"]) == (cols["evidence_level"], cols["linked_proof"]), r["check_id"]


def test_unknown_level_is_refused(tmp_path):
    cl = tmp_path / "cl.csv"; _checklist(cl, ["A"])
    a = tmp_path / "a.csv"; _w(a, [("A", "PASS", "e", "production", "")])
    try:
        bt.build(cl, [a]); raise AssertionError("accepted")
    except ValueError:
        pass


def test_the_committed_rebuilt_table_is_what_the_builder_makes_from_the_committed_raw_rows(tmp_path):
    d = pathlib.Path(__file__).resolve().parents[2] / "results" / "check_table_70"
    out = tmp_path / "o.csv"
    bt.main([str(d / "ERA_V5_POSTTRAINING_ACCEPTANCE_CHECKLIST_2026-12-07.csv"), str(out), *(str(d / f"checks_{n}_9dec.csv") for n in ("mac", "box", "pilot"))])
    assert out.read_bytes() == (d / "CHECK_TABLE_70_REBUILT.csv").read_bytes()
