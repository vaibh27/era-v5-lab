"""V5-PT-003: the published acceptance table is regenerated from raw runs and a machine-readable scope file, with no hand edit.

A scope entry names one raw row (check id and source file) and either retires it as superseded by a named later run or scopes it out of the
selected route with a reason. The row stays visible in a sidecar as retired or scoped-out evidence; a relevant FAIL that no entry names remains
a FAIL; an entry that names nothing is refused so a stale scope cannot hide a failure."""
import csv, hashlib, json, pathlib, sys
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import build_table as bt  # noqa: E402

D = pathlib.Path(__file__).resolve().parents[2] / "results" / "check_table_70"


def _w(p, rows, cols=("check_id", "status", "evidence", "evidence_level", "linked_proof")):
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in rows: w.writerow(r)


def _setup(tmp_path):
    cl = tmp_path / "cl.csv"; _w(cl, [("RL-04", "req"), ("DATA-06", "req"), ("X-1", "req")], ("check_id", "requirement"))
    old, new, pilot = tmp_path / "old.csv", tmp_path / "new.csv", tmp_path / "pilot.csv"
    _w(old, [("RL-04", "FAIL", "8 failed", "helper", ""), ("DATA-06", "FAIL", "older store lacks fields", "persisted-shards", ""), ("X-1", "PASS", "ok", "helper", "")])
    _w(new, [("RL-04", "FAIL", "1 failed: swe image", "helper", "")])
    _w(pilot, [("DATA-06", "PASS", "current writer carries every field", "persisted-shards", "")])
    return cl, [old, new, pilot]


def _scope(tmp_path, *entries):
    p = tmp_path / "scope.json"
    p.write_text(json.dumps({"schema": "check-evidence-scope/1", "entries": list(entries)}))
    return p


E_RETIRE = {"check_id": "RL-04", "source": "old.csv", "action": "retire", "superseded_by": "new.csv", "reason": "pool fixed; rerun in new.csv"}
E_SCOPE_RL = {"check_id": "RL-04", "source": "new.csv", "action": "scope_out", "reason": "the SWE route is not used by the selected reward backend"}
E_SCOPE_DATA = {"check_id": "DATA-06", "source": "old.csv", "action": "scope_out", "reason": "older store written before the current writer"}


def status(res):
    return {r["check_id"]: r["status"] for r in res}


def test_without_a_scope_every_relevant_fail_stands(tmp_path):
    cl, ins = _setup(tmp_path)
    assert status(bt.build(cl, ins)) == {"RL-04": "FAIL", "DATA-06": "FAIL", "X-1": "PASS"}


def test_a_scoped_out_fail_becomes_not_run_with_its_reason_and_is_kept_in_the_sidecar(tmp_path):
    cl, ins = _setup(tmp_path)
    decisions = []
    res = bt.build(cl, ins, _scope(tmp_path, E_RETIRE, E_SCOPE_RL, E_SCOPE_DATA), decisions)
    assert status(res) == {"RL-04": "NOT_RUN", "DATA-06": "PASS", "X-1": "PASS"}
    rl = next(r for r in res if r["check_id"] == "RL-04")
    assert "SWE route" in rl["evidence"] and "1 failed: swe image" in rl["evidence"]
    kept = {(d["check_id"], d["source"]): d for d in decisions}
    assert kept[("RL-04", "old.csv")]["disposition"] == "retired" and kept[("RL-04", "old.csv")]["status"] == "FAIL"
    assert kept[("RL-04", "new.csv")]["disposition"] == "scoped_out" and kept[("RL-04", "new.csv")]["evidence"] == "1 failed: swe image"
    assert kept[("DATA-06", "pilot.csv")]["disposition"] == "selected"


def test_a_fail_no_entry_names_stays_a_fail_even_when_another_row_is_scoped(tmp_path):
    cl, ins = _setup(tmp_path)
    assert status(bt.build(cl, ins, _scope(tmp_path, E_RETIRE)))["RL-04"] == "FAIL"        # new.csv's own failure is not covered by retiring old.csv


def test_an_entry_that_matches_no_row_is_refused(tmp_path):
    cl, ins = _setup(tmp_path)
    for bad in ({**E_SCOPE_RL, "source": "gone.csv"}, {**E_SCOPE_RL, "check_id": "NOPE-1"}):
        with pytest.raises(ValueError, match="matches no row"):
            bt.build(cl, ins, _scope(tmp_path, bad))


def test_an_entry_needs_a_reason_and_a_known_action(tmp_path):
    cl, ins = _setup(tmp_path)
    with pytest.raises(ValueError, match="reason"):
        bt.build(cl, ins, _scope(tmp_path, {**E_SCOPE_RL, "reason": " "}))
    with pytest.raises(ValueError, match="action"):
        bt.build(cl, ins, _scope(tmp_path, {**E_SCOPE_RL, "action": "ignore"}))


def test_a_retirement_needs_a_later_run_that_ran_the_same_check(tmp_path):
    cl, ins = _setup(tmp_path)
    with pytest.raises(ValueError, match="superseded_by"):
        bt.build(cl, ins, _scope(tmp_path, {**E_RETIRE, "superseded_by": None}))
    with pytest.raises(ValueError, match="superseded_by"):
        bt.build(cl, ins, _scope(tmp_path, {**E_RETIRE, "superseded_by": "pilot.csv"}))      # pilot.csv has no RL-04 row
    with pytest.raises(ValueError, match="superseded_by"):
        bt.build(cl, ins, _scope(tmp_path, {**E_RETIRE, "superseded_by": "old.csv"}))        # a run cannot supersede itself


def test_two_entries_for_one_row_are_refused(tmp_path):
    cl, ins = _setup(tmp_path)
    with pytest.raises(ValueError, match="twice"):
        bt.build(cl, ins, _scope(tmp_path, E_SCOPE_RL, E_SCOPE_RL))


def test_the_command_writes_the_table_and_a_deterministic_sidecar_that_names_the_builder_and_every_input(tmp_path):
    cl, ins = _setup(tmp_path)
    sc = _scope(tmp_path, E_RETIRE, E_SCOPE_RL, E_SCOPE_DATA)
    outs = []
    for i in (1, 2):
        out, side = tmp_path / f"o{i}.csv", tmp_path / f"s{i}.json"
        bt.main([str(cl), str(out), *map(str, ins), "--scope", str(sc), "--sidecar", str(side)])
        outs.append((out.read_bytes(), side.read_bytes()))
    assert outs[0] == outs[1]
    side = json.loads(outs[0][1])
    assert side["builder_sha256"] == hashlib.sha256(pathlib.Path(bt.__file__).read_bytes()).hexdigest()
    assert side["scope_sha256"] == hashlib.sha256(sc.read_bytes()).hexdigest()
    assert {i["file"]: i["sha256"] for i in side["inputs"]} == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in ins}
    assert side["counts"] == {"NOT_RUN": 1, "PASS": 2}
    assert {d["disposition"] for d in side["decisions"]} >= {"retired", "scoped_out", "selected"}


def test_a_scope_without_a_sidecar_gets_the_default_sidecar_beside_the_table(tmp_path):
    cl, ins = _setup(tmp_path)
    out = tmp_path / "o.csv"
    bt.main([str(cl), str(out), *map(str, ins), "--scope", str(_scope(tmp_path, E_SCOPE_RL))])
    assert (tmp_path / "o.sidecar.json").is_file()


# ----------------------------------------------------------------------------------------------- the committed release
def test_the_released_table_is_regenerated_from_the_raw_runs_and_the_committed_scope_with_no_hand_edit(tmp_path):
    out, side = tmp_path / "t.csv", tmp_path / "t.sidecar.json"
    bt.main([str(D / "ERA_V5_POSTTRAINING_ACCEPTANCE_CHECKLIST_2026-12-07.csv"), str(out), *(str(D / f"checks_{n}_9dec.csv") for n in ("mac", "box", "pilot")),
             "--scope", str(D / "evidence_scope.json"), "--sidecar", str(side)])
    assert out.read_bytes() == (D / "CHECK_TABLE_70_SCOPED.csv").read_bytes()
    assert side.read_bytes() == (D / "CHECK_TABLE_70_SCOPED.sidecar.json").read_bytes()
    got = {r["check_id"]: r["status"] for r in csv.DictReader(open(out))}
    pub = {r["check_id"]: r["status"] for r in csv.DictReader(open(D / "CHECK_TABLE_70_9DEC_FINAL.csv"))}
    assert got == pub                                                                  # every one of the 70 statuses, including RL-04 and DATA-06
    assert sorted(set(got.values())) == ["N/A", "NOT_RUN", "PASS"] and list(got.values()).count("PASS") == 62


def test_the_unscoped_rebuild_still_shows_the_two_failures_the_scope_explains(tmp_path):
    out = tmp_path / "t.csv"
    bt.main([str(D / "ERA_V5_POSTTRAINING_ACCEPTANCE_CHECKLIST_2026-12-07.csv"), str(out), *(str(D / f"checks_{n}_9dec.csv") for n in ("mac", "box", "pilot"))])
    assert sorted(r["check_id"] for r in csv.DictReader(open(out)) if r["status"] == "FAIL") == ["DATA-06", "RL-04"]


def test_every_scope_entry_in_the_committed_file_names_a_reason_and_a_row():
    entries = json.loads((D / "evidence_scope.json").read_text())["entries"]
    assert {(e["check_id"]) for e in entries} == {"RL-04", "DATA-06"} and all(e["reason"].strip() for e in entries)
