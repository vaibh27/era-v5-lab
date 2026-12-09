import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import csv, pathlib, subprocess, sys
H = pathlib.Path(__file__).resolve().parents[1]
def rows():
    with (H / "source_registry_v1.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))
def test_never_train_rows_are_inactive():
    for r in rows():
        if r["decision"] in ("HOLD", "DEFER", "UTILITY", "EVAL", "RESERVE"):
            assert r["active"] == "no" and r["status"] in ("NOT_FOR_TRAINING", "INACTIVE")
def test_pilots_have_ceilings():
    for r in rows():
        if r["decision"] == "PILOT":
            assert r["pilot_ceiling_bytes"] and r["pilot_ceiling_tokens"]
def test_preflight_refuses_blocked_active_rows():
    blocked = [r for r in rows() if r["active"] == "yes" and r["status"] != "READY"]
    p = subprocess.run([sys.executable, str(H / "preflight.py")], capture_output=True, text=True)
    assert (p.returncode != 0) == bool(blocked)


def test_preflight_refuses_a_forged_registry(tmp_path):
    import preflight
    src = (H / "source_registry_v1.csv").read_text(encoding="utf-8").splitlines()
    head = src[0].split(",")
    def forge(**kw):
        r = dict(zip(head, [""] * len(head)))
        r.update(dataset_id="x/y", status="READY", **kw)
        p = tmp_path / "r.csv"
        with p.open("w", newline="", encoding="utf-8") as f:
            import csv as c
            w = c.DictWriter(f, head); w.writeheader(); w.writerow(r)
        return preflight.registry_problems(p)
    assert forge(decision="HOLD", active="yes")
    assert forge(decision="hold", active="Yes")
    assert forge(decision="MYSTERY", active="yes")
    assert forge(decision="CORE", active="maybe")


def test_the_committed_registry_is_what_the_builder_makes_today():
    import build_registry
    got = build_registry.build()
    assert [dict(r) for r in rows()] == [{k: str(v) for k, v in r.items()} for r in got]


def test_v3_pk008_route_ready_and_admitted_source_ready_are_separate_and_a_source_without_a_cap_is_not_active():
    import csv
    rows = {r["dataset_id"]: r for r in csv.DictReader((H / "source_registry_v1.csv").open(encoding="utf-8", newline=""))}
    for ds, pack in (("nvidia/nemotron-cc-code-v1", "code-nemotron-cc-code"), ("nvidia/nemotron-pretraining-code-v2", "code-nemotron-code-v2"),
                     ("nvidia/nemotron-cc-math-v1", "math-nemotron-cc-math")):
        r = rows[ds]
        assert r["status"] == "READY" and r["active"] == "yes" and r["admitted_packs"] == pack   # checksums from the Hub, test-scale cap set by Rohan
    r = rows["huggingfacefw/finephrase"]                                                          # route ready, but no positive cap: not admitted
    assert r["status"] == "READY" and r["active"] == "no" and not r["admitted_packs"] and "no positive cap" in r["admission_blockers"]
    assert rows["huggingfacefw/fineweb-edu"]["active"] == "yes" and rows["huggingfacefw/fineweb-edu"]["admitted_packs"] == "en-fineweb-edu"


def test_v3_pk008_the_preflight_refuses_an_active_row_with_no_admitted_pack(tmp_path):
    import csv
    import preflight
    src = H / "source_registry_v1.csv"
    rd = list(csv.DictReader(src.open(encoding="utf-8", newline="")))
    bad = next(r for r in rd if r["dataset_id"] == "huggingfacefw/finephrase")
    bad["active"] = "yes"
    p = tmp_path / "r.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rd[0]))
        w.writeheader()
        w.writerows(rd)
    assert any("no pack passes the admission gate" in x for x in preflight.registry_problems(p))


def test_v3_the_registry_admission_columns_agree_with_the_real_admission_gate():
    """pack_admission in build_registry re-states four data tests; admission.build is the authority. A READY pack the registry calls admitted must pass
    the data tests of admission.build on the committed file lists and caps."""
    import csv
    import admission
    import build_registry as br
    caps = H.parent / "supply" / "source_list_v1_caps_1t.csv"
    rows = {r["dataset_id"]: r for r in csv.DictReader((H / "source_registry_v1.csv").open(encoding="utf-8", newline=""))}
    files = {}
    for f in sorted((H.parent / "supply").glob("source_list_v1_files*.csv")):
        for r in csv.DictReader(f.open(encoding="utf-8", newline="")):
            files.setdefault(r["pack_id"], []).append(r)
    for ds, r in rows.items():
        for p in filter(None, r["admitted_packs"].split(";")):
            admission.build(H / "source_registry_v1.csv", caps, files[p], pilot_ledger_id="0" * 32)   # raises AdmissionRefused if the two disagree (a PILOT pack needs a ledger id since #1667)
