"""PT-013: every check row names the level of what it executed, and a higher-level proof is a real, separate test."""
import ast, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import run_checks as rc  # noqa: E402

TEAM = pathlib.Path(rc.__file__).resolve().parents[1]


def test_every_row_has_a_valid_level_and_helper_rows_carry_no_model_or_shard_label():
    for cid in rc.ALL_IDS:
        cols = rc.evidence_columns(cid)
        assert cols["evidence_level"] in rc.EVIDENCE_LEVELS, cid
        if cols["evidence_level"] != "helper":   # its own run reached that level (OWN_LEVEL), or a separate test is linked
            assert cid in rc.OWN_LEVEL or cid in rc.LINKED_PROOF or cols["linked_proof"], f"{cid} claims {cols['evidence_level']} with no basis"
    assert set(rc.OWN_LEVEL) | set(rc.LINKED_PROOF) <= set(rc.ALL_IDS)


def test_every_linked_proof_is_an_existing_test_function():
    for cid, (level, proof) in rc.LINKED_PROOF.items():
        assert level in rc.EVIDENCE_LEVELS and level != "helper", cid
        path, name = proof.split("::")
        tree = ast.parse((TEAM / path).read_text(encoding="utf-8"))
        assert name in {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}, f"{cid}: {proof} does not exist"


def test_the_two_rows_the_audit_named_are_labelled_by_what_they_run():
    for cid in ("SFT-01", "DATA-01"):
        status, evidence = rc.CHECKS[cid]()
        cols = rc.evidence_columns(cid)
        assert status == "PASS" and cols["evidence_level"] == "helper" and evidence.startswith("helper level")
        assert cols["linked_proof"].startswith("small-model-cpu: ")
    assert "persisted" not in rc.CHECKS["DATA-01"]()[1]
