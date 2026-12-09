"""V3-PK-004: the pilot ledger has an id the admission manifest can bind, a charge is keyed by part AND identity, and an exhausted ceiling is visible to the scheduler."""
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pilot_ledger as pl  # noqa: E402


def test_the_ledger_id_is_stable_and_another_file_is_refused(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    ia = pl.ledger_id(a)
    assert pl.ledger_id(a) == ia and pl.bind(a, ia) == ia
    with pytest.raises(pl.PilotNamespaceMismatch):
        pl.bind(b, ia)                                              # a second ledger would give a second allowance


def test_the_same_identity_and_count_is_idempotent_and_anything_else_is_a_conflict(tmp_path):
    p = tmp_path / "l.json"
    assert pl.charge_tokens(p, "ds", "part-1", 4, 100, "id-A") == 4
    assert pl.charge_tokens(p, "ds", "part-1", 4, 100, "id-A") == 4          # same charge: no change
    with pytest.raises(pl.PilotChargeConflict):
        pl.charge_tokens(p, "ds", "part-1", 9, 100, "id-A")                 # was silently kept as 4 before
    with pytest.raises(pl.PilotChargeConflict):
        pl.charge_tokens(p, "ds", "part-1", 4, 100, "id-B")                 # a changed source, cleaner or codec
    assert pl.charged_total(p, "ds") == 4


def test_an_exhausted_ceiling_is_visible_before_the_next_part_and_an_old_ledger_still_reads(tmp_path):
    p = tmp_path / "l.json"
    assert not pl.exhausted(p, "ds", 10)
    pl.charge_tokens(p, "ds", "part-1", 6, 10, "i")
    assert not pl.exhausted(p, "ds", 10)
    pl.charge_tokens(p, "ds", "part-2", 4, 10, "i")
    assert pl.exhausted(p, "ds", 10) and not pl.exhausted(p, "ds", None)
    with pytest.raises(pl.PilotExhausted):
        pl.charge_tokens(p, "ds", "part-3", 1, 10, "i")
    old = tmp_path / "old.json"
    old.write_text('{"ds": {"reserved": {}, "attempts": {}, "tokens": {"part-0": 7}}}')
    assert pl.charged_total(old, "ds") == 7


def test_an_old_ledger_entry_with_the_same_count_adopts_the_identity_and_a_different_count_conflicts(tmp_path):
    old = tmp_path / "old.json"
    old.write_text('{"ds": {"reserved": {}, "attempts": {}, "tokens": {"part-0": 7}}}')
    assert pl.charge_tokens(old, "ds", "part-0", 7, 100, "id-A") == 7                # a rerun after the upgrade is a no-op, not a conflict
    with pytest.raises(pl.PilotChargeConflict):
        pl.charge_tokens(old, "ds", "part-0", 7, 100, "id-B")                        # the identity is now fixed
    legacy = tmp_path / "legacy.json"
    legacy.write_text('{"ds": {"reserved": {}, "attempts": {}, "tokens": {"part-0": 7}}}')
    with pytest.raises(pl.PilotChargeConflict):
        pl.charge_tokens(legacy, "ds", "part-0", 8, 100, "id-A")
