"""PT-008: a preference pair is ONE atomic record with the shared prompt ids once, both branches as exact policy-emitted actions through the
stop id, any post-stop document suffix stored as context but never scored, explicit masks, provenance, and a reference-cache identity
that binds the masks and the declared position and normalisation policy."""
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import post_adapters as pa  # noqa: E402
import preference_record as pr  # noqa: E402

STOP, NL, EOT = 130816, 131075, 130822
PROV = {"source": "helpsteer3", "revision": "r0", "config": "default", "split": "train", "language": "en",
        "transformation": "adapter-v1"}
PROMPT = [11, 12, 13, 14]


def branch(*answer, suffix=(NL, EOT)):
    return list(answer) + [STOP] + list(suffix)


def rec(chosen=None, rejected=None, **kw):
    return pr.build_pair("p0", PROMPT, chosen or branch(7, 8), rejected or branch(9), stop_id=STOP, provenance=PROV, **kw)


def test_the_branch_ends_at_the_stop_id_and_the_suffix_is_context_only():
    r = rec()
    assert r["chosen_actions"] == [7, 8, STOP] and r["chosen_suffix"] == [NL, EOT]
    assert r["rejected_actions"] == [9, STOP] and r["rejected_suffix"] == [NL, EOT]
    ids, mask = pr.branch_ids_and_mask(r, "chosen")
    assert ids == PROMPT + [7, 8, STOP, NL, EOT]
    assert mask == [0, 0, 0, 0, 1, 1, 1, 0, 0]


def test_every_scored_id_is_a_policy_emitted_action_and_the_stop_id_is_scored_exactly_once():
    r = rec()
    for which in ("chosen", "rejected"):
        scored = pr.scored_ids(r, which)
        assert scored == r[f"{which}_actions"]
        assert scored.count(STOP) == 1 and scored[-1] == STOP
        assert NL not in scored and EOT not in scored


def test_both_branches_follow_the_same_prompt_ids_stored_once():
    r = rec()
    assert r["prompt"] == PROMPT and "chosen_prompt" not in r
    for which in ("chosen", "rejected"):
        ids, mask = pr.branch_ids_and_mask(r, which)
        assert ids[:len(PROMPT)] == PROMPT and mask[:len(PROMPT)] == [0] * len(PROMPT)


@pytest.mark.parametrize("bad,why", [
    (dict(chosen=[7, 8]), "no stop"),
    (dict(chosen=[STOP, NL, EOT]), "empty"),
    (dict(chosen=[7, STOP, NL, STOP]), "second stop in the suffix"),
    (dict(rejected=branch(7, 8)), "identical"),
])
def test_a_malformed_branch_is_refused_with_a_reason(bad, why):
    with pytest.raises(pr.PreferenceRecordError):
        rec(**bad)


def test_missing_provenance_keys_are_refused():
    for key in PROV:
        p = {k: v for k, v in PROV.items() if k != key}
        with pytest.raises(pr.PreferenceRecordError):
            pr.build_pair("p0", PROMPT, branch(7), branch(9), stop_id=STOP, provenance=p)


def test_write_and_read_back_is_exact_and_atomic(tmp_path):
    recs = [pr.build_pair(f"p{i}", PROMPT + [i], branch(7, i), branch(9, i, 3), stop_id=STOP, provenance=PROV) for i in range(5)]
    path = tmp_path / "pairs.jsonl"
    sha = pr.write_records(path, recs)
    assert [p.name for p in tmp_path.iterdir()] == ["pairs.jsonl"]           # no temporary file left behind
    back = pr.read_records(path, expect_sha256=sha)
    assert back == recs
    with pytest.raises(pr.PreferenceRecordError):
        pr.read_records(path, expect_sha256="0" * 64)


def test_a_record_with_inconsistent_masks_or_a_duplicate_pair_id_is_refused_on_read(tmp_path):
    r = rec()
    bad = dict(r, chosen_mask=r["chosen_mask"][:-1])
    p = tmp_path / "bad.jsonl"
    p.write_text(json.dumps(bad) + "\n")
    with pytest.raises(pr.PreferenceRecordError):
        pr.read_records(p)
    p.write_text(json.dumps(r) + "\n" + json.dumps(r) + "\n")
    with pytest.raises(pr.PreferenceRecordError, match="duplicate"):
        pr.read_records(p)
    stopless = dict(r, chosen_actions=[7, 8], chosen_mask=[1, 1, 0, 0])
    p.write_text(json.dumps(stopless) + "\n")
    with pytest.raises(pr.PreferenceRecordError):
        pr.read_records(p)


def test_suffix_positions_never_change_the_dpo_pair_loss_but_action_positions_do():
    r = rec()
    n_c, n_r = len(PROMPT) + 5, len(PROMPT) + 4
    rng = np.random.default_rng(0)
    lp_c, lp_r = rng.normal(size=n_c), rng.normal(size=n_r)
    ref_c, ref_r = rng.normal(size=n_c), rng.normal(size=n_r)
    mc = np.array(pr.branch_ids_and_mask(r, "chosen")[1]); mr = np.array(pr.branch_ids_and_mask(r, "rejected")[1])

    def loss(lc, lr):
        return pa.dpo_loss(pa.branch_logp(lc, mc), pa.branch_logp(lr, mr), pa.branch_logp(ref_c, mc), pa.branch_logp(ref_r, mr))
    base = loss(lp_c, lp_r)
    moved = lp_c.copy(); moved[-2:] += 5.0                                    # the NL and EOT positions of the chosen branch
    assert loss(moved, lp_r) == base
    moved = lp_c.copy(); moved[len(PROMPT)] += 5.0                            # the first action
    assert loss(moved, lp_r) != base


BASE = dict(ref_weights_sha="w1", tokenizer_sha="t1", template_sha="p1", ids=[1, 2, 3], mask=[0, 1, 1], trunc_policy="reject",
            position_policy="doc-reset", normalization="sum")


def test_the_reference_cache_key_binds_masks_position_policy_and_normalisation():
    k0 = pa.ref_cache_key(**BASE)
    assert pa.ref_cache_key(**BASE) == k0
    for change in (dict(ref_weights_sha="w2"), dict(tokenizer_sha="t2"), dict(template_sha="p2"), dict(ids=[1, 2, 4]),
                   dict(mask=[0, 0, 1]), dict(trunc_policy="cut"), dict(position_policy="continuous"), dict(normalization="mean")):
        assert pa.ref_cache_key(**{**BASE, **change}) != k0, change


def test_the_old_cache_key_signature_without_position_and_normalisation_is_refused():
    with pytest.raises(TypeError):
        pa.ref_cache_key("w1", "t1", "p1", [1, 2, 3], [0, 1, 1], "reject")


# ---------------------------------------------------------------- review nits: typed validation, file mode, directory fsync

REQUIRED = ["schema", "pair_id", "prompt", "stop_id", "chosen_actions", "chosen_suffix", "chosen_mask", "rejected_actions",
            "rejected_suffix", "rejected_mask", "provenance"]


@pytest.mark.parametrize("key", REQUIRED)
def test_a_missing_required_key_is_a_preference_record_error_not_a_key_error(key):
    r = rec()
    del r[key]
    with pytest.raises(pr.PreferenceRecordError):
        pr.validate(r)


@pytest.mark.parametrize("key,bad", [
    ("pair_id", 5), ("pair_id", ""), ("prompt", "abc"), ("prompt", [1, "2"]), ("prompt", [1, True]), ("prompt", [1.5]),
    ("stop_id", "130816"), ("stop_id", True), ("chosen_actions", [7, "x", STOP]), ("chosen_actions", None),
    ("rejected_suffix", [NL, "a"]), ("chosen_mask", [1, 1, True]), ("provenance", "x"), ("provenance", None), ("schema", 1),
])
def test_wrongly_typed_fields_are_a_preference_record_error(key, bad):
    r = rec()
    r[key] = bad
    with pytest.raises(pr.PreferenceRecordError):
        pr.validate(r)


@pytest.mark.parametrize("line", ["[]", "5", "null", '"x"', "{}"])
def test_a_line_that_is_not_a_record_object_is_a_preference_record_error(tmp_path, line):
    p = tmp_path / "x.jsonl"
    p.write_text(line + "\n")
    with pytest.raises(pr.PreferenceRecordError):
        pr.read_records(p)


def test_write_refuses_a_record_missing_a_key_with_the_same_error(tmp_path):
    r = rec()
    del r["rejected_mask"]
    with pytest.raises(pr.PreferenceRecordError):
        pr.write_records(tmp_path / "x.jsonl", [r])
    assert list(tmp_path.iterdir()) == []


def test_the_final_file_is_private_0600(tmp_path):
    import os
    import stat
    path = tmp_path / "pairs.jsonl"
    pr.write_records(path, [rec()])
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_the_directory_is_fsynced_after_the_atomic_rename(tmp_path, monkeypatch):
    import os
    import stat
    events = []
    real_replace, real_fsync = os.replace, os.fsync
    monkeypatch.setattr(os, "replace", lambda a, b: (events.append("replace"), real_replace(a, b))[1])

    def fsync(fd):
        events.append("fsync-dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "fsync-file")
        return real_fsync(fd)
    monkeypatch.setattr(os, "fsync", fsync)
    pr.write_records(tmp_path / "pairs.jsonl", [rec()])
    assert events == ["fsync-file", "replace", "fsync-dir"]
