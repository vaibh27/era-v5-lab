"""Tests for T07 R5 (backup/s3_backup_policy.py). CPU only; S3 is the moto emulator, nothing reaches an account.

    pip install "boto3==1.35.99" "moto[s3]==5.0.28" "pytest==8.3.4"
    python -m pytest -q backup/test_s3_backup_policy.py        (from teams/07-infrastructure/)

The consistency test against `ckpt.py run_retention` also needs torch (ckpt.py imports it); without torch it is
skipped and says so.
"""
import json
import os
import sys
from pathlib import Path

import pytest

boto3 = pytest.importorskip("boto3")
moto = pytest.importorskip("moto")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import s3_backup_policy as bp  # noqa: E402

BUCKET, REPLICA = "v5-test-bucket", "v5-test-replica"
CK, DATA = "ckpt", ["shards", "manifests"]
RUN = "v5-main-01"
BIG = b"x" * (bp.BIG_OBJECT_BYTES + 10)


@pytest.fixture(autouse=True)
def fake_aws(monkeypatch):
    for k, v in {"AWS_ACCESS_KEY_ID": "testing", "AWS_SECRET_ACCESS_KEY": "testing",
                 "AWS_DEFAULT_REGION": "us-east-1", "V5_S3_REGION": "us-east-1"}.items():
        monkeypatch.setenv(k, v)
    for k in ("V5_S3_ENDPOINT", "V5_S3_ACCESS_KEY", "V5_S3_SECRET_KEY", "AWS_PROFILE"):
        monkeypatch.delenv(k, raising=False)
    with moto.mock_aws():
        yield


def _size_blind(rule):
    """moto 5.0.28 stores lifecycle filters without ObjectSizeGreaterThan / ObjectSizeLessThan (AWS keeps them).
    Only for comparisons against the emulator: drop the two size keys on both sides. `check` on the real account
    compares them in full (TSAI's account run)."""
    r = json.loads(json.dumps(rule))
    for k in ("ObjectSizeGreaterThan", "ObjectSizeLessThan"):
        r.get("Filter", {}).get("And", {}).pop(k, None)
    return json.dumps(r, sort_keys=True)


@pytest.fixture
def moto_sizes(monkeypatch):
    monkeypatch.setattr(bp, "_norm", _size_blind)


@pytest.fixture
def s3():
    c = boto3.client("s3", region_name="us-east-1")
    c.create_bucket(Bucket=BUCKET)
    return c


def make_run(s3, n_commits=25, pins=(3,), final=False, latest_step=None):
    """A run laid out as ckpt.py writes it: commits.jsonl, pins.json, latest.json, one folder per step with a
    big shard and a small MANIFEST.json."""
    base = f"{CK}/{RUN}"
    commits = []
    for i in range(n_commits):
        step = (i + 1) * 100
        path = f"main/step_{step}-e1"
        reason = "final" if final and i == n_commits - 1 else "interval"
        commits.append({"step": step, "branch": "main", "path": path, "reason": reason})
        s3.put_object(Bucket=BUCKET, Key=f"{base}/{path}/__0_0.distcp", Body=BIG)
        s3.put_object(Bucket=BUCKET, Key=f"{base}/{path}/MANIFEST.json", Body=b"{}")
    s3.put_object(Bucket=BUCKET, Key=f"{base}/commits.jsonl",
                  Body="".join(json.dumps(c) + "\n" for c in commits).encode())
    s3.put_object(Bucket=BUCKET, Key=f"{base}/pins.json", Body=json.dumps(list(pins)).encode())
    last = commits[-1] if latest_step is None else next(c for c in commits if c["step"] == latest_step)
    s3.put_object(Bucket=BUCKET, Key=f"{base}/latest.json",
                  Body=json.dumps({"step": last["step"], "path": last["path"], "epoch": 1}).encode())
    return commits


def tags_of(s3, key):
    return {t["Key"]: t["Value"] for t in s3.get_object_tagging(Bucket=BUCKET, Key=key)["TagSet"]}


# ----------------------------------------------------------------------------- the policy itself

def test_plan_never_expires_a_current_object():
    """Deleting checkpoints is the retention job's (it knows what is protected); a lifecycle rule must not."""
    rules = bp.desired(CK, DATA)["lifecycle"]
    for r in rules:
        assert "Days" not in r.get("Expiration", {}), r["ID"]
        assert "Date" not in r.get("Expiration", {}), r["ID"]
    ids = [r["ID"] for r in rules]
    assert len(ids) == len(set(ids)) == 4 + len(DATA)
    big = next(r for r in rules if r["ID"] == "v5-ckpt-big-noncurrent")
    small = next(r for r in rules if r["ID"] == "v5-ckpt-small-noncurrent")
    # the two size filters split the checkpoint prefix with no gap and no overlap
    assert big["Filter"]["And"]["ObjectSizeGreaterThan"] + 1 == small["Filter"]["And"]["ObjectSizeLessThan"]
    assert big["NoncurrentVersionExpiration"]["NoncurrentDays"] == 1
    assert small["NoncurrentVersionExpiration"]["NoncurrentDays"] == 30


@pytest.mark.parametrize("ckpt,data", [("", []), ("ckpt", ["ckpt/shards"]), ("ckpt", ["shards", "shards/"]),
                                       ("data/ckpt", ["data"])])
def test_bad_prefixes_are_refused(ckpt, data):
    with pytest.raises(bp.PolicyError):
        bp.desired(ckpt, data)


# ----------------------------------------------------------------------------- apply and check

def test_apply_dry_run_changes_nothing(s3):
    out = bp.apply(s3, BUCKET, bp.desired(CK, DATA), dry_run=True)
    assert out["changes"] and not out["applied"]
    assert bp.current(s3, BUCKET) == {"versioning": "Off", "lifecycle": []}


def test_apply_then_check_passes_and_is_idempotent(s3, moto_sizes):
    out = bp.apply(s3, BUCKET, bp.desired(CK, DATA))
    assert out["applied"]
    have = bp.current(s3, BUCKET)
    assert have["versioning"] == "Enabled"
    assert bp.diff(bp.desired(CK, DATA), have) == []
    assert bp.apply(s3, BUCKET, bp.desired(CK, DATA))["changes"] == []          # second run: nothing to do
    assert bp.main(["check", "--bucket", BUCKET, "--ckpt-prefix", CK] + sum([["--data-prefix", d] for d in DATA],
                                                                             []), s3=s3) == 0


def test_another_teams_rule_is_kept(s3):
    other = {"ID": "team01-tmp", "Status": "Enabled", "Filter": {"Prefix": "tmp/"}, "Expiration": {"Days": 3}}
    s3.put_bucket_lifecycle_configuration(Bucket=BUCKET, LifecycleConfiguration={"Rules": [other]})
    bp.apply(s3, BUCKET, bp.desired(CK, DATA))
    ids = {r["ID"] for r in bp.current(s3, BUCKET)["lifecycle"]}
    assert "team01-tmp" in ids and "v5-ckpt-big-noncurrent" in ids


def test_check_holds_when_versioning_is_suspended(s3, capsys):
    bp.apply(s3, BUCKET, bp.desired(CK, DATA))
    s3.put_bucket_versioning(Bucket=BUCKET, VersioningConfiguration={"Status": "Suspended"})
    rc = bp.main(["check", "--bucket", BUCKET, "--ckpt-prefix", CK, "--data-prefix", "shards",
                  "--data-prefix", "manifests"], s3=s3)
    assert rc == 78
    assert "versioning is Suspended" in capsys.readouterr().out


def test_check_holds_when_a_rule_was_changed_by_hand(s3, moto_sizes):
    bp.apply(s3, BUCKET, bp.desired(CK, DATA))
    rules = bp.current(s3, BUCKET)["lifecycle"]
    for r in rules:
        if r["ID"] == "v5-ckpt-big-noncurrent":
            r["NoncurrentVersionExpiration"]["NoncurrentDays"] = 90     # someone "made it safer": 90x the cost
    s3.put_bucket_lifecycle_configuration(Bucket=BUCKET, LifecycleConfiguration={"Rules": rules})
    problems = bp.diff(bp.desired(CK, DATA), bp.current(s3, BUCKET))
    assert problems == ["lifecycle rule v5-ckpt-big-noncurrent differs from the policy"]


# ----------------------------------------------------------------------------- protected checkpoints

def test_tag_protected_tags_exactly_the_protected_checkpoints(s3):
    commits = make_run(s3, n_commits=25, pins=(300,))
    url = f"s3://{BUCKET}/{CK}/{RUN}"
    dry = bp.tag_protected(s3, url, protect_every=10, dry_run=True)
    assert dry["tagged"] == 8 and not tags_of(s3, f"{CK}/{RUN}/main/step_1000-e1/MANIFEST.json")
    out = bp.tag_protected(s3, url, protect_every=10)
    # every 10th (1000, 2000), the pinned one (300), and latest (2500): 4 folders x 2 objects
    assert out["protected"] == ["main/step_1000-e1", "main/step_2000-e1", "main/step_2500-e1", "main/step_300-e1"]
    assert out["tagged"] == 8 and out["missing"] == []
    for c in commits:
        key = f"{CK}/{RUN}/{c['path']}/__0_0.distcp"
        assert (tags_of(s3, key).get(bp.TAG_KEY) == "true") == (c["path"] in out["protected"])
    again = bp.tag_protected(s3, url, protect_every=10)
    assert again["tagged"] == 0 and again["already_tagged"] == 8


def test_existing_tags_are_kept(s3):
    make_run(s3, n_commits=10, pins=())
    key = f"{CK}/{RUN}/main/step_1000-e1/__0_0.distcp"
    s3.put_object_tagging(Bucket=BUCKET, Key=key, Tagging={"TagSet": [{"Key": "team", "Value": "07"}]})
    bp.tag_protected(s3, f"s3://{BUCKET}/{CK}/{RUN}", protect_every=10)
    assert tags_of(s3, key) == {"team": "07", bp.TAG_KEY: "true"}


def test_missing_protected_checkpoint_holds(s3):
    make_run(s3, n_commits=10, pins=())
    for k in ("__0_0.distcp", "MANIFEST.json"):
        s3.delete_object(Bucket=BUCKET, Key=f"{CK}/{RUN}/main/step_1000-e1/{k}")
    rc = bp.main(["tag-protected", "--run", f"s3://{BUCKET}/{CK}/{RUN}", "--protect-every", "10"], s3=s3)
    assert rc == 78


def test_same_protected_set_as_ckpt_retention(s3):
    """protected_paths() must match the set `ckpt.py retention --keep 9 --protect-every 10` never deletes."""
    try:
        from ckpt.ckpt import run_retention
    except Exception as e:  # noqa: BLE001  (torch missing on this machine)
        pytest.skip(f"ckpt.py not importable here ({type(e).__name__}); needs torch")
    make_run(s3, n_commits=37, pins=(300, 1700), final=True, latest_step=3600)
    url = f"s3://{BUCKET}/{CK}/{RUN}"
    ret = run_retention(url, keep=9, protect_every=10, dry_run=True)
    ours = bp.tag_protected(s3, url, protect_every=10, dry_run=True)["protected"]
    assert sorted(ret["protected"]) == ours


# ----------------------------------------------------------------------------- recovery

def test_undelete_brings_back_a_wrongly_deleted_checkpoint(s3):
    bp.apply(s3, BUCKET, bp.desired(CK, DATA))
    make_run(s3, n_commits=10, pins=())
    folder = f"{CK}/{RUN}/main/step_1000-e1/"
    before = s3.get_object(Bucket=BUCKET, Key=folder + "__0_0.distcp")["Body"].read()
    s3.delete_objects(Bucket=BUCKET, Delete={"Objects": [{"Key": folder + "__0_0.distcp"},
                                                         {"Key": folder + "MANIFEST.json"}]})
    assert "Contents" not in s3.list_objects_v2(Bucket=BUCKET, Prefix=folder)
    dry = bp.undelete(s3, BUCKET, folder, dry_run=True)
    assert len(dry["restored"]) == 2 and "Contents" not in s3.list_objects_v2(Bucket=BUCKET, Prefix=folder)
    out = bp.undelete(s3, BUCKET, folder)
    assert sorted(out["restored"]) == [folder + "MANIFEST.json", folder + "__0_0.distcp"]
    assert s3.get_object(Bucket=BUCKET, Key=folder + "__0_0.distcp")["Body"].read() == before


def test_retention_delete_is_undoable_with_versioning(s3):
    """The real retention job deletes an unprotected checkpoint; with the policy on, it can still be brought back."""
    try:
        from ckpt.ckpt import run_retention
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"ckpt.py not importable here ({type(e).__name__}); needs torch")
    bp.apply(s3, BUCKET, bp.desired(CK, DATA))
    make_run(s3, n_commits=12, pins=())
    out = run_retention(f"s3://{BUCKET}/{CK}/{RUN}", keep=9, protect_every=10)
    # keep 9 of 12: steps 100, 200, 300 go (none of them is every 10th, pinned or latest)
    assert out["deleted"] == ["main/step_100-e1", "main/step_200-e1", "main/step_300-e1"]
    back = bp.undelete(s3, BUCKET, f"{CK}/{RUN}/main/step_200-e1/")
    assert len(back["restored"]) == 2
    assert s3.get_object(Bucket=BUCKET, Key=f"{CK}/{RUN}/main/step_200-e1/__0_0.distcp")["Body"].read() == BIG


def test_undelete_refuses_the_whole_bucket(s3):
    with pytest.raises(bp.PolicyError):
        bp.undelete(s3, BUCKET, "/")


# ----------------------------------------------------------------------------- second region

def test_replication_copies_protected_only_and_never_deletes(s3):
    cfg = bp.replication_config("arn:aws:iam::000000000000:role/v5-replication", REPLICA, CK)
    rule = cfg["Rules"][0]
    assert rule["DeleteMarkerReplication"] == {"Status": "Disabled"}
    assert rule["Filter"]["And"]["Tags"] == [{"Key": bp.TAG_KEY, "Value": bp.TAG_VALUE}]
    s3.create_bucket(Bucket=REPLICA)
    s3.put_bucket_versioning(Bucket=REPLICA, VersioningConfiguration={"Status": "Enabled"})
    bp.apply(s3, BUCKET, bp.desired(CK, DATA))
    assert bp.apply_replication(s3, BUCKET, cfg, dry_run=True)["dry_run"]
    bp.apply_replication(s3, BUCKET, cfg)
    got = s3.get_bucket_replication(Bucket=BUCKET)["ReplicationConfiguration"]["Rules"][0]
    assert got["ID"] == "v5-protected-to-second-region"


def test_replication_needs_both_role_and_bucket():
    with pytest.raises(bp.PolicyError):
        bp.replication_config("", REPLICA, CK)


def test_cli_plan_and_apply_dry_run(s3, capsys):
    assert bp.main(["plan", "--bucket", BUCKET, "--ckpt-prefix", CK, "--data-prefix", "shards"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["policy"] == bp.POLICY_VERSION and plan["versioning"] == "Enabled"
    assert bp.main(["apply", "--bucket", BUCKET, "--ckpt-prefix", CK, "--data-prefix", "shards", "--dry-run"],
                   s3=s3) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] and not out["applied"] and out["changes"]
    assert bp.current(s3, BUCKET)["versioning"] == "Off"
    assert bp.main(["plan", "--bucket", BUCKET, "--ckpt-prefix", ""]) == 78
