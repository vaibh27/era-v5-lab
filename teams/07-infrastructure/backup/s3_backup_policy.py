"""T07 R5: backup and retention policy for shards, manifests and checkpoints in S3, as code.

In simple words: training data and checkpoints cost weeks of work and money to make again. This script puts the
rules from `backup/retention_policy.md` on the bucket, so they hold even when nobody is watching:
- versioning on, so a wrong delete or overwrite can be undone (for a set time, see the policy);
- lifecycle rules: half-finished uploads cleaned up after 1 day; deleted versions of big checkpoint files kept
  1 day, of everything else 30 days; protected checkpoints moved to a cheaper tier after 30 days;
- the protected checkpoints (pinned, every N-th commit, the final one, the one `latest.json` names) carry the tag
  `v5:protected=true`, the same set `ckpt.py retention` never deletes (ADR 0001 §5). The tag drives the cheaper
  tier and the copy to a second region;
- `undelete` brings back objects deleted by mistake, inside the window.

Deleting old checkpoints stays with `ckpt.py retention --keep 9 --protect-every 10` (its own cloud role). An S3
lifecycle rule cannot know which checkpoint is protected, so this script never expires a current object.

    python backup/s3_backup_policy.py plan          --bucket B --ckpt-prefix ckpt/ --data-prefix shards/
    python backup/s3_backup_policy.py apply         --bucket B --ckpt-prefix ckpt/ --data-prefix shards/ --dry-run
    python backup/s3_backup_policy.py check         --bucket B --ckpt-prefix ckpt/ --data-prefix shards/
    python backup/s3_backup_policy.py tag-protected --run s3://B/ckpt/<run_id> --keep 9 --protect-every 10 --dry-run
    python backup/s3_backup_policy.py undelete      --bucket B --prefix ckpt/<run_id>/main/step_1200-e3/ --dry-run

Exit codes as in the rest of Team 7: 0 fine, 78 the bucket does not follow the policy (a person must look).
Credentials come from the AWS chain (role or profile), never from arguments or files. Needs boto3 only (no torch).
"""
import argparse
import json
import sys

POLICY_VERSION = "v5-backup/1"
TAG_KEY, TAG_VALUE = "v5:protected", "true"
ABORT_MULTIPART_DAYS = 1         # a crashed upload's parts are billed like data: clean them after 1 day
BIG_OBJECT_BYTES = 1024 * 1024   # checkpoint files above this are model and optimizer shards
CKPT_BIG_NONCURRENT_DAYS = 1     # a deleted or overwritten big checkpoint file can be brought back for 1 day
SMALL_NONCURRENT_DAYS = 30       # pointers, manifests, commits.jsonl, records: 30 days (they are tiny)
DATA_NONCURRENT_DAYS = 30        # shards and their manifests: 30 days
PROTECTED_ARCHIVE_DAYS = 30      # protected checkpoints older than this move to Glacier Instant Retrieval
ARCHIVE_CLASS = "GLACIER_IR"     # millisecond reads, so restore code does not change
DEFAULT_KEEP, DEFAULT_PROTECT_EVERY = 9, 10   # the same numbers as mainrun's `ckpt.py retention`
EXIT_OK, EXIT_HOLD = 0, 78


class PolicyError(Exception):
    """The bucket does not follow the policy, or the input is unusable."""


def _prefix(p: str) -> str:
    p = (p or "").strip("/")
    if not p:
        raise PolicyError("a prefix must not be empty: a rule on the whole bucket would also touch other teams' data")
    return p + "/"


def parse_s3(url: str) -> tuple:
    if not url.startswith("s3://"):
        raise PolicyError(f"{url}: expected s3://bucket/prefix")
    bucket, _, prefix = url[len("s3://"):].partition("/")
    return bucket, prefix.strip("/")


# ----------------------------------------------------------------------------- the policy as data

def lifecycle_rules(ckpt_prefix: str, data_prefixes: list) -> list:
    """The bucket's lifecycle rules. None of them expires a current object: deleting stays with people and with
    the retention job, which knows what is protected."""
    ck = _prefix(ckpt_prefix)
    rules = [
        {"ID": "v5-ckpt-big-noncurrent", "Status": "Enabled",
         "Filter": {"And": {"Prefix": ck, "ObjectSizeGreaterThan": BIG_OBJECT_BYTES}},
         "NoncurrentVersionExpiration": {"NoncurrentDays": CKPT_BIG_NONCURRENT_DAYS}},
        {"ID": "v5-ckpt-small-noncurrent", "Status": "Enabled",
         "Filter": {"And": {"Prefix": ck, "ObjectSizeLessThan": BIG_OBJECT_BYTES + 1}},
         "NoncurrentVersionExpiration": {"NoncurrentDays": SMALL_NONCURRENT_DAYS}},
        {"ID": "v5-ckpt-abort-multipart", "Status": "Enabled", "Filter": {"Prefix": ck},
         "AbortIncompleteMultipartUpload": {"DaysAfterInitiation": ABORT_MULTIPART_DAYS},
         "Expiration": {"ExpiredObjectDeleteMarker": True}},
        {"ID": "v5-ckpt-protected-archive", "Status": "Enabled",
         "Filter": {"And": {"Prefix": ck, "Tags": [{"Key": TAG_KEY, "Value": TAG_VALUE}]}},
         "Transitions": [{"Days": PROTECTED_ARCHIVE_DAYS, "StorageClass": ARCHIVE_CLASS}]},
    ]
    seen = {ck}
    for i, d in enumerate(data_prefixes or []):
        dp = _prefix(d)
        if dp in seen or dp.startswith(ck) or ck.startswith(dp):
            raise PolicyError(f"data prefix {dp} overlaps {sorted(seen)}: one object would get two policies")
        seen.add(dp)
        rules.append({"ID": f"v5-data-{i}", "Status": "Enabled", "Filter": {"Prefix": dp},
                      "NoncurrentVersionExpiration": {"NoncurrentDays": DATA_NONCURRENT_DAYS},
                      "AbortIncompleteMultipartUpload": {"DaysAfterInitiation": ABORT_MULTIPART_DAYS},
                      "Expiration": {"ExpiredObjectDeleteMarker": True}})
    return rules


def desired(ckpt_prefix: str, data_prefixes: list) -> dict:
    return {"policy": POLICY_VERSION, "versioning": "Enabled",
            "lifecycle": lifecycle_rules(ckpt_prefix, data_prefixes)}


def replication_config(role_arn: str, replica_bucket: str, ckpt_prefix: str) -> dict:
    """Copy protected checkpoints to a bucket in a second region (ADR 0001 §5). Deletes are not copied, so a
    wrong delete in the main bucket cannot remove the copy. Both buckets need versioning."""
    if not role_arn or not replica_bucket:
        raise PolicyError("replication needs --replication-role and --replica-bucket (TSAI's second-region bucket)")
    return {"Role": role_arn, "Rules": [{
        "ID": "v5-protected-to-second-region", "Priority": 1, "Status": "Enabled",
        "Filter": {"And": {"Prefix": _prefix(ckpt_prefix), "Tags": [{"Key": TAG_KEY, "Value": TAG_VALUE}]}},
        "DeleteMarkerReplication": {"Status": "Disabled"},
        "Destination": {"Bucket": f"arn:aws:s3:::{replica_bucket}", "StorageClass": ARCHIVE_CLASS}}]}


# ----------------------------------------------------------------------------- read, compare, apply

def current(s3, bucket: str) -> dict:
    from botocore.exceptions import ClientError
    v = s3.get_bucket_versioning(Bucket=bucket).get("Status", "Off")
    try:
        rules = s3.get_bucket_lifecycle_configuration(Bucket=bucket).get("Rules", [])
    except ClientError as e:
        if e.response["Error"]["Code"] != "NoSuchLifecycleConfiguration":
            raise
        rules = []
    return {"versioning": v, "lifecycle": rules}


def _norm(rule: dict) -> str:
    """Compare rules by content, not by the order S3 gives the keys back in."""
    r = {k: v for k, v in rule.items() if k != "Prefix" or v}
    return json.dumps(r, sort_keys=True)


def diff(want: dict, have: dict) -> list:
    """What must change on the bucket, in plain words. Empty: the bucket follows the policy."""
    out = []
    if have["versioning"] != "Enabled":
        out.append(f"versioning is {have['versioning']}: turn it on (a wrong delete cannot be undone without it)")
    have_by_id = {r.get("ID"): r for r in have["lifecycle"]}
    for r in want["lifecycle"]:
        got = have_by_id.get(r["ID"])
        if got is None:
            out.append(f"lifecycle rule {r['ID']} is missing")
        elif _norm(got) != _norm(r):
            out.append(f"lifecycle rule {r['ID']} differs from the policy")
    for rid in sorted(set(have_by_id) - {r["ID"] for r in want["lifecycle"]}):
        if str(rid).startswith("v5-"):
            out.append(f"lifecycle rule {rid} is not in the policy any more: remove it")
    return out


def apply(s3, bucket: str, want: dict, dry_run: bool = False) -> dict:
    """Make the bucket follow the policy. Rules not named v5-* (another team's) are kept as they are."""
    have = current(s3, bucket)
    changes = diff(want, have)
    if changes and not dry_run:
        if have["versioning"] != "Enabled":
            s3.put_bucket_versioning(Bucket=bucket, VersioningConfiguration={"Status": "Enabled"})
        others = [r for r in have["lifecycle"] if not str(r.get("ID", "")).startswith("v5-")]
        s3.put_bucket_lifecycle_configuration(Bucket=bucket,
                                              LifecycleConfiguration={"Rules": others + want["lifecycle"]})
    return {"bucket": bucket, "dry_run": dry_run, "changes": changes, "applied": bool(changes) and not dry_run}


def apply_replication(s3, bucket: str, cfg: dict, dry_run: bool = False) -> dict:
    if not dry_run:
        s3.put_bucket_replication(Bucket=bucket, ReplicationConfiguration=cfg)
    return {"bucket": bucket, "dry_run": dry_run, "replication": cfg["Rules"][0]["ID"]}


# ----------------------------------------------------------------------------- protected checkpoints

def protected_paths(commits: list, pins: set, latest_path, protect_every: int) -> set:
    """The same rule as `ckpt.py run_retention`: every N-th commit, the final one, pinned steps, and the one
    `latest.json` points to. Tested against run_retention itself, so the two cannot drift apart."""
    out = {c["path"] for i, c in enumerate(commits)
           if (protect_every and (i + 1) % protect_every == 0) or c.get("reason") == "final"
           or c["step"] in pins}
    if latest_path:
        out.add(latest_path)
    return out


def _read_json(s3, bucket: str, key: str, default):
    from botocore.exceptions import ClientError
    try:
        return s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except ClientError as e:
        if e.response["Error"]["Code"] in ("NoSuchKey", "404"):
            return default
        raise


def tag_protected(s3, run_url: str, protect_every: int = DEFAULT_PROTECT_EVERY, dry_run: bool = False) -> dict:
    """Put `v5:protected=true` on every object of every protected checkpoint of one run. Adds tags only: a
    checkpoint that stops being protected (unpinned) keeps its tag until a person removes it."""
    bucket, run_prefix = parse_s3(run_url)
    base = run_prefix + "/" if run_prefix else ""
    raw = _read_json(s3, bucket, base + "commits.jsonl", b"")
    commits = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    pins = set(json.loads(_read_json(s3, bucket, base + "pins.json", b"[]")))
    latest_raw = _read_json(s3, bucket, base + "latest.json", None)
    latest = json.loads(latest_raw).get("path") if latest_raw else None
    prot = sorted(protected_paths(commits, pins, latest, protect_every))
    tagged, already, missing = [], 0, []
    for rel in prot:
        objs = []
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=f"{base}{rel}/"):
            objs += [o["Key"] for o in page.get("Contents", [])]
        if not objs:
            missing.append(rel)   # protected but gone: CK-15 (HIGH); undelete it inside the window
            continue
        for key in objs:
            tags = s3.get_object_tagging(Bucket=bucket, Key=key)["TagSet"]
            if {"Key": TAG_KEY, "Value": TAG_VALUE} in tags:
                already += 1
                continue
            if not dry_run:
                keep = [t for t in tags if t["Key"] != TAG_KEY]
                s3.put_object_tagging(Bucket=bucket, Key=key,
                                      Tagging={"TagSet": keep + [{"Key": TAG_KEY, "Value": TAG_VALUE}]})
            tagged.append(key)
    return {"run": run_url, "protect_every": protect_every, "protected": prot, "tagged": len(tagged),
            "already_tagged": already, "missing": missing, "dry_run": dry_run}


# ----------------------------------------------------------------------------- recovery

def undelete(s3, bucket: str, prefix: str, dry_run: bool = False) -> dict:
    """Bring back objects under prefix that were deleted (their newest version is a delete marker), by removing
    the delete marker. Works only inside the noncurrent window of the policy (1 day for big checkpoint files)."""
    if not prefix.strip("/"):
        raise PolicyError("undelete needs a prefix (one checkpoint folder), not the whole bucket")
    markers = []
    for page in s3.get_paginator("list_object_versions").paginate(Bucket=bucket, Prefix=prefix):
        markers += [(m["Key"], m["VersionId"]) for m in page.get("DeleteMarkers", []) if m["IsLatest"]]
    if not dry_run:
        for key, vid in markers:
            s3.delete_object(Bucket=bucket, Key=key, VersionId=vid)
    return {"bucket": bucket, "prefix": prefix, "restored": [k for k, _ in markers], "dry_run": dry_run}


# ----------------------------------------------------------------------------- CLI

def _client():
    import boto3
    return boto3.client("s3")


def main(argv=None, s3=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "apply", "check"):
        p = sub.add_parser(name)
        p.add_argument("--bucket", required=True)
        p.add_argument("--ckpt-prefix", required=True, help="prefix of V5_REMOTE_ROOT inside the bucket")
        p.add_argument("--data-prefix", action="append", default=[], help="shards and manifests (repeatable)")
        if name == "apply":
            p.add_argument("--dry-run", action="store_true", help="print the changes, change nothing")
            p.add_argument("--replication-role", help="IAM role ARN for replication (optional)")
            p.add_argument("--replica-bucket", help="bucket in a second region, versioning on (optional)")
    t = sub.add_parser("tag-protected")
    t.add_argument("--run", required=True, help="s3://bucket/prefix/<run_id>, as V5_REMOTE_ROOT/V5_RUN_ID")
    t.add_argument("--keep", type=int, default=DEFAULT_KEEP, help="(for the record: retention keeps this many)")
    t.add_argument("--protect-every", type=int, default=DEFAULT_PROTECT_EVERY)
    t.add_argument("--dry-run", action="store_true")
    u = sub.add_parser("undelete")
    u.add_argument("--bucket", required=True)
    u.add_argument("--prefix", required=True, help="one checkpoint folder, e.g. ckpt/<run>/main/step_1200-e3/")
    u.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "plan":
            print(json.dumps(desired(a.ckpt_prefix, a.data_prefix), indent=1))
            return EXIT_OK
        s3 = s3 or _client()
        if a.cmd == "apply":
            out = apply(s3, a.bucket, desired(a.ckpt_prefix, a.data_prefix), a.dry_run)
            if a.replication_role or a.replica_bucket:
                cfg = replication_config(a.replication_role, a.replica_bucket, a.ckpt_prefix)
                out["replication"] = apply_replication(s3, a.bucket, cfg, a.dry_run)
            print(json.dumps(out, indent=1))
            return EXIT_OK
        if a.cmd == "check":
            changes = diff(desired(a.ckpt_prefix, a.data_prefix), current(s3, a.bucket))
            print(json.dumps({"bucket": a.bucket, "follows_policy": not changes, "problems": changes}, indent=1))
            return EXIT_OK if not changes else EXIT_HOLD
        if a.cmd == "tag-protected":
            out = tag_protected(s3, a.run, a.protect_every, a.dry_run)
            out["keep"] = a.keep
            print(json.dumps(out, indent=1))
            return EXIT_OK if not out["missing"] else EXIT_HOLD
        if a.cmd == "undelete":
            print(json.dumps(undelete(s3, a.bucket, a.prefix, a.dry_run), indent=1))
            return EXIT_OK
    except PolicyError as e:
        print(f"hold (78): {e}", file=sys.stderr)
        return EXIT_HOLD
    return EXIT_HOLD


if __name__ == "__main__":
    sys.exit(main())
