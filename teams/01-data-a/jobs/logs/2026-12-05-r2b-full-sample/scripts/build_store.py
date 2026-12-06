r"""Build a streamed-run store and its queues from signed parts, for the R2b full-sample run.

global_dedup.py (store mode) and global_dedup_sharded.py read a streamed run's store, as stream_v1.py leaves it:
    <store>/out/<part id>/minhash/<split>/<pack>/<part>.*            the part's signature files
    <store>/out/<part id>/parts/<split>/<pack>/<part>.parquet.json   its part manifest (part-provenance-v1)
    <store>/done/<part id>.json                                      marks the part finished
and a queue (one {"part": <part id>, "lane": ...} per line). This script builds that from a signature root written by
part_signature.py's back-fill, as the test helper stream_store() does (dedup/tests/test_global_dedup.py), with two
differences: the signature files are HARD-LINKED, not copied (no extra disk; the store and the signature root must be on
one file system), and the manifest's file hashes are taken from each part's signed .json (the dedup jobs check every
file against them anyway).

Two queues over the same parts:
    queue_one_lane.jsonl   every part in lane "all" (R2b must then give global_dedup.py's drop list byte for byte)
    queue_lanes.jsonl      each part in its pack's lane from mix/first_1t_supply_gap/sources.csv (#1433):
                           real code -> code, code-adjacent, real web text -> web, synthetic text -> synthetic-text,
                           math, science, Indic -> indic-<language>

    python -I build_store.py --repo <era-v5-lab> --sig out/r2b-full/sig --store out/r2b-full/store \
        [--cleaned-root <cleaned root>] [--cleaned-manifest <cleaned root>/cleaned_manifest.json] [--exclude <part> ...]

--sig and --store are relative to the repository root (the dedup configs name paths that way). With --cleaned-root, the
signed parts must be exactly the folder's Parquet parts, each signed with its row count. With --cleaned-manifest
(the clean job's manifest, any version that lists "files" or "parts" with "path" and "rows"), every part it lists must be
signed with that many documents, and no other part may be signed.
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

FORMAT = "part_signature/3"
LANE_SLUG = {"real code": "code", "code-adjacent": "code-adjacent", "real web text": "web",
             "synthetic text": "synthetic-text", "math": "math", "science": "science"}
SOURCES = "teams/01-data-a/mix/first_1t_supply_gap/sources.csv"


def fail(msg):
    sys.exit(f"build_store: {msg}")


def lanes_of(repo):
    """{pack_id: lane slug} from sources.csv."""
    lanes = {}
    with (repo / SOURCES).open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lane, lang = r["lane"].strip(), r["language"].strip()
            if lane == "Indic" and lang:
                lanes[r["pack_id"]] = f"indic-{lang}"
            elif lane in LANE_SLUG:
                lanes[r["pack_id"]] = LANE_SLUG[lane]
    return lanes


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--sig", required=True, help="signature root, relative to the repository root")
    ap.add_argument("--store", required=True, help="store to create, relative to the repository root")
    ap.add_argument("--splits", nargs="+", default=["train", "heldout"])
    ap.add_argument("--cleaned-root", default="", help="cleaned folder that was signed (train/, heldout/)")
    ap.add_argument("--cleaned-manifest", default="")
    ap.add_argument("--exclude", nargs="*", default=[], help="parts to leave out of the store, as <split>/<pack>/<part> "
                    "(no .parquet); left out of the folder and manifest checks too")
    a = ap.parse_args()
    repo = Path(a.repo).resolve()
    sig, store = repo / a.sig, repo / a.store
    if store.exists():
        fail(f"{a.store} exists; move it aside first")
    if not sig.is_dir():
        fail(f"{a.sig} is not a folder")
    lanes = lanes_of(repo)

    # every signed part: its record, checked for format and for its place under the signature root
    parts = []
    for split in a.splits:
        for j in sorted((sig / split).rglob("*.json")):
            rec = json.loads(j.read_text(encoding="utf-8"))
            rel = j.relative_to(sig).as_posix()[: -len(".json")]
            if rec.get("format") != FORMAT:
                fail(f"{rel}: format {rec.get('format')}, not {FORMAT}: sign again with today's part_signature.py")
            if rec["part"].replace("\\", "/")[: -len(".parquet")] != rel or rec["split"] != split:
                fail(f"{rel}.json is not this part's record (it names {rec['part']}, split {rec['split']})")
            if rec["pack_id"] not in lanes:
                fail(f"{rel}: pack {rec['pack_id']} has no lane in {SOURCES}")
            parts.append((split, rel, rec))
    if not parts:
        fail(f"no signed parts under {a.sig}")
    exclude = set(a.exclude)
    signed_rels = {rel for _, rel, _ in parts}
    parts = [p for p in parts if p[1] not in exclude]
    for rel in sorted(exclude):   # a copy without the part (the doc-link copy has no Tamil train part) leaves out nothing
        print(f"left out: {rel}" if rel in signed_rels else f"not signed, so nothing to leave out: {rel}")

    if a.cleaned_root:   # the signed parts are exactly the cleaned folder's parts, each with its row count
        import pyarrow.parquet as pq
        root = Path(a.cleaned_root)
        on_disk = {p.relative_to(root).as_posix()[: -len(".parquet")]: pq.read_metadata(p).num_rows
                   for split in a.splits for p in sorted((root / split).rglob("*.parquet"))
                   if p.relative_to(root).as_posix()[: -len(".parquet")] not in exclude}
        signed = {rel: rec["documents"] for _, rel, rec in parts}
        if set(on_disk) != set(signed):
            fail(f"signed parts differ from the cleaned folder's parts: not signed {sorted(set(on_disk) - set(signed))[:5]}, "
                 f"signed but not in the folder {sorted(set(signed) - set(on_disk))[:5]}")
        rows = sorted(r for r in on_disk if on_disk[r] != signed[r])
        if rows:
            fail(f"documents differ from the cleaned parts' rows: {[(r, on_disk[r], signed[r]) for r in rows[:5]]}")
        print(f"cleaned folder: {len(on_disk)} parts, {sum(on_disk.values())} rows, all signed with the same rows")

    if a.cleaned_manifest:
        m = json.loads(Path(a.cleaned_manifest).read_text(encoding="utf-8"))
        listed = {e["path"].replace("\\", "/")[: -len(".parquet")]: e["rows"]
                  for e in (m.get("parts") or m.get("files") or []) if e["path"].split("/")[0] in a.splits
                  and e["path"].replace("\\", "/")[: -len(".parquet")] not in exclude}
        signed = {rel: rec["documents"] for _, rel, rec in parts}
        if set(listed) != set(signed):
            fail(f"signed parts differ from the cleaned manifest: not signed {sorted(set(listed) - set(signed))[:5]}, "
                 f"not listed {sorted(set(signed) - set(listed))[:5]}")
        rows = sorted(r for r in listed if listed[r] != signed[r])
        if rows:
            fail(f"documents differ from the manifest's rows: {[(r, listed[r], signed[r]) for r in rows[:5]]}")
        print(f"cleaned manifest: {len(listed)} parts, {sum(listed.values())} rows, all signed with the same rows")

    one, real, per_lane = [], [], Counter()
    lane_docs = Counter()
    sig_bytes = 0
    for split, rel, rec in parts:
        pack, file = rec["pack_id"], rel.rsplit("/", 1)[1]
        pid = f"{pack}--{split}--{file}"
        up = store / "out" / pid
        dst = up / "minhash" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        for sfx in [*rec["files"], ".json"]:
            src = sig / f"{rel}{sfx}"
            try:
                os.link(src, dst.parent / f"{file}{sfx}")
            except OSError as e:
                fail(f"cannot hard-link {src.relative_to(repo)} into the store ({e}); the store and the signature root "
                     "must be on one file system")
            sig_bytes += src.stat().st_size
        pm = up / "parts" / split / pack / f"{file}.parquet.json"
        pm.parent.mkdir(parents=True, exist_ok=True)
        pm.write_text(json.dumps({"schema": "part-provenance-v1", "mode": "streaming",
                                  "part": {"split": split, "part": f"{pack}/{file}.parquet", "pack_id": pack},
                                  "clean": {"cleaned_part_sha256": rec["cleaned_part_sha256"],
                                            "summary": {"output_rows": rec["documents"]}},
                                  "minhash": {"files": dict(rec["files"]), "path": f"minhash/{rel}"}},
                                 sort_keys=True), encoding="utf-8")
        (store / "done").mkdir(parents=True, exist_ok=True)
        (store / "done" / f"{pid}.json").write_text(json.dumps({"part": pid}), encoding="utf-8")
        lane = lanes[pack]
        one.append({"part": pid, "lane": "all"})
        real.append({"part": pid, "lane": lane})
        per_lane[lane] += 1
        lane_docs[lane] += rec["documents"]

    for name, entries in (("queue_one_lane.jsonl", one), ("queue_lanes.jsonl", real)):
        (store / name).write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")

    docs = sum(rec["documents"] for _, _, rec in parts)
    print(f"store {a.store}: {len(parts)} parts, {docs} documents, {len({r['pack_id'] for _, _, r in parts})} packs, "
          f"signature files {sig_bytes} B ({sig_bytes / docs:.0f} B per document), hard-linked")
    print(f"per split: {dict(Counter(s for s, _, _ in parts))}")
    print(f"{len(per_lane)} lanes (parts, documents):")
    for lane in sorted(per_lane):
        print(f"  {lane:16s} {per_lane[lane]:3d} {lane_docs[lane]:9d}")


if __name__ == "__main__":
    main()
