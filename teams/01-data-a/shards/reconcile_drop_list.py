"""R7: name the global drop list in every streamed part's manifest, once, after the global dedup job.

  python -I teams/01-data-a/shards/reconcile_drop_list.py --parts <folder> --drop-list <global_dedup out>/drop_list.csv \
      --global-summary <global_dedup out>/global_dedup_summary.json --out reconcile.json [--stamp]

A streamed part is sharded before the cross-part stages run (provenance.py, STREAMING MODE): its part manifest
(<shard out>/parts/<split>/<pack>/<part>.json, written by shard_writer.py) records overlap, dedup and apply as deferred
and leaves drop_list.sha256 empty. dedup/global_dedup.py then writes ONE drop_list.csv over all parts, which the loader
applies (teams/06-performance/dataio/mixture/droplist.py names it by the file's sha256). This step, run once after that
job, binds the two. --parts is any folder holding the uploaded shard outputs, or a copy of each output's parts/ folder
TOGETHER WITH its shards_summary.json (<out>/parts/... and <out>/shards_summary.json: the part's status is read there).
Every *.json under it with "schema": "part-provenance-v1" is one part manifest. Syncing a store down for this step:
copy parts/** and shards_summary.json of every output; after --stamp, sync parts/** back up (nothing else changes).

It refuses (exit 1, and with --stamp nothing is written) when
  - global_dedup_summary.json is not complete, or does not name this drop_list.csv (outputs sha256);
  - a part manifest is not a streamed one, or names another drop list than this one (a mismatch);
  - a part manifest is listed twice;
  - the parts do not match the parts the global job read (signature_parts): a part it read with no manifest (its shards
    are missing), a manifest of a part it did not read (the drop list never saw it), or a part whose cleaned sha256 is not
    the one the global job signed (the drop list was made from other cleaned data);
  - a row of the drop list names a part with no manifest.
Otherwise every part manifest names this drop list. With --stamp each one whose drop_list.sha256 is empty is rewritten
(.tmp, then renamed) with the drop list's sha256, the summary's sha256 and the rows it drops in the part; a manifest that
already names it is left as it is, so a second run changes nothing. Without --stamp nothing is changed: the report says
what would be named. The report (--out, JSON) lists every part (raw sha256, cleaned sha256, rows dropped, status), counts
and hashes only, never text. It also copies what global_dedup_summary.json says the list is not sure of
(global_dedup_limits: same_as_single_machine_path, mixed_code_text_pairs_unresolved, text_reread): in a streamed run the
cleaned parts are gone, so rule 2 (url) decides nothing and text/code candidate pairs stay undecided. A .json under
--parts that is not valid JSON is counted (counts.unreadable_json); one inside a parts/ folder is refused.
EXIT 0 when every part manifest names (or, without --stamp, can name) this drop list; 1 otherwise.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse, csv, hashlib, json, os  # noqa: E402,E401
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "pipeline"))
import provenance  # noqa: E402
import store_layout  # noqa: E402  (a part's upload folder comes from its done marker's keys, #1604)


def sha256(path):
    return provenance.sha256(path)


def roots_of(folder):
    """The folders to read: one folder, or a list of them (a store's committed upload folders, store_roots)."""
    return [Path(x) for x in folder] if isinstance(folder, (list, tuple)) else [Path(folder)]


def walk_json(folder):
    """(root, path) of every .json file under the root(s), each root sorted."""
    for root in roots_of(folder):
        for path in sorted(root.rglob("*.json")):
            yield root, path


def store_roots(store):
    """The committed upload folder of every done part of a synced store (store_layout.upload_dir), so a stale attempt's folder
    next to it is not read, counted or stamped."""
    store = Path(store)
    return [store_layout.upload_dir_strict(store, p.stem) for p in sorted((store / "done").glob("*.json"))]


def read_part_manifests(folder):
    """{"<split>/<pack>/<part>": (path, manifest)}, problems, and the .json files that are not valid JSON. One of those
    in a parts/ folder may be a part manifest cut short (an interrupted sync), so it is a problem; elsewhere it is counted."""
    found, problems, unreadable = {}, [], []
    for root, path in walk_json(folder):
        try:
            m = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            unreadable.append(path)
            if "parts" in path.relative_to(root).parts:
                problems.append(f"{path}: not valid JSON, in a parts/ folder (a part manifest cut short?)")
            continue
        if not isinstance(m, dict) or m.get("schema") != provenance.PART_SCHEMA:
            continue
        if not isinstance(m.get("part"), dict) or not {"split", "part"} <= set(m["part"]):
            problems.append(f"{path}: a part manifest without its part")
            continue
        key = f"{m['part']['split']}/{m['part']['part']}"
        summary = path.parents[len(Path(m["part"]["part"]).parts) + 1] / "shards_summary.json"  # <out>/parts/<split>/<part>
        try:
            status = ((json.loads(summary.read_text(encoding="utf-8")).get("parts") or {}).get(key) or {}).get("status")
        except (OSError, ValueError, AttributeError):
            status = None  # missing, not valid JSON, or not a summary: named below
        if status not in ("written", "empty", "all_left_out"):
            problems.append(f"{key}: its shards_summary.json says {status!r}, not written, empty or all_left_out: the part "
                            "failed after provenance or its summary is missing")
            continue
        deferred = m.get("deferred") or {}
        if m.get("mode") != "streaming":
            problems.append(f"{key}: the part manifest is not a streamed part's (mode {m.get('mode')!r})")
        elif any(deferred.get(s) != provenance.DEFERRED for s in ("overlap", "dedup", "apply")):
            problems.append(f"{key}: the part manifest does not record overlap, dedup and apply as deferred to the global "
                            f"drop list ({deferred})")
        elif not ((m.get("minhash") or {}).get("files")):
            problems.append(f"{key}: the part manifest names no MinHash signature files: the global dedup could not have read "
                            "this part")
        elif key in found:
            problems.append(f"{key}: two part manifests ({found[key][0]} and {path}), raw sha256 "
                            f"{found[key][1]['raw_input']['sha256'][:12]}… and {m['raw_input']['sha256'][:12]}…: two source "
                            "files streamed under one part name; the drop list and the loader name a part by split, pack "
                            "and part name, so the stream must give each source file its own part name")
        found[key] = (path, m)
    return found, problems, unreadable


def drop_rows(drop_list):
    """{"<split>/<part>": rows dropped} from drop_list.csv (global_dedup.py: pack_id, split, part, row_in_part, doc_id, ...)."""
    with open(drop_list, newline="", encoding="utf-8") as f:
        return Counter(f"{r['split']}/{r['part'].replace(chr(92), '/')}" for r in csv.DictReader(f))


def reconcile(parts_dir, drop_list, global_summary, stamp=False, base=None):
    """parts_dir: a folder, or a list of folders (store_roots); base: what the report's manifest paths are relative to
    (default: parts_dir, or the common parent of the list)."""
    drop_list, global_summary = Path(drop_list), Path(global_summary)
    base = Path(base) if base else (Path(parts_dir) if not isinstance(parts_dir, (list, tuple)) else Path(os.path.commonpath([str(r) for r in parts_dir])) if parts_dir else Path("."))
    problems = []
    dl_sha, gs_sha = sha256(drop_list), sha256(global_summary)
    gs = json.loads(global_summary.read_text(encoding="utf-8"))
    if gs.get("status") != "complete":
        problems.append(f"{global_summary.name}: status {gs.get('status')!r}, not complete")
    named = ((gs.get("outputs") or {}).get("drop_list.csv") or {}).get("sha256")
    if named != dl_sha:
        problems.append(f"{global_summary.name} names drop_list.csv {str(named)[:12]}…, the file given is {dl_sha[:12]}…")
    signed = {p["part"].replace("\\", "/"): p for p in gs.get("signature_parts") or []}
    manifests, found_problems, unreadable = read_part_manifests(parts_dir)
    problems += found_problems
    shard_ids = Counter()  # Team 6's loader refuses a shard_id found twice: catch it here, before anything loads
    for _, path in walk_json(parts_dir):
        try:
            m = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if isinstance(m, dict) and m.get("schema_version") == "shard-v1":
            shard_ids[m.get("shard_id")] += 1
    twice = sorted(s for s, n in shard_ids.items() if n > 1)
    if twice:
        problems.append(f"{len(twice)} shard_id(s) found more than once across the parts' folders, e.g. {twice[:3]}: each "
                        "worker numbers its pack's shards from 000000, so the loader would refuse them")
    rows = drop_rows(drop_list)
    report = []
    for key in sorted(set(manifests) | set(signed)):
        path, m = manifests.get(key, (None, None))
        entry = {"part": key, "drop_list_rows": rows.get(key, 0)}
        if m is None:
            problems.append(f"{key}: the global dedup job read it, but no part manifest is there (its shards are missing)")
            report.append({**entry, "status": "no part manifest"})
            continue
        entry.update(raw_sha256=m["raw_input"]["sha256"], cleaned_part_sha256=m["clean"]["cleaned_part_sha256"],
                     manifest=path.relative_to(base).as_posix(),
                     deferred=sorted(s for s, v in (m.get("deferred") or {}).items() if v == provenance.DEFERRED))
        have = (m.get("drop_list") or {}).get("sha256", "")
        if key not in signed:
            problems.append(f"{key}: a part manifest, but the global dedup job did not read the part: the drop list never saw it")
            entry["status"] = "not in the drop list's input"
        elif signed[key].get("cleaned_part_sha256") != m["clean"]["cleaned_part_sha256"]:
            problems.append(f"{key}: the global dedup job signed cleaned part {str(signed[key].get('cleaned_part_sha256'))[:12]}…, "
                            f"the part manifest records {m['clean']['cleaned_part_sha256'][:12]}…")
            entry["status"] = "other cleaned data"
        elif have and have != dl_sha:
            problems.append(f"{key}: the part manifest names drop list {have[:12]}…, not {dl_sha[:12]}… (a mismatch)")
            entry["status"] = "names another drop list"
        else:
            entry["status"] = "named" if have else ("to name" if not stamp else "named now")
        report.append(entry)
    unknown = sorted(set(rows) - set(manifests))
    if unknown:
        problems.append(f"{len(unknown)} part(s) in the drop list have no part manifest, e.g. {unknown[:3]}")
    if stamp and not problems:
        for e in report:
            if e["status"] == "named now":
                path, m = manifests[e["part"]]
                m["drop_list"] = {"sha256": dl_sha, "status": "applied", "global_dedup_summary_sha256": gs_sha,
                                  "rows_dropped_in_part": e["drop_list_rows"]}
                tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
                tmp.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
                os.replace(tmp, path)
    return {"tool": "reconcile_drop_list.py",
            "code_sha256": hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "drop_list_sha256": dl_sha, "global_dedup_summary_sha256": gs_sha, "stamped": bool(stamp and not problems),
            "counts": {"parts": len(report), "drop_list_rows": sum(rows.values()),
                       "by_status": dict(Counter(e["status"] for e in report)), "unreadable_json": len(unreadable)},
            # what global_dedup.py says the list is not sure of: a streamed run has no cleaned parts to read again, so
            # rule 2 (url) decides nothing and text/code candidate pairs stay undecided (R2's summary, copied as it is)
            "global_dedup_limits": {k: gs.get(k) for k in ("same_as_single_machine_path", "mixed_code_text_pairs_unresolved",
                                                           "text_reread")},
            "ok": not problems, "problems": problems, "parts": report}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--parts", type=Path, help="a folder holding the streamed parts' part manifests")
    g.add_argument("--store", type=Path, help="a synced stream store: only each done part's committed upload folder is read and stamped "
                   "(out/<part>/<attempt>/ of the attempt its done marker names); a stale attempt's folder is left alone")
    ap.add_argument("--drop-list", type=Path, required=True, help="global_dedup.py's drop_list.csv, as the loader applies it")
    ap.add_argument("--global-summary", type=Path, required=True, help="global_dedup.py's global_dedup_summary.json")
    ap.add_argument("--out", type=Path, required=True, help="the report (JSON)")
    ap.add_argument("--stamp", action="store_true", help="write the drop list into every part manifest that names none yet")
    a = ap.parse_args(argv)
    if a.parts and (a.parts / "done").is_dir():
        ap.error(f"{a.parts} has a done/ folder, so it is a stream store: --parts would read every .json under it, including a stale "
                 "attempt's folders next to the committed ones. Use --store instead")
    result = (reconcile(store_roots(a.store), a.drop_list, a.global_summary, a.stamp, base=a.store / "out") if a.store
              else reconcile(a.parts, a.drop_list, a.global_summary, a.stamp))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.name + ".tmp")
    tmp.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, a.out)
    print(json.dumps({k: result[k] for k in ("ok", "drop_list_sha256", "stamped", "counts")}, indent=1))
    for p in result["problems"][:50]:
        print("FAIL", p, file=sys.stderr)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
