"""Compare a baseline and a candidate cleaner for the shared-F1 e-mail change: gold, all pack samples, all of sample v0.

For every document both cleaners' clean() run. It counts, and lists by doc_id:
  - documents whose result differs, sorted into: only_address_to_email (every address-like span of both outputs, and every
    <EMAIL>, is turned into one token, and the two texts are then equal; the action may go keep -> fix);
    email_tags_only_other_shape (not equal that way, but <EMAIL> tags were added and no <PHONE> or <ADDRESS> was);
    also_new_phone_or_address (a <PHONE> or <ADDRESS> tag was added too: masking one more address can make a contact card);
    unexplained (anything else, including a removed tag: must be empty);
  - documents shard_writer.py would leave out as secret-like (its SECRET pattern, read from its source) with each cleaner;
  - gold documents: results and F1 harm for both cleaners, as validate_f1_ligatures.py (#1049) does;
  - the candidate's idempotence on each changed document (a second clean() changes nothing).
Writes IDs, counts and hashes only. Raw text and addresses stay local.
Parts of sample v0 are checked against sample_manifest.json and run in parallel (--workers, about 300 MB each).
"""
import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import re
import time
from multiprocessing import Pool
from pathlib import Path

import pyarrow.parquet as pq

# one token for every address-like span (and for <EMAIL>), so two outputs that differ only in which addresses are masked compare equal
ADDRESSISH = re.compile(r"<EMAIL>|[\w.+%-]+@[\w-]+(?:\.[\w-]+)*|[a-z0-9._%+-]+ at (?:[a-z0-9-]+\.)+[a-z]{2,}", re.I)
G = {}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def writer_secret(path):
    """shard_writer.py's SECRET pattern from its source: importing the module needs torch and tokenizers."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "SECRET" for t in n.targets))
    scope = {"re": re}
    exec(compile(ast.Module([node], []), str(path), "exec"), scope)
    return scope["SECRET"]


def init(baseline, candidate, writer):
    G["before"], G["after"], G["secret"] = load(baseline, "baseline"), load(candidate, "candidate"), writer_secret(writer)


def run_docs(docs, pack, gold_ids=frozenset()):
    """Counts for the documents of one pack or part (each doc a dict with doc_id, text, lang_label, ...)."""
    before, after, secret = G["before"], G["after"], G["secret"]
    item = dict(rows=0, differences=[], only_email_tags=0, email_tags_only_other_shape=[], also_new_phone_or_address=[],
                other_changes=[], idempotence_failures=[],
                writer_left_out_before=[], writer_left_out_after=[], gold_rows=0, gold_differences=[],
                baseline_f1_gold_harm=0, candidate_f1_gold_harm=0, baseline_gold_changed=0, candidate_gold_changed=0,
                baseline_gold_dropped=0, candidate_gold_dropped=0)
    for doc in docs:
        doc = dict(doc, pack_id=pack)
        old, new = before.clean(doc), after.clean(doc)
        item["rows"] += 1
        if old[0] != "drop" and secret.search(old[1]):
            item["writer_left_out_before"].append(doc["doc_id"])
        if new[0] != "drop" and secret.search(new[1]):
            item["writer_left_out_after"].append(doc["doc_id"])
        if doc["doc_id"] in gold_ids:
            item["gold_rows"] += 1
            if old != new:
                item["gold_differences"].append(doc["doc_id"])
            for name, result, cleaner in (("baseline", old, before), ("candidate", new, after)):
                item[name + "_gold_dropped"] += result[0] == "drop"
                item[name + "_gold_changed"] += result[0] != "drop" and result[1] != doc["text"]
                f1 = cleaner.f1(doc)
                item[name + "_f1_gold_harm"] += f1[0] == "drop" or f1[1] != doc["text"]
        if old == new:
            continue
        item["differences"].append(dict(doc_id=doc["doc_id"], before=old[0], after=new[0],
                                        added_email_tags=new[1].count("<EMAIL>") - old[1].count("<EMAIL>")))
        delta = {tag: new[1].count(tag) - old[1].count(tag) for tag in ("<EMAIL>", "<PHONE>", "<ADDRESS>")}
        if "drop" not in (old[0], new[0]) and ADDRESSISH.sub("<EMAIL>", old[1]) == ADDRESSISH.sub("<EMAIL>", new[1]):
            item["only_email_tags"] += 1
        elif "drop" not in (old[0], new[0]) and delta["<EMAIL>"] > 0 and delta["<PHONE>"] == delta["<ADDRESS>"] == 0:
            item["email_tags_only_other_shape"].append(doc["doc_id"])
        elif "drop" not in (old[0], new[0]) and delta["<EMAIL>"] > 0 and delta["<PHONE>"] >= 0 and delta["<ADDRESS>"] >= 0:
            item["also_new_phone_or_address"].append(doc["doc_id"])
        else:
            item["other_changes"].append(doc["doc_id"])
        if new[0] != "drop" and after.clean(dict(doc, text=new[1]))[1] != new[1]:
            item["idempotence_failures"].append(doc["doc_id"])
    return item


def task(job):
    kind, path, pack, gold_ids = job
    started = time.monotonic()
    item = dict(kind=kind, name=Path(path).name if kind == "pack" else "/".join(Path(path).parts[-3:]), pack=pack, input_sha256=digest(path))
    pf = pq.ParquetFile(path)
    parts = []
    for batch in pf.iter_batches(batch_size=1024, columns=["doc_id", "text", "lang_label"]):
        parts.append(run_docs(batch.to_pylist(), pack, gold_ids))
    for key in ("rows", "only_email_tags", "gold_rows", "baseline_f1_gold_harm", "candidate_f1_gold_harm", "baseline_gold_changed",
                "candidate_gold_changed", "baseline_gold_dropped", "candidate_gold_dropped"):
        item[key] = sum(p[key] for p in parts)
    for key in ("differences", "other_changes", "email_tags_only_other_shape", "also_new_phone_or_address", "idempotence_failures", "writer_left_out_before", "writer_left_out_after", "gold_differences"):
        item[key] = [x for p in parts for x in p[key]]
    item["seconds"] = round(time.monotonic() - started, 1)
    return item


def gold_ids_of(pack, folders):
    ids, files = set(), []
    for folder in folders:
        gold = folder / (pack + "_gold.csv")
        if gold.exists():
            files.append(dict(file=gold.name, sha256=digest(gold)))
            with gold.open(newline="", encoding="utf-8-sig") as stream:
                ids.update(r["doc_id"] for r in csv.DictReader(stream))
    return ids, files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--writer", type=Path, default=Path(__file__).resolve().parents[3] / "shards" / "shard_writer.py")
    ap.add_argument("--packs", type=Path, required=True, help="the directory of the 38 500-document pack files")
    ap.add_argument("--gold", type=Path, nargs="+", required=True)
    ap.add_argument("--sample-root", type=Path, required=True, help="tokenizer sample v0, with sample_manifest.json")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    started = time.monotonic()
    report = dict(baseline_sha256=digest(args.baseline), candidate_sha256=digest(args.candidate),
                  writer_sha256=digest(args.writer), packs=[], sample_parts=[])

    jobs, gold_files = [], {}
    for path in sorted(args.packs.glob("*.parquet")):
        ids, gold_files[path.stem] = gold_ids_of(path.stem, args.gold)
        jobs.append(("pack", path, path.stem, frozenset(ids)))
    manifest_path = args.sample_root / "sample_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    expected = {p["path"]: p for p in manifest["shards"]}
    report["sample_manifest_sha256"] = digest(manifest_path)
    for path in sorted(args.sample_root.rglob("*.parquet")):
        rel = path.relative_to(args.sample_root).as_posix()
        if rel in expected:
            jobs.append(("sample", path, path.parent.name, frozenset()))
    jobs.sort(key=lambda j: -j[1].stat().st_size)  # biggest first, so the workers finish together
    print(len(jobs), "files,", args.workers, "workers", flush=True)

    with Pool(args.workers, initializer=init, initargs=(args.baseline, args.candidate, args.writer)) as pool:
        for item in pool.imap_unordered(task, jobs):
            if item["kind"] == "pack":
                item["gold_files"] = gold_files[item["pack"]]
                item["gold_status"] = "NOT_TESTABLE" if not item["gold_files"] else (
                    "PASS" if not item["gold_differences"] and item["candidate_f1_gold_harm"] == item["baseline_f1_gold_harm"] else "FAIL")
                report["packs"].append(item)
            else:
                item["part"] = item["name"]  # <split>/<pack>/part-NNNNN.parquet
                item["matches_manifest"] = expected[item["part"]]["sha256"] == item["input_sha256"]
                report["sample_parts"].append(item)
            print(item["kind"], item["name"], "rows", item["rows"], "changed", len(item["differences"]),
                  "writer", len(item["writer_left_out_before"]), "->", len(item["writer_left_out_after"]), item["seconds"], "s", flush=True)
    report["packs"].sort(key=lambda p: p["pack"])
    report["sample_parts"].sort(key=lambda p: p["part"])
    report["sample_missing_parts"] = sorted(set(expected) - {p["part"] for p in report["sample_parts"]})
    report["sample_input_mismatches"] = [p["part"] for p in report["sample_parts"] if not p["matches_manifest"]]

    def total(rows, key, count=True):
        return sum(len(r[key]) if count else r[key] for r in rows)

    summary = {}
    for name, rows in (("packs", report["packs"]), ("sample_v0", report["sample_parts"])):
        changed_packs = sorted({r["pack"] for r in rows if r["differences"]})
        summary[name] = dict(files=len(rows), rows=total(rows, "rows", False), changed=total(rows, "differences"),
                             only_address_to_email=total(rows, "only_email_tags", False),
                             email_tags_only_other_shape=total(rows, "email_tags_only_other_shape"),
                             also_new_phone_or_address=total(rows, "also_new_phone_or_address"), unexplained=total(rows, "other_changes"),
                             idempotence_failures=total(rows, "idempotence_failures"), packs_with_changes=changed_packs,
                             writer_left_out_before=total(rows, "writer_left_out_before"), writer_left_out_after=total(rows, "writer_left_out_after"),
                             drops_changed=sum(1 for r in rows for d in r["differences"] if "drop" in (d["before"], d["after"])))
    summary["gold"] = dict(rows=total(report["packs"], "gold_rows", False), differences=total(report["packs"], "gold_differences"),
                           baseline_f1_gold_harm=total(report["packs"], "baseline_f1_gold_harm", False),
                           candidate_f1_gold_harm=total(report["packs"], "candidate_f1_gold_harm", False),
                           statuses={s: sum(1 for p in report["packs"] if p["gold_status"] == s) for s in ("PASS", "FAIL", "NOT_TESTABLE")})
    report["summary"] = summary
    report["elapsed_seconds"] = round(time.monotonic() - started, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=True) + "\n")
    print(json.dumps(summary, indent=1))
    problems = (summary["gold"]["differences"] or summary["packs"]["unexplained"] or summary["sample_v0"]["unexplained"]
                or summary["packs"]["idempotence_failures"] or summary["sample_v0"]["idempotence_failures"]
                or summary["packs"]["drops_changed"] or summary["sample_v0"]["drops_changed"]
                or report["sample_missing_parts"] or summary["gold"]["candidate_f1_gold_harm"] != summary["gold"]["baseline_f1_gold_harm"])
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
