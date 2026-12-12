#!/usr/bin/env python3
"""V9-PA-001: a capped canary of the SELECTED source on the deployed image, with a hash-bound raw receipt.

    python3 native_canary.py --stages STAGES.json --part PART --piece-bytes N --first-shard K --limit-mb M \
        --dict-dir D --encoder E --byte-table-dir B [--declared-drops DROPS.json] [--image-id ID] [--out RECEIPT.json]

One piece of the selected source (the part id names the file and the piece; the extraction stage is given `--piece-bytes N`, so the piece is capped) goes
through the selected stage list exactly as stream_v1.run_stages runs it in production: extraction first, then the cleaner and the writer with the native
encoder. The whole process tree's peak resident memory is sampled (memory_canary.run_measured), the rows after every stage are counted, and the receipt binds
the outcome to what ran: the source piece (its sha256 and the file's, as the extraction recorded them), the stage list as given and as run, the code of the
canary and of every script the stages run, the dictionary manifest, the encoder and the byte table listing, the interpreter and the image id, and the sha256
of the output tree. The receipt carries its own digest.

A stage that writes no rows fails; so does one that writes more rows than its input held, or fewer than its input held less the drops declared for it (the
declared-drops file, plus the drops the stage's own job_summary.json accounts for). A peak above the limit fails (exit 1). A measurement that was not really
observed, a limit that is not a finite number above zero, a missing asset or a stage list with no extraction stage (unless --allow-no-extraction) is refused before anything runs (exit 2).
"""
import re
import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import memory_canary as mc  # noqa: E402

RUNNER = r'''
import sys, json
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import stream_v1 as sv
stages = json.load(open(sys.argv[2]))
part = json.loads(sys.argv[5])
out = sv.run_stages(part, Path(sys.argv[4]), Path(sys.argv[3]), stages)
print(json.dumps({"out": str(out)}))
'''


def cap_stages(stages, piece_bytes):
    """A copy of the stage list in which every stage that runs txt_to_part.py is held to ONE effective cap: the requested --piece-bytes, or the stage's own smaller one.
    V10-PA-001: a stage list that already carries a larger --piece-bytes (also in the --piece-bytes=N form) is lowered to the requested cap, so the cap the receipt
    states is the cap the extraction ran with. A value that is not a positive integer is refused (ValueError)."""
    out = []
    cap = int(piece_bytes)
    for st in stages:
        st = {**st, "cmd": list(st["cmd"])}
        if any(Path(a).name == "txt_to_part.py" for a in st["cmd"]):
            cmd, found = st["cmd"], False
            for i, a in enumerate(cmd):
                if a == "--piece-bytes" or a.startswith("--piece-bytes="):
                    raw = a.split("=", 1)[1] if "=" in a else (cmd[i + 1] if i + 1 < len(cmd) else "")
                    try:
                        have = int(raw)
                    except ValueError:
                        raise ValueError(f"stage {st.get('name')}: --piece-bytes {raw!r} is not an integer")
                    if have < 1:
                        raise ValueError(f"stage {st.get('name')}: --piece-bytes {have} is not positive")
                    new = min(have, cap)
                    if "=" in a:
                        cmd[i] = f"--piece-bytes={new}"
                    else:
                        cmd[i + 1] = str(new)
                    found = True
                    break
            if not found:
                cmd += ["--piece-bytes", str(cap)]
        out.append(st)
    return out


def effective_caps(stages):
    """The --piece-bytes value of every extraction stage of a (capped) stage list."""
    caps = []
    for st in stages:
        if any(Path(a).name == "txt_to_part.py" for a in st["cmd"]):
            cmd = st["cmd"]
            for i, a in enumerate(cmd):
                if a == "--piece-bytes":
                    caps.append(int(cmd[i + 1]))
                elif a.startswith("--piece-bytes="):
                    caps.append(int(a.split("=", 1)[1]))
    return caps


_HEX64 = re.compile(r"[0-9a-f]{64}")


def claim_problems(claim, cap):
    """V10-PA-001: the extraction's claim.json names the source piece completely and the piece fits the effective cap. An empty claim, a null or wrong-typed field, a
    range that is empty or longer than the cap are problems, so a receipt never rests on an unidentified or oversized source."""
    if not isinstance(claim, dict):
        return ["claim.json is not an object"]
    piece = claim.get("piece")
    if not isinstance(piece, dict):
        return ["claim.json has no piece object: the source piece is not identified"]
    out = []
    for name, v in (("piece_sha256", claim.get("piece_sha256")), ("piece.file_sha256", piece.get("file_sha256"))):
        if not isinstance(v, str) or not _HEX64.fullmatch(v):
            out.append(f"claim {name} is not a sha256 digest")
    for name in ("revision", "hub_id", "file"):
        if not isinstance(piece.get(name), str) or not piece[name]:
            out.append(f"claim piece.{name} is missing")
    start, end = piece.get("start"), piece.get("end")
    if not (isinstance(start, int) and isinstance(end, int) and not isinstance(start, bool) and not isinstance(end, bool)) or start < 0 or end <= start:
        out.append(f"claim range start={start!r} end={end!r} is not a non-empty byte range")
    elif end - start > cap:
        out.append(f"claim range is {end - start} bytes, over the effective cap {cap}")
    return out


def payload_problems(folder):
    """V10-PA-001: every shard manifest (a json with doc_count) of a stage folder names a payload and an index that exist beside it, are not empty and hash to what the manifest says.
    A manifest that only claims documents is not output."""
    out = []
    base = Path(folder).resolve()
    for f in sorted(base.rglob("*.json")):
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if not (isinstance(doc, dict) and isinstance(doc.get("doc_count"), int)):
            continue
        for uri_key, sha_key in (("payload_uri", "payload_sha256"), ("index_uri", "index_sha256")):
            uri, want = doc.get(uri_key), doc.get(sha_key)
            if not isinstance(uri, str) or not uri:
                if uri_key == "payload_uri":
                    out.append(f"{f.name}: the manifest names no payload_uri")
                continue
            target = (f.parent / uri).resolve()
            if base not in target.parents or not target.is_file():
                out.append(f"{f.name}: {uri_key} {uri!r} is missing or outside the stage folder")
            elif target.stat().st_size == 0:
                out.append(f"{f.name}: {uri_key} {uri!r} is empty")
            elif not isinstance(want, str) or _sha(target) != want:
                out.append(f"{f.name}: {uri_key} {uri!r} does not hash to the manifest's {sha_key}")
    return out


def summary_problems(folder):
    """V10-PA-001: a job summary that declares output rows must be backed by that many rows in the stage folder (a stale summary over missing data is refused)."""
    declared, manifests = 0, False
    for f in sorted(Path(folder).rglob("*.json")):
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if isinstance(doc, dict) and isinstance(doc.get("doc_count"), int):
            manifests = True
        if f.name == "job_summary.json" and isinstance(doc, dict):
            declared += sum(int(p.get("output_rows", 0)) for p in doc.get("parts", []))
    if declared and not manifests:
        actual = mc._out_rows_digest(folder)[0]
        if actual != declared:
            return [f"the job summary declares {declared} output rows but the stage folder holds {actual}"]
    return []


def pin_problems(assets, pins_file):
    """V10-PA-001: the native encoder is the pinned one. A missing or unreadable pin file is a problem, not a pass."""
    try:
        pins = json.loads(Path(pins_file).read_text(encoding="utf-8"))["pins"]
    except (OSError, ValueError, KeyError):
        return [f"the pin file {pins_file} is missing or unreadable"]
    want = pins.get("encoder_sha256")
    if assets.get("encoder_sha256") != want:
        return [f"the encoder is {str(assets.get('encoder_sha256'))[:12]}, not the pinned {str(want)[:12]}"]
    return []


def has_extraction(stages):
    return any(Path(a).name == "txt_to_part.py" for st in stages for a in st["cmd"])


def stage_rows(folder):
    """(rows, drops the stage's own accounting declares) of a stage output folder: shard manifests give doc_count, a job summary gives output_rows and the
    cleaner's drop count, otherwise Parquet rows and JSONL lines."""
    rows = drops = 0
    counted = False
    for f in sorted(Path(folder).rglob("*.json")):
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if isinstance(doc, dict) and isinstance(doc.get("doc_count"), int):
            rows, counted = rows + doc["doc_count"], True
        if f.name == "job_summary.json" and isinstance(doc, dict):
            for p in doc.get("parts", []):
                rows, counted = rows + int(p.get("output_rows", 0)), True
                drops += int((p.get("actions") or {}).get("drop", 0))
    if not counted:
        rows = mc._out_rows_digest(folder)[0]
    return rows, drops


def stage_problems(stages, rows, declared, own_drops):
    out = []
    for i, st in enumerate(stages):
        n, name = rows[i], st["name"]
        if not n:
            out.append(f"stage {name} wrote no rows")
        elif i:
            before = rows[i - 1]
            allowed = int(declared.get(name, 0)) + own_drops[i]
            if n > before:
                out.append(f"stage {name} wrote {n} rows from {before} input rows")
            elif n < before - allowed:
                out.append(f"stage {name} kept {n} of {before} rows with {allowed} drop(s) declared or accounted")
    return out


def _sha(path):
    return mc._sha_file(path)


def _maybe(path):
    try:
        return _sha(path) if path and Path(path).is_file() else None
    except OSError:
        return None


def identities(image_id):
    """The interpreter and libraries by version, all installed distributions by one hash, and the image id."""
    import importlib.metadata as md
    dists = sorted(f"{d.metadata['Name']}=={d.version}" for d in md.distributions() if d.metadata["Name"])
    try:
        import pyarrow
        pa_v = pyarrow.__version__
    except ImportError:
        pa_v = None
    return {"python": sys.version.split()[0], "pyarrow": pa_v, "dependencies_sha256": hashlib.sha256("\n".join(dists).encode()).hexdigest(),
            "dependencies": len(dists), "image_id": image_id}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", type=Path, required=True)
    ap.add_argument("--part", required=True, help="the part id: <pack>--<Hub path with / as __>--p<5 digits>")
    ap.add_argument("--piece-bytes", type=int, required=True, help="the cap: bytes of the source piece")
    ap.add_argument("--first-shard", type=int, required=True)
    ap.add_argument("--limit-mb", type=float, required=True)
    ap.add_argument("--dict-dir", type=Path, required=True)
    ap.add_argument("--encoder", type=Path, required=True)
    ap.add_argument("--byte-table-dir", type=Path, required=True)
    ap.add_argument("--pipeline-dir", type=Path, default=HERE.parents[1] / "02-data-b" / "pipeline")
    ap.add_argument("--declared-drops", type=Path, help="JSON {stage: rows the stage is declared to drop}")
    ap.add_argument("--pins", type=Path, help="the pin file the native encoder must match (default: <pipeline-dir>/pins_v1.json)")
    ap.add_argument("--allow-unpinned-assets", action="store_true", help="opt out of the encoder pin check. Only the tests' stand-in encoders need it; it is recorded in the receipt")
    ap.add_argument("--image-id", default=os.environ.get("CANARY_IMAGE_ID"))
    ap.add_argument("--require-image-id", action="store_true")
    ap.add_argument("--allow-no-extraction", action="store_true", help="opt out of the extraction requirement: a stage list with no txt_to_part.py stage is otherwise refused (the selected source is a text piece). Only the tests' stand-in stages need this; the receipt records it")
    ap.add_argument("--work-root", type=Path, help="where the run's scratch folder is made (the cleaner takes only a named subfolder of ./out/, so the deployed run gives one there); removed afterwards")
    ap.add_argument("--min-samples", type=int, default=mc.MIN_SAMPLES)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)

    def refuse(msg):
        print(f"native_canary: {msg}", file=sys.stderr)
        return 2
    problem = mc.argument_problem(a.limit_mb, 1.0, a.min_samples)
    if problem:
        return refuse(problem)
    if a.piece_bytes < 1 or a.first_shard < 0:
        return refuse("--piece-bytes must be at least 1 and --first-shard not negative")
    if a.require_image_id and not a.image_id:
        return refuse("--require-image-id needs --image-id or CANARY_IMAGE_ID")
    assets = {"dictionary_manifest_sha256": _maybe(a.dict_dir / "MANIFEST.json"), "encoder_sha256": _maybe(a.encoder),
              "byte_table_listing_sha256": _maybe(a.byte_table_dir / "byte_table.sha256")}
    missing = [k for k, v in assets.items() if v is None]
    if missing:
        return refuse("missing native asset(s): " + ", ".join(missing))
    pin_issues = [] if a.allow_unpinned_assets else pin_problems(assets, a.pins or a.pipeline_dir / "pins_v1.json")
    if pin_issues:
        return refuse("; ".join(pin_issues))
    doc = json.loads(a.stages.read_text(encoding="utf-8"))
    stages = doc["stages"] if isinstance(doc, dict) else doc
    if not a.allow_no_extraction and not has_extraction(stages):
        return refuse("the stage list has no extraction stage (txt_to_part.py)")
    declared = json.loads(a.declared_drops.read_text()) if a.declared_drops else {}
    try:
        effective = cap_stages(stages, a.piece_bytes)
    except ValueError as e:
        return refuse(str(e))
    caps = effective_caps(effective)
    eff_cap = min(caps) if caps else int(a.piece_bytes)
    part = {"part": a.part, "files": [], "first_shard": a.first_shard, "max_shards": 64}
    problems = []
    with tempfile.TemporaryDirectory(prefix="native_canary_", dir=a.work_root) as d:
        root = Path(d)
        raw, work = root / "raw", root / "work"
        raw.mkdir()
        work.mkdir()
        eff = root / "effective_stages.json"
        eff.write_text(json.dumps(effective), encoding="utf-8")
        rc, so, se, peak, seconds = mc.run_measured([sys.executable, "-I", "-c", RUNNER, str(a.pipeline_dir), str(eff), str(work), str(raw), json.dumps(part)])
        info = dict(mc.run_measured.last)
        valid = mc.measurement_valid(peak, info, a.min_samples)
        rec = {"schema": "native-canary-raw/1", "limit_mb": a.limit_mb, "cap": {"part": a.part, "piece_bytes": a.piece_bytes},
               "extraction_required": not a.allow_no_extraction, "effective_piece_bytes": caps, "assets_pinned": not a.allow_unpinned_assets, "stages_file_sha256": _sha(a.stages), "effective_stages_sha256": _sha(eff), "assets": assets,
               "peak_tree_rss_mb": peak, "seconds": round(seconds, 2), **info, "measurement_valid": valid, "stages": []}
        if rc != 0:
            logs = {f.name: f.read_text(errors="replace")[-600:] for f in sorted(work.glob("*.log"))}
            rec["stage_logs"] = logs
            problems.append(f"the selected stages failed: {se[-400:]}")
        else:
            rows, own = [], []
            for i, st in enumerate(effective):
                r, dr = stage_rows(work / f"{i:02d}-{st['name']}")
                rows.append(r)
                own.append(dr)
                rec["stages"].append({"stage": st["name"], "rows": r, "accounted_drops": dr})
                problems += [f"stage {st['name']}: {m}" for m in payload_problems(work / f"{i:02d}-{st['name']}") + summary_problems(work / f"{i:02d}-{st['name']}")]
            problems += stage_problems(effective, rows, declared, own)
            claim = work / f"00-{effective[0]['name']}" / "claim.json"
            if claim.is_file():
                c = json.loads(claim.read_text(encoding="utf-8"))
                p = c.get("piece", {})
                problems += claim_problems(c, eff_cap)
                rec["source"] = {"piece_sha256": c.get("piece_sha256"), "file_sha256": p.get("file_sha256"), "start": p.get("start"), "end": p.get("end"),
                                 "revision": p.get("revision"), "hub_id": p.get("hub_id"), "file": p.get("file")}
            else:
                problems.append("the extraction stage left no claim.json: the source piece is not recorded")
            last = work / f"{len(effective) - 1:02d}-{effective[-1]['name']}"
            _, nbytes, digest = mc._out_rows_digest(last)
            rec.update(output_bytes=nbytes, output_tree_sha256=digest)
    if not valid:
        problems.append("the process tree was not really observed (too few samples, a long gap or a zero peak)")
    elif peak > a.limit_mb:
        problems.append(f"peak {peak} MiB is over the declared limit {a.limit_mb} MiB")
    code_files = {"native_canary.py": Path(__file__), "memory_canary.py": HERE / "memory_canary.py", "arrowtools.py": HERE / "arrowtools.py",
                  "stream_v1.py": a.pipeline_dir / "stream_v1.py"}
    for st in effective:
        for w in st["cmd"]:
            if w.endswith(".py") and Path(w).is_file():
                code_files.setdefault(Path(w).name, Path(w))
    rec["code_sha256"] = {k: _maybe(v) for k, v in sorted(code_files.items())}
    rec["identities"] = identities(a.image_id)
    rec["problems"] = problems
    rec["ok"] = not problems
    rec["receipt_sha256"] = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()
    if a.out:
        a.out.write_text(json.dumps(rec, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps(rec, indent=1, sort_keys=True))
    if not valid:
        return 2
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
