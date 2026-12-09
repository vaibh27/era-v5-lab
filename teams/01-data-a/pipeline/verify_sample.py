"""The sample of parts whose cleaned output is kept, so verify_shards.py --final can check their shards after the stream
(TSAI on #1546, 7 Dec): one part per pack, the first part by id, chosen by a fixed rule before the stream starts.

  python -I teams/01-data-a/pipeline/verify_sample.py plan --queue <queue.jsonl> --out <RUN>/verify_sample.json
  python -I teams/01-data-a/pipeline/verify_sample.py check --sample <file> --queue <queue.jsonl>   (start_workers.sh, before any worker)
  python -I teams/01-data-a/pipeline/verify_sample.py keep --sample <RUN>/verify_sample.json --part {part} \
      --shards {in} --final <the folder the shards stage read> --out {out}     (the last stage of each part)

plan     reads the queue and writes the sample: for every pack, the first of its part ids in sorted order. The pack of a
         part id is the text before its first "--" (make-queue --source-list names parts <pack>--<file>); a part id
         without "--" is refused. The file records the rule, the queue's sha256 and {pack: part id}. Run it once, after
         the queue is made and before the stream starts; the stages and finish_data_a.py both read it.
keep     the last stage of every part: passes the shards stage's output on unchanged (hard links where the file system
         allows them, else copies), and, only when the part is in the sample, copies the Parquet files the shards
         stage read (--final: the clean job's output, or F2's when the stages run F2;
         <final>/<split>/<pack>/<file>.parquet, train/ and heldout/, not the signature files or the reports) to
         <out>/final_sample/, keeping their paths: what verify_shards.py --final reads. Those files are uploaded with the part (the stages file's upload
         list holds *.parquet), so the store holds final_sample/ in the committed upload folder of the sampled parts only
         (out/<part id>/<attempt>/ since #1604; store_layout.upload_dir finds it from the done marker). Every other part's
         cleaned output is deleted with the worker's folders, as before.

check    the sample is the one plan makes from this queue: its queue_sha256 is the queue file's, and its {pack: part} is
         the rule's choice for the queue (every pack covered, the first part id of each, nothing else). start_workers.sh
         runs it before it starts a worker, so a stale or wrong sample stops the start, not the final check.
         keep also refuses a shards output that holds a Parquet file other than <shard>.docs.parquet: with the keep stage
         last, the only *.parquet a part uploads are the shards' docs tables and final_sample/'s files.

finish_data_a.py step 6 runs verify_shards.py --out <upload> --final <upload>/final_sample on the sampled parts, <upload>
being store_layout.upload_dir(store, part): the folder the done marker commits to, never a stale attempt's.
EXIT 0, or a message and 1 (plan: a bad queue; keep: a missing input, an existing output, a sample of another kind).
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse, hashlib, json, os, shutil  # noqa: E402,E401
from pathlib import Path  # noqa: E402

RULE = "first part id of each pack, in sorted order; the pack is the part id before its first '--'"
FORMAT = "verify_sample/1"
SAMPLE_DIR = "final_sample"
SPLITS = ("train", "heldout")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pack_of(part):
    if "--" not in part or not part.split("--", 1)[0]:
        raise ValueError(f"part id {part!r} has no pack: expected <pack>--<file>")
    return part.split("--", 1)[0]


def queue_parts(queue):
    parts = []
    for n, line in enumerate(Path(queue).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                parts.append(json.loads(line)["part"])
            except (ValueError, KeyError, TypeError):
                raise ValueError(f"{queue}: line {n} is not a queue entry")
    if not parts or len(parts) != len(set(parts)):
        raise ValueError(f"{queue}: no parts, or a part listed twice")
    return parts


def choose(parts):
    """{pack: the first of its part ids in sorted order}, packs sorted."""
    first = {}
    for p in sorted(parts):
        first.setdefault(pack_of(p), p)
    return dict(sorted(first.items()))


def plan(queue):
    return {"format": FORMAT, "rule": RULE, "queue_sha256": sha256(queue), "parts": choose(queue_parts(queue))}


def read_sample(path):
    s = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(s, dict) or s.get("format") != FORMAT or s.get("rule") != RULE or not isinstance(s.get("parts"), dict):
        raise ValueError(f"{path} is not a {FORMAT} sample made with this rule")
    return s


def check(sample, queue):
    """[] when the sample is the one plan makes from this queue, else the problems (stale queue, wrong or missing packs)."""
    s, problems = read_sample(sample), []
    if s.get("queue_sha256") != sha256(queue):
        problems.append(f"the sample was made from another queue (queue_sha256 {str(s.get('queue_sha256'))[:12]}..., "
                        f"this queue {sha256(queue)[:12]}...): make it again with plan")
    want = choose(queue_parts(queue))
    for pack in sorted(set(want) | set(s["parts"])):
        if want.get(pack) != s["parts"].get(pack):
            problems.append(f"pack {pack}: the sample has {s['parts'].get(pack)!r}, the rule chooses {want.get(pack)!r}")
    return problems


def link_or_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


SAMPLE_PLACEHOLDER = "<VERIFY_SAMPLE>"   # start_workers.sh fills it from VERIFY_SAMPLE (the file plan wrote)
UPLOAD = ("*.parquet", "*.dump.md")      # final_sample/'s Parquet, and the shard dump verify_shards.py requires


def keep_sample_stage(stages, sample=SAMPLE_PLACEHOLDER):
    """The keep stage that follows `stages`, whose last stage must be the shards stage: its --final is the folder the
    shards stage read (stream_v1.py names a part's stage folders NN-<stage name>), so the kept Parquet is exactly the
    shards stage's input, whichever stages come before it (part and clean; clean and F2; ...)."""
    names = [s["name"] for s in stages]
    if not names or names[-1] != "shards" or len(names) < 2:
        raise ValueError(f"the keep stage follows the shards stage, after at least one stage that feeds it: stages {names}")
    k = len(names) - 2   # the stage whose output the shards stage reads
    return {"name": "keep_sample", "cmd": ["{python}", "-I", "teams/01-data-a/pipeline/verify_sample.py", "keep", "--sample", sample,
                                           "--part", "{part}", "--shards", "{in}", "--final", f"{{in}}/../{k:02d}-{names[k]}",
                                           "--out", "{out}"]}


def with_keep_sample(spec, sample=SAMPLE_PLACEHOLDER):
    """A copy of a stages file with the keep stage last (made again if present) and, when the file has upload and skip
    lists, UPLOAD in upload and not in skip. Applying it twice gives the same file."""
    spec = json.loads(json.dumps(spec))
    stages = [s for s in spec["stages"] if s["name"] != "keep_sample"]
    spec["stages"] = stages + [keep_sample_stage(stages, sample)]
    if "upload" in spec:
        spec["upload"] = spec["upload"] + [p for p in UPLOAD if p not in spec["upload"]]
    if "skip" in spec:
        spec["skip"] = [p for p in spec["skip"] if p not in UPLOAD]
    return spec


def keep(sample, part, shards, final, out):
    """Pass the shards output on; for a sampled part, copy the Parquet the shards stage read to <out>/final_sample/.
    The files kept."""
    s = read_sample(sample)
    shards, final, out = Path(shards), Path(final), Path(out)
    if not shards.is_dir():
        raise ValueError(f"{shards}: no shards output")
    if (out / SAMPLE_DIR).exists():
        raise ValueError(f"{out / SAMPLE_DIR} exists")
    stray = sorted(f.relative_to(shards).as_posix() for f in shards.rglob("*.parquet") if not f.name.endswith(".docs.parquet"))
    if stray:   # the upload list takes *.parquet for final_sample/: no other Parquet may reach it
        raise ValueError(f"{shards} holds Parquet files other than the shards' docs tables: {stray[:5]}")
    for f in sorted(shards.rglob("*")):
        if f.is_file():
            link_or_copy(f, out / f.relative_to(shards))
    if s["parts"].get(pack_of(part)) != part:
        return []
    kept = [f for split in SPLITS if (final / split).is_dir() for f in sorted((final / split).rglob("*.parquet"))]
    if not kept:
        raise ValueError(f"{part} is in the sample but {final} holds no part under {' or '.join(SPLITS)}/")
    for f in kept:
        dst = out / SAMPLE_DIR / f.relative_to(final)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
    return [(out / SAMPLE_DIR / f.relative_to(final)).relative_to(out).as_posix() for f in kept]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--queue", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("check")
    c.add_argument("--sample", type=Path, required=True)
    c.add_argument("--queue", type=Path, required=True)
    k = sub.add_parser("keep")
    for name in ("--sample", "--part", "--shards", "--final", "--out"):
        k.add_argument(name, required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "check":
            problems = check(a.sample, a.queue)
            for x in problems:
                print(f"verify_sample: {x}", file=sys.stderr)
            if problems:
                return 1
            print(f"verify_sample: {a.sample} is this queue's sample ({len(read_sample(a.sample)['parts'])} packs)")
            return 0
        if a.cmd == "plan":
            s = plan(a.queue)
            if a.out.exists():
                raise ValueError(f"{a.out} exists")
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(s, indent=1) + "\n", encoding="utf-8", newline="\n")
            print(f"verify_sample: {len(s['parts'])} packs, one part each -> {a.out}")
        else:
            kept = keep(a.sample, a.part, a.shards, a.final, a.out)
            print(f"verify_sample: {a.part}: " + (f"in the sample, kept {kept}" if kept else "not in the sample"))
    except (ValueError, OSError) as e:
        print(f"verify_sample: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
