"""V9-PK-003: the tiny selected route, run for real in the deployed image.

  report = run_route(dictionary, encoder, byte_table, spec, work)

A few made-up documents go through the same steps the selected route takes: the cleaned part in the streamed layout (the converter's output),
the native encoder through the shard writer (dictionary mode, round-trip check on), the strict reader, the byte-table decode of what was read,
a learner step with a checkpoint written, restored and continued, and the selected packed learner (native_learner.py) on the verified shards. Each step returns (name, ok, detail); the report also carries the
identities the outcome is bound to (interpreter, torch, platform, the sha256 of the code that ran, of the dictionary manifest, the encoder and
the byte table listing) and the final outcome, and a digest over all of it. Nothing here passes when an asset is missing: a missing or changed
asset is a failed step with the reason, never a skipped one.

spec is the selected route's values (vocab size, EOS id, special range, forced rows, dictionary sha256, byte table pin): they are the caller's,
for the dictionary the run was given.
"""
import hashlib
import json
import platform
import sys
import tempfile
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAMS = HERE.parents[1]
SHARDS = TEAMS / "01-data-a" / "shards"
PIPELINE = TEAMS / "01-data-a" / "pipeline"
DATAIO = TEAMS / "06-performance"
CODE = ("02-data-b/registry/native_route.py", "01-data-a/shards/shard_writer.py", "01-data-a/shards/read_shards_strict.py",
        "01-data-a/pipeline/supertok_serve.py", "01-data-a/pipeline/byte_table.py", "06-performance/dataio/loader.py",
        "02-data-b/registry/native_learner.py", "05-architecture/harness/train_week2.py", "05-architecture/harness/week2/mixture_source.py",
        "06-performance/dataio/mixture/loader.py", "06-performance/dataio/mixture/shards.py", "06-performance/dataio/mixture/config.py")

DOCS = [
    "The tide rises twice a day on most coasts of the world.\nA second line, with café.\n",
    "Write to <EMAIL> or call <PHONE> today.",
    "café and naïve text in NFD form, then more words after it.",
    "हिन्दी भाषा में एक छोटा वाक्य।",
    "package main\n\nfunc area(r float64) float64 {\n\treturn 3.14159 * r * r\n}\n",
]
CLEAN_SHA = "c" * 64
PACK = "pk-route"
SPLIT, PART = "train", f"{PACK}/part-00000.parquet"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _paths():
    for p in (SHARDS, PIPELINE, DATAIO, TEAMS / "07-infrastructure" / "ckpt"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def identities(dictionary, encoder, byte_table):
    """What this outcome is bound to. A value that cannot be read is recorded as None, and the route then fails its first step."""
    def maybe(path):
        try:
            return sha256_file(path)
        except OSError:
            return None
    try:
        import torch
        torch_version = torch.__version__
    except Exception:   # a missing torch is a failed learner step, not a crash here
        torch_version = None
    return {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(), "torch": torch_version,
            "code_sha256": {rel: maybe(TEAMS / rel) for rel in CODE},
            "dictionary_manifest_sha256": maybe(Path(dictionary) / "MANIFEST.json"), "encoder_sha256": maybe(encoder),
            "byte_table_listing_sha256": maybe(Path(byte_table) / "byte_table.sha256")}


def streamed_part(work, texts):
    """The converter's output in the layout a stream worker leaves: <work>/00-clean (the cleaned part and its job summary; the selected route shards it with --no-f2).
    Returns (cleaned part, pipeline manifest path)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import provenance
    work = Path(work)
    run = work / "run"
    (run / "cfg").mkdir(parents=True)
    cfg = run / "cfg" / "clean.json"
    cfg.write_text(json.dumps({"clean": "teams/01-data-a/spec_v1_5/clean.py", "clean_sha256": CLEAN_SHA, "minhash": False}), encoding="utf-8")
    (run / "pipeline_manifest.json").write_text(json.dumps({"tool": "run_pipeline.py", "run_id": "route-check", "git_commit": None,
                                                            "stages": [{"stage": "clean"}], "checks": []}), encoding="utf-8")
    docs = [{"doc_id": f"r{k}", "text": t, "url": "", "lang_label": "en", "pack_id": PACK} for k, t in enumerate(texts)]
    clean = work / "part" / "00-clean"
    cleaned = clean / SPLIT / PART
    cleaned.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(docs), cleaned)
    name = f"{SPLIT}/{PART}"
    raw = hashlib.sha256(f"raw {name}".encode()).hexdigest()
    (clean / "job_summary.json").write_text(json.dumps({
        "clean_sha256": CLEAN_SHA, "config_sha256": sha256_file(cfg), "errors": 0, "expected_parts": 1, "completed_parts": 1,
        "parts": [{"part": name, "split": SPLIT, "pack_id": PACK, "status": "cleaned", "input_sha256": raw, "output_sha256": sha256_file(cleaned),
                   "input_rows": len(docs), "output_rows": len(docs), "actions": {"keep": len(docs), "fix": 0, "drop": 0}}]}), encoding="utf-8")
    return cleaned, run / "pipeline_manifest.json"


def _writer_argv(final, manifest, dictionary, encoder, byte_table, spec, out):
    pack_table = Path(out).parent / "pack_table.json"
    pack_table.write_text(json.dumps({"packs": {PACK: {"language": "en", "script": "Latn", "domain": "english", "lane": "english"}}}), encoding="utf-8")
    return ["--input", str(final), "--manifest", str(manifest), "--dictionary", str(dictionary), "--encoder", str(encoder), "--threads", "1",
            "--byte-table", str(byte_table), "--byte-table-sha256", spec["byte_table_sha256"], "--vocab-size", str(spec["vocab_size"]),
            "--eos-id", str(spec["eos_id"]), "--tokenizer-sha256", spec["dictionary_sha256"], "--special-start", str(spec["special_start"]),
            "--special-end", str(spec["special_end"]), "--forced-rows", str(spec["forced_rows"]), "--forced-start", str(spec["forced_start"]),
            "--forced-placeholders", str(Path(dictionary) / "MANIFEST.json"), "--no-f2", "--rt-check", "--language", "en", "--script", "Latn",
            "--lane", "english", "--domain", "english", "--dataset-version", "corpus-v1", "--out", str(out)]


def learner_step(tokens, resume_dir, vocab_width=64):
    """One optimizer step on the tokens read from the shard, a checkpoint saved, restored into a fresh model and optimizer, and one more step that
    must equal the step the original takes (same loss, same weights). The model is a tiny embedding and linear head over ids folded to a small width,
    so the step runs on a CPU; the data and the checkpoint round trip are the route's."""
    import numpy as np
    import torch
    torch.manual_seed(0)

    def build():
        m = torch.nn.Sequential(torch.nn.Embedding(vocab_width, 8), torch.nn.Linear(8, vocab_width))
        return m, torch.optim.AdamW(m.parameters(), lr=1e-2)

    ids = torch.from_numpy(np.asarray(tokens, dtype=np.int64) % vocab_width)
    x, y = ids[:-1], ids[1:]

    def step(m, o):
        o.zero_grad()
        loss = torch.nn.functional.cross_entropy(m(x), y)
        loss.backward()
        o.step()
        return float(loss.detach())

    m, o = build()
    first = step(m, o)
    path = Path(resume_dir) / "learner.pt"
    torch.save({"model": m.state_dict(), "optim": o.state_dict()}, path)
    ahead = step(m, o)
    m2, o2 = build()
    blob = torch.load(path, map_location="cpu", weights_only=True)
    m2.load_state_dict(blob["model"], strict=True)
    o2.load_state_dict(blob["optim"])
    again = step(m2, o2)
    same = all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), m2.state_dict().values()))
    finite = all(torch.isfinite(torch.tensor(v)) for v in (first, ahead, again))
    return {"first_loss": first, "resumed_loss": again, "continued_loss": ahead, "resume_equal": bool(same and again == ahead), "finite": bool(finite)}


def run_route(dictionary, encoder, byte_table, spec, work=None, texts=None, pins_file=None):
    """Run the tiny route. Returns {"steps": [(name, ok, detail)], "identities": {...}, "ok": bool, "route_sha256": hex}."""
    texts = list(texts or DOCS)
    ident = identities(dictionary, encoder, byte_table)
    steps = []

    def add(name, ok, detail=""):
        steps.append((name, bool(ok), str(detail)))
        return bool(ok)

    try:
        missing = [k for k, v in (("dictionary manifest", ident["dictionary_manifest_sha256"]), ("encoder", ident["encoder_sha256"]),
                                  ("byte table listing", ident["byte_table_listing_sha256"])) if v is None]
        if not add("native assets present", not missing, "missing: " + ", ".join(missing) if missing else "dictionary, encoder and byte table are files"):
            return _finish(steps, ident)
        _paths()
        own = work is None
        tmp = tempfile.TemporaryDirectory(prefix="native_route_") if own else None
        root = Path(tmp.name if own else work)
        try:
            return _run(root, dictionary, encoder, byte_table, spec, texts, steps, ident, add, pins_file)
        finally:
            if own:
                tmp.cleanup()
    except Exception as e:   # a step that raised is a failed step with the reason, and the report is still written
        add("route raised", False, f"{type(e).__name__}: {str(e)[:300]}")
        return _finish(steps, ident)


def _run(root, dictionary, encoder, byte_table, spec, texts, steps, ident, add, pins_file=None):
    import numpy as np
    import byte_table as bt
    import read_shards_strict as strict
    import shard_writer
    from dataio.loader import open_shard
    final, manifest = streamed_part(root / "in", texts)
    add("converter output", final.is_file(), f"{len(texts)} documents in the streamed layout")
    out = root / "out"
    try:
        manifests = shard_writer.main(_writer_argv(final, manifest, dictionary, encoder, byte_table, spec, out))
    except SystemExit as e:
        add("writer with the native encoder", False, f"the writer stopped: {str(e)[:300]}")
        return _finish(steps, ident)
    if not add("writer with the native encoder", bool(manifests), f"{len(manifests or [])} shard(s)"):
        return _finish(steps, ident)
    m = manifests[0]
    report = json.loads((out / m["quality_report_uri"]).read_text(encoding="utf-8"))
    left = [d for v in (report.get("left_out_docs") or {}).values() for d in v] if isinstance(report.get("left_out_docs"), dict) else (report.get("left_out_docs") or [])
    add("no document left out", not left, f"{len(left)} left out" if left else f"{len(texts)} written")
    binpath = out / m["payload_uri"]
    problems, _ = strict.check_shard(str(binpath), spec["dictionary_sha256"], spec["vocab_size"], spec["eos_id"])
    add("strict reader", not problems, "; ".join(problems[:3]) if problems else "header, ids, EOS, offsets and hashes hold")
    tokens, idx = open_shard(binpath), np.load(out / m["index_uri"])
    docs = [np.asarray(tokens[idx[k]:idx[k + 1]]) for k in range(len(idx) - 1)]
    table = bt.ByteTable.load(byte_table, spec["byte_table_sha256"], spec["vocab_size"])
    wrong = [k for k, d in enumerate(docs) if bytes(table.decode(d[:-1])) != unicodedata.normalize("NFC", texts[k]).encode("utf-8")]
    add("read-back decodes to the normalized text", len(docs) == len(texts) and not wrong,
        f"{len(docs)} documents read" + (f", differing: {wrong}" if wrong else ", every one equals its NFC text through the byte table"))
    try:
        got = learner_step(np.asarray(tokens), root)
    except Exception as e:
        add("learner step and resume", False, f"{type(e).__name__}: {str(e)[:300]}")
        return _finish(steps, ident)
    add("learner step and resume", got["finite"] and got["resume_equal"], json.dumps(got, sort_keys=True))
    try:
        import native_learner
        run = native_learner.selected_learner_run(out, m, spec, dictionary, byte_table, spec["byte_table_sha256"], root / "learner", pins_file=pins_file)
    except BaseException as e:   # the trainer exits through SystemExit on a refusal: that is a failed step with its reason
        add("selected packed learner", False, f"{type(e).__name__}: {str(e)[:300]}")
        return _finish(steps, ident)
    add("selected packed learner", run["ok"], json.dumps(run["detail"], sort_keys=True) if run["ok"] else "; ".join(run["problems"]))
    return _finish(steps, ident)


def _finish(steps, ident):
    ok = bool(steps) and all(s[1] for s in steps)
    body = {"schema": "native-route/1", "ok": ok, "steps": [list(s) for s in steps], "identities": ident}
    body["route_sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body
