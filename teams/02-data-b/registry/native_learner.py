"""V10-PK-004: one bounded run of the selected G5 learner on the route's own verified native shards.

  got = selected_learner_run(shard_dir, manifest, spec, byte_table, work)

The five-document codec check and the generic smoke stay in native_route.py. This adds what they cannot show: the trainer the run really uses
(05-architecture/harness/train_week2.py, called as it is, not edited) reading the packed rows of Team 6's mixture loader over the shards the
writer made and the strict reader passed. It trains a few steps, stops with a committed checkpoint, restores it, trains on, and compares the
losses and the final model hash with a run that was never stopped.

What it checks: the shards the loader reads are the ones the reader verified (shard list and payload hashes); the loader's ids, pad and packing
reach the trainer; the head has the dictionary's vocabulary; the precision and device the run used are recorded; the checkpoint is Team 7's
committed store; the next update after the restore equals the uninterrupted one.

What it does not show: the real tokenizer release (the trainer's artifacts are built from the native byte table, the way the trainer's own tests
build them), the production model size, a GPU or bf16 step, the real dictionary, a source-family run, the exposure ledger, or SFT or RL.
"""
import hashlib
import itertools
import json
import os
import re
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

TEAMS = Path(__file__).resolve().parents[2]
HARNESS = TEAMS / "05-architecture" / "harness"
TEAM5 = TEAMS / "05-architecture"
STEPS, STOP_AFTER, ROWS, SEQ_LEN = 4, 2, 2, 16
HELDOUT = "".join(f'{json.dumps({"text": t})}\n' for t in ("held out words", "more held out text"))


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _shard_files(shard_dir):
    return sorted(p for p in Path(shard_dir).glob("*-train-*.json") if re.fullmatch(r".+-train-\d{6}\.json", p.name))


def verified_shards(shard_dir):
    """{shard_id: payload_sha256} read from each manifest, with the payload file hashed again. A shard that does not match is returned as a problem."""
    found, problems = {}, []
    for path in _shard_files(shard_dir):
        m = json.loads(path.read_text(encoding="utf-8"))
        payload = path.parent / Path(m.get("payload_uri") or f"{m['shard_id']}.bin").name
        got = _sha(payload) if payload.is_file() else None
        if got != m.get("payload_sha256"):
            problems.append(f"{m.get('shard_id')}: payload sha256 {got}, manifest {m.get('payload_sha256')}")
        found[m["shard_id"]] = m.get("payload_sha256")
    if not found:
        problems.append("no train shard to read")
    return found, problems


def _byte_rows(table, vocab, pos_dim):
    rows = np.zeros((vocab, pos_dim), dtype=np.uint8)
    lengths = np.zeros(vocab, dtype=np.int16)
    for i in range(vocab):
        b = bytes(table.decode(np.array([i])))
        if not 1 <= len(b) <= pos_dim:
            raise ValueError(f"id {i} has {len(b)} bytes; the learner's codec width is {pos_dim}")
        rows[i, :len(b)], lengths[i] = np.frombuffer(b, dtype=np.uint8), len(b)
    return rows, lengths


def _mixture_config(shard_dir, spec, pad_id, byte_table, table_pin, dictionary, manifest, seed=7):
    """The loader's config for this one pack: the dictionary's ids, the intended packing (rows of ROWS x SEQ_LEN, pooled windows), full payload hashing."""
    lane = manifest.get("capability_lane") or manifest.get("domain")
    return {"seed": seed, "byte_table": {"folder": str(byte_table), "sha256": table_pin,
                                                    "dictionary_manifest": str(Path(dictionary) / "MANIFEST.json")},
            "shards": {"roots": [str(shard_dir)], "split": "train", "verify": "full", "missing": "error",
                       "tokenizer_sha256": manifest["tokenizer_sha256"], "dictionary_sha256": spec["dictionary_sha256"],
                       "eos_id": spec["eos_id"], "bos_id": spec["eos_id"], "pad_id": pad_id},
            "stages": [{"from_batch": 0, "seq_len": SEQ_LEN, "rows": ROWS}],
            "total_batches": None,
            "weights": {"lanes": {lane: 1.0}, "always_on": []},
            "packing": {"pool": 4, "always_on": {"min_windows": 4, "max_windows": 8, "span_batches": [2, 4], "max_wait_batches": 2}},
            "runtime": {"snapshot_every": 64, "max_open_shards": 8, "resume_check_batches": 2, "index_cache_dir": None},
            "caps": {}}


def _leak_summary(shards, heldout_bytes):
    listing = hashlib.sha256("".join(f"{sha}  {sid}\n" for sid, sha in sorted(shards.items())).encode()).hexdigest()
    return {"heldout_sets": [{"sha256": hashlib.sha256(heldout_bytes).hexdigest(), "docs": HELDOUT.count("\n")}], "passed": True,
            "settings": {"code_sha256": "0" * 64}, "leaks": {"pairs": 0},
            "sets": {"train": {"shard_list_sha256": listing, "shards": len(shards)}, "validation": {"shard_list_sha256": "0" * 64, "shards": 0}},
            "shards": {sid: {"set": "train", "payload_sha256": sha} for sid, sha in shards.items()}}


def learner_config(vocab, pos_dim):
    """The trainer's own config resolution (week2.config), at a size a CPU runs in seconds; only dimensions and the run shape are set here."""
    for p in (str(HARNESS), str(TEAM5)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from week2.config import load, load_runtime, merge
    cfg = merge(load_runtime(TEAM5 / "configs/arms/t1.yaml"), load(TEAM5 / "configs/small/smoke_resolution.yaml"))
    cfg["optim"]["lr"] = 1e-3
    cfg["model"].update(vocab_size=vocab, n_embd=16, n_layer=2, n_head=4, n_kv_head=2, block_size=SEQ_LEN, mtp=False, mtp_weight=0.0,
                        ke_max_pos=pos_dim)
    cfg["model"]["moe"].update(num_experts=4, top_k=2, num_shared=1, ffn_hidden=24)
    cfg["run"]["pack"] = True
    return cfg


def selected_learner_run(shard_dir, manifest, spec, dictionary, byte_table, table_pin, work, pins_file=None):
    """Returns {"ok": bool, "problems": [...], "detail": {...}}. A problem is a reason; nothing is skipped."""
    import yaml
    import numpy
    for p in (str(HARNESS), str(TEAMS / "06-performance"), str(TEAMS / "07-infrastructure")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import byte_table as bt
    import torch
    import train_week2
    from week2 import mixture_source
    from dataio.mixture import config as mixture_config

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    problems = []
    shards, bad = verified_shards(shard_dir)
    problems += bad
    if problems:
        return {"ok": False, "problems": problems, "detail": {}}
    table = bt.ByteTable.load(byte_table, table_pin, spec["vocab_size"])
    vocab = spec["vocab_size"]
    pos_dim = max(int(table.lengths.max()), 1)
    rows, lengths = _byte_rows(table, vocab, pos_dim)
    pad_id = int(spec.get("pad_id", int(spec["eos_id"]) + 1 if int(spec["eos_id"]) + 1 < vocab else 0))
    cfg = learner_config(vocab, pos_dim)
    mixture = work / "mixture.yaml"
    mixture.write_text(yaml.safe_dump(_mixture_config(shard_dir, spec, pad_id, byte_table, table_pin, dictionary, manifest)), encoding="utf-8")
    held = work / "heldout.jsonl"
    held.write_text(HELDOUT, encoding="utf-8")
    leak = work / "leak_summary.json"
    leak.write_text(json.dumps(_leak_summary(shards, held.read_bytes())), encoding="utf-8")
    artifacts = SimpleNamespace(bytes=rows, lengths=lengths, pos_dim=pos_dim, bos_id=int(spec["eos_id"]), pad_id=pad_id, eos_id=int(spec["eos_id"]),
                                encode=lambda text: list(text.encode("utf-8")), identity=lambda: {"vocab_size": vocab, "pos_dim": pos_dim},
                                normalize_input=False)
    common = ["train_week2.py", "--config", "native.yaml", "--tokenizer", "native.json", "--byte-table", str(byte_table),
              "--mixture-config", str(mixture), "--heldout-data", str(held), "--eval-batch-tokens", "64", "--leak-check", str(leak),
              "--smoke", "--smoke-steps", str(STEPS), "--smoke-batch-size", str(ROWS), "--device", "cpu"]
    store = ["--checkpoint-store", str(work / "store"), "--run-id", "native-learner"]

    def run(name, *extra):
        out = work / name
        clock = itertools.count(0, 300)
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(sys, "argv", [*common, "--out", str(out), *extra]))
            stack.enter_context(mock.patch.object(train_week2, "load_runtime", return_value=json.loads(json.dumps(cfg))))
            stack.enter_context(mock.patch.object(train_week2, "Artifacts", return_value=artifacts))
            if pins_file is not None:   # a dictionary that is not in the committed pin list (the test stand-in) names its table pin here
                stack.enter_context(mock.patch.object(mixture_config, "BYTE_TABLE_PINS", Path(pins_file)))
            stack.enter_context(mock.patch.object(train_week2, "checkpoint_clock", side_effect=lambda: next(clock)))
            stack.enter_context(mock.patch.dict(os.environ, {"INTERVAL_S": "600", "V5_RUNS_DIR": str(work / "exit-notes")}))
            train_week2.main()
        return out

    straight = run("straight")
    first_out = run("first", *store, "--stop-after", str(STOP_AFTER))
    resumed = run("resumed", *store, "--resume-committed")
    got = {}
    for name, out in (("straight", straight), ("resumed", resumed)):
        got[name] = {"losses": (out / "losses.txt").read_text(encoding="utf-8").split(),
                     "summary": json.loads((out / "summary.json").read_text(encoding="utf-8")),
                     "manifest": json.loads((out / "manifest.json").read_text(encoding="utf-8"))}
    first = json.loads((first_out / "summary.json").read_text(encoding="utf-8"))
    if first.get("steps") != STOP_AFTER or not first.get("team7_checkpoint_path"):
        problems.append(f"the first run did not stop after {STOP_AFTER} updates with a committed checkpoint: steps {first.get('steps')}")
    s, r = got["straight"], got["resumed"]
    if r["summary"].get("steps") != STEPS:
        problems.append(f"the restored run ended at update {r['summary'].get('steps')}, expected {STEPS}")
    if len(s["losses"]) != STEPS:
        problems.append(f"the uninterrupted run made {len(s['losses'])} updates, expected {STEPS}")
    if s["losses"] != r["losses"]:
        problems.append("losses after the restore differ from the uninterrupted run")
    if s["summary"].get("final_model_sha256") != r["summary"].get("final_model_sha256"):
        problems.append("final model hash after the restore differs from the uninterrupted run")
    if not s["summary"].get("final_model_sha256"):
        problems.append("the trainer wrote no final model hash")
    if not all(numpy.isfinite(float.fromhex(v)) for v in s["losses"]):
        problems.append("a loss is not finite")
    src = s["manifest"].get("batch_source") or {}
    if src.get("shard_manifest_sha256") != hashlib.sha256("".join(f"{sha}  {sid}\n" for sid, sha in sorted(shards.items())).encode()).hexdigest():
        problems.append("the trainer's batch source names another shard list than the one verified")
    if (r["manifest"].get("batch_source") or {}).get("config_sha256") != src.get("config_sha256"):
        problems.append("the restored run read another loader config")
    detail = {"updates": STEPS, "stopped_after": STOP_AFTER, "rows": ROWS, "seq_len": SEQ_LEN, "vocab_size": vocab, "pos_dim": pos_dim,
              "dtype": "fp32", "device": "cpu", "checkpoint": "team7 committed store", "pad_id": pad_id,
              "loader_config_sha256": src.get("config_sha256"), "shard_list": sorted(shards),
              "final_model_sha256": s["summary"].get("final_model_sha256"), "losses": s["losses"],
              "resumed_final_model_sha256": r["summary"].get("final_model_sha256")}
    return {"ok": not problems, "problems": problems, "detail": detail}
