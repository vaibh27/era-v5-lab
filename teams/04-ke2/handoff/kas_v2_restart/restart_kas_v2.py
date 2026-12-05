"""SIGKILL restart proof for the KAS v2 head (Lab 5, T2 of teams/04-ke2/lab5_evidence.md).

In simple words:
1. Team 7's restart test (teams/07-infrastructure/jobs/restart_test/restart_test.py) runs with
   --model-factory kas_v2_model:factory, so it trains Team 5's week-2 model with the KAS v2 head
   (configs/arms/kas_v2_smoke.yaml) instead of the week-1 tiny MoE. Run A trains straight through; run B is the same
   command under ckpt/supervisor.py, killed with SIGKILL once past --kill-at and a COMPLETE checkpoint exists, then
   restarted from that checkpoint. Team 7 compares loss_ntp bits, loss_mtp bits and the batch data ID of every step.
2. This script then loads the FINAL checkpoint of run A and of run B through Team 7's Checkpointer.restore (strict
   keys, state digest, probe loss) and compares every tensor of the two: each KAS head parameter (W_out, tok_u, tok_c
   on Muon; beta, unigram on AdamW), every optimizer state tensor (Muon buf; AdamW exp_avg, exp_avg_sq, step) and the
   rest of the model, with torch.equal and a sha256 of each tensor's bits. The optimizer scalars (learning rates,
   betas, group membership) must be equal too.
3. The report (results/restart_kas_v2_cpu_<label>.txt and .json) holds Team 7's PASS line, the per-step table around
   the kill (batch id and loss bits of both attempts), the KAS tensor table with sha256 per tensor, the MANIFEST state
   digests, and the provenance (trainer commit, config sha256, torch). With several --labels the whole proof runs once
   per label and a repeats file checks that the runs agree step by step.

    python teams/04-ke2/handoff/kas_v2_restart/restart_kas_v2.py --labels run1 run2
    KE2_KAS_RESTART_FULL=1 pytest teams/04-ke2/tests/test_kas_v2_restart.py   # the short form of the same proof

Exit 0 and PASS when every check holds, 1 otherwise. Output under --out (git-ignored) and --results.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
TEAMS = HERE.parents[2]
REPO = TEAMS.parent
TEAM7 = TEAMS / "07-infrastructure"
RESTART_TEST = TEAM7 / "jobs" / "restart_test" / "restart_test.py"
FACTORY = "kas_v2_model:factory"
KAS_PREFIXES = ("model.head.", "optim.state.head.")
FIELDS = ("loss_ntp_bits", "loss_mtp_bits", "batch_id")


# ------------------------------------------------------------------ compare
def tensor_sha256(t: torch.Tensor) -> str:
    """sha256 over the dtype, the shape and the raw bits of a tensor."""
    t = t.detach().contiguous().cpu()
    h = hashlib.sha256(f"{t.dtype}|{tuple(t.shape)}|".encode())
    h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def state_rows(flat_a: dict, flat_b: dict) -> list:
    """One row per tensor name of either state: dtype, shape, sha256 of each side, and whether they are bit-equal."""
    rows = []
    for key in sorted(set(flat_a) | set(flat_b)):
        ta, tb = flat_a.get(key), flat_b.get(key)
        both = ta is not None and tb is not None
        equal = bool(both and ta.dtype == tb.dtype and ta.shape == tb.shape and torch.equal(ta.cpu(), tb.cpu()))
        ref = ta if ta is not None else tb
        rows.append({"key": key, "dtype": str(ref.dtype).replace("torch.", ""), "shape": list(ref.shape),
                     "sha256_a": tensor_sha256(ta) if ta is not None else "missing",
                     "sha256_b": tensor_sha256(tb) if tb is not None else "missing", "equal": equal})
    return rows


def kas_rows(rows: list) -> list:
    """The KAS head's parameters and their optimizer state, in the order of state_rows."""
    return [r for r in rows if r["key"].startswith(KAS_PREFIXES)]


def verdict(rows: list) -> tuple:
    """(every tensor bit-equal, number equal, number of tensors)."""
    n_equal = sum(1 for r in rows if r["equal"])
    return n_equal == len(rows) and bool(rows), n_equal, len(rows)


def state_table(rows: list) -> str:
    width = max([len(r["key"]) for r in rows] + [6])
    out = [f"  {'tensor':<{width}}  dtype    shape             sha256 run A (first 16)  sha256 run B (first 16)  equal"]
    for r in rows:
        out.append(f"  {r['key']:<{width}}  {r['dtype']:<8} {tuple(r['shape'])!s:<17} {r['sha256_a'][:16]:<24} "
                   f"{r['sha256_b'][:16]:<24} {'yes' if r['equal'] else 'NO'}")
    return "\n".join(out)


def repeat_diff(detail_1: dict, detail_2: dict):
    """First step where run A of one proof run differs from run A of another (same machine: none expected)."""
    by_1 = {r["step"]: r for r in detail_1["run_a"]}
    by_2 = {r["step"]: r for r in detail_2["run_a"]}
    for step in range(1, max(detail_1["steps"], detail_2["steps"]) + 1):
        if step not in by_1 or step not in by_2:
            return {"step": step, "field": "missing", "run_1": step in by_1, "run_2": step in by_2}
        for k in FIELDS:
            if by_1[step][k] != by_2[step][k]:
                return {"step": step, "field": k, "run_1": by_1[step][k], "run_2": by_2[step][k]}
    return None


def scrub(text: str, roots) -> str:
    """Local paths out of the report: every root (and its realpath) becomes <local>."""
    seen = []
    for root in roots:
        for r in (str(root), os.path.realpath(str(root))):
            r = r.rstrip("/")
            if r and r not in seen:
                seen.append(r)
    for r in sorted(seen, key=len, reverse=True):
        text = text.replace(r + "/", "<local>/").replace(r, "<local>")
    return text


def check_ascii(text: str) -> str:
    if not text.isascii():
        bad = sorted({c for c in text if not c.isascii()})
        raise ValueError(f"non-ASCII characters in the report: {bad!r}")
    return text


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------ report
def render_report(label, team7_line, detail, rows, digests, restored, scalars_equal, provenance, files, command,
                  roots) -> str:
    sys.path.insert(0, str(RESTART_TEST.parent))
    import restart_test  # Team 7's proof table, so the step table reads the same as in their results

    ok_state, n_equal, n_total = verdict(rows)
    kas = kas_rows(rows)
    digests_equal = bool(digests) and len(set(digests.values())) == 1
    passed = bool(detail.get("pass")) and team7_line.startswith("PASS") and ok_state and digests_equal and scalars_equal
    other = [r for r in rows if r not in kas]
    n_other_equal = sum(1 for r in other if r["equal"])
    prov = "\n".join(f"  {k:<16} {v}" for k, v in provenance.items())
    file_lines = "\n".join(f"  {k:<48} {v}" for k, v in files.items())
    redone = (detail["killed_after_step"] - detail["restarted_from_step"]
              if detail.get("restarted_from_step") is not None else "n/a")
    text = f"""SIGKILL restart proof for the KAS v2 head (T2), CPU, run {label}
Date: {time.strftime('%d %b %Y')}

Command (from the repository root):
  {command}

What it does:
  Team 7's restart_test.py with --model-factory kas_v2_model:factory: Team 5's week-2 LanguageModel with head_mode
  kas_v2 (configs/arms/kas_v2_smoke.yaml), Muon on every 2D matrix and AdamW on the 1D rest, fp32, deterministic
  algorithms, one CPU thread, seed from Team 7's stream config. Run A trains steps 1-{detail['steps']} straight with a
  checkpoint every {detail.get('save_every', '?')} steps. Run B is the same command under ckpt/supervisor.py, killed with
  SIGKILL once past step {detail.get('kill_at', '?')} and a COMPLETE checkpoint exists, then restarted by the supervisor
  from the newest COMPLETE checkpoint. Then the final checkpoints of run A and run B are restored through Team 7's
  Checkpointer and compared tensor by tensor.

Provenance:
{prov}
{file_lines}

Result: {'PASS' if passed else 'FAIL'}

  Team 7 per-step check      {'PASS' if detail.get('pass') else 'FAIL'}: {detail.get('bit_equal_steps')} of {detail.get('compared_steps')} steps bit-equal, fields {', '.join(detail.get('fields', FIELDS))}
  killed after step          {detail.get('killed_after_step')}
  restarted from step        {detail.get('restarted_from_step')} (latest.json at the restart: {detail.get('pointer_step')})
  steps done twice           {redone}
  final checkpoint           step {restored['a']['step']} (run A {restored['a']['from_path']}, run B {restored['b']['from_path']})
  MANIFEST state_digest      run A {digests.get('a')}
                             run B {digests.get('b')}  {'equal' if digests_equal else 'DIFFERENT'}
  MANIFEST code_sha256       run A {restored['a'].get('code_sha256', 'n/a')}
                             run B {restored['b'].get('code_sha256', 'n/a')}  (inputs listed under Provenance)
  tensors bit-equal          {n_equal} of {n_total} (torch.equal on every model parameter, buffer and optimizer state tensor)
  KAS v2 head tensors        {sum(1 for r in kas if r['equal'])} of {len(kas)} bit-equal (table below)
  optimizer scalars          {'equal' if scalars_equal else 'DIFFERENT'} (lr, base_lr, betas, momentum, weight decay, group membership)
  wall time                  run A {detail.get('run_a_s')} s, run B {detail.get('run_b_s')} s

Team 7's line:
  {team7_line}

Resume proof around the kill (Team 7's rows/a.jsonl and rows/b.jsonl; every step is in detail.json):
{restart_test.proof_table(detail)}

KAS v2 head state at the final checkpoint, run A against run B (model.head.* are the parameters; optim.state.head.*
are the optimizer tensors: buf is Muon's momentum, exp_avg/exp_avg_sq/step are AdamW's):
{state_table(kas) if kas else '  (no KAS head tensors found)'}

Other tensors (embedding, blocks, norm, their optimizer state): {n_other_equal} of {len(other)} bit-equal.
"""
    if not ok_state:
        bad = [r for r in rows if not r["equal"]]
        text += "\nTensors that differ:\n" + state_table(bad) + "\n"
    return check_ascii(scrub(text, roots))


# ------------------------------------------------------------------ the proof
def run_team7(a, label: str, out: Path) -> tuple:
    """Team 7's restart test on the KAS v2 model. Returns (exit code, PASS/FAIL line, detail.json)."""
    cmd = [sys.executable, str(RESTART_TEST), "--model-factory", FACTORY, "--optim", a.optim,
           "--steps", str(a.steps), "--save-every", str(a.save_every), "--kill-at", str(a.kill_at),
           "--out", str(out), "--keep-shards"]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(HERE), os.environ.get("PYTHONPATH", "")]).rstrip(":"),
               CUDA_VISIBLE_DEVICES="")
    env.setdefault("OMP_NUM_THREADS", "1")
    print(f"[{label}] python " + " ".join(scrub(x, [REPO]) for x in cmd[1:]), flush=True)
    p = subprocess.run(cmd, cwd=str(TEAM7), env=env, capture_output=True, text=True)
    sys.stdout.write(scrub(p.stdout, [REPO, out]))
    sys.stderr.write(scrub(p.stderr[-4000:], [REPO, out]))
    lines = [x for x in p.stdout.splitlines() if x.startswith(("PASS", "FAIL", "STOPPED"))]
    line = lines[-1] if lines else f"FAIL restart_test: no result line (exit {p.returncode})"
    detail = json.loads((out / "detail.json").read_text()) if (out / "detail.json").exists() else {}
    return p.returncode, line, detail


def load_final_states(a, out: Path) -> dict:
    """Restore the final checkpoint of each arm through Team 7's Checkpointer (strict keys, digest, probe) into a
    fresh KAS v2 model and return its flattened tensors, scalars, MANIFEST digest and restore info."""
    sys.path[:0] = [str(TEAM7), str(RESTART_TEST.parent), str(HERE)]
    import kas_v2_model
    import restart_test
    from ckpt.ckpt import MANIFEST, Checkpointer, flatten, scalar_state
    from torch.distributed.checkpoint.state_dict import get_state_dict

    rt = restart_test.rt
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    os.environ.setdefault("OMP_NUM_THREADS", "1")              # part of Team 7's must-match environment
    os.environ["V5_EVENTS_DIR"] = str(out / "logs" / "state_check_events")
    tiny = (rt.CONFIGS / "small" / "tiny_moe.yaml").resolve()
    cfg = rt.load_cfg(rt.CONFIGS / "config_v0.yaml", tiny, a.steps)
    seed = int(cfg["run.seed"])
    result = {}
    for arm in ("a", "b"):
        torch.manual_seed(seed)
        spec = kas_v2_model.factory(cfg, torch.device("cpu"), a.optim, a.muon_lr)
        loader = rt.make_loader(cfg, seed, 0, 1, None)
        ck = Checkpointer(arm, str(out / "state_check_scratch"), str(out / "ckpt"), config_path=str(tiny), seed=seed,
                          code_paths=(*rt.CODE_PATHS, str(RESTART_TEST), *spec.code_paths),
                          frozen_keys=tuple(spec.frozen_keys))
        optim = spec.optims[0] if len(spec.optims) == 1 else spec.optims
        info = ck.restore(spec.model, optim, loader, spec.probe, from_step=a.steps)
        msd, osd = get_state_dict(spec.model, spec.optims)
        state = {"model": msd, "optim": osd}
        tensors = {k: v for k, v in flatten(state).items() if isinstance(v, torch.Tensor)}
        manifest = json.loads((out / "ckpt" / arm / info["from_path"] / MANIFEST).read_text())
        result[arm] = {"tensors": tensors, "scalars": scalar_state(state), "digest": manifest["state_digest"],
                       "info": {"step": info["step"], "from_path": info["from_path"],
                                "code_sha256": manifest["env"]["code_sha256"]}}
    return result


def prune_but_final(out: Path, steps: int) -> list:
    """Like Team 7's R4 prune (shard files go, the receipts stay), but for every step except the final one, which the
    state check reads (python restart_kas_v2.py --state-only redoes it). One kas_v2 smoke checkpoint is about 70 MB."""
    pruned = []
    for d in sorted(p for p in (out / "ckpt").glob("*/*/step_*") if p.is_dir()):
        if d.name.startswith(f"step_{steps:08d}-"):
            continue
        for f in d.rglob("*"):
            if f.is_file() and f.name not in ("latest.json", "commits.jsonl", "MANIFEST.json") \
                    and not f.name.startswith("sums_rank"):
                f.unlink()
        pruned.append(str(d.relative_to(out)))
    return pruned


def provenance(a) -> tuple:
    def git(*args):
        try:
            r = subprocess.run(["git", "-C", str(HERE), *args], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout.strip() if r.returncode == 0 else None

    sys.path.insert(0, str(HERE))
    import kas_v2_model
    import numpy

    head = git("rev-parse", "HEAD") or "unknown"
    dirty = git("status", "--porcelain", "--untracked-files=no")
    prov = {"trainer commit": head + (" (uncommitted changes present)" if dirty else ""),
            "python": platform.python_version(), "torch": torch.__version__ + " (CPU only)",
            "numpy": numpy.__version__, "OS": platform.platform(),
            "optimizer": f"{a.optim} (Muon on 2D, AdamW on 1D, by shape)" if a.optim == "muon" else a.optim,
            "steps": f"{a.steps}, checkpoint every {a.save_every}, SIGKILL once past step {a.kill_at}"}
    # the files whose content the Checkpointer's code_sha256 covers for this model (kas_v2_model.CODE_PATHS plus
    # Team 7's own), so the report shows that the KAS config and its inherit chain are in the fingerprint
    prov["code_sha256 inputs"] = ("ckpt.py, Team 7's CODE_PATHS, restart_test.py and the factory's code_paths: "
                                  + ", ".join(str(Path(p).relative_to(REPO)) for p in kas_v2_model.CODE_PATHS))
    files = {}
    for p in (*kas_v2_model.config_chain(), kas_v2_model.TOKENIZER, kas_v2_model.BYTE_TABLE, HERE / "kas_v2_model.py",
              HERE / "restart_kas_v2.py", RESTART_TEST, kas_v2_model.HARNESS / "train_week2.py",
              kas_v2_model.HARNESS / "week2" / "kas_v2.py", kas_v2_model.HARNESS / "week2" / "optim.py",
              TEAM7 / "ckpt" / "ckpt.py"):
        files[f"sha256 {p.relative_to(REPO)}"] = sha256_file(p)
    return prov, files


def prove(a, label: str, prov: dict, files: dict) -> dict:
    out = (a.out / label).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    a.results.mkdir(parents=True, exist_ok=True)
    command = (f"python {RESTART_TEST.relative_to(REPO)} --model-factory {FACTORY} --optim {a.optim} --steps {a.steps} "
               f"--save-every {a.save_every} --kill-at {a.kill_at} --keep-shards --out <out>/{label}  (PYTHONPATH={HERE.relative_to(REPO)}), "
               f"then the state check of this script: python {HERE.relative_to(REPO)}/restart_kas_v2.py --labels {label}")
    rc, line, detail = (0, "SKIPPED training (--state-only)", {}) if a.state_only else run_team7(a, label, out)
    if a.state_only:
        detail = json.loads((out / "detail.json").read_text())
        line = "PASS (reused detail.json)" if detail.get("pass") else "FAIL (reused detail.json)"
    summary = {"label": label, "team7": {"exit": rc, "line": scrub(line, [REPO, out]), "pass": bool(detail.get("pass")),
                                         "numbers": {k: detail.get(k) for k in (
                                             "steps", "save_every", "kill_at", "killed_after_step", "restarted_from_step",
                                             "pointer_step", "redone_steps", "bit_equal_steps", "compared_steps",
                                             "run_a_s", "run_b_s", "torch")}}}
    if not detail:
        summary["pass"] = False
        summary["error"] = "Team 7's restart test wrote no detail.json"
        return summary
    states = load_final_states(a, out)
    rows = state_rows(states["a"]["tensors"], states["b"]["tensors"])
    ok_state, n_equal, n_total = verdict(rows)
    kas = kas_rows(rows)
    digests = {arm: states[arm]["digest"] for arm in states}
    restored = {arm: states[arm]["info"] for arm in states}
    scalars_equal = states["a"]["scalars"] == states["b"]["scalars"]
    text = render_report(label, line, detail, rows, digests, restored, scalars_equal, prov, files, command,
                         [REPO, out, a.out])
    passed = bool(detail.get("pass")) and rc == 0 and ok_state and scalars_equal and len(set(digests.values())) == 1
    summary.update({
        "pass": passed,
        "state": {"pass": ok_state and scalars_equal and len(set(digests.values())) == 1, "rows_equal": n_equal,
                  "rows_total": n_total, "kas_rows": len(kas), "kas_rows_equal": sum(1 for r in kas if r["equal"]),
                  "digests": digests, "restored": restored, "scalars_equal": scalars_equal, "kas": kas,
                  "differences": [r for r in rows if not r["equal"]]},
        "provenance": prov, "files": files, "command": command,
    })
    if not a.keep_all:
        summary["state"]["pruned_step_folders"] = prune_but_final(out, a.steps)
    (a.results / f"restart_kas_v2_cpu_{label}.txt").write_text(text)
    (a.results / f"restart_kas_v2_cpu_{label}.json").write_text(
        check_ascii(scrub(json.dumps(summary, indent=1), [REPO, out, a.out])) + "\n")
    print(text, flush=True)
    return summary


def repeats_report(a, summaries: list) -> bool:
    """The runs agree with each other: run A step by step, and the final state's sha256 per tensor."""
    details = [json.loads((a.out / s["label"] / "detail.json").read_text()) for s in summaries]
    lines = [f"Repeat check, {len(summaries)} runs of the same command ({', '.join(s['label'] for s in summaries)})",
             f"Date: {time.strftime('%d %b %Y')}", ""]
    ok = all(s["pass"] for s in summaries)
    first = summaries[0]
    for s, d in zip(summaries[1:], details[1:], strict=True):
        diff = repeat_diff(details[0], d)
        same_sha = all(x["sha256_a"] == y["sha256_a"] for x, y in zip(first["state"]["kas"], s["state"]["kas"], strict=True))
        same_digest = first["state"]["digests"]["a"] == s["state"]["digests"]["a"]
        ok = ok and diff is None and same_sha and same_digest
        lines.append(f"  {first['label']} vs {s['label']}: run A loss bits and batch ids step by step: "
                     f"{'equal' if diff is None else 'DIFFERENT at ' + json.dumps(diff)}; KAS head sha256 at the final "
                     f"checkpoint: {'equal' if same_sha else 'DIFFERENT'}; state_digest: {'equal' if same_digest else 'DIFFERENT'}")
    lines.append("")
    for s in summaries:
        n = s["team7"]["numbers"]
        lines.append(f"  {s['label']}: {'PASS' if s['pass'] else 'FAIL'}; killed after step {n['killed_after_step']}, "
                     f"restarted from {n['restarted_from_step']}, {n['bit_equal_steps']} of {n['compared_steps']} steps "
                     f"bit-equal; {s['state']['rows_equal']} of {s['state']['rows_total']} tensors bit-equal")
    lines.append("")
    lines.append(f"Result: {'PASS' if ok else 'FAIL'}")
    text = check_ascii(scrub("\n".join(lines) + "\n", [REPO, a.out]))
    (a.results / "restart_kas_v2_cpu_repeats.txt").write_text(text)
    print(text, flush=True)
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--save-every", type=int, default=10, help="checkpoint every N steps (Team 7's --save-every)")
    ap.add_argument("--kill-at", type=int, default=35, help="SIGKILL run B once it is past this step")
    ap.add_argument("--optim", default="muon", choices=["adamw", "muon"], help="must match kas_v2_smoke.yaml (muon)")
    ap.add_argument("--muon-lr", type=float, default=0.006, help="must match kas_v2_smoke.yaml (0.006)")
    ap.add_argument("--out", type=Path, default=HERE / "out", help="checkpoints, rows and logs (git-ignored)")
    ap.add_argument("--results", type=Path, default=HERE / "results", help="where the reports go")
    ap.add_argument("--labels", nargs="+", default=["run1"], help="one full proof per label (e.g. run1 run2)")
    ap.add_argument("--label", dest="labels", nargs=1, help=argparse.SUPPRESS)
    ap.add_argument("--keep-all", action="store_true",
                    help="keep the shard files of every checkpoint (default: after the state check only the final "
                         "step of each arm keeps its shards, the others keep their receipts)")
    ap.add_argument("--state-only", action="store_true",
                    help="skip the training; redo the state check on an existing --out/<label>")
    a = ap.parse_args(argv)
    if not (0 < a.save_every <= a.kill_at < a.steps):
        ap.error("need 0 < --save-every <= --kill-at < --steps")
    a.out, a.results = a.out.resolve(), a.results.resolve()
    prov, files = provenance(a)      # once, before any report is written: the tree must read as committed
    summaries = [prove(a, label, prov, files) for label in a.labels]
    ok = all(s["pass"] for s in summaries)
    if len(summaries) > 1:
        ok = repeats_report(a, summaries) and ok
    print(("PASS" if ok else "FAIL") + " restart_kas_v2: " + "; ".join(
        f"{s['label']} {'pass' if s['pass'] else 'FAIL'}" for s in summaries), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
