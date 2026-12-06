"""T07 R2: pause and resume test. Kill a training job mid-run the way a node loss does, relaunch it, and prove the
loss stays on the same curve and the data position is the same.

In simple words: we train the same small model twice on the same shards.
- baseline: one run, step 1 to N, never stopped.
- drill: the same command, killed with SIGKILL at step K (a node loss with no notice: no last save), then started
  again with the same command. The second start restores the newest committed checkpoint and trains to N.
Every step writes one JSON line: the loss (per-token mean, fp32), its exact bits, the data position and the sha256 of
the batch. PASS means every step 1..N of the drill has the same loss bits and the same batch hash as the baseline,
and the steps between the checkpoint and the kill, trained twice, gave the same bits both times.

The parts are the production ones: Team 6's mixture loader (dataio/mixture) on shard-v1 shards, Team 7's
Checkpointer (ckpt/ckpt.py: state digest, probe-loss bits, next-batch hash and frozen fingerprints checked at
restore), Muon on matrices + AdamW on 1D parameters (Team 5, through trainer/train.py's build_optim). The model is
small and takes its sizes as input (--vocab, --dim, --seq-len, --rows), so the same test runs at the production
config once it is set.

    # 1. a mixture config for the shards (Team 6's CLI; once per shard folder and shape)
    cd teams/06-performance && PYTHONPATH=$PWD python -m dataio.mixture --data $SHARDS --weights equal \\
        --allow-missing --seq-len 128 --rows 4 --work $WORK/mix
    # 2. the drill
    python teams/07-infrastructure/pause_resume/pause_resume.py drill --mixture-config $WORK/mix/config.yaml \\
        --work $WORK/drill --steps 40 --save-every 10 --kill-at 27 --signal KILL

`train` is one attempt (what the relaunch runs); `drill` runs baseline + kill + relaunch and compares.
Exit codes: 0 PASS / done, 1 FAIL, 75 saved and stopped (SIGTERM), 78 restore refused.
"""
import argparse
import hashlib
import json
import os
import signal
import struct
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TEAM = os.path.dirname(HERE)                                     # teams/07-infrastructure
G6 = os.path.join(TEAM, "..", "06-performance")
sys.path[:0] = [TEAM, os.path.join(TEAM, "support", "simulation"), G6]

EXIT_DONE, EXIT_FAIL, EXIT_RETRY, EXIT_FATAL = 0, 1, 75, 78


def bits(x: float) -> str:
    return struct.pack(">f", x).hex()


def build_model(vocab: int, dim: int, seed: int):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Small(nn.Module):
        """Embedding, one pre-norm MLP block, an untied head. Sizes come from the caller."""

        def __init__(self):
            super().__init__()
            torch.manual_seed(seed)
            self.embed = nn.Embedding(vocab, dim)
            self.norm = nn.LayerNorm(dim)
            self.ff1 = nn.Linear(dim, 4 * dim)
            self.ff2 = nn.Linear(4 * dim, dim)
            self.head = nn.Linear(dim, vocab, bias=False)

        def forward(self, x):
            h = self.embed(x)
            h = h + self.ff2(F.gelu(self.ff1(self.norm(h))))
            return self.head(h)

    return Small()


def token_mean_loss(model, f):
    """Cross-entropy averaged over real target tokens (padding is -100), computed in fp32."""
    import torch.nn.functional as F
    logits = model(f["input_ids"])
    return F.cross_entropy(logits.float().flatten(0, 1), f["targets"].flatten(), ignore_index=-100)


def train(a) -> int:
    stop = {"sig": None}
    signal.signal(signal.SIGTERM, lambda s, _f: stop.update(sig="SIGTERM"))   # the 2-minute notice; before imports
    import torch
    from ckpt.ckpt import Checkpointer, CheckpointError, EnvMismatchError, StrictLoadError
    from dataio.mixture import MixtureLoader, fields
    from dataio.mixture.loader import batch_sha256
    from trainer.train import build_optim

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    os.environ.setdefault("RUN_ID", a.run_id)

    loader = MixtureLoader(a.mixture_config)
    model = build_model(a.vocab, a.dim, a.seed)
    opts = build_optim(model, a.optim, a.lr, a.muon_lr)
    optim = opts[0] if len(opts) == 1 else tuple(opts)
    g = torch.Generator().manual_seed(a.seed + 999_983)
    probe_x = torch.randint(0, a.vocab, (2, 65), generator=g)       # fixed held-out batch, never trained on

    def probe(m) -> float:
        with torch.no_grad():
            return token_mean_loss(m, {"input_ids": probe_x[:, :-1], "targets": probe_x[:, 1:]}).item()

    ck = Checkpointer(a.run_id, os.path.join(a.work, "local"), os.path.join(a.work, "remote"),
                      config_path=a.mixture_config, seed=a.seed, code_paths=(os.path.abspath(__file__),))
    try:
        info = ck.restore(model, optim, loader, probe)
    except (StrictLoadError, EnvMismatchError, CheckpointError) as e:
        print(f"FATAL restore: {e}", file=sys.stderr)
        return EXIT_FATAL
    step = info["step"] if info else 0
    tokens = info["tokens"] if info else 0
    log = open(a.log, "a")

    def write(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()

    write({"event": "start", "pid": os.getpid(), "restored_step": step if info else None,
           "loader_position": loader.state_dict()["position"]})
    while step < a.steps:
        pos = loader.state_dict()["position"]
        b = loader.next()
        f = fields(b)
        if int(f["input_ids"].max()) >= a.vocab:
            raise SystemExit(f"token id {int(f['input_ids'].max())} >= --vocab {a.vocab}")
        loss = token_mean_loss(model, f)
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
        step += 1
        n_tok = int((f["targets"] != -100).sum())
        tokens += n_tok
        write({"step": step, "loss": round(loss.item(), 6), "loss_bits": bits(loss.item()), "tokens": n_tok,
               "position": pos, "batch_sha256": batch_sha256(b)[:16], "pid": os.getpid()})
        if stop["sig"]:
            ck.save(step, model, optim, loader, probe, tokens, reason="signal")
            ok = ck.wait()
            write({"event": "stopped", "signal": stop["sig"], "step": step, "committed": ok})
            if not ok:   # the relaunch will go back to the older checkpoint: say so, never silently
                print(f"NOT COMMITTED: the save at step {step} after {stop['sig']} failed; the relaunch restores an "
                      f"older checkpoint", file=sys.stderr, flush=True)
            return EXIT_RETRY
        if step % a.save_every == 0 and step < a.steps:
            ck.save(step, model, optim, loader, probe, tokens, reason="interval")
        if a.step_sleep:
            time.sleep(a.step_sleep)
    ck.save(step, model, optim, loader, probe, tokens, reason="final")
    ok = ck.wait()
    write({"event": "done", "step": step, "committed": ok})
    return EXIT_DONE if ok else EXIT_RETRY


def read_log(path):
    steps, events = {}, []
    for line in open(path):
        r = json.loads(line)
        if "event" in r:
            events.append(r)
        else:
            steps.setdefault(r["step"], []).append(r)
    return steps, events


def compare(base_log, drill_log, steps) -> dict:
    """PASS: every step 1..steps has the baseline's loss bits and batch hash (newest attempt counts), and each
    step trained twice (between the restored checkpoint and the kill) gave the same bits both times."""
    base, _ = read_log(base_log)
    drill, events = read_log(drill_log)
    problems = []
    for s in range(1, steps + 1):
        if s not in base or s not in drill:
            problems.append(f"step {s}: missing (baseline {s in base}, drill {s in drill})")
            continue
        b = base[s][-1]
        for r in drill[s]:
            for k in ("loss_bits", "batch_sha256", "position", "tokens"):
                if r[k] != b[k]:
                    problems.append(f"step {s} pid {r['pid']}: {k} {r[k]} != baseline {b[k]}")
    starts = [e for e in events if e["event"] == "start"]
    problems += [f"step {e['step']}: save after {e['signal']} not committed" for e in events
                 if e["event"] == "stopped" and not e["committed"]]
    replayed = sorted(s for s, rs in drill.items() if len(rs) > 1)
    return {"pass": not problems and len(starts) == 2, "problems": problems[:20], "attempts": len(starts),
            "restored_step": starts[-1]["restored_step"] if len(starts) > 1 else None,
            "loader_position_after_restore": starts[-1]["loader_position"] if len(starts) > 1 else None,
            "steps_trained_twice": replayed, "steps_compared": steps,
            "first_loss": base[1][-1]["loss"] if 1 in base else None,
            "last_loss": base[steps][-1]["loss"] if steps in base else None}


def drill(a) -> int:
    os.makedirs(a.work, exist_ok=True)
    me = [sys.executable, os.path.abspath(__file__), "train", "--mixture-config", a.mixture_config,
          "--steps", str(a.steps), "--save-every", str(a.save_every), "--vocab", str(a.vocab), "--dim", str(a.dim),
          "--optim", a.optim, "--seed", str(a.seed), "--step-sleep", str(a.step_sleep)]

    def run(name):
        d = os.path.join(a.work, name)
        if os.path.exists(d):
            raise SystemExit(f"{d} exists: use a new --work folder (a leftover checkpoint would be restored)")
        os.makedirs(d)
        cmd = me + ["--work", d, "--log", os.path.join(d, "steps.jsonl"), "--run-id", f"r2-{name}"]
        return d, cmd

    bdir, bcmd = run("baseline")
    print("$", " ".join(bcmd), flush=True)
    rc = subprocess.call(bcmd, stdout=open(os.path.join(bdir, "stdout.log"), "w"), stderr=subprocess.STDOUT)
    print(f"baseline exit {rc}", flush=True)
    if rc != EXIT_DONE:
        return EXIT_FAIL

    ddir, dcmd = run("drill")
    dlog = os.path.join(ddir, "steps.jsonl")
    out = open(os.path.join(ddir, "stdout.log"), "w")
    print("$", " ".join(dcmd), flush=True)
    p = subprocess.Popen(dcmd, stdout=out, stderr=subprocess.STDOUT)
    sig = getattr(signal, f"SIG{a.signal}")
    killed_at = None
    while p.poll() is None:
        if os.path.exists(dlog):
            done = [json.loads(x) for x in open(dlog) if '"step"' in x and '"event"' not in x]
            if done and done[-1]["step"] >= a.kill_at:
                killed_at = done[-1]["step"]
                os.kill(p.pid, sig)
                break
        time.sleep(0.02)
    rc1 = p.wait()
    print(f"attempt 1: sent SIG{a.signal} after step {killed_at}, exit {rc1}", flush=True)
    if killed_at is None:
        print("FAIL: the run finished before --kill-at; lower it or raise --step-sleep")
        return EXIT_FAIL
    print("$", " ".join(dcmd), "   # relaunch, same command", flush=True)
    rc2 = subprocess.call(dcmd, stdout=out, stderr=subprocess.STDOUT)
    print(f"attempt 2: exit {rc2}", flush=True)

    res = compare(os.path.join(bdir, "steps.jsonl"), dlog, a.steps)
    res.update(signal=f"SIG{a.signal}", killed_after_step=killed_at, attempt1_exit=rc1, attempt2_exit=rc2)
    res["pass"] = res["pass"] and rc2 == EXIT_DONE
    json.dump(res, open(os.path.join(a.work, "result.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
    print("PASS" if res["pass"] else "FAIL")
    return EXIT_DONE if res["pass"] else EXIT_FAIL


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "drill"):
        s = sub.add_parser(name)
        s.add_argument("--mixture-config", required=True, help="Team 6 mixture config (sets shards, seq_len, rows)")
        s.add_argument("--work", required=True)
        s.add_argument("--steps", type=int, default=40)
        s.add_argument("--save-every", type=int, default=10)
        s.add_argument("--vocab", type=int, default=131072, help="model vocabulary; must exceed every token id")
        s.add_argument("--dim", type=int, default=64)
        s.add_argument("--optim", default="muon", choices=["muon", "adamw"])
        s.add_argument("--seed", type=int, default=1234)
        s.add_argument("--step-sleep", type=float, default=0.0, help="test only: slow each step")
    t = sub.choices["train"]
    t.add_argument("--log", required=True)
    t.add_argument("--run-id", default="r2")
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--muon-lr", type=float, default=0.006)
    d = sub.choices["drill"]
    d.add_argument("--kill-at", type=int, default=27, help="send the signal once this step is logged")
    d.add_argument("--signal", default="KILL", choices=["KILL", "TERM"],
                   help="KILL: node loss with no notice (no last save). TERM: the 2-minute notice (save, exit 75)")
    a = ap.parse_args(argv)
    return train(a) if a.cmd == "train" else drill(a)


if __name__ == "__main__":
    sys.exit(main())
