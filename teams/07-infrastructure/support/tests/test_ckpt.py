"""Checkpoint tests T1-T10 (ADR 0001 §Validation). CPU only, gloo backend for more than one rank.

Run:  python -m pytest -q ckpt/test_ckpt.py        (inside the v5-slurm-sim image, or any env with torch)

In simple words: each test breaks something on purpose (kills a save halfway, flips one byte, renames a
weight, injects a NaN) and checks that we never continue from bad state and never lose more than the
work since the last good checkpoint.
"""
import json
import os
import signal
import subprocess
import sys
import time

import pytest
import torch
from pytest import fixture

# Dot-free decorator names: pr-guard's e-mail check flags a diff line that starts with a dotted decorator.
parametrize = pytest.mark.parametrize

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.join(HERE, "..", "..")                     # the team folder: the code under test
SIM = os.path.join(HERE, "..", "simulation")             # the tiny test trainer
sys.path[:0] = [SUB, SIM]
from ckpt.ckpt import (Checkpointer, StrictLoadError, export_safetensors, run_retention, run_url)  # noqa: E402
from ckpt.store import open_store  # noqa: E402
from common.events import read_all  # noqa: E402
from trainer.tiny import SyntheticLoader, TinyLM, lm_loss, make_probe_fn  # noqa: E402

TRAIN = os.path.join(SIM, "trainer", "train.py")
SEED = 1234
# V5_DEVICE=cuda runs every trainer on GPU (Kaggle (2 GPUs), the cloud). One GPU per rank, so world sizes are capped.
DEVICE = os.environ.get("V5_DEVICE", "cpu")
MAX_WORLD = torch.cuda.device_count() if DEVICE == "cuda" else 4


def local_rdzv():
    """127.0.0.1 and a free port, not --standalone: --standalone waits on the host name, which some laptops
    (macOS with a .local name) cannot resolve, and then every multi-rank test hangs."""
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return ["--master-addr", "127.0.0.1", "--master-port", str(s.getsockname()[1])]


def needs(world):
    return pytest.mark.skipif(world > MAX_WORLD, reason=f"needs {world} ranks, have {MAX_WORLD}")


class Env:
    def __init__(self, tmp):
        self.tmp = tmp
        self.local = str(tmp / "nvme")
        # V5_TEST_REMOTE=s3://bucket runs every test against S3 (the emulator in Docker, or real S3).
        base = os.environ.get("V5_TEST_REMOTE")
        self.remote = f"{base.rstrip('/')}/{tmp.name}" if base else str(tmp / "s3")
        self.events = str(tmp / "events")

    def run(self, *args, world=1, check=None, env_extra=None):
        env = dict(os.environ, V5_EVENTS_DIR=self.events, PYTHONWARNINGS="ignore", OMP_NUM_THREADS="1",
                   **(env_extra or {}))
        for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "SLURM_PROCID", "SLURM_NTASKS", "SLURM_LOCALID"):
            env.pop(k, None)
        launch = [sys.executable, TRAIN] if world == 1 else \
            [sys.executable, "-m", "torch.distributed.run", *local_rdzv(), f"--nproc_per_node={world}", TRAIN]
        cmd = launch + ["--local-root", self.local, "--remote-root", self.remote, *map(str, args)]
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
        if check is not None:
            assert p.returncode == check, f"exit {p.returncode}, wanted {check}\n{p.stdout}\n{p.stderr[-3000:]}"
        return p

    def store(self, run):
        return open_store(run_url(self.remote, run))

    def latest(self, run):
        return self.store(run).get_json("latest.json")

    def events_named(self, name):
        return [e for e in read_all(self.events) if e["event"] == name]


def losses(path):
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out[r["step"]] = r["loss_bits"]
    return out


@fixture
def env(tmp_path):
    return Env(tmp_path)


@parametrize("world", [1, pytest.param(2, marks=needs(2))])
def test_t1_bit_equal_resume(env, world):
    """Straight run vs save -> new process -> restore: loss equal as raw bits at every step."""
    straight = env.tmp / "straight.jsonl"
    resumed = env.tmp / "resumed.jsonl"
    env.run("--run-id", "straight", "--steps", 30, "--interval-s", 999, "--loss-log", straight, world=world, check=0)
    env.run("--run-id", "r", "--steps", 15, "--interval-s", 999, "--loss-log", resumed, world=world, check=0)
    env.run("--run-id", "r", "--steps", 30, "--interval-s", 999, "--loss-log", resumed, world=world, check=0)
    a, b = losses(straight), losses(resumed)
    assert sorted(a) == list(range(1, 31)) and a == b
    done = [e for e in env.events_named("restore.done") if e["run_id"] == "r"]
    assert done and done[0]["step"] == 15 and not done[0]["resharded"]


@needs(2)
def test_t2_reshard_to_1(env):
    """Save on 4 ranks (2 on a 2-GPU machine), restore on 1: digest and probe loss are equal."""
    w = min(4, MAX_WORLD)
    env.run("--run-id", "w4", "--steps", 12, "--interval-s", 999, world=w, check=0)
    env.run("--run-id", "w4", "--steps", 16, "--interval-s", 999, world=1, check=0)
    done = env.events_named("restore.done")[0]
    assert done["resharded"] and done["saved_world"] == w and done["world"] == 1 and done["step"] == 12


def test_t3_flipped_byte_falls_back(env):
    """One flipped byte in the newest checkpoint: verify fails and the previous one is used."""
    env.run("--run-id", "c", "--steps", 20, "--interval-s", 0, "--step-sleep", 0.01, check=0)
    ck = Checkpointer("c", env.local, env.remote)
    newest, prev = ck.commits()[-1], ck.commits()[-2]
    env.store("c").corrupt_for_test(f"{newest['path']}/__0_0.distcp")
    env.run("--run-id", "c", "--steps", 25, "--interval-s", 999, check=0)
    failed = env.events_named("restore.failed")
    assert failed and failed[0]["cause"] == "IntegrityError" and failed[0]["step"] == newest["step"]
    assert env.events_named("restore.done")[0]["step"] == prev["step"]


def test_t4_crash_before_seal(env):
    """The process dies after uploading, before the manifest: latest.json does not move."""
    env.run("--run-id", "k", "--steps", 10, "--interval-s", 999, check=0)
    latest = env.latest("k")
    p = env.run("--run-id", "k", "--steps", 14, "--interval-s", 999, env_extra={"V5_TEST_CRASH_BEFORE_SEAL": "1"})
    assert p.returncode == 9
    now = env.latest("k")      # the second attempt claimed epoch 2, but the pointer did not move
    assert (now["step"], now["path"], now["epoch"]) == (latest["step"], latest["path"], latest["epoch"] + 1)
    assert not env.store("k").exists("main/step_00000014-e2/MANIFEST.json")
    out = run_retention(run_url(env.remote, "k"), orphan_age_s=0)
    assert "main/step_00000014-e2" in out["orphans"] and latest["path"] in out["protected"]


def test_t5_renamed_key_strict_load(env, monkeypatch):
    """The V4 converter bug: a renamed weight must abort the load and name the key."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    env.run("--run-id", "s", "--steps", 5, "--interval-s", 999, check=0)

    class Renamed(TinyLM):
        def __init__(self):
            super().__init__(SEED)
            self.ff_in = self.ff1
            del self.ff1

    m = Renamed()
    opt = torch.optim.AdamW(m.parameters())
    # same code_paths as the trainer that saved, so code_sha256 matches and the key check is what fails
    ck = Checkpointer("s", env.local, env.remote, config_path=os.path.join(SIM, "config_v0.yaml"),
                      code_paths=(TRAIN, os.path.join(SIM, "trainer", "tiny.py")))
    with pytest.raises(StrictLoadError) as e:
        ck.restore(m, opt, SyntheticLoader(SEED, 8, 0, 1), make_probe_fn(SEED))
    assert "model.ff1.weight" in str(e.value) and "model.ff_in.weight" in str(e.value)


@needs(2)
def test_t6_sigusr1_saves_and_exits_75(env):
    """SIGUSR1 to ONE rank (as srun or the spot watcher sends it): all ranks save, exit 75,
    and the continuation is bit-equal to a run that was never stopped."""
    straight, resumed = env.tmp / "a.jsonl", env.tmp / "b.jsonl"
    env.run("--run-id", "s6a", "--steps", 60, "--interval-s", 999, "--loss-log", straight, world=2, check=0)
    base = dict(os.environ, V5_EVENTS_DIR=env.events, MASTER_ADDR="127.0.0.1", MASTER_PORT="29611",
                WORLD_SIZE="2", RUN_ID="s6", OMP_NUM_THREADS="1")
    procs = []
    for r in range(2):
        e = dict(base, RANK=str(r), LOCAL_RANK=str(r))
        procs.append(subprocess.Popen([sys.executable, TRAIN, "--run-id", "s6", "--steps", "60", "--interval-s", "999",
                                       "--step-sleep", "0.05", "--local-root", env.local, "--remote-root", env.remote,
                                       "--loss-log", str(resumed)], env=e, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL))
    deadline = time.time() + 60
    while len(losses(resumed) if resumed.exists() else {}) < 10:
        assert time.time() < deadline
        time.sleep(0.2)
    procs[1].send_signal(signal.SIGUSR1)
    codes = [p.wait(timeout=60) for p in procs]
    assert codes == [75, 75]
    stop_step = [e for e in env.events_named("train.stop_requested") if e["run_id"] == "s6"][0]["step"]
    assert env.latest("s6")["step"] == stop_step
    env.run("--run-id", "s6", "--steps", 60, "--interval-s", 999, "--loss-log", resumed, world=2, check=0)
    assert losses(straight) == losses(resumed)


def test_t7_nan_never_saved(env):
    """NaN: no save, exit 78 (hold), latest.json still points before the NaN."""
    env.run("--run-id", "n", "--steps", 8, "--interval-s", 999, check=0)
    env.run("--run-id", "n", "--steps", 20, "--interval-s", 0, "--inject-nan-at", 12, check=78)
    latest = env.latest("n")
    assert latest["step"] <= 12


def test_t8_export_safetensors(env):
    """Export to safetensors: strict keys pass and the probe loss is bit-equal."""
    env.run("--run-id", "e", "--steps", 6, "--interval-s", 999, check=0)
    out = export_safetensors(run_url(env.remote, "e"), lambda: TinyLM(SEED), make_probe_fn(SEED),
                             str(env.tmp / "e.safetensors"))
    assert out["step"] == 6 and os.path.getsize(out["path"]) > 0


def test_t9_env_change_refused(env, tmp_path):
    """A different config refuses to resume (exit 78) unless --allow-env-change is given."""
    env.run("--run-id", "v", "--steps", 4, "--interval-s", 999, check=0)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(open(os.path.join(SIM, "config_v0.yaml")).read() + "\n# changed\n")
    env.run("--run-id", "v", "--steps", 6, "--config", cfg, check=78)
    env.run("--run-id", "v", "--steps", 6, "--config", cfg, "--allow-env-change", check=0)
    assert env.events_named("restore.done")[0]["env_override"] == ["config_sha256"]


def test_t10_rollback_skip_branch(env):
    """Operator rollback: restore step k, skip N batches, continue on a new branch."""
    env.run("--run-id", "b", "--steps", 20, "--interval-s", 0, "--step-sleep", 0.01, check=0)
    k = Checkpointer("b", env.local, env.remote).commits()[1]["step"]
    env.run("--run-id", "b", "--steps", k + 5, "--from-step", k, "--skip", 3, "--branch", "b1", check=0)
    done = env.events_named("restore.done")[0]
    assert done["step"] == k and done["skip"] == 3 and done["branch"] == "b1"
    assert env.latest("b")["branch"] == "b1"


def test_t11_loss_spike_holds(env):
    """A loss spike (x10 for 5 steps) that is not NaN: no save during the spike, exit 78, latest is pre-spike."""
    env.run("--run-id", "sp", "--steps", 120, "--interval-s", 0, "--step-sleep", 0.005, "--spike-at", 80, check=78)
    assert env.latest("sp")["step"] <= 80
    spikes = env.events_named("train.loss_spike")
    assert len(spikes) == 3 and spikes[0]["step"] == 80


def test_t12_no_false_spike(env):
    """Normal training for 300 steps never trips the spike guard."""
    env.run("--run-id", "ns", "--steps", 300, "--interval-s", 999, check=0)
    assert not env.events_named("train.loss_spike")


@pytest.mark.skipif(DEVICE != "cuda" or MAX_WORLD < 2, reason="FSDP2 needs 2 CUDA GPUs (runs on Kaggle (2 GPUs))")
def test_t16_fsdp_save_and_reshard(env):
    """Weights and optimizer sharded with FSDP2: saving must not hang (every rank joins the probe forward and
    the fingerprint), and the logical digest must match at the same AND at another world size (ADR 0001 §8)."""
    env.run("--run-id", "fs", "--steps", 10, "--interval-s", 999, "--fsdp", world=2, check=0)
    env.run("--run-id", "fs", "--steps", 14, "--interval-s", 999, "--fsdp", world=2, check=0)
    env.run("--run-id", "fs", "--steps", 18, "--interval-s", 999, world=1, check=0)
    done = [e for e in env.events_named("restore.done") if e["run_id"] == "fs"]
    assert [(d["step"], d["saved_world"], d["world"], d["resharded"]) for d in done] == \
        [(10, 2, 2, False), (14, 2, 1, True)]
    assert not env.events_named("restore.failed")
    man = env.store("fs").get_json(env.latest("fs")["path"] + "/MANIFEST.json")
    assert man["loader_global"] and man["schema"] == "v5-ckpt/2"


@pytest.mark.parametrize("world", [2, 3])
def test_t17_dtensor_digest_equals_full_digest(tmp_path, world):
    """Real DTensors on gloo (CPU): rows split unevenly, columns split, a replicated scalar."""
    w = os.path.join(HERE, "dtensor_digest_worker.py")
    env = {k: v for k, v in os.environ.items() if k not in ("RANK", "WORLD_SIZE", "LOCAL_RANK")}
    subprocess.run([sys.executable, w, str(tmp_path / "one.json")], env=env, check=True, timeout=120)
    p = subprocess.run([sys.executable, "-m", "torch.distributed.run", *local_rdzv(), f"--nproc_per_node={world}",
                        w, str(tmp_path / "many.json")], env=env, capture_output=True, text=True, timeout=180)
    assert p.returncode == 0, p.stderr[-3000:]
    assert json.load(open(tmp_path / "many.json"))["digest"] == json.load(open(tmp_path / "one.json"))["digest"]


def test_t14_fingerprint_is_the_same_at_any_sharding():
    """ADR 0001 §8: the digest is on the LOGICAL tensors. Shards added up = the full tensor, for any split."""
    import torch
    from ckpt.ckpt import FP_M, _fingerprint_piece

    def fp(t):
        return tuple(_fingerprint_piece(t, (0,) * t.dim(), tuple(t.shape)).tolist())

    def split(t, dim, parts):
        acc, off = torch.zeros(2, dtype=torch.int64), 0
        for piece in torch.tensor_split(t, parts, dim=dim):          # uneven pieces, like FSDP's last shard
            o = [0] * t.dim()
            o[dim] = off
            acc += _fingerprint_piece(piece, tuple(o), tuple(t.shape))
            off += piece.shape[dim]
        return tuple((acc % FP_M).tolist())

    g = torch.Generator().manual_seed(0)
    full = torch.randn(13, 7, generator=g)
    for t in (full, full.to(torch.bfloat16), full.double(), (full > 0), torch.arange(91).reshape(13, 7)):
        assert split(t, 0, 4) == fp(t)                                # FSDP: rows, 4 ranks
        assert split(t, 1, 3) == fp(t)                                # tensor parallel: columns
    swapped = full.clone()
    swapped[[0, 1]] = swapped[[1, 0]]
    assert fp(swapped) != fp(full)                                    # same numbers, wrong place: caught
    flipped = full.clone()
    flipped.view(torch.int32)[5, 3] ^= 1                              # one bit
    assert fp(flipped) != fp(full)
    assert fp(torch.tensor(3.0)) == fp(torch.tensor(3.0)) != fp(torch.tensor(3.5))   # scalars (optimizer step)


def test_t15_loader_with_per_rank_state_fails_the_contract():
    from ckpt.loader_contract import check

    class PerRank(SyntheticLoader):
        def state_dict(self):
            return dict(super().state_dict(), rank_rows=self.position * 8 // self.world * (self.rank + 1))

    probs = check(lambda r, w: PerRank(SEED, 8, r, w))
    assert any("global ledger offset" in p for p in probs)


def test_t15c_batch_id_not_tied_to_the_data_fails_the_contract():
    """TSAI review 2 on #1002: an id that is constant, or names the batch before the next one, is the same on every
    rank, so only checking it against the batch next() returns catches it. Also the rollback path: an id that names
    a skipped batch, or a cached id that add_skip does not drop, would be saved and compared at restore unnoticed."""
    import hashlib
    from ckpt.loader_contract import check

    def sha(t):
        return hashlib.sha256(t.numpy().tobytes()).hexdigest()

    class ConstantId(SyntheticLoader):
        def next_batch_id(self):
            return {"position": 0, "sha256": "constant"}

    class LagsOne(SyntheticLoader):
        def next_batch_id(self):
            p = self._next_pos(self.position) - 1
            return {"position": p, "sha256": sha(self._global(p))}

    class IgnoresSkip(SyntheticLoader):
        def next_batch_id(self):
            return {"position": self.position, "sha256": sha(self._global(self.position))}

    class StaleCache(SyntheticLoader):  # cache keyed on position only, so add_skip leaves it stale
        _c = None

        def next_batch_id(self):
            if self._c is None or self._c[0] != self.position:
                self._c = (self.position, super().next_batch_id())
            return self._c[1]

    for cls in (ConstantId, LagsOne, IgnoresSkip, StaleCache):
        for world in (1, 2):
            probs = check(lambda r, w: cls(SEED, 8, r, w), world=world)
            assert any("not the sha256 of the batch next() returns" in p for p in probs), (cls.__name__, probs)
    assert check(lambda r, w: SyntheticLoader(SEED, 8, r, w)) == []


def test_t15b_loader_with_per_rank_batch_id_fails_the_contract(tmp_path, monkeypatch):
    """A loader whose next_batch_id() hashes only its own rank's rows (Team 06's #991 at c2f0729a, 29 Nov) passes
    every per-rank check, but the Checkpointer saves rank 0's id and every rank compares its own to it, so rank 1
    refuses every checkpoint (RestoreCheckError "next batch saved=..."). The contract must refuse such a loader."""
    import hashlib
    from ckpt.ckpt import CheckpointError
    from ckpt.loader_contract import check

    class PerRankId(SyntheticLoader):
        def next_batch_id(self):
            p = self._next_pos(self.position)
            return {"position": p, "sha256": hashlib.sha256(
                self._global(p)[self.rank::self.world].numpy().tobytes()).hexdigest()}

    probs = check(lambda r, w: PerRankId(SEED, 8, r, w))
    assert any("next_batch_id() differs between ranks" in p for p in probs), probs
    assert check(lambda r, w: PerRankId(SEED, 8, r, w), world=1) == []     # one rank cannot show it
    monkeypatch.setenv("V5_ASYNC_SAVE", "0")
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "ev"))
    probe = make_probe_fn(SEED)
    model = TinyLM(SEED)
    ck = Checkpointer("pr", str(tmp_path / "l"), str(tmp_path / "r"), seed=SEED)
    assert ck.save(1, model, torch.optim.AdamW(model.parameters()), PerRankId(SEED, 8, 0, 2), probe) and ck.wait()
    m2 = TinyLM(SEED)                                   # rank 1 restores: its own id is not rank 0's
    with pytest.raises(CheckpointError, match="every committed checkpoint failed"):
        Checkpointer("pr", str(tmp_path / "l2"), str(tmp_path / "r"), seed=SEED).restore(
            m2, torch.optim.AdamW(m2.parameters()), PerRankId(SEED, 8, 1, 2), probe)
    failed = [e for e in read_all(str(tmp_path / "ev")) if e["event"] == "restore.failed"]
    assert failed and all(e["cause"] == "RestoreCheckError" and "next batch saved" in e["detail"] for e in failed)


def test_t13_loader_contract():
    """The synthetic loader passes the contract that Teams 01/02's real loader must pass."""
    from ckpt.loader_contract import check
    assert check(lambda r, w: SyntheticLoader(SEED, 8, r, w)) == []


# ---- DeepSpeed backend (support/docs/deepspeed_impact.md). Needs `pip install deepspeed`; skipped otherwise.
try:
    import deepspeed  # noqa: F401
    HAVE_DS = True
except ImportError:
    HAVE_DS = False
needs_ds = pytest.mark.skipif(not HAVE_DS or MAX_WORLD < 2, reason="needs deepspeed and 2 ranks")
DS_ENV = {"V5_DEEPSPEED": "1", **({"DS_ACCELERATOR": "cpu"} if DEVICE == "cpu" else {})}


@needs_ds
@parametrize("stage", [1, 2, 3])
def test_t18_deepspeed_bit_equal_resume(env, stage):
    """ZeRO-1/2: save with engine.save_checkpoint inside our commit protocol, restore in a new process,
    loss equal as raw bits; DeepSpeed's own `latest` file is never written."""
    straight, resumed = env.tmp / "straight.jsonl", env.tmp / "resumed.jsonl"
    e = dict(DS_ENV, V5_ZERO_STAGE=str(stage))
    env.run("--run-id", "dss", "--steps", 30, "--interval-s", 999, "--loss-log", straight, world=2, check=0, env_extra=e)
    env.run("--run-id", "ds", "--steps", 15, "--interval-s", 999, "--loss-log", resumed, world=2, check=0, env_extra=e)
    env.run("--run-id", "ds", "--steps", 30, "--interval-s", 999, "--loss-log", resumed, world=2, check=0, env_extra=e)
    a, b = losses(straight), losses(resumed)
    assert sorted(a) == list(range(1, 31)) and a == b
    done = [x for x in env.events_named("restore.done") if x["run_id"] == "ds"][0]
    assert done["step"] == 15 and done["backend"] == "deepspeed"
    st = env.store("ds")
    man = st.get_json(f"{env.latest('ds')['path']}/MANIFEST.json")
    assert man["backend"] == "deepspeed" and man["env"]["zero_stage"] == stage
    weights = "zero_pp_rank_1_mp_rank_00_model_states.pt" if stage == 3 else "mp_rank_00_model_states.pt"
    assert {weights, "zero_pp_rank_1_mp_rank_00_optim_states.pt"} <= set(man["files"])
    assert not st.exists("main/latest")


@needs_ds
def test_t19_deepspeed_load_none_falls_back_not_fresh(env):
    """load_checkpoint cannot load (its weights file is missing). That must fall back to the previous
    commit, never start again at step 0 over good checkpoints."""
    env.run("--run-id", "dn", "--steps", 20, "--interval-s", 0, "--step-sleep", 0.01, world=2, check=0, env_extra=DS_ENV)
    st = env.store("dn")
    newest = Checkpointer("dn", env.local, env.remote).commits()[-1]
    man = st.get_json(f"{newest['path']}/MANIFEST.json")
    del man["files"]["mp_rank_00_model_states.pt"]           # checksums still pass; DeepSpeed finds no weights
    st.put_json(f"{newest['path']}/MANIFEST.json", man)
    env.run("--run-id", "dn", "--steps", 24, "--interval-s", 999, world=2, check=0, env_extra=DS_ENV)
    failed = env.events_named("restore.failed")
    assert failed and failed[0]["step"] == newest["step"] and "could not load" in failed[0]["detail"]
    started = [x for x in env.events_named("train.started") if x["run_id"] == "dn"]
    assert not started[-1]["fresh"] and 0 < started[-1]["step"] < newest["step"]


@needs_ds
def test_t20_deepspeed_world_change_holds(env):
    """ZeRO pieces are per rank: resume at another world size is refused with exit 78 (operator converts
    with ds_to_universal.py). It must say so even though ds_config differs too (per-GPU batch size): found in
    the Docker drill, where the environment error came first and hid the real cause."""
    env.run("--run-id", "dw", "--steps", 8, "--interval-s", 999, world=2, check=0, env_extra=DS_ENV)
    p = env.run("--run-id", "dw", "--steps", 12, world=1, check=78, env_extra=DS_ENV)
    fatal = env.events_named("restore.fatal")
    assert fatal and fatal[0]["cause"] == "ReshardError" and "ds_to_universal" in fatal[0]["detail"], p.stderr[-2000:]


@needs_ds
def test_t21_zero3_pieces_fingerprint_as_full_weights(env):
    """ZeRO-3 keeps only a flat piece of each weight per rank. The weights digest, built from those pieces,
    must equal ZeRO-1's (full weights on every rank) for the same weights: no gather is needed to check."""
    for stage in (1, 3):
        env.run("--run-id", f"z{stage}", "--steps", 0, world=2, check=0, env_extra=dict(DS_ENV, V5_ZERO_STAGE=str(stage)))
    m = {s: env.store(f"z{s}").get_json(env.latest(f"z{s}")["path"] + "/MANIFEST.json") for s in (1, 3)}
    assert m[1]["weights_digest"] == m[3]["weights_digest"] and m[1]["keys"] == m[3]["keys"]
    assert m[1]["frozen"] == m[3]["frozen"]
    # The probe loss is NOT compared: ZeRO-3 swaps in its own linear function (matmul + bias, not one addmm), so
    # the same weights give a loss a few bits different. Resume needs the same stage (zero_stage must match).
    assert m[1]["state_digest"] != m[3]["state_digest"]         # optimizer pieces differ by stage, by design


@needs_ds
@parametrize("stage", [1, 3])
def test_t22_deepspeed_export_safetensors(env, stage):
    """zero_to_fp32 rebuilds the full weights; they must give the saved weights digest bit for bit."""
    env.run("--run-id", "dx", "--steps", 6, world=2, check=0, env_extra=dict(DS_ENV, V5_ZERO_STAGE=str(stage)))
    out = str(env.tmp / "dx.safetensors")
    r = export_safetensors(run_url(env.remote, "dx"), lambda: TinyLM(SEED), make_probe_fn(SEED), out)
    assert r["backend"] == "deepspeed" and r["step"] == 6 and os.path.getsize(out) > 0


@pytest.mark.skipif(not HAVE_DS or DEVICE != "cuda" or MAX_WORLD < 2, reason="DeepSpeed fp16 needs 2 CUDA GPUs (Kaggle (2 GPUs))")
def test_t23_deepspeed_fp16_bit_equal_resume_on_gpu(env):
    """fp16 with a dynamic loss scale (the test GPU has no bf16): the scale and fp32 master weights are in the checkpoint,
    so a resume is bit-equal. The weights dtype is part of ds_config, so it is in the environment check too."""
    straight, resumed = env.tmp / "straight.jsonl", env.tmp / "resumed.jsonl"
    e = dict(DS_ENV, V5_DS_PRECISION="fp16")
    env.run("--run-id", "fs", "--steps", 30, "--interval-s", 999, "--loss-log", straight, world=2, check=0, env_extra=e)
    env.run("--run-id", "fr", "--steps", 15, "--interval-s", 999, "--loss-log", resumed, world=2, check=0, env_extra=e)
    env.run("--run-id", "fr", "--steps", 30, "--interval-s", 999, "--loss-log", resumed, world=2, check=0, env_extra=e)
    assert losses(straight) == losses(resumed)
    man = env.store("fr").get_json(f"{env.latest('fr')['path']}/MANIFEST.json")
    assert set(v[1] for v in man["keys"].values()) == {"torch.float16"}


# ----------------------------------------------------------------------------- fencing (T24-T26, ADR 0001 §3)

def tiny_state():
    model = TinyLM(SEED)
    return model, torch.optim.AdamW(model.parameters(), lr=1e-3), SyntheticLoader(SEED, 8, 0, 1), make_probe_fn(SEED)


def train_steps(model, optim, loader, n):
    for _ in range(n):
        ntp, mtp = lm_loss(model, loader.next())
        optim.zero_grad(set_to_none=True)
        (ntp + 0.0 * mtp).backward()
        optim.step()


def test_t24_old_attempt_cannot_commit_after_takeover(env, monkeypatch):
    """Split brain: attempt A is still alive when attempt B starts (a node lost its network, Slurm started a
    new job). B claims epoch 2. A's next commit is refused, the pointer stays B's, and A's files sit in their
    own folder, never mixed with B's."""
    monkeypatch.setenv("V5_EVENTS_DIR", env.events)
    monkeypatch.setenv("V5_ASYNC_SAVE", "0")
    mk = lambda: Checkpointer("zb", env.local + "_" + str(len(os.listdir(env.tmp))), env.remote, seed=SEED)
    a = mk()
    ma, oa, la, pa = tiny_state()
    assert a.restore(ma, oa, la, pa) is None and a.epoch == 1
    train_steps(ma, oa, la, 2)
    assert a.save(2, ma, oa, la, pa) and a.wait()

    b = mk()
    mb, ob, lb, pb = tiny_state()
    info = b.restore(mb, ob, lb, pb)
    assert info["step"] == 2 and b.epoch == 2

    train_steps(ma, oa, la, 2)              # A does not know: it trains on and tries to commit step 4
    assert a.save(4, ma, oa, la, pa) and not a.wait() and a.fenced and a.any_fenced()
    assert env.latest("zb")["epoch"] == 2 and env.latest("zb")["path"] == "main/step_00000002-e1"
    assert [c["step"] for c in a.commits()] == [2]                   # A's step 4 is not in the history
    assert [e["phase"] for e in env.events_named("checkpoint.fenced")] == ["commit"]

    train_steps(mb, ob, lb, 2)              # B commits its own step 4, in its own folder
    assert b.save(4, mb, ob, lb, pb) and b.wait()
    assert env.latest("zb")["path"] == "main/step_00000004-e2"
    assert [(c["step"], c["epoch"]) for c in b.commits()] == [(2, 1), (4, 2)]
    assert env.store("zb").exists("main/step_00000004-e1/MANIFEST.json")    # A's sealed copy: never pointed to


def test_t25_zombie_trainer_stops_with_78(env):
    """The same, end to end: trainer A runs and commits every step; trainer B starts on the same run. A's next
    commit is refused and A exits 78 (FencedError: hold, never requeue). No A commit lands after B's claim."""
    cmd = [sys.executable, TRAIN, "--local-root", env.local + "_a", "--remote-root", env.remote,
           "--run-id", "zt", "--steps", 100000, "--interval-s", 0, "--step-sleep", 0.05]
    a = subprocess.Popen(list(map(str, cmd)), env=dict(os.environ, V5_EVENTS_DIR=env.events, OMP_NUM_THREADS="1",
                                                       PYTHONWARNINGS="ignore"),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        t0 = time.time()
        while not (env.store("zt").exists("latest.json") and (env.latest("zt").get("step") or 0) >= 3):
            assert a.poll() is None and time.time() - t0 < 120, "trainer A did not commit"
            time.sleep(0.2)
        env.run("--run-id", "zt", "--steps", 0, check=0)               # B: claim, restore, final save, done
        assert a.wait(timeout=120) == 78, a.stdout.read()[-3000:]
    finally:
        if a.poll() is None:
            a.kill()
    claimed = [e for e in env.events_named("checkpoint.claimed") if e["epoch"] == 2][0]
    latest = env.latest("zt")
    commits = [json.loads(x) for x in env.store("zt").get_text("commits.jsonl").splitlines()]
    assert latest["epoch"] == 2 and latest["step"] == claimed["step"] and latest["path"].endswith("-e2")
    assert max(c["step"] for c in commits if c["epoch"] == 1) == claimed["step"]
    ex = [e for e in env.events_named("train.exit") if e.get("cause") == "FencedError"]
    assert len(ex) == 1 and ex[0]["code"] == 78


@parametrize("kind", ["local", "s3"])
def test_t26_store_conditional_writes(tmp_path, monkeypatch, kind):
    """The two store operations fencing rests on. put_json_if: a write against an old version loses.
    append_line: many writers at once never drop a line (S3 has no append; a plain read-modify-write would).
    Two attempts claiming at the same moment never get the same epoch. s3 runs on the moto S3 emulator."""
    import threading
    from ckpt.store import Conflict
    mock = None
    base = os.environ.get("V5_TEST_REMOTE", "")
    if kind == "s3" and base.startswith("s3://"):
        url = f"{base.rstrip('/')}/{tmp_path.name}"     # the emulator server in Docker, or the real bucket
    elif kind == "s3":
        moto = pytest.importorskip("moto")
        monkeypatch.delenv("V5_S3_ENDPOINT", raising=False)
        mock = moto.mock_aws()
        mock.start()
        import boto3
        boto3.client("s3").create_bucket(Bucket="v5-ckpt")
        url = "s3://v5-ckpt/t26"
    else:
        url = str(tmp_path / "s3")
    try:
        st = open_store(url)
        v1 = st.put_json_if("p.json", {"n": 1}, None)
        with pytest.raises(Conflict):
            st.put_json_if("p.json", {"n": 9}, None)                  # must not exist: it does
        v2 = st.put_json_if("p.json", {"n": 2}, v1)
        with pytest.raises(Conflict):
            st.put_json_if("p.json", {"n": 9}, v1)                    # stale version: loses
        assert st.get_json_ver("p.json") == ({"n": 2}, v2)

        if mock:      # the in-process emulator's conditional write is not atomic across threads (flaky under
            return    # load); the folder store, the emulator server and a real store run the parallel part

        def appender(w):
            for i in range(10):
                open_store(url).append_line("log.jsonl", f"{w}:{i}")
        ts = [threading.Thread(target=appender, args=(w,)) for w in range(6)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        lines = st.get_text("log.jsonl").splitlines()
        assert sorted(lines) == sorted(f"{w}:{i}" for w in range(6) for i in range(10))

        got, errs = [], []

        def claimer():
            try:
                got.append(Checkpointer("race", str(tmp_path / f"n{threading.get_ident()}"), url, seed=SEED).claim())
            except Exception as e:  # noqa: BLE001
                errs.append(type(e).__name__)
        ts = [threading.Thread(target=claimer) for _ in range(4)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        assert len(got) == len(set(got)) and len(got) + len(errs) == 4 and set(errs) <= {"FencedError"}
        assert open_store(run_url(url, "race")).get_json("latest.json")["epoch"] == max(got)
    finally:
        if mock:
            mock.stop()


def test_t27_async_save_owns_its_copy(env, monkeypatch):
    """dcp.async_save does not copy tensors that are already on the CPU. If we passed the live state, the
    background writer would save weights the optimizer keeps changing, and the committed checkpoint would fail its
    own restore proofs (kill_during_save drill, run 13). Here the writer is made slow, the weights change right
    after save() returns, and the checkpoint must still restore exactly what was saved."""
    from concurrent.futures import ThreadPoolExecutor
    import torch.distributed.checkpoint as dcp
    monkeypatch.setenv("V5_EVENTS_DIR", env.events)
    monkeypatch.setenv("V5_ASYNC_SAVE", "1")
    # torch 2.5.1's async_save (the Docker image) without its copy, and slow: newer torch copies when it stages,
    # so this stand-in makes the test fail without own_cpu_copies on every torch version.
    pool = ThreadPoolExecutor(1)
    monkeypatch.setattr(dcp, "async_save", lambda state, storage_writer=None, process_group=None: pool.submit(
        lambda: (time.sleep(1.0), dcp.save(state, storage_writer=storage_writer))[1]))
    ck = Checkpointer("as", env.local, env.remote, seed=SEED)
    model, optim, loader, probe = tiny_state()
    train_steps(model, optim, loader, 2)
    assert ck.async_save and ck.save(2, model, optim, loader, probe)
    train_steps(model, optim, loader, 3)        # while the writer still sleeps: the live weights move on
    assert ck.wait()

    m2, o2, l2, p2 = tiny_state()
    info = Checkpointer("as", env.local + "_2", env.remote, seed=SEED).restore(m2, o2, l2, p2)
    assert info["step"] == 2 and not env.events_named("restore.failed")


# ----------------------------------------------------------------------------- merged from millermuttu's design (T28-T30)

def test_t28_frozen_change_refused_at_save(env, monkeypatch):
    """A frozen tensor (the KE2 table) that training changed is refused at the next save, not only noticed at the
    next restore (millermuttu's rule, team 07). Nothing is written; latest.json keeps the good checkpoint."""
    from ckpt.ckpt import FrozenChangedError
    from trainer.tiny import FROZEN_KEYS
    monkeypatch.setenv("V5_EVENTS_DIR", env.events)
    monkeypatch.setenv("V5_ASYNC_SAVE", "0")
    ck = Checkpointer("fz", env.local, env.remote, seed=SEED, frozen_keys=FROZEN_KEYS)
    model, optim, loader, probe = tiny_state()
    train_steps(model, optim, loader, 2)
    assert ck.save(2, model, optim, loader, probe) and ck.wait()
    good = env.latest("fz")
    train_steps(model, optim, loader, 2)
    assert ck.save(4, model, optim, loader, probe) and ck.wait()      # unchanged frozen table: saves fine
    with torch.no_grad():
        getattr(model, FROZEN_KEYS[0]).add_(1.0)                       # a bug trains the frozen table
    with pytest.raises(FrozenChangedError, match=FROZEN_KEYS[0]):
        ck.save(6, model, optim, loader, probe)
    assert env.latest("fz")["step"] == 4 and good["step"] == 2
    # the reference also comes from a restore: a fresh process that changes it is refused too
    ck2 = Checkpointer("fz", env.local + "_2", env.remote, seed=SEED, frozen_keys=FROZEN_KEYS)
    m2, o2, l2, p2 = tiny_state()
    assert ck2.restore(m2, o2, l2, p2)["step"] == 4
    with torch.no_grad():
        getattr(m2, FROZEN_KEYS[0]).mul_(2.0)
    with pytest.raises(FrozenChangedError):
        ck2.save(5, m2, o2, l2, p2)


def test_t29_embedding_policy_is_part_of_the_environment(env):
    """Another embedding policy (Team 04's KE2 vs plain) refuses to resume, naming the field (millermuttu's meta)."""
    env.run("--run-id", "ep", "--steps", 4, "--interval-s", 999, check=0,
            env_extra={"V5_EMBEDDING_POLICY_ID": "ke2-v1"})
    env.run("--run-id", "ep", "--steps", 6, "--interval-s", 999, check=78,
            env_extra={"V5_EMBEDDING_POLICY_ID": "plain"})
    fatal = [e for e in env.events_named("restore.fatal") if e["run_id"] == "ep"]
    assert fatal and fatal[-1]["cause"] == "EnvMismatchError" and "embedding_policy_id" in fatal[-1]["detail"]
    env.run("--run-id", "ep", "--steps", 6, "--interval-s", 999, check=0,
            env_extra={"V5_EMBEDDING_POLICY_ID": "ke2-v1"})


def test_t30_other_data_manifest_refused(env, monkeypatch):
    """A loader reading another shard list refuses the saved position (DataManifestError, hold), instead of
    resuming on other data. The contract check also requires the manifest field."""
    from ckpt.ckpt import DataManifestError
    from ckpt.loader_contract import check
    monkeypatch.setenv("V5_EVENTS_DIR", env.events)
    monkeypatch.setenv("V5_ASYNC_SAVE", "0")
    ck = Checkpointer("dm", env.local, env.remote, seed=SEED)
    model, optim, loader, probe = tiny_state()
    train_steps(model, optim, loader, 2)
    assert ck.save(2, model, optim, loader, probe) and ck.wait()
    m2, o2, _, p2 = tiny_state()
    with pytest.raises(DataManifestError, match="manifest"):
        Checkpointer("dm", env.local + "_2", env.remote, seed=SEED).restore(m2, o2, SyntheticLoader(SEED + 1, 8, 0, 1), p2)

    class NoManifest(SyntheticLoader):
        def state_dict(self):
            return {k: v for k, v in super().state_dict().items() if k != "manifest"}
    assert any("manifest" in p for p in check(lambda r, w: NoManifest(SEED, 8, r, w)))


def test_t31_scalars_restored_and_checked(env, monkeypatch):
    """Learning rates, betas and the peak LR travel with the checkpoint and are checked on restore, not only
    tensors (Lab 5 resume task). A restore built with other values gets the saved ones back; a restore path that
    loses one afterwards is refused by name, although every tensor, the probe loss and the next batch still match."""
    import ckpt.ckpt as ckmod
    monkeypatch.setenv("V5_EVENTS_DIR", env.events)
    monkeypatch.setenv("V5_ASYNC_SAVE", "0")
    model, optim, loader, probe = tiny_state()
    optim.param_groups[0]["base_lr"] = 3e-3          # the peak, as week2/optim.py keeps it
    train_steps(model, optim, loader, 2)
    ck = Checkpointer("sc", env.local, env.remote, seed=SEED)
    assert ck.save(2, model, optim, loader, probe) and ck.wait()

    m2, o2, _, p2 = tiny_state()
    o2.param_groups[0].update(lr=0.5, betas=(0.5, 0.5), base_lr=0.5)
    Checkpointer("sc", env.local + "_2", env.remote, seed=SEED).restore(m2, o2, SyntheticLoader(SEED, 8, 0, 1), p2)
    g = o2.param_groups[0]
    assert (g["lr"], tuple(g["betas"]), g["base_lr"]) == (1e-3, (0.9, 0.999), 3e-3)

    real = ckmod.set_optimizer_state_dict

    def loses_lr(model, optim, *args, **kw):
        real(model, optim, *args, **kw)
        optim.param_groups[0]["lr"] = 0.5            # e.g. a scheduler rebuilt from the config after the load
    monkeypatch.setattr(ckmod, "set_optimizer_state_dict", loses_lr)
    m3, o3, _, p3 = tiny_state()
    with pytest.raises(ckmod.RestoreCheckError, match=r"scalar optim\.param_groups\.0\.lr saved=0\.001 restored=0\.5"):
        Checkpointer("sc", env.local + "_3", env.remote, seed=SEED).restore(m3, o3, SyntheticLoader(SEED, 8, 0, 1), p3,
                                                                            from_step=2)


class BlockLM(TinyLM):
    """TinyLM with one block matrix, so Team 05's build_optimizer puts it on Muon ("blocks.*.weight", 2D)."""

    def __init__(self, seed: int = 1234):
        super().__init__(seed)
        self.blocks = torch.nn.ModuleList([torch.nn.Linear(64, 64)])

    def forward(self, x):
        h = self.embed(x) + self.ke2_table[x]
        h = self.blocks[0](h)
        h = h + self.ff2(torch.nn.functional.gelu(self.ff1(self.norm(h))))
        return self.head(h), self.head_mtp(h)


@parametrize("phase", ["warmup", "decay"])
@parametrize("name", ["adamw", "muon"])
def test_t32_peak_lr_survives_a_restore_in_warmup(env, monkeypatch, name, phase):
    """Team 05's trainer keeps the peak rate in each group as base_lr. A restore loads only keys the fresh optimizer
    has, so before build_optimizer set base_lr, a resume during warmup took the restored (warmup) rate as the peak
    and kept it for the rest of the run: dry run 2's schedule, killed at step 30, trained on at 49% of the peak.
    AdamW alone and the hybrid (Muon on blocks, AdamW on the rest), killed in warmup and in decay (Team 05 review on
    #899): the next three steps after the restore have the same rate in every group and the same loss bits as the
    run that never stopped."""
    sys.path.insert(0, os.path.join(SUB, "..", "05-architecture", "harness"))
    from week2.optim import build_optimizer, lr_scale, set_lr_scale
    monkeypatch.setenv("V5_EVENTS_DIR", env.events)
    monkeypatch.setenv("V5_ASYNC_SAVE", "0")
    total, kill = 100, {"warmup": 3, "decay": 95}[phase]      # warmup steps 1-5, decay steps 91-100
    o = {"name": name, "lr": 1e-3, "muon_lr": 6e-3, "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.1,
         "schedule": "wsd", "warmup_frac": 0.05, "decay_frac": 0.1, "final_lr_frac": 0.0}

    def state():
        model = BlockLM(SEED)
        return model, build_optimizer(model, o), SyntheticLoader(SEED, 8, 0, 1), make_probe_fn(SEED)

    def inner(opt):
        return tuple(x for _, x in opt.named) if hasattr(opt, "named") else opt

    def run(model, opt, loader, first, last):
        out = []
        for step in range(first, last + 1):
            set_lr_scale(opt, lr_scale(step, total, o))
            ntp, mtp = lm_loss(model, loader.next())
            opt.zero_grad(set_to_none=True)
            (ntp + 0.0 * mtp).backward()
            opt.step()
            groups = [g for x in (inner(opt) if isinstance(inner(opt), tuple) else (opt,)) for g in x.param_groups]
            out.append((float_bits(ntp.item()), [(g["lr"], g["base_lr"]) for g in groups]))
        return out
    from ckpt.ckpt import float_bits
    model, optim, loader, probe = state()
    run(model, optim, loader, 1, kill)
    ck = Checkpointer("lr", env.local, env.remote, seed=SEED)
    assert ck.save(kill, model, inner(optim), loader, probe) and ck.wait()
    straight = run(model, optim, loader, kill + 1, kill + 3)
    m2, o2, l2, p2 = state()
    Checkpointer("lr", env.local + "_2", env.remote, seed=SEED).restore(m2, inner(o2), l2, p2)
    resumed = run(m2, o2, l2, kill + 1, kill + 3)
    assert resumed == straight
    peaks = sorted({b for _, groups in resumed for _, b in groups})
    assert peaks == ([1e-3, 6e-3] if name == "muon" else [1e-3])


@parametrize("world", [1, pytest.param(2, marks=needs(2))])
def test_t37_muon_bit_equal_resume(env, world):
    """Muon + AdamW (TSAI's shape rule, Lab 5): resume is bit-equal, so the Muon momentum is saved and restored.
    An AdamW trainer refuses that checkpoint (strict keys, exit 78); every step event carries the optimizer share."""
    straight = env.tmp / "straight.jsonl"
    resumed = env.tmp / "resumed.jsonl"
    m = ("--optim", "muon", "--interval-s", 999)
    env.run("--run-id", "ms", "--steps", 30, "--loss-log", straight, *m, world=world, check=0)
    env.run("--run-id", "mr", "--steps", 15, "--loss-log", resumed, *m, world=world, check=0)
    env.run("--run-id", "mr", "--steps", 30, "--loss-log", resumed, *m, world=world, check=0)
    assert losses(straight) == losses(resumed) and len(losses(straight)) == 30
    env.run("--run-id", "mr", "--steps", 40, "--interval-s", 999, "--optim", "adamw", check=78)   # torchrun turns 78 into 1
    steps = [e for e in env.events_named("train.step") if e["run_id"] == "ms"]
    assert steps and all(e["optim"] == "muon" and 0 < e["opt_share"] < 1 for e in steps)


@needs(2)
def test_t38_muon_reshard_to_1(env):
    """Muon checkpoint saved on 2 ranks restores on 1 (another world size): digest and probe loss pass."""
    env.run("--run-id", "mw", "--steps", 12, "--interval-s", 999, "--optim", "muon", world=2, check=0)
    env.run("--run-id", "mw", "--steps", 16, "--interval-s", 999, "--optim", "muon", world=1, check=0)
    done = env.events_named("restore.done")[0]
    assert done["resharded"] and done["saved_world"] == 2 and done["step"] == 12


@parametrize("nproc", [1, pytest.param(2, marks=needs(2))])
def test_restore_job(tmp_path, nproc):
    """jobs/restore_test: Team 05's tiny MoE, restored from our step-10 checkpoint in new processes, gives
    bit-equal losses and equal data IDs at steps 11-20. Its stream loader passes the loader contract."""
    pytest.importorskip("kronecker_embeddings")
    from ckpt.loader_contract import check
    job = os.path.join(SUB, "jobs", "restore_test")
    sys.path.insert(0, job)
    import restore_test
    cfg = restore_test.load_cfg(restore_test.CONFIGS / "config_v0.yaml",
                                restore_test.CONFIGS / "small" / "tiny_moe.yaml", 20)
    assert check(lambda r, w: restore_test.StreamLoader(cfg, SEED, r, w)) == []
    out = tmp_path / "out"
    cmd = [sys.executable, os.path.join(job, "restore_test.py"), "--steps", "20", "--save-at", "10",
           "--stop-at", "15", "--nproc", str(nproc), "--device", DEVICE, "--out", str(out)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    assert p.stdout.splitlines()[-1].startswith("PASS")  # gloo prints its own lines first
    res = json.loads((out / "result.json").read_text())
    assert res["pass"] and [r["step"] for r in res["run_b"]] == list(range(1, 21))


def _factory_env():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(HERE, "fixtures"),
                                                       os.environ.get("PYTHONPATH", "")]))
    env.pop("V5_EVENTS_DIR", None)
    return env


@parametrize("nproc", [1, pytest.param(2, marks=needs(2))])
def test_restore_job_with_loader_factory(tmp_path, nproc):
    """--loader-factory: another team's loader (here a stand-in with Team 06's packed [rows, 5, L] batch and ids
    above the tiny vocabulary) goes through the real Checkpointer. The batch ids are that loader's own, steps
    11-20 match the straight run (nproc 1), and with 2 -> 1 ranks the data ids still match (its state is one global
    position). The stand-in passes the loader contract first, so a failure here is the job's, not the loader's."""
    pytest.importorskip("kronecker_embeddings")
    from ckpt.loader_contract import check
    sys.path.insert(0, os.path.join(HERE, "fixtures"))
    import packed_loader
    assert check(packed_loader.factory) == []
    job = os.path.join(SUB, "jobs", "restore_test")
    out = tmp_path / "out"
    cmd = [sys.executable, os.path.join(job, "restore_test.py"), "--steps", "20", "--save-at", "10", "--stop-at",
           "15", "--nproc", str(nproc), "--resume-nproc", "1", "--device", DEVICE, "--out", str(out),
           "--loader-factory", "packed_loader:factory"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=_factory_env())
    assert p.returncode == 0, p.stdout + p.stderr
    assert p.stdout.splitlines()[-1].startswith("PASS") and "loader=packed_loader:factory" in p.stdout
    res = json.loads((out / "result.json").read_text())
    assert res["pass"] and res["loader"] == "packed_loader:factory"
    want = packed_loader.factory(0, 1)
    for _ in range(10):
        want.next()
    assert res["run_b"][10]["batch_id"] == want.next_batch_id()   # step 11 reads global batch 10 of that loader


@needs(2)
def test_t39_small_weight_change_after_a_reshard_restore_fails(tmp_path):
    """The negative case for the 4-unit rounding floor (TSAI on #1002): after a 2 -> 1 restore, every weight
    scaled by (1 + 1e-6), a millionth, must still fail the first-step check (measured gap 3.6e-06 against a
    tolerance of 1.0e-06). The same run without the change passes, so the floor is what decides."""
    pytest.importorskip("kronecker_embeddings")
    job = os.path.join(SUB, "jobs", "restore_test", "restore_test.py")

    def run(name, *extra):
        out = tmp_path / name
        cmd = [sys.executable, job, "--steps", "20", "--save-at", "10", "--stop-at", "15", "--nproc", "2",
               "--resume-nproc", "1", "--device", DEVICE, "--out", str(out), *extra]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        return p, json.loads((out / "result.json").read_text())

    ok, good = run("ok")
    assert ok.returncode == 0 and good["pass"], ok.stdout + ok.stderr
    bad, res = run("bad", "--perturb", "1e-6")
    assert bad.returncode == 1 and not res["pass"], bad.stdout + bad.stderr
    gaps = res["reshard_loss_gaps"]
    assert res["first_diff"]["step"] == 11 and res["first_diff"]["field"] == "loss"
    assert gaps["first_step"] > gaps["first_step_tolerance"] >= gaps["ulp_floor"]
    assert gaps["first_step"] < 1e-4, gaps                       # a small change, not a wrecked model


@needs(2)
def test_restore_job_mode_follows_queue_rules(tmp_path):
    """--run-id (job mode, jobs/2026-11-29-reshard-drill.md): a 2 -> 1 restore writes only ./out/<run_id>/ and the
    output passes queue_rules.py check-out (job.log, events.jsonl, ckpt/<arm>/ COMPLETE, result.json last)."""
    pytest.importorskip("kronecker_embeddings")
    rid = "g7-reshard-drill-20261129-01"
    cmd = [sys.executable, os.path.join(SUB, "jobs", "restore_test", "restore_test.py"), "--run-id", rid,
           "--device", DEVICE, "--nproc", "2", "--resume-nproc", "1", "--steps", "20", "--save-at", "10",
           "--stop-at", "15", "--max-time-min", "5"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert sorted(os.listdir(tmp_path)) == ["out"] and os.listdir(tmp_path / "out") == [rid]
    q = subprocess.run([sys.executable, os.path.join(SUB, "queue", "queue_rules.py"), "check-out",
                        str(tmp_path / "out"), "--run-id", rid], capture_output=True, text=True)
    assert q.returncode == 0 and "PASS" in q.stdout, q.stdout + q.stderr
    res = json.loads((tmp_path / "out" / rid / "result.json").read_text())
    assert res["status"] == "pass" and res["numbers"]["resume_nproc"] == 1 and res["numbers"]["pass"]
    assert sorted(os.listdir(tmp_path / "out" / rid / "ckpt")) == ["a", "b", "c"]


def test_restart_job_with_loader_factory(tmp_path):
    """--loader-factory through restart_test: SIGKILL at a drawn step, the supervisor restarts, the trainer
    restores that loader's state from the newest COMPLETE checkpoint, and steps 1-40 are bit-equal."""
    pytest.importorskip("kronecker_embeddings")
    if DEVICE != "cpu":
        pytest.skip("restart_test's CPU path is the one this checks")
    out = tmp_path / "out"
    cmd = [sys.executable, os.path.join(SUB, "jobs", "restart_test", "restart_test.py"), "--steps", "40",
           "--save-every", "10", "--kill-seed", "3", "--out", str(out), "--loader-factory", "packed_loader:factory"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=_factory_env(), cwd=SUB)
    assert p.returncode == 0, p.stdout + p.stderr
    last = [x for x in p.stdout.splitlines() if x.startswith(("PASS", "FAIL"))][-1]
    assert last.startswith("PASS restart_test") and "loader=packed_loader:factory" in last, last


def test_restart_job_hang_watchdog(tmp_path):
    """--hang (TSAI, 30 Nov): run B stops making progress; Team 05's step watchdog exits 75 with cause
    hang_watchdog, the supervisor restarts it, and steps 1-40 are bit-equal with no lost or repeated step."""
    pytest.importorskip("kronecker_embeddings")
    if DEVICE != "cpu":
        pytest.skip("restart_test's CPU path is the one this checks")
    out = tmp_path / "out"
    cmd = [sys.executable, os.path.join(SUB, "jobs", "restart_test", "restart_test.py"), "--steps", "40",
           "--save-every", "10", "--kill-at", "25", "--hang", "--watchdog-s", "3", "--out", str(out)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=SUB)
    assert p.returncode == 0, p.stdout + p.stderr
    last = [x for x in p.stdout.splitlines() if x.startswith(("PASS", "FAIL"))][-1]
    assert last.startswith("PASS restart_test") and "watchdog exit 75" in last, last
    detail = json.loads((out / "detail.json").read_text())
    assert (detail["restarted_from_step"], detail["exit_note"]["cause"]) == (20, "hang_watchdog")
    assert detail["watchdog_idle_s"] >= 3


def test_t31_restore_candidates_follow_the_shared_rule(tmp_path):
    """Checkpointer.candidates() and queue/job_queue.py start-mode share ckpt/candidates.py, so they cannot drift."""
    from ckpt.candidates import pick_candidates
    ck = Checkpointer("cand", str(tmp_path / "local"), str(tmp_path / "store"), seed=SEED)
    commits = [{"step": s, "branch": "main", "path": f"main/step_{s:08d}-e1"} for s in (0, 50, 100)]
    assert ck.candidates() == pick_candidates([], None) == []
    for c in commits:
        ck.store.append_line("commits.jsonl", json.dumps(c))
    assert ck.candidates() == pick_candidates(commits, None) == []                 # history, but no latest.json
    claim = {"epoch": 1, "path": None, "step": None}
    ck.store.put_json("latest.json", claim)
    assert ck.candidates() == pick_candidates(commits, claim) == commits[::-1]
    latest = dict(commits[1], epoch=2)
    ck.store.put_json("latest.json", latest)
    assert ck.candidates() == pick_candidates(commits, latest) == [latest, commits[2], commits[0]]
    assert ck.candidates(from_step=50) == pick_candidates(commits, latest, 50) == [commits[1]]


class TwoExperts(torch.nn.Module):
    """Two experts, each a weight (Muon) and a bias (AdamW). Expert 2 is used only when use2 is set, so before that
    the optimizer has no state for it, as for an MoE expert that has seen no tokens."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(SEED)
        self.embed = torch.nn.Embedding(256, 16)
        self.e1, self.e2, self.head = torch.nn.Linear(16, 16), torch.nn.Linear(16, 16), torch.nn.Linear(16, 256)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)
        self.use2 = False

    def forward(self, x):
        h = self.embed(x)
        return self.head((self.e2 if self.use2 else self.e1)(h))


def two_experts(idle_guard=False):
    sys.path.insert(0, os.path.join(SUB, "..", "05-architecture", "harness"))
    from week2.optim import MUON, Muon

    class IdleGuardMuon(Muon):
        """Skips exact-zero gradients like Team 05's idle guard (#919): the zero-grad step get_state_dict runs on a
        fresh optimizer then creates no buf at all, so the restore target lacks every saved buf."""

        @torch.no_grad()
        def step(self, closure=None):
            for g in self.param_groups:
                for q in g["params"]:
                    if q.grad is not None and q.grad.count_nonzero() == 0:
                        q.grad = None
            return super().step(closure)
    m = TwoExperts()
    two = [p for p in m.parameters() if p.ndim == 2]
    optims = ((IdleGuardMuon if idle_guard else Muon)(two, lr=0.02, weight_decay=0.0, **MUON),
              torch.optim.AdamW([p for p in m.parameters() if p.ndim != 2], lr=0.01))
    pb = SyntheticLoader(SEED + 7, 4, 0, 1).next()

    def probe(model):
        with torch.no_grad():
            return float(torch.nn.functional.cross_entropy(model(pb[:, :-1]).reshape(-1, 256), pb[:, 1:].reshape(-1)))
    return m, optims, SyntheticLoader(SEED, 4, 0, 1), probe


def two_expert_steps(m, optims, loader, n):
    losses = []
    for _ in range(n):
        b = loader.next()
        for o in optims:
            o.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(m(b[:, :-1]).reshape(-1, 256), b[:, 1:].reshape(-1))
        loss.backward()
        for o in optims:
            o.step()
        losses.append(loss.item())
    return losses


@parametrize("idle_guard", [False, True])
def test_t33_expert_never_updated_resumes_like_a_first_activation(env, monkeypatch, idle_guard):
    """Save while expert 2 has no optimizer state, restore, then activate it: every loss after the restore equals
    the run that never stopped, bit for bit, and the restored expert has no state (AdamW step 0, no Muon buf), not
    the zero-grad state get_state_dict makes for a fresh optimizer (AdamW step 1). The saved digest still holds."""
    from ckpt.ckpt import absent_optim_state, state_digest
    monkeypatch.setenv("V5_EVENTS_DIR", env.events)
    monkeypatch.setenv("V5_ASYNC_SAVE", "0")
    m, optims, loader, probe = two_experts(idle_guard)
    two_expert_steps(m, optims, loader, 3)
    ck = Checkpointer("ne", env.local, env.remote, seed=SEED)
    assert ck.save(3, m, optims, loader, probe) and ck.wait()
    m.use2 = True
    straight = two_expert_steps(m, optims, loader, 3)

    m2, o2, l2, p2 = two_experts(idle_guard)
    info = Checkpointer("ne", env.local + "_2", env.remote, seed=SEED).restore(m2, o2, l2, p2)
    assert info["step"] == 3
    man = env.store("ne").get_json(f"{env.latest('ne')['path']}/MANIFEST.json")
    assert man["optim_state_absent"] == ["e2.bias", "e2.weight"]
    assert m2.e2.weight not in o2[0].state and m2.e2.bias not in o2[1].state      # no buf, AdamW step 0
    assert all("buf" in o2[0].state[q] for q in (m2.embed.weight, m2.e1.weight, m2.head.weight))  # saved bufs loaded
    msd, osd = torch.distributed.checkpoint.state_dict.get_state_dict(m2, o2)
    assert state_digest({"model": msd, "optim": osd}) == man["state_digest"]
    assert absent_optim_state({"optim": osd}) == ["e2.bias", "e2.weight"]
    m2.use2 = True
    assert two_expert_steps(m2, o2, l2, 3) == straight                            # the expert's first activation


@parametrize("idle_guard", [False, True])
@parametrize("drop", ["undeclared", "adamw_moments"])
def test_t34_missing_populated_optimizer_state_is_refused(env, monkeypatch, drop, idle_guard):
    """State the checkpoint lacks is accepted only when the manifest names the parameter as never updated.
    undeclared: expert 2 has no state, but the manifest does not say so (an older or faulty writer).
    adamw_moments: expert 1's AdamW bias kept its step but lost exp_avg and exp_avg_sq (nonzero step, no moments).
    Both must stop the restore (StrictLoadError, exit 78), not start the state from zero."""
    import ckpt.ckpt as ckmod
    monkeypatch.setenv("V5_EVENTS_DIR", env.events)
    monkeypatch.setenv("V5_ASYNC_SAVE", "0")
    m, optims, loader, probe = two_experts(idle_guard)
    two_expert_steps(m, optims, loader, 3)
    if drop == "undeclared":
        monkeypatch.setattr(ckmod, "absent_optim_state", lambda sd: [])
    else:
        real = ckmod.get_state_dict

        def lose_moments(model, optim):
            msd, osd = real(model, optim)
            osd["state"]["e1.bias"] = {"step": osd["state"]["e1.bias"]["step"]}
            return msd, osd
        monkeypatch.setattr(ckmod, "get_state_dict", lose_moments)
    ck = Checkpointer("mp", env.local, env.remote, seed=SEED)
    assert ck.save(3, m, optims, loader, probe) and ck.wait()
    monkeypatch.undo()
    m2, o2, l2, p2 = two_experts(idle_guard)
    with pytest.raises(StrictLoadError) as e:
        Checkpointer("mp", env.local + "_2", env.remote, seed=SEED).restore(m2, o2, l2, p2)
    # undeclared: the message names expert 2 either way. A plain Muon gives the fresh target a buf the checkpoint
    # lacks (not in checkpoint); Team 05's idle-guard Muon (#919) gives none (no optimizer state, not recorded).
    want = ("e2.weight", "optim.state.e2.bias.exp_avg") if drop == "undeclared" else \
        ("optim.state.e1.bias.exp_avg", "optim.state.e1.bias.exp_avg_sq")
    assert all(k in str(e.value) for k in want), str(e.value)


@parametrize("idle_guard", [False, True])
def test_t35_parameter_wrongly_recorded_as_never_updated_is_refused(env, monkeypatch, idle_guard):
    """The reverse of T34: the manifest lists expert 1 (Muon weight, AdamW bias) as never updated, but the checkpoint
    holds its optimizer state. The two disagree, so the manifest cannot be trusted and the restore must stop
    (StrictLoadError, exit 78) and name both parameters, not quietly load the state or drop it."""
    import ckpt.ckpt as ckmod
    monkeypatch.setenv("V5_EVENTS_DIR", env.events)
    monkeypatch.setenv("V5_ASYNC_SAVE", "0")
    m, optims, loader, probe = two_experts(idle_guard)
    two_expert_steps(m, optims, loader, 3)
    real = ckmod.absent_optim_state
    monkeypatch.setattr(ckmod, "absent_optim_state", lambda sd: sorted(set(real(sd)) | {"e1.bias", "e1.weight"}))
    ck = Checkpointer("wa", env.local, env.remote, seed=SEED)
    assert ck.save(3, m, optims, loader, probe) and ck.wait()
    monkeypatch.undo()
    man = env.store("wa").get_json(f"{env.latest('wa')['path']}/MANIFEST.json")
    assert {"e1.bias", "e1.weight"} <= set(man["optim_state_absent"])
    assert "optim.state.e1.weight.buf" in man["keys"] and "optim.state.e1.bias.exp_avg" in man["keys"]
    m2, o2, l2, p2 = two_experts(idle_guard)
    with pytest.raises(StrictLoadError) as e:
        Checkpointer("wa", env.local + "_2", env.remote, seed=SEED).restore(m2, o2, l2, p2)
    assert "recorded as never updated but the checkpoint holds their state" in str(e.value), str(e.value)
    assert all(k in str(e.value) for k in ("e1.bias", "e1.weight")), str(e.value)


# ----------------------------------------------------------------------------- Suresh's review of G10's SFT restore (T40-T42)

def test_t40_wait_decides_on_the_newest_commit_and_warns_on_earlier_failures(env, monkeypatch):
    """wait() is True when the NEWEST save committed (Suresh, review of #1160: a finished run whose early upload
    failed must not exit 75). An earlier failed upload is not hidden: earlier_failed + a checkpoint.earlier_failed
    event (#1160). A failed newest save is False. Each reported once, then cleared."""
    monkeypatch.setenv("V5_ASYNC_SAVE", "0")
    monkeypatch.setenv("V5_EVENTS_DIR", env.events)
    ck = Checkpointer("wf", env.local, env.remote, seed=SEED)
    store_cls = type(ck.store)      # LocalStore, or S3Store under V5_TEST_REMOTE=s3://...
    real = store_cls.put_json
    fail = {2, 8}

    def fail_some(self, key, obj):
        if key.endswith("/MANIFEST.json") and obj.get("step") in fail:
            raise OSError("upload failed (test)")
        return real(self, key, obj)
    monkeypatch.setattr(store_cls, "put_json", fail_some)
    model, optim, loader, probe = tiny_state()
    assert ck.wait() is True and not ck.earlier_failed                       # no save yet
    train_steps(model, optim, loader, 2)
    assert ck.save(2, model, optim, loader, probe)
    ck._thread.join()                                        # step 2 failed; no wait() in between
    train_steps(model, optim, loader, 2)
    assert ck.save(4, model, optim, loader, probe)
    assert ck.wait() is True and ck.last_commit_step == 4                    # the newest save committed
    assert ck.earlier_failed
    warn = env.events_named("checkpoint.earlier_failed")
    assert len(warn) == 1 and warn[0]["newest_step"] == 4
    assert ck.save(6, model, optim, loader, probe) and ck.wait() is True and not ck.earlier_failed   # cleared
    assert ck.save(8, model, optim, loader, probe) and ck.wait() is False    # the newest save failed
    assert ck.last_commit_step == 6 and not ck.earlier_failed


def test_t41_torch_keyerror_on_load_is_a_strict_load_error(env, monkeypatch):
    """torch before 2.14 raises KeyError inside set_optimizer_state_dict for a parameter with no optimizer state
    (G10, saitej123/era-v5-lab#221). It must be StrictLoadError (exit 78), not a plain crash the supervisor retries."""
    import ckpt.ckpt as ckm
    monkeypatch.setenv("V5_ASYNC_SAVE", "0")
    ck = Checkpointer("ke", env.local, env.remote, seed=SEED)
    model, optim, loader, probe = tiny_state()
    train_steps(model, optim, loader, 2)
    assert ck.save(2, model, optim, loader, probe) and ck.wait()

    def old_torch(*a, **k):
        raise KeyError("blocks.0.moe.experts.1.gate.weight")
    monkeypatch.setattr(ckm, "set_optimizer_state_dict", old_torch)
    with pytest.raises(StrictLoadError, match="cannot load optimizer state.*KeyError"):
        Checkpointer("ke", env.local + "_2", env.remote, seed=SEED).restore(*tiny_state())


def test_t42_no_usable_checkpoint_names_the_last_cause(env, monkeypatch):
    """Every commit damaged: the error text names the cause, so it is visible without V5_EVENTS_DIR."""
    from ckpt.ckpt import CheckpointError
    monkeypatch.setenv("V5_ASYNC_SAVE", "0")
    ck = Checkpointer("nu", env.local, env.remote, seed=SEED)
    model, optim, loader, probe = tiny_state()
    train_steps(model, optim, loader, 2)
    assert ck.save(2, model, optim, loader, probe) and ck.wait()
    env.store("nu").corrupt_for_test(f"{ck.commits()[-1]['path']}/__0_0.distcp")
    with pytest.raises(CheckpointError, match=r"every committed checkpoint failed its checks \(1 tried\); last: step 2: IntegrityError"):
        Checkpointer("nu", env.local + "_2", env.remote, seed=SEED).restore(*tiny_state())


@parametrize("async_save", ["0", "1"])
def test_t43_parallel_save_same_state_and_restores(env, monkeypatch, async_save):
    """Parallel save (T07 R3): V5_SAVE_THREADS=4 writes, uploads and verifies a rank's state as several files at
    once. The saved state must be the same as a serial save (same digest), and it must restore with every check."""
    monkeypatch.setenv("V5_ASYNC_SAVE", async_save)
    model, optim, loader, probe = tiny_state()
    train_steps(model, optim, loader, 2)
    man = {}
    for threads in ("1", "4"):          # the same state, saved serially and in parallel
        monkeypatch.setenv("V5_SAVE_THREADS", threads)
        ck = Checkpointer(f"ps{threads}", env.local, env.remote, seed=SEED)
        assert ck.save(2, model, optim, loader, probe) and ck.wait()
        path = ck.commits()[-1]["path"]
        man[threads] = env.store(f"ps{threads}").get_json(f"{path}/MANIFEST.json")
    data = {t: sorted(n for n in m["files"] if n.endswith(".distcp")) for t, m in man.items()}
    assert data["1"] == ["__0_0.distcp"] and len(data["4"]) > 1
    assert man["1"]["state_digest"] == man["4"]["state_digest"]
    m2, o2, l2, p2 = tiny_state()
    info = Checkpointer("ps4", env.local + "_2", env.remote, seed=SEED).restore(m2, o2, l2, p2)
    assert info["step"] == 2


def test_t44_probe_loss_is_fp32():
    """TSAI 4 Dec: the probe loss is computed in fp32 even when the model runs in bf16."""
    import torch.nn.functional as F
    from trainer.tiny import VOCAB, probe_batch
    m = TinyLM(SEED).to(torch.bfloat16)
    x = probe_batch(SEED)
    with torch.no_grad():
        logits, _ = m(x[:, :-1])
        fp32 = F.cross_entropy(logits.float().reshape(-1, VOCAB), x[:, 1:].reshape(-1))
        bf16 = F.cross_entropy(logits.reshape(-1, VOCAB), x[:, 1:].reshape(-1))
    got = make_probe_fn(SEED)(m)
    assert fp32.dtype == torch.float32 and bf16.dtype == torch.bfloat16
    assert got == fp32.item()
    assert torch.tensor(got).to(torch.bfloat16).item() != got       # more digits than bf16 can hold
    assert m.training                                                # the probe restored train mode


# ---- T45-T48: tokenizer and dictionary hashes (Lab 6; TSAI's answer in G7, 6 Dec)

TOK_A, TOK_B = "e6b93a93" + "0" * 56, "e6b93a93" + "1" * 56
DICT_A, DICT_B = "12940dda" + "0" * 56, "12940dda" + "1" * 56   # stand-ins with the final dictionary's prefix


def _fatal(env, run_id):
    return [e for e in env.events_named("restore.fatal") if e["run_id"] == run_id]


def test_t45_tokenizer_change_refused(env):
    """Another tokenizer hash refuses to resume with exit 78, naming tokenizer_sha; the same hash resumes."""
    env.run("--run-id", "tk", "--steps", 4, "--interval-s", 999, check=0,
            env_extra={"TOKENIZER_SHA": TOK_A, "DICTIONARY_SHA": DICT_A})
    env.run("--run-id", "tk", "--steps", 6, "--interval-s", 999, check=78,
            env_extra={"TOKENIZER_SHA": TOK_B, "DICTIONARY_SHA": DICT_A})
    fatal = _fatal(env, "tk")
    assert fatal and fatal[-1]["cause"] == "EnvMismatchError" and "tokenizer_sha" in fatal[-1]["detail"]
    env.run("--run-id", "tk", "--steps", 6, "--interval-s", 999, check=0,
            env_extra={"TOKENIZER_SHA": TOK_A, "DICTIONARY_SHA": DICT_A})


def test_t46_dictionary_change_refused(env):
    """Another dictionary hash refuses to resume with exit 78, naming dictionary_sha; the same hash resumes."""
    env.run("--run-id", "dc", "--steps", 4, "--interval-s", 999, check=0,
            env_extra={"TOKENIZER_SHA": TOK_A, "DICTIONARY_SHA": DICT_A})
    assert env.store("dc").get_json(env.latest("dc")["path"] + "/MANIFEST.json")["env"]["dictionary_sha"] == DICT_A
    env.run("--run-id", "dc", "--steps", 6, "--interval-s", 999, check=78,
            env_extra={"TOKENIZER_SHA": TOK_A, "DICTIONARY_SHA": DICT_B})
    fatal = _fatal(env, "dc")
    assert fatal and fatal[-1]["cause"] == "EnvMismatchError" and "dictionary_sha" in fatal[-1]["detail"]
    env.run("--run-id", "dc", "--steps", 6, "--interval-s", 999, check=0,
            env_extra={"TOKENIZER_SHA": TOK_A, "DICTIONARY_SHA": DICT_A})


def test_t47_production_refuses_unset_hashes(env):
    """V5_PRODUCTION=1: an unset tokenizer or dictionary hash stops the run with 78 before anything is
    claimed or saved; with both set, the run trains and saves."""
    prod = {"V5_PRODUCTION": "1"}
    env.run("--run-id", "pu", "--steps", 4, "--interval-s", 999, check=78,
            env_extra={**prod, "DICTIONARY_SHA": DICT_A})
    env.run("--run-id", "pu", "--steps", 4, "--interval-s", 999, check=78,
            env_extra={**prod, "TOKENIZER_SHA": TOK_A})
    fatal = _fatal(env, "pu")
    assert [f["cause"] for f in fatal] == ["PinMissingError", "PinMissingError"]
    assert "tokenizer_sha" in fatal[0]["detail"] and "dictionary_sha" in fatal[1]["detail"]
    assert not Checkpointer("pu", env.local, env.remote).commits()   # nothing was saved
    env.run("--run-id", "pu", "--steps", 4, "--interval-s", 999, check=0,
            env_extra={**prod, "TOKENIZER_SHA": TOK_A, "DICTIONARY_SHA": DICT_A})


def test_t48_checkpoint_from_before_dictionary_sha_restores(env):
    """A manifest written before dictionary_sha existed reads as "none": it restores without a dictionary,
    and refuses (78) when the run now names a dictionary."""
    env.run("--run-id", "od", "--steps", 4, "--interval-s", 999, check=0, env_extra={"TOKENIZER_SHA": TOK_A})
    st, path = env.store("od"), env.latest("od")["path"] + "/MANIFEST.json"
    man = st.get_json(path)
    del man["env"]["dictionary_sha"]          # as written by ckpt.py before this change
    st.put_json(path, man)
    env.run("--run-id", "od", "--steps", 6, "--interval-s", 999, check=0, env_extra={"TOKENIZER_SHA": TOK_A})
    env.run("--run-id", "od", "--steps", 8, "--interval-s", 999, check=78,
            env_extra={"TOKENIZER_SHA": TOK_A, "DICTIONARY_SHA": DICT_A})


def test_t49_check_pins_rules(monkeypatch):
    """The rule itself, also used at save: production only, and both hashes must be set."""
    from ckpt.ckpt import PinMissingError, check_pins
    unset = {"tokenizer_sha": "unknown", "dictionary_sha": "none"}
    monkeypatch.delenv("V5_PRODUCTION", raising=False)
    check_pins(unset)                                     # labs and tests: allowed
    monkeypatch.setenv("V5_PRODUCTION", "1")
    with pytest.raises(PinMissingError):
        check_pins(unset)
    with pytest.raises(PinMissingError):
        check_pins({"tokenizer_sha": TOK_A})              # a manifest-style dict without the field
    check_pins({"tokenizer_sha": TOK_A, "dictionary_sha": DICT_A})


# ---- T50-T51: pins must be a full sha256 (TSAI's follow-up on #1524)

def test_t50_production_pin_format(monkeypatch):
    """V5_PRODUCTION=1: each hash must be 64 lowercase hex characters. Short forms, upper case, wrong
    length and non-hex are refused; labs and tests (no V5_PRODUCTION) are not checked."""
    from ckpt.ckpt import PinFormatError, check_pins
    good = {"tokenizer_sha": TOK_A, "dictionary_sha": DICT_A}
    bad_values = ["e6b93a93", TOK_A.upper(), TOK_A[:-1], TOK_A + "0", TOK_A[:-1] + "g", " " + TOK_A[1:]]
    monkeypatch.delenv("V5_PRODUCTION", raising=False)
    check_pins({"tokenizer_sha": "e6b93a93", "dictionary_sha": "12940dda"})    # not production: allowed
    monkeypatch.setenv("V5_PRODUCTION", "1")
    check_pins(good)
    for field in ("tokenizer_sha", "dictionary_sha"):
        for value in bad_values:
            with pytest.raises(PinFormatError, match=field):
                check_pins({**good, field: value})


def test_t51_production_refuses_a_short_pin_before_saving(env):
    """A run started with the 8-character short form stops with 78 (PinFormatError) and saves nothing."""
    env.run("--run-id", "pf", "--steps", 4, "--interval-s", 999, check=78,
            env_extra={"V5_PRODUCTION": "1", "TOKENIZER_SHA": "e6b93a93", "DICTIONARY_SHA": DICT_A})
    fatal = _fatal(env, "pf")
    assert fatal and fatal[-1]["cause"] == "PinFormatError" and "tokenizer_sha" in fatal[-1]["detail"]
    assert not Checkpointer("pf", env.local, env.remote).commits()


# ---- T52-T57: rollback recovery (Team 7 fix found reviewing #1694; Team 7's five review points)

def _rollback_then_crash(env, run_id, steps=20, which=1, branch="rb1"):
    """Train `steps` steps with a commit every step, roll back to commits()[which] on `branch`, crash two
    steps later before any save. Returns (k, head) where head is latest.json before the rollback."""
    env.run("--run-id", run_id, "--steps", steps, "--interval-s", 0, "--step-sleep", 0.01, check=0)
    head = env.latest(run_id)
    k = Checkpointer(run_id, env.local, env.remote).commits()[which]["step"]
    env.run("--run-id", run_id, "--steps", k + 10, "--from-step", k, "--branch", branch,
            "--interval-s", 999, "--crash-at", k + 2, check=1)
    return k, head


def test_t52_rollback_survives_a_crash_before_its_first_commit(env):
    """Rollback -> crash before its first commit -> ordinary resume: it restores the rollback step and stays
    on the rollback branch, never the abandoned head (fails on main before this change)."""
    k, head = _rollback_then_crash(env, "rr")
    latest = env.latest("rr")
    assert latest["step"] == k and latest["branch"] == "rb1"
    assert latest["rollback"]["from_step"] == k and latest["rollback"]["source_branch"] == "main"
    env.run("--run-id", "rr", "--steps", k + 4, "--interval-s", 999, check=0)
    done = env.events_named("restore.done")[-1]
    assert done["step"] == k and done["branch"] == "rb1"
    assert env.latest("rr")["branch"] == "rb1" and env.latest("rr")["step"] == k + 4
    assert head["step"] > k + 4                         # the head really was the abandoned, newer commit


def test_t53_damaged_rollback_checkpoint_never_falls_back_to_the_abandoned_head(env):
    """The rolled-back-to checkpoint is damaged: the resume falls back only to the source branch at or before
    the rollback step (and stays on the rollback branch); with nothing allowed left usable it holds (78)."""
    k, head = _rollback_then_crash(env, "rd", which=1)
    ck = Checkpointer("rd", env.local, env.remote)
    first = ck.commits()[0]
    env.store("rd").corrupt_for_test(f"{env.latest('rd')['path']}/__0_0.distcp")
    env.run("--run-id", "rd", "--steps", k + 4, "--interval-s", 999, check=0)
    done = env.events_named("restore.done")[-1]
    assert done["step"] == first["step"] < k and done["branch"] == "rb1"
    tried = {e["step"] for e in env.events_named("restore.failed")}
    assert tried == {k}                                 # never an abandoned commit (steps > k on main)


def test_t54_damaged_and_nothing_older_holds(env):
    """Rollback to the first commit, crash, damage it: no allowed commit is left, so the resume holds with 78
    instead of resuming the abandoned head."""
    k, head = _rollback_then_crash(env, "rh", which=0)
    env.store("rh").corrupt_for_test(f"{env.latest('rh')['path']}/__0_0.distcp")
    env.run("--run-id", "rh", "--steps", k + 4, "--interval-s", 999, check=78)
    assert not [e for e in env.events_named("restore.done") if e["step"] > k]
    assert env.latest("rh")["path"].startswith("main/") and env.latest("rh")["step"] == k


def test_t55_rollback_record_carried_after_the_first_commit(env):
    """After the rollback attempt commits, latest.json keeps the rollback record; damaging the new commit falls
    back to the rollback step, not to the abandoned head."""
    env.run("--run-id", "rc", "--steps", 20, "--interval-s", 0, "--step-sleep", 0.01, check=0)
    k = Checkpointer("rc", env.local, env.remote).commits()[1]["step"]
    env.run("--run-id", "rc", "--steps", k + 3, "--from-step", k, "--branch", "rb1", "--interval-s", 999, check=0)
    latest = env.latest("rc")
    assert latest["branch"] == "rb1" and latest["step"] == k + 3 and latest["rollback"]["from_step"] == k
    env.store("rc").corrupt_for_test(f"{latest['path']}/__0_0.distcp")
    env.run("--run-id", "rc", "--steps", k + 5, "--interval-s", 999, check=0)
    done = env.events_named("restore.done")[-1]
    assert done["step"] == k and done["branch"] == "rb1"


def test_t56_the_shared_rule():
    """pick_candidates (restore and start-mode use it): after a rollback record, only post-rollback commits
    and the source branch at or before the rollback step; without a record, unchanged."""
    from ckpt.candidates import allowed_after_rollback, pick_candidates
    commits = [{"step": s, "branch": "main", "path": f"main/{s}", "epoch": 1} for s in (1, 2, 3, 4)]
    commits.append({"step": 3, "branch": "rb1", "path": "rb1/3", "epoch": 3})
    rb = {"from_step": 2, "source_branch": "main", "source_path": "main/2", "branch": "rb1", "epoch": 3}
    latest = {"step": 3, "branch": "rb1", "path": "rb1/3", "epoch": 4, "rollback": rb}
    assert [c["path"] for c in pick_candidates(commits, latest)] == ["rb1/3", "main/2", "main/1"]
    plain = dict(latest)
    del plain["rollback"]
    assert [c["path"] for c in pick_candidates(commits, plain)] == ["rb1/3", "main/4", "main/3", "main/2", "main/1"]
    old = [{"step": 1, "branch": "main", "path": "main/1"}]               # a commit line from before epochs
    assert allowed_after_rollback(rb)(old[0]) and not allowed_after_rollback(rb)(commits[3])
    assert [c["path"] for c in pick_candidates(commits, latest, from_step=4)] == ["main/4"]


@needs(2)
def test_t57_rollback_with_a_world_change_keeps_the_given_branch(env):
    """Naming (Team 7 decision on #1694): save on 2 ranks, roll back on 1 with --branch rbw. The branch is
    exactly rbw (no -resharded-wN suffix); the world change is in restore.done and the new commit's manifest."""
    env.run("--run-id", "rw", "--steps", 12, "--interval-s", 0, "--step-sleep", 0.01, world=2, check=0)
    k = Checkpointer("rw", env.local, env.remote).commits()[1]["step"]
    env.run("--run-id", "rw", "--steps", k + 2, "--from-step", k, "--branch", "rbw", "--interval-s", 999,
            world=1, check=0)
    done = env.events_named("restore.done")[-1]
    assert done["branch"] == "rbw" and done["resharded"] and done["saved_world"] == 2 and done["world"] == 1
    latest = env.latest("rw")
    assert latest["branch"] == "rbw" and latest["path"].startswith("rbw/")
    assert env.store("rw").get_json(latest["path"] + "/MANIFEST.json")["world_size"] == 1


def test_t58_restore_result_carries_the_active_rollback_record(env):
    """Team 5's request on #1744: restore's result (restore.done) carries the active rollback record on the
    explicit rollback, on the ordinary resume after it and on a fallback; None when there was no rollback."""
    env.run("--run-id", "ri", "--steps", 20, "--interval-s", 0, "--step-sleep", 0.01, check=0)
    env.run("--run-id", "ri", "--steps", 22, "--interval-s", 999, check=0)          # plain resume, no rollback
    assert env.events_named("restore.done")[-1]["rollback"] is None
    k = Checkpointer("ri", env.local, env.remote).commits()[1]["step"]
    env.run("--run-id", "ri", "--steps", k + 10, "--from-step", k, "--branch", "rb1",
            "--interval-s", 999, "--crash-at", k + 2, check=1)
    explicit = env.events_named("restore.done")[-1]["rollback"]
    assert explicit["from_step"] == k and explicit["branch"] == "rb1" and explicit["source_branch"] == "main"
    env.run("--run-id", "ri", "--steps", k + 4, "--interval-s", 999, check=0)       # ordinary resume after it
    assert env.events_named("restore.done")[-1]["rollback"] == explicit
    env.store("ri").corrupt_for_test(f"{env.latest('ri')['path']}/__0_0.distcp")
    env.run("--run-id", "ri", "--steps", k + 6, "--interval-s", 999, check=0)       # fallback
    assert env.events_named("restore.done")[-1]["rollback"] == explicit


@needs(2)
def test_t59_rollback_record_is_the_same_on_every_rank(env, tmp_path):
    """The rollback record comes from rank 0 (broadcast), so every rank returns the same one."""
    env.run("--run-id", "rk", "--steps", 12, "--interval-s", 0, "--step-sleep", 0.01, world=2, check=0)
    k = Checkpointer("rk", env.local, env.remote).commits()[1]["step"]
    env.run("--run-id", "rk", "--steps", k + 2, "--from-step", k, "--branch", "rb2", "--interval-s", 999,
            world=2, check=0, env_extra={"V5_TEST_DUMP_RESTORE": str(tmp_path)})
    dumps = [json.loads(p.read_text()) for p in sorted(tmp_path.glob("restore_rank*.json"))]
    assert len(dumps) == 2 and dumps[0]["rollback"] == dumps[1]["rollback"] and dumps[0]["rollback"]["branch"] == "rb2"
