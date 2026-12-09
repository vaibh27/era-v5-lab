"""The mixture loader on several processes through the G5 adapter (TSAI's review of #1006; #1119).

Two real processes (gloo on CPU, started with torchrun's variables) read Team 6's loader through
`mixture_source.rank_stream` on small synthetic shards (Team 6's `write_synthetic`, about 0.8M tokens):
  - the two ranks' rows are disjoint and together are the one-process global batch, step by step;
  - 2 processes stopped after 3 steps and resumed on 1 process continue with the same global batches, and give the
    same losses as a straight 1-process run, up to float summation order (and 1 -> 2 as well);
  - a batch size that does not divide by the world size is refused.
Skipped when Team 6's loader cannot be imported.
"""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest

import yaml

TEAM = Path(__file__).resolve().parents[1]
TEAM6 = TEAM.parent / "06-performance"
WORKER = TEAM / "lab5" / "loader_multiprocess" / "rank_worker.py"
sys.path.insert(0, str(TEAM / "harness"))
from week2 import mixture_source  # noqa: E402

ROWS, SEQ = 4, 64

try:
    sys.path.insert(0, str(TEAM6))
    import dataio.mixture  # noqa: F401
    HAVE_LOADER = True
except ImportError:
    HAVE_LOADER = False


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless(HAVE_LOADER, "needs Team 6's loader (teams/06-performance/dataio/mixture)")
class RanksTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.util

        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        spec = importlib.util.spec_from_file_location("mixture_proofs", TEAM6 / "jobs" / "mixture_proofs.py")
        proofs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(proofs)
        base = TEAM6 / "configs" / "mixture"
        cfg = yaml.safe_load((base / "stage1_placeholder.yaml").read_text(encoding="utf-8"))
        proofs.write_synthetic(root / "shards", cfg["shards"]["tokenizer_sha256"], int(cfg["shards"]["eos_id"]),
                               tokens_per_pack=20_000, shards_per_pack=1,
                               dictionary_sha256=cfg["shards"]["dictionary_sha256"])
        cfg["shards"] = dict(cfg["shards"], roots=[str(root / "shards")], missing="renormalise")
        cfg["runtime"]["index_cache_dir"] = None             # no cache folder on Windows (as the T1 runs)
        cfg["stages"] = [{"from_batch": 0, "seq_len": SEQ, "rows": ROWS}]
        cfg["weights"] = {"file": str(base / "weights_equal.yaml")}
        if isinstance(cfg.get("byte_table"), dict):          # Team 6's stage 1 names the indic3 folder ($G6_...):
            cfg["byte_table"] = "../../../04-ke2/results/tables/p1536-s0/raw_table_P32.npz"   # synthetic ids are p1536
        for key in ("sources_file", "byte_table"):
            if cfg.get(key):
                cfg[key] = str((base / cfg[key]).resolve())
        cls.config = root / "config.yaml"
        cls.config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def assertLoss(self, got, want):
        """Equal up to float summation order: W ranks sum the fp32 gradients in another order (about 1e-9 here)."""
        self.assertLess(abs(got - want), 1e-6 * abs(want), (got, want))

    def ranks(self, name, world, steps, resume=None):
        """Run `world` worker processes; returns their rank{r}.json, by rank."""
        out = Path(self.tmp.name) / name
        env = {k: v for k, v in os.environ.items() if k not in ("RANK", "WORLD_SIZE", "LOCAL_RANK")}
        env.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(free_port()), WORLD_SIZE=str(world),
                   PYTHONDONTWRITEBYTECODE="1")
        cmd = [sys.executable, str(WORKER), "--config", str(self.config), "--rows", str(ROWS), "--seq", str(SEQ),
               "--steps", str(steps), "--out", str(out)] + (["--resume", str(resume)] if resume else [])
        procs = [subprocess.Popen(cmd, env={**env, "RANK": str(r), "LOCAL_RANK": str(r)}, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True) for r in range(world)]
        for r, proc in enumerate(procs):
            text, _ = proc.communicate(timeout=300)
            self.assertEqual(proc.returncode, 0, f"rank {r}: {text[-2000:]}")
        return [json.loads((out / f"rank{r}.json").read_text()) for r in range(world)], out

    def test_two_ranks_split_each_global_batch(self):
        (one,), _ = self.ranks("one", 1, 4)
        two, _ = self.ranks("two", 2, 4)
        for n in range(4):
            whole = one["steps"][n]["rows"]
            r0, r1 = two[0]["steps"][n]["rows"], two[1]["steps"][n]["rows"]
            self.assertEqual((len(r0), len(r1)), (ROWS // 2, ROWS // 2))
            self.assertEqual(r0, whole[0::2])                         # rank r gets global rows [r::W]
            self.assertEqual(r1, whole[1::2])
            self.assertEqual(two[0]["steps"][n]["batch_id"], two[1]["steps"][n]["batch_id"])   # same id on all ranks
            self.assertEqual(two[0]["steps"][n]["batch_id"], one["steps"][n]["batch_id"])
            self.assertLoss(two[0]["steps"][n]["loss"], one["steps"][n]["loss"])

    def test_two_to_one_resume_continues_the_same_batches_and_losses(self):
        (straight,), _ = self.ranks("straight", 1, 6)
        first, out = self.ranks("first", 2, 3)
        (resumed,), _ = self.ranks("resumed", 1, 3, resume=out / "state.pt")
        self.assertEqual([s["batch_id"] for s in resumed["steps"]], [s["batch_id"] for s in straight["steps"][3:]])
        self.assertEqual([s["rows"] for s in resumed["steps"]], [s["rows"] for s in straight["steps"][3:]])
        losses = [s["loss"] for s in first[0]["steps"]] + [s["loss"] for s in resumed["steps"]]
        for got, want in zip(losses, [s["loss"] for s in straight["steps"]]):
            self.assertLoss(got, want)

    def test_one_to_two_resume(self):
        (straight,), _ = self.ranks("straight12", 1, 5)
        _, out = self.ranks("first12", 1, 2)
        resumed, _ = self.ranks("resumed12", 2, 3, resume=out / "state.pt")
        for n in range(3):
            self.assertEqual(resumed[0]["steps"][n]["rows"], straight["steps"][2 + n]["rows"][0::2])
            self.assertEqual(resumed[1]["steps"][n]["rows"], straight["steps"][2 + n]["rows"][1::2])
            self.assertLoss(resumed[0]["steps"][n]["loss"], straight["steps"][2 + n]["loss"])

    def test_a_batch_size_that_does_not_divide_is_refused(self):
        with self.assertRaisesRegex(ValueError, "does not divide by WORLD_SIZE 3"):
            mixture_source.rank_stream(self.config, ROWS, SEQ, 0, 3)


class DataParallelTests(unittest.TestCase):
    def test_rank_and_world_from_torchrun_variables(self):
        self.assertEqual(mixture_source.data_parallel({}), (0, 1))
        self.assertEqual(mixture_source.data_parallel({"RANK": "1", "WORLD_SIZE": "2"}), (1, 2))
        for env in ({"RANK": "2", "WORLD_SIZE": "2"}, {"RANK": "0", "WORLD_SIZE": "0"}, {"RANK": "x"}):
            with self.assertRaises(ValueError):
                mixture_source.data_parallel(env)


if __name__ == "__main__":
    unittest.main()
