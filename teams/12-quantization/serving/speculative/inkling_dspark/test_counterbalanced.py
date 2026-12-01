"""CPU checks for the counterbalanced A3: the design is a Latin square, a3_counterbalanced_stats.py gives the exact speed-up and
position effect on synthetic launches whose speeds are known, and it reproduces the committed statistics from the committed
results (floats compared with a tolerance)."""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_inkling_dspark import close

HERE = Path(__file__).resolve().parent
RES = HERE / "results"


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


RUN = load_module("run_a3_counterbalanced")
STATS = load_module("a3_counterbalanced_stats")
ROUNDS = [list(r) for r in RUN.ROUNDS]


def synthetic(base, factor, n=6, mean_len=None):
    """Launches of a made-up run: `base[mode]` tokens per second, times `factor[position]`; 100 tokens per prompt."""
    launches = []
    for r, modes in enumerate(ROUNDS, start=1):
        for pos, mode in enumerate(modes, start=1):
            tps = base[mode] * factor[pos - 1]
            per = []
            for i in range(n):
                x = dict(id=f"chat-{i:02d}" if i < n // 2 else f"reason-{i:02d}", category="chat" if i < n // 2 else "reason", generated_tokens=100,
                         predicted_ms=100 / tps * 1000, wall_s=100 / tps, text_sha256="a" * 8)
                if mode != "alone":
                    x.update(draft_n=30, draft_n_accepted=15, mean_len=mean_len or 2.5)
                per.append(x)
            launches.append(dict(round=r, position=pos, mode=mode, load_s=1.0, warmup=dict(gen_tps=tps), per_prompt=per))
    return dict(max_tokens=192, design=dict(rounds=ROUNDS, prompt_order_seed=RUN.ORDER_SEED, warmup_prompt=RUN.WARMUP_ID), launches=launches)


class Design(unittest.TestCase):
    def test_latin_square(self):
        for r in ROUNDS:
            self.assertEqual(sorted(r), sorted(RUN.MODES))
        for pos in range(3):
            self.assertEqual(sorted(r[pos] for r in ROUNDS), sorted(RUN.MODES), f"position {pos + 1}")

    def test_prompt_orders_are_seeded_permutations_that_differ_by_round(self):
        orders = [RUN.prompt_order(20, r) for r in (1, 2, 3)]
        for o in orders:
            self.assertEqual(sorted(o), list(range(20)))
        self.assertEqual(orders, [RUN.prompt_order(20, r) for r in (1, 2, 3)])
        self.assertEqual(len({tuple(o) for o in orders}), 3)

    def test_committed_run_followed_the_design(self):
        data = json.loads((RES / "a3_counterbalanced.json").read_text())
        self.assertEqual(data["design"]["rounds"], ROUNDS)
        self.assertEqual(data["design"]["prompt_order_seed"], RUN.ORDER_SEED)
        self.assertEqual(len(data["launches"]), 9)
        ids = None
        for l in data["launches"]:
            self.assertEqual(l["mode"], ROUNDS[l["round"] - 1][l["position"] - 1])
            self.assertEqual(len(l["per_prompt"]), 20)
            self.assertEqual(sorted(l["prompt_order"]), sorted(x["id"] for x in l["per_prompt"]))
            order = RUN.prompt_order(20, l["round"])
            by_pos = {x["order_in_launch"]: x["id"] for x in l["per_prompt"]}
            self.assertEqual([by_pos[k + 1] for k in range(20)], l["prompt_order"])
            self.assertEqual(sorted(order), list(range(20)))
            ids = ids or [x["id"] for x in l["per_prompt"]]
            self.assertEqual([x["id"] for x in l["per_prompt"]], ids)
            self.assertNotIn(RUN.WARMUP_ID, ids)
            self.assertNotIn("text_sha256", l["warmup"])
            self.assertTrue(all(x["finish_reason"] in ("length", "stop") for x in l["per_prompt"]))


class Statistics(unittest.TestCase):
    def test_speedups_are_exact_and_position_cancels(self):
        base = {"alone": 10.0, "dspark:default": 20.0, "dspark:7": 12.0}
        res = STATS.stats(synthetic(base, [1.0, 0.95, 0.90]))
        m = {x["mode"]: x for x in res["modes"]}
        self.assertAlmostEqual(m["dspark:default"]["speedup"], 2.0, places=12)
        self.assertAlmostEqual(m["dspark:7"]["speedup"], 1.2, places=12)
        for md in ("dspark:default", "dspark:7"):
            lo, hi = m[md]["speedup_ci95"]
            self.assertLessEqual(lo, m[md]["speedup"])                      # rounds differ by position here, so the interval has width:
            self.assertGreaterEqual(hi, m[md]["speedup"])                   # resampled rounds pair a mode with the alone run of another position
            self.assertAlmostEqual(m[md]["wall_clock_ratio_alone_over_mode"], m[md]["speedup"], places=12)
            self.assertEqual(m[md]["drafted"], 3 * 6 * 30)
            self.assertAlmostEqual(m[md]["accept_rate_per_drafted"], 0.5)
            self.assertAlmostEqual(m[md]["mean_accepted_length_per_verify_step"], 2.5)
            self.assertAlmostEqual(m[md]["drafted_per_verify_step"], 3.0)
        self.assertAlmostEqual(res["alone_pooled_gen_tps"], 10 * 3 / (1 / 1.0 + 1 / 0.95 + 1 / 0.9), places=9)

    def test_identical_rounds_and_prompts_give_a_point_interval(self):
        base = {"alone": 10.0, "dspark:default": 20.0, "dspark:7": 12.0}
        res = STATS.stats(synthetic(base, [1.0, 1.0, 1.0]))
        for e in res["modes"][1:]:
            self.assertAlmostEqual(e["speedup_ci95"][0], e["speedup"], places=9)
            self.assertAlmostEqual(e["speedup_ci95"][1], e["speedup"], places=9)
            self.assertEqual(e["speedup_by_round"], [e["speedup"]] * 3)

    def test_position_effect_is_recovered(self):
        base = {"alone": 10.0, "dspark:default": 20.0, "dspark:7": 12.0}
        res = STATS.stats(synthetic(base, [1.0, 0.95, 0.90]))
        pe = res["position_effect"]
        mean = (1.0 + 0.95 + 0.90) / 3
        for got, f in zip(pe["mean_normalised_speed"], [1.0, 0.95, 0.90]):
            self.assertAlmostEqual(got, f / mean, places=9)
        self.assertAlmostEqual(pe["ratio_3_over_1"], 0.90, places=9)
        self.assertAlmostEqual(pe["ratio_2_over_1"], 0.95, places=9)
        for per_mode in pe["per_mode_normalised_speed"]:
            self.assertEqual(sorted(per_mode), sorted(RUN.MODES))
        for x in res["round_effect"]["mean_normalised_speed"]:             # no round effect was put in
            self.assertAlmostEqual(x, 1.0, places=9)
        for md, e in res["position_effect_per_mode"].items():
            self.assertAlmostEqual(e["ratio_3_over_1"], 0.90, places=9, msg=md)

    def test_a_round_effect_is_recovered_and_position_stays_flat(self):
        base = {"alone": 10.0, "dspark:default": 20.0, "dspark:7": 12.0}
        data = synthetic(base, [1.0, 1.0, 1.0])
        scale = {1: 1.0, 2: 0.8, 3: 0.6}
        for l in data["launches"]:
            for x in l["per_prompt"]:
                x["predicted_ms"] /= scale[l["round"]]
        res = STATS.stats(data)
        for x in res["position_effect"]["mean_normalised_speed"]:
            self.assertAlmostEqual(x, 1.0, places=9)
        mean = sum(scale.values()) / 3
        for got, k in zip(res["round_effect"]["mean_normalised_speed"], (1, 2, 3)):
            self.assertAlmostEqual(got, scale[k] / mean, places=9)

    def test_same_text_counts(self):
        base = {"alone": 10.0, "dspark:default": 20.0, "dspark:7": 12.0}
        data = synthetic(base, [1.0, 1.0, 1.0])
        for l in data["launches"]:
            if l["mode"] == "dspark:7" and l["round"] == 2:
                l["per_prompt"][0]["text_sha256"] = "b" * 8
                l["per_prompt"][3]["text_sha256"] = "c" * 8
        m = {x["mode"]: x for x in STATS.stats(data)["modes"]}
        self.assertEqual(m["dspark:7"]["same_text_as_alone_by_round"], [6, 4, 6])
        self.assertEqual(m["dspark:7"]["prompts_same_text_in_every_round"], 4)
        self.assertEqual(m["dspark:default"]["same_text_as_alone_by_round"], [6, 6, 6])


class Reproduces(unittest.TestCase):
    def test_stats_reproduce_the_committed_numbers(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "stats.json"
            subprocess.run([sys.executable, "-I", "-B", str(HERE / "a3_counterbalanced_stats.py"), "--a3", str(RES / "a3_counterbalanced.json"),
                            "--fixed", str(RES / "a3_dspark_fixed_order.json"), "--out", str(out)], check=True, capture_output=True, text=True)
            got = json.loads(out.read_text())
        want = json.loads((RES / "a3_counterbalanced_stats.json").read_text())
        self.assertTrue(close(got, want))

    def test_headline_numbers(self):
        m = {x["mode"]: x for x in json.loads((RES / "a3_counterbalanced_stats.json").read_text())["modes"]}
        d, k = m["dspark:default"], m["dspark:7"]
        self.assertEqual(round(d["speedup"], 2), 1.25)
        self.assertEqual(round(k["speedup"], 2), 1.01)
        self.assertGreater(d["speedup_ci95"][0], 1.0)                       # a clear speed-up at the default draft length
        self.assertLess(k["speedup_ci95"][0], 1.0)                          # none at 7 drafted tokens: the interval holds 1
        self.assertGreater(k["speedup_ci95"][1], 1.0)
        self.assertTrue(all(x > 1.2 for x in d["speedup_by_round"]))
        self.assertEqual(d["same_text_as_alone_by_round"], [18, 18, 18])
        self.assertEqual(k["same_text_as_alone_by_round"], [17, 17, 17])
        self.assertEqual(round(d["mean_accepted_length_per_verify_step"], 2), 2.52)
        self.assertEqual(round(k["mean_accepted_length_per_verify_step"], 2), 2.97)

    def test_acceptance_and_text_equal_the_fixed_order_run_in_every_round(self):
        cb = json.loads((RES / "a3_counterbalanced.json").read_text())
        fixed = {r["mode"]: r for r in json.loads((RES / "a3_dspark_fixed_order.json").read_text())["runs"]}
        for l in cb["launches"]:
            old = {x["id"]: x for x in fixed[l["mode"]]["per_prompt"]}
            for x in l["per_prompt"]:
                self.assertEqual(x["text_sha256"], old[x["id"]]["text_sha256"], (l["round"], l["mode"], x["id"]))
                self.assertEqual((x.get("draft_n"), x.get("draft_n_accepted")), (old[x["id"]].get("draft_n"), old[x["id"]].get("draft_n_accepted")))


if __name__ == "__main__":
    unittest.main()
