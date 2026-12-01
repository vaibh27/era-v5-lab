"""CPU checks for the Inkling 2 Mini DSpark folder: a3_stats.py reproduces the committed numbers from the committed fixed-order A3 file
(floats compared with a tolerance, not for equality), and the committed results hold numbers and hashes only (no local paths, no text fields, no token ids)."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
REL_TOL, ABS_TOL = 1e-9, 1e-12      # floats from a rerun may differ in the last digits (the sum order differs between Python versions)


def close(a, b):
    """Equal up to REL_TOL / ABS_TOL for floats; anything else (ints, strings, lists, dicts) compared recursively and exactly."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    return a == b


class DsparkResults(unittest.TestCase):
    def test_a3_stats_reproduces_the_committed_numbers(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "stats.json"
            subprocess.run([sys.executable, "-I", "-B", str(HERE / "a3_stats.py"), "--a3", str(RES / "a3_dspark_fixed_order.json"), "--out", str(out)],
                           check=True, capture_output=True, text=True)
            got = {m["mode"]: m for m in json.loads(out.read_text())["modes"]}
        want = {m["mode"]: m for m in json.loads((RES / "a3_stats.json").read_text())["modes"]}
        self.assertEqual(set(got), set(want))
        for mode, w in want.items():
            for key, value in w.items():
                if key == "mean_accepted_length_per_verify_step":
                    continue                       # from the server logs, which are not committed
                self.assertTrue(close(got[mode][key], value), (mode, key, got[mode][key], value))

    def test_headline_numbers(self):
        m = {x["mode"]: x for x in json.loads((RES / "a3_stats.json").read_text())["modes"]}
        self.assertEqual(round(m["dspark:default"]["speedup"], 2), 1.27)
        self.assertEqual(round(m["dspark:7"]["speedup"], 2), 1.05)
        self.assertLess(m["dspark:7"]["speedup_ci95"][0], 1.0)           # no clear speed-up at 7 drafted tokens
        self.assertEqual(round(m["dspark:default"]["mean_accepted_length_per_verify_step"]["mean_len_aggregate"], 2), 2.52)
        self.assertEqual(round(m["dspark:7"]["mean_accepted_length_per_verify_step"]["mean_len_aggregate"], 2), 2.97)

    def test_results_hold_no_paths_text_or_token_ids(self):
        for path in RES.glob("*.json"):
            text = path.read_text()
            for folder in ("Us" + "ers", "ho" + "me"):          # a local path such as /<folder>/<name>/...
                self.assertNotIn("/" + folder + "/", text, path.name)
        forbidden = {"top1_id", "top2_id", "chosen_id", "ids", "tokens", "content", "reasoning_content", "text", "completion_probabilities"}

        def walk(x, where):
            if isinstance(x, dict):
                for k, v in x.items():
                    self.assertNotIn(k, forbidden, f"{where}: {k}")
                    walk(v, where)
            elif isinstance(x, list):
                for v in x:
                    walk(v, where)
        for name in ("a3_dspark_fixed_order.json", "a3_counterbalanced.json", "a3_counterbalanced_stats.json", "d1_dspark_divergence.json", "a3_stats.json"):
            walk(json.loads((RES / name).read_text()), name)

    def test_d1_two_alone_runs_identical_and_two_differences(self):
        s = json.loads((RES / "d1_dspark_divergence.json").read_text())["summary"]
        self.assertEqual(s["alone_1_vs_alone_2"]["n_identical"], 20)
        self.assertEqual(s["alone_runs_bitwise_logprobs"]["prompts_with_any_logprob_difference"], 0)
        self.assertEqual(s["alone_1_vs_dspark_3"]["differing"], ["chat-02", "chat-07"])


if __name__ == "__main__":
    unittest.main()
