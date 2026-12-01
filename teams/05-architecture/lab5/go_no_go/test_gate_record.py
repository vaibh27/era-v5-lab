"""Tests for gate_record.py, check_request.py and the gates in run_report.py (TSAI's review of #893, 30 Nov)."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_gates as G  # noqa: E402
import check_request as R  # noqa: E402
import gate_record  # noqa: E402

TEAM = HERE.parents[1]
DRYRUN2 = TEAM / "results/dryrun2-1234"


def request(follows=None, override=None):
    lines = ["# Next stage", "", "```text", "Team:            05-architecture"]
    if follows:
        lines.append(f"Follows:         {follows}")
    if override:
        lines.append(f"Gate override:   {override}")
    return "\n".join(lines + ["```", ""])


class GatesRecord(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.run = self.tmp / "dryrun2-copy"
        shutil.copytree(DRYRUN2, self.run)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_record_matches_the_checker_and_binds_its_inputs(self):
        record = gate_record.write_gates(self.run)
        on_disk = json.loads((self.run / "gates.json").read_text(encoding="utf-8"))
        self.assertEqual(record, on_disk)
        expected = G.run_gates(type("A", (), dict(run=str(self.run), restart=None, eval=None, eval_model=None, fit=None,
                                                  team9=None, token_budget=None, wall_hours=None))(),
                               __import__("yaml").safe_load((HERE / "gates_v1.yaml").read_text(encoding="utf-8")))
        self.assertEqual([(g["gate"], g["status"], g["detail"]) for g in record["gates"]], expected)
        self.assertEqual(record["verdict"], "NO-GO")
        self.assertEqual(record["worst"], G.FAIL)                         # dry run 2's router collapse
        self.assertEqual(record["metrics_sha256"], R.sha256(self.run / "metrics.jsonl"))
        self.assertEqual(record["gates_sheet_sha256"], R.sha256(HERE / "gates_v1.yaml"))
        self.assertIn("Router evenness | FAIL", gate_record.render(record))

    def test_run_report_writes_the_gates_by_default(self):
        out = subprocess.run([sys.executable, str(TEAM / "harness/run_report.py"), str(self.run / "metrics.jsonl")],
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr[-800:])
        self.assertIn("## Gates (gates.json): **NO-GO**", out.stdout)
        self.assertTrue((self.run / "gates.json").exists())
        (self.run / "gates.json").unlink()
        out = subprocess.run([sys.executable, str(TEAM / "harness/run_report.py"), str(self.run / "metrics.jsonl"),
                              "--no-gates"], capture_output=True, text=True)
        self.assertNotIn("## Gates", out.stdout)
        self.assertFalse((self.run / "gates.json").exists())


class Request(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.run = self.tmp / "results" / "run1"
        shutil.copytree(DRYRUN2, self.run)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def all_pass(self):
        """The checker with every gate PASS (as a run that clears the sheet would; the checker itself is tested in
        test_check_gates.py). Patched for both the record and the check's fresh run."""
        real = G.run_gates
        return patch.object(G, "run_gates", lambda args, cfg: [(g, G.PASS, d) for g, _, d in real(args, cfg)])

    def test_a_request_without_a_follows_line_is_refused(self):
        """TSAI's review of #1118: leaving the line out must not skip the gate."""
        code, msg = R.check(request(), self.tmp)
        self.assertEqual(code, 1)
        self.assertIn("names no run", msg)
        self.assertEqual(R.check(request(override="lead shivman; TSAI 05 Architecture"), self.tmp)[0], 1)

    def test_a_hand_written_or_edited_record_is_refused(self):
        """TSAI's review of #1118: a gates.json with the right metrics hash but made-up results must not pass."""
        record = gate_record.write_gates(self.run)                        # dry run 2: NO-GO
        forged = dict(record, verdict="GO", worst=G.PASS, gates=[dict(g, status=G.PASS) for g in record["gates"]])
        self.assertEqual(forged["metrics_sha256"], R.sha256(self.run / "metrics.jsonl"))
        (self.run / "gates.json").write_text(json.dumps(forged), encoding="utf-8")
        code, msg = R.check(request("results/run1"), self.tmp)
        self.assertEqual(code, 1)
        self.assertIn("does not match the checker run again", msg)
        # the override does not rescue a forged record either
        self.assertEqual(R.check(request("results/run1", "lead shivman; TSAI 05 Architecture"), self.tmp)[0], 1)
        # nor does a record that only changes the verdict, or that points at another gate sheet
        for change in ({"verdict": "GO"}, {"checker_sha256": "0" * 64}, {"gates_sheet_sha256": "0" * 64}):
            (self.run / "gates.json").write_text(json.dumps(dict(record, **change)), encoding="utf-8")
            self.assertEqual(R.check(request("results/run1"), self.tmp)[0], 1, change)

    def test_no_gates_record_is_refused(self):
        code, msg = R.check(request("results/run1"), self.tmp)
        self.assertEqual(code, 1)
        self.assertIn("no gates.json", msg)

    def test_fail_or_pending_blocks_and_all_pass_goes(self):
        gate_record.write_gates(self.run)                                 # dry run 2: one FAIL, five PENDING
        code, msg = R.check(request("results/run1"), self.tmp)
        self.assertEqual(code, 1)
        self.assertIn("Router evenness: FAIL", msg)
        self.assertIn("PENDING", msg)
        with self.all_pass():
            gate_record.write_gates(self.run)
            self.assertEqual(R.check(request("results/run1"), self.tmp)[0], 0)
        # a record written while every gate passed, checked against the real checker: the fresh run differs
        self.assertEqual(R.check(request("results/run1"), self.tmp)[0], 1)

    def test_changed_metrics_make_the_record_stale(self):
        with self.all_pass():
            gate_record.write_gates(self.run)
            with open(self.run / "metrics.jsonl", "a", encoding="utf-8") as f:
                f.write('{"step": 9999, "loss": 1.0}\n')
            code, msg = R.check(request("results/run1"), self.tmp)
        self.assertEqual(code, 1)
        self.assertIn("does not match", msg)

    def test_override_needs_both_the_lead_and_tsai(self):
        gate_record.write_gates(self.run)
        for line, code in (("lead shivman; TSAI 05 Architecture, 2 Dec", 0),
                           ("lead shivman", 1), ("TSAI 05 Architecture", 1), ("lead; TSAI", 1)):
            self.assertEqual(R.check(request("results/run1", line), self.tmp)[0], code, line)

    def test_command_line(self):
        gate_record.write_gates(self.run)                                 # dry run 2: NO-GO
        req = self.tmp / "request.md"
        for text, code, words in ((request("results/run1"), 1, "Router evenness: FAIL"),
                                  (request("results/run1", "lead shivman; TSAI 05 Architecture, 2 Dec"), 0, "override"),
                                  (request(), 1, "names no run")):
            req.write_text(text, encoding="utf-8")
            out = subprocess.run([sys.executable, str(HERE / "check_request.py"), str(req), "--root", str(self.tmp)],
                                 capture_output=True, text=True)
            self.assertEqual(out.returncode, code, out.stdout + out.stderr)
            self.assertIn(words, out.stdout)


if __name__ == "__main__":
    unittest.main()
