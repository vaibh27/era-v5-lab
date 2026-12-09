"""V4-PK-007: reusing a queue is an explicit frozen resume; a changed launch request is refused. V4-PK-010: no default pack."""
import csv
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stream_v1 as sv  # noqa: E402
import test_queue_admission_v3 as qt  # noqa: E402


class Reuse(qt.PK001Launcher):
    def build(self, **kw):
        q = self.tmp / "run" / "queue.jsonl"
        r = self.sh(HERE / "second_pack_queue.sh", self.env(QUEUE=str(q), **kw))
        return q, r

    def test_the_same_request_resumes_the_frozen_queue_and_says_what_it_holds(self):
        q, r = self.build()
        self.assertEqual(r.returncode, 0, r.stderr)
        before = (q.read_bytes(), Path(str(q) + ".admission.json").read_bytes())
        q, r2 = self.build()
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertIn("reusing", r2.stdout)
        self.assertIn("frozen queue: packs ind-hi-fw2, 3 part(s), admission ", r2.stdout)
        self.assertEqual(before, (q.read_bytes(), Path(str(q) + ".admission.json").read_bytes()))

    def test_another_pack_is_refused_not_labelled_onto_the_old_queue(self):
        q, _ = self.build()
        for pack in ("pk-nope", "ind-gu-fw2"):
            _, r = self.build(PACK=pack)
            self.assertEqual(r.returncode, 2, pack)
            self.assertIn("is not a pack of the queue in place", r.stderr)
        self.assertEqual(len(sv.read_queue(q)), 3)

    def test_a_changed_request_is_refused_and_an_explicit_frozen_resume_keeps_the_old_queue(self):
        q, _ = self.build()
        before = (q.read_bytes(), Path(str(q) + ".admission.json").read_bytes())
        _, r = self.build(MAX_PARTS="1")
        self.assertEqual(r.returncode, 2)
        self.assertIn("max_parts", r.stderr)
        self.assertIn("RESUME_FROZEN=1", r.stderr)
        _, r = self.build(MAX_PARTS="1", RESUME_FROZEN="1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("FROZEN RESUME", r.stdout)
        self.assertEqual(len(sv.read_queue(q)), 3)                                       # the frozen queue, not a rebuilt one of one part
        self.assertEqual(before, (q.read_bytes(), Path(str(q) + ".admission.json").read_bytes()))

    def test_v5_pk008_a_queue_without_a_request_record_resumes_only_with_the_explicit_override(self):
        q, _ = self.build()
        Path(str(q) + ".request.json").unlink()                                          # a queue made before the request record
        before = (q.read_bytes(), Path(str(q) + ".admission.json").read_bytes())
        _, r = self.build(MAX_PARTS="1")                                                  # and a changed limit
        self.assertEqual(r.returncode, 2)
        self.assertIn("no request record", r.stderr)
        self.assertIn("RESUME_FROZEN=1", r.stderr)
        _, r = self.build(MAX_PARTS="1", RESUME_FROZEN="1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("FROZEN RESUME", r.stdout)
        self.assertEqual(before, (q.read_bytes(), Path(str(q) + ".admission.json").read_bytes()))

    def test_current_caps_set_to_zero_are_a_changed_request_too(self):
        q, _ = self.build()
        with open(self.caps, newline="") as f:
            rows = list(csv.DictReader(f))
        with open(self.caps, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for row in rows:
                w.writerow(dict(row, cap_tokens_b="0"))
        _, r = self.build()
        self.assertEqual(r.returncode, 2)
        self.assertIn("lanes", r.stderr)
        _, r = self.build(RESUME_FROZEN="1")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_the_wrapper_has_no_default_pack(self):
        e = self.env()
        e.pop("PACK", None)
        r = subprocess.run(["bash", str(HERE / "upload" / "run_second_pack.sh")], cwd=qt.REPO, env=e, capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("PACK", r.stderr)
        self.assertNotIn("sangraha", (HERE / "upload" / "run_second_pack.sh").read_text().split("set -euo pipefail")[1].split("\n")[0:25].__str__())


if __name__ == "__main__":
    unittest.main()
