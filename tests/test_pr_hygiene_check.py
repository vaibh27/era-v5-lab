"""Unit tests for tools/pr_hygiene_check.py. Git and file inputs are local fixtures."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import pr_hygiene_check as hygiene

LIMIT = hygiene.LIMIT
AWS = "AKIADUMMYKEY0EXAMPLE"
GPU = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


def rules(text, path):
    return [(item.rule, item.value) for item in hygiene.scan_text(path, text)]


def git(repo, *args):
    env = os.environ.copy()
    env.update({
        "GIT_AUTHOR_NAME": "hygiene",
        "GIT_AUTHOR_EMAIL": "hygiene@example.com",
        "GIT_COMMITTER_NAME": "hygiene",
        "GIT_COMMITTER_EMAIL": "hygiene@example.com",
    })
    subprocess.run(["git", "-C", repo, *args], check=True, env=env, capture_output=True, text=True)


def commit_file(repo, name, text):
    path = Path(repo) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    git(repo, "add", name)
    git(repo, "commit", "-q", "-m", name)
    return subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()


class HygieneTests(unittest.TestCase):
    def test_email_positive_and_negative(self):
        self.assertEqual(rules("write ada@lab.org today", "a.py"), [("EMAIL", "ada@lab.org")])
        self.assertEqual(rules("user@example.com", "a.py"), [("EMAIL", "user@example.com")])
        self.assertEqual(rules("@pytest.fixture\nnot-an-email\nuser@localhost\n", "a.py"), [])

    def test_personal_paths_linux_windows_wsl_and_colab(self):
        self.assertEqual(rules("bin /home/ada/proj", "a.py")[0][1], "/home/ada/proj")
        self.assertEqual(rules("src /Users/ada/proj", "a.py")[0][1], "/Users/ada/proj")
        self.assertEqual(rules(r"src C:\Users\ada\proj", "a.py")[0][1], r"C:\Users\ada\proj")
        self.assertEqual(rules("src C:/Users/ada/proj", "a.py")[0][1], "C:/Users/ada/proj")
        self.assertIn(("PERSONAL_PATH", "/mnt/c/Users/ada/Downloads"), rules(
            "p /mnt/c/Users/ada/Downloads", "a.json"))
        self.assertEqual(rules("store /content/store", "a.json")[0][1], "/content/store")
        clean = "https://example.com/home/datasets\nhttps://example.com/content/page\n"
        self.assertEqual(rules(clean, "a.md"), [])

    def test_temp_paths_json_and_markdown_only(self):
        self.assertEqual(rules('{"out": "/tmp/job"}', "run.json"), [("TEMP_PATH", "/tmp/job")])
        self.assertEqual(rules("see /private/tmp/job", "note.md"), [("TEMP_PATH", "/private/tmp/job")])
        self.assertEqual(rules(r"read C:\tmp\flores", "note.md"), [("TEMP_PATH", r"C:\tmp\flores")])
        self.assertEqual(rules("see /tmp/job and /temporary", "code.py"), [])
        self.assertEqual(rules('{"p": "/temporary"}', "run.json"), [])

    def test_gpu_uuid_and_hostname(self):
        self.assertEqual(rules(f"uuid {GPU}", "a.json"), [("GPU_UUID", GPU)])
        self.assertEqual(rules("GPU-0 GPU-memory", "a.json"), [])
        self.assertEqual(rules("hostname=build-box", "a.log"), [("HOSTNAME", "build-box")])
        self.assertEqual(rules("hostname: gpu.cluster.local", "a.log"), [("HOSTNAME", "gpu.cluster.local")])
        self.assertEqual(rules(
            "see the hostname later\nhostname: 10.0.0.5\nhostname: https://logs.example.com\n",
            "a.log"), [])

    def test_secrets_on_the_whole_file_hide_the_value(self):
        samples = [
            (AWS, "AWS key"),
            ("-----BEGIN RSA PRIVATE KEY-----", "private key"),
            ("ghp_" + "a" * 30, "GitHub token"),
            ("sk-" + "b" * 20, "API key"),
            ("xoxb-" + "c" * 10, "Slack token"),
        ]
        for secret, label in samples:
            found = rules(f"keep {secret} here", "config.txt")
            self.assertIn(("SECRET", label), found)
            self.assertNotIn(secret, [value for _, value in found])
        self.assertEqual(rules("AKIA short\nsk-short\nxoxb-short\nhf_hub\nAIzaSHORT\n", "a.txt"), [])
        hf = "hf_" + "a" * 34
        google = "AIza" + "b" * 35
        for secret, label in ((hf, "Hugging Face token"), (google, "Google API key")):
            found = rules(f"keep {secret} here", "config.txt")
            self.assertIn(("SECRET", label), found)
            self.assertNotIn(secret, [value for _, value in found])

    def test_size_threshold_and_lfs_exemption(self):
        def sized(size, lfs=False):
            return hygiene.scan_record(hygiene.Record("blob.bin", b"abc", size, lfs=lfs), {})

        self.assertEqual(sized(LIMIT - 1), [])
        self.assertEqual(sized(LIMIT), [])
        over = sized(LIMIT + 1)
        self.assertEqual(over, [hygiene.Finding("blob.bin", None, "OVERSIZE", f"{LIMIT + 1} bytes")])
        self.assertEqual(sized(LIMIT + 1, lfs=True), [])

    def test_allowlist_skips_content_not_size(self):
        allow = hygiene.load_allowlist(ROOT / "tools" / "pr_hygiene_allowlist.txt")
        fixture = ROOT / "tests" / "fixtures" / "pr_hygiene" / "intentional_email.md"
        listed = hygiene.scan_record(hygiene.Record(str(fixture.relative_to(ROOT)), fixture.read_bytes()), allow)
        self.assertEqual(listed, [])
        other = hygiene.scan_text("notes/copy.md", fixture.read_text(encoding="utf-8"))
        self.assertEqual(other[0].rule, "EMAIL")
        huge = hygiene.scan_record(
            hygiene.Record("tests/fixtures/pr_hygiene/intentional_email.md", fixture.read_bytes(), LIMIT + 1),
            allow)
        self.assertEqual([item.rule for item in huge], ["OVERSIZE"])
        wild = Path(tempfile.mkdtemp()) / "allow.txt"
        wild.write_text("notes/*\tbroad\nnotes/\tbroad\nnotes/copy.md\n", encoding="utf-8")
        self.assertEqual(hygiene.load_allowlist(wild), {})

    def test_checker_files_are_allowlisted_and_size_still_applies(self):
        allow = hygiene.load_allowlist(ROOT / "tools" / "pr_hygiene_allowlist.txt")
        sources = (
            "tools/pr_hygiene_check.py",
            "tests/test_pr_hygiene_check.py",
            "docs/pr-hygiene-examples.md",
        )
        for rel in sources:
            data = (ROOT / rel).read_bytes()
            self.assertEqual(hygiene.scan_record(hygiene.Record(rel, data), allow), [], rel)
            copy = "notes/not-allowlisted" + Path(rel).suffix
            self.assertTrue(hygiene.scan_record(hygiene.Record(copy, data), allow), rel)
            huge = hygiene.scan_record(hygiene.Record(rel, data, LIMIT + 1), allow)
            self.assertEqual([item.rule for item in huge], ["OVERSIZE"])

    def test_many_findings_one_file_and_pr_body_lines(self):
        text = f"ada@lab.org {GPU}\n/home/ada/proj\n"
        found = hygiene.scan_text("mix.txt", text)
        self.assertEqual([item.rule for item in found], ["EMAIL", "GPU_UUID", "PERSONAL_PATH"])
        body = hygiene.scan_text("PR_BODY", "hello\n\nada@lab.org\n/tmp/job\n")
        self.assertEqual([(item.line, item.rule) for item in body], [(3, "EMAIL")])

    def test_binary_empty_malformed_and_encoding(self):
        binary = hygiene.scan_record(
            hygiene.Record("raw.bin", b"\0ada@lab.org", LIMIT + 1), {})
        self.assertEqual([item.rule for item in binary], ["OVERSIZE"])
        self.assertEqual(hygiene.render(binary[0]).split(" | ")[0], "[FAIL] raw.bin:N/A")
        self.assertEqual(hygiene.scan_record(hygiene.Record("empty.txt", b""), {}), [])
        broken = hygiene.scan_record(hygiene.Record("bad.json", b'{ "out": "/tmp/out"'), {})
        self.assertEqual([item.rule for item in broken], ["TEMP_PATH"])
        odd = hygiene.scan_record(hygiene.Record("odd.txt", b"caf\xff ada@lab.org"), {})
        self.assertEqual([item.rule for item in odd], ["EMAIL"])
        self.assertEqual(hygiene.scan_record(hygiene.Record("gone.txt", missing=True), {}), [])
        self.assertEqual(hygiene.scan_record(hygiene.Record("locked.txt", unreadable=True), {}), [])

    def test_clean_input_has_no_findings(self):
        text = "\n".join([
            "https://example.com/home/datasets/details/page.html",
            "@pytest.fixture",
            "GPU-0",
            "see the hostname later",
            "hostname: 10.1.2.3",
            "the run finished",
        ])
        self.assertEqual(hygiene.scan_text("readme.md", text), [])

    def test_dummy_result_lines(self):
        pin = rules(
            '  "command": "/home/ada/venv/bin/python run.py --out /tmp/dummy-job/out.json"',
            "result.json")
        self.assertEqual(pin, [
            ("PERSONAL_PATH", "/home/ada/venv/bin/python"),
            ("TEMP_PATH", "/tmp/dummy-job/out.json"),
        ])
        note = rules(
            "- scratch: `/tmp/work`, same tree\n"
            "- Python from `/home/ada/envs/py/bin/python` on Linux.\n",
            "README.md")
        self.assertEqual(note, [
            ("TEMP_PATH", "/tmp/work"),
            ("PERSONAL_PATH", "/home/ada/envs/py/bin/python"),
        ])
        self.assertEqual(rules(
            ' "shard_root": "/Users/ada/Downloads/shards",', "proofs.json"), [
            ("PERSONAL_PATH", "/Users/ada/Downloads/shards"),
        ])
        self.assertEqual(rules(
            '  "packs_root": "/mnt/c/Users/ada/packs",', "summary.json"), [
            ("PERSONAL_PATH", "/mnt/c/Users/ada/packs"),
        ])
        self.assertEqual(rules('    "store": "/content/store",', "manifest.json"), [
            ("PERSONAL_PATH", "/content/store"),
        ])

    def test_log_masks_email_and_path(self):
        email = hygiene.render(hygiene.Finding("a.py", 1, "EMAIL", "ada@lab.org"))
        self.assertEqual(email, "[FAIL] a.py:1 | EMAIL | ***@***")
        self.assertNotIn("ada", email)
        home = hygiene.render(hygiene.Finding("a.py", 2, "PERSONAL_PATH", "/home/ada/proj"))
        self.assertEqual(home, "[FAIL] a.py:2 | PERSONAL_PATH | /home/***")
        self.assertNotIn("ada", home)
        users = hygiene.render(hygiene.Finding("a.py", 3, "PERSONAL_PATH", r"C:\Users\ada\proj"))
        self.assertEqual(users, "[FAIL] a.py:3 | PERSONAL_PATH | C:/Users/***")
        self.assertNotIn("ada", users)
        temp = hygiene.render(hygiene.Finding("a.json", 4, "TEMP_PATH", "/tmp/dummy-job/out.json"))
        self.assertEqual(temp, "[FAIL] a.json:4 | TEMP_PATH | /tmp/***")

    def test_prefix_scrub_list_is_not_a_leak(self):
        listed = 'PRIVATE_PATH_PREFIXES = ("/Users/", "/home/", "/content/", "/private/tmp/")'
        self.assertEqual(rules(listed, "collect.py"), [])
        self.assertEqual(rules(listed, "note.md"), [])
        self.assertEqual(rules('root = "/home/"', "a.py"), [("PERSONAL_PATH", "/home/")])
        leaked = rules('cmd = "/home/ada/proj --out /tmp/job"', "run.json")
        self.assertEqual([rule for rule, _ in leaked], ["PERSONAL_PATH", "TEMP_PATH"])

    def test_git_diff_scans_the_whole_modified_file(self):
        parent = ROOT / ".hygiene-test-tmp"
        parent.mkdir(exist_ok=True)
        try:
            self._git_diff_case(parent)
        finally:
            if not any(parent.iterdir()):
                parent.rmdir()

    def _git_diff_case(self, parent):
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            repo = Path(tmp)
            git(repo, "init", "-q")
            commit_file(repo, "secret.txt", f"{AWS}\nline\n")
            commit_file(repo, "quiet.txt", "ada@lab.org\n")
            base = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
            quiet = repo / "quiet.txt"
            quiet.write_text("ada@lab.org\nchanged\n", encoding="utf-8")
            git(repo, "add", "quiet.txt")
            git(repo, "commit", "-q", "-m", "edit quiet")
            head = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
            records = hygiene.records_from_git(repo, base, head)
            self.assertEqual([record.path for record in records], ["quiet.txt"])
            secret = repo / "secret.txt"
            secret.write_text(f"{AWS}\nchanged\n", encoding="utf-8")
            git(repo, "add", "secret.txt")
            git(repo, "commit", "-q", "-m", "edit secret")
            head = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
            found = hygiene.scan_records(hygiene.records_from_git(repo, base, head), {})
            self.assertIn(hygiene.Finding("secret.txt", 1, "SECRET", "AWS key"), found)
            self.assertTrue(all(AWS not in item.value for item in found))
            pointer = (
                "version https://git-lfs.github.com/spec/v1\n"
                "oid sha256:" + "ab" * 32 + "\n"
                "size 1\n"
            )
            commit_file(repo, "weights.bin", pointer)
            head = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
            lfs = [record for record in hygiene.records_from_git(repo, base, head) if record.path == "weights.bin"]
            self.assertEqual(lfs[0].lfs, True)
            big = repo / "big.bin"
            big.write_bytes(b"a" * (LIMIT + 1))
            git(repo, "add", "big.bin")
            git(repo, "commit", "-q", "-m", "big")
            head = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
            out = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "pr_hygiene_check.py"),
                 "--repo", str(repo), "--base", base, "--head", head,
                 "--allowlist", str(ROOT / "tools" / "pr_hygiene_allowlist.txt")],
                check=False, capture_output=True, text=True, env={**os.environ, "PR_BODY": "fine\nada@lab.org\n"})
            self.assertEqual(out.returncode, 1)
            self.assertIn("[FAIL] big.bin:N/A | OVERSIZE |", out.stdout)
            self.assertIn("[FAIL] PR_BODY:2 | EMAIL | ***@***", out.stdout)
            self.assertNotIn("ada@lab.org", out.stdout)
            self.assertIn("violation(s)", out.stdout)
            clean = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "pr_hygiene_check.py"),
                 "--repo", str(repo), "--base", base, "--head", base, "--body-file", str(repo / "missing-body.txt")],
                check=False, capture_output=True, text=True)
            self.assertEqual(clean.returncode, 0)
            self.assertIn("0 violation(s)", clean.stdout)


if __name__ == "__main__":
    unittest.main()
