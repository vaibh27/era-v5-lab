"""CPU test of public_repo.py on small folders that the test makes itself.

    python teams/11-release/release/public_repo/test_public_repo.py      # or: python -m pytest -q <this file>
"""
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import public_repo as pr  # noqa: E402

FILES = ["teams/01-a/code/x.py", "teams/01-a/jobs/log.txt", "teams/02-b/tool.py"]


def layout(**take):
    return {"teams": {t.replace("_", "-")[1:]: {"take": v} for t, v in take.items()}}


def test_only_listed_paths_go_in():
    assert pr.select(layout(t01_a=["code"], t02_b=["tool.py"]), FILES) == (
        ["teams/01-a/code/x.py", "teams/02-b/tool.py"], [])


def test_missing_path_double_path_and_missing_team_are_problems():
    assert "02-b: gone is not on main" in pr.select(layout(t01_a=["code"], t02_b=["gone"]), FILES)[1]
    assert pr.select(layout(t01_a=["code", "code/x.py"], t02_b=["tool.py"]), FILES)[1] == ["01-a: code/x.py is listed twice"]
    assert pr.select(layout(t01_a=["code"]), FILES)[1] == ["team folder without a row: 02-b"]


def test_a_longer_name_is_not_inside_a_shorter_one():
    files = ["teams/01-a/spec_v1/a.py", "teams/01-a/spec_v1_1/b.py"]
    assert pr.select(layout(t01_a=["spec_v1"]), files)[0] == ["teams/01-a/spec_v1/a.py"]


def test_empty_input_and_one_file():
    assert pr.select({"teams": {}}, []) == ([], [])
    assert pr.named_paths("") == [] and pr.outside([], set(), set()) == []
    assert pr.select(layout(t01_a=["f.py"]), ["teams/01-a/f.py"]) == (["teams/01-a/f.py"], [])


def test_paths_that_text_names():
    assert pr.named_paths("run teams/01-a/code/x.py, then teams/02-b/tool.py.") == [
        "teams/01-a/code/x.py", "teams/02-b/tool.py"]
    assert pr.outside(["teams/01-a/jobs", "teams/01-a/code", "teams/09-z/none"],
                      pr.index(FILES[:1]), pr.index(FILES)) == ["teams/01-a/jobs"]


IMPORTING = {
    "user.py": "import os, json\nimport gone, kept_mod\ntry:\n    import gone2\nexcept (ImportError, OSError):\n    pass\n"
               "try:\n    import gone3\nexcept ValueError:\n    pass\nfrom .sub import x\nimport numpy\nimport other\n"
               "def f():\n    import gone.deep\n",
    "user2.py": "# needs teams/02-b on the path\nimport other\n",
    "user3.py": "try:\n    import gone\nexcept:\n    pass\nfrom . import kept_mod, sub\n",
    "pkg_user.py": "from pkg.inner import y\n", "kept_mod.py": "", "broken.py": "def (", "R.md": "import gone\n"}
STAYS_OUT = ["teams/01-a/jobs/gone.py", "teams/01-a/jobs/gone2.py", "teams/01-a/jobs/gone3.py", "teams/01-a/code/sub.py",
             "teams/01-a/lib/pkg/__init__.py", "teams/02-b/other.py", "teams/01-a/jobs/json.py", "teams/01-a/jobs/kept_mod.py"]


def test_kept_code_that_imports_a_module_that_stays_out():
    with tempfile.TemporaryDirectory() as d:
        kept = sorted("teams/01-a/code/" + f for f in IMPORTING)
        for f in kept:
            os.makedirs(os.path.dirname(os.path.join(d, f)), exist_ok=True)
            with open(os.path.join(d, f), "w") as h:
                h.write(IMPORTING[f.rsplit("/", 1)[1]])
        assert pr.imports_out(d, kept, kept + STAYS_OUT) == [
            "teams/01-a/code/pkg_user.py line 1 imports pkg", "teams/01-a/code/user.py line 2 imports .sub, gone, gone3",
            "teams/01-a/code/user2.py line 2 imports other", "teams/01-a/code/user3.py line 5 imports .sub"]
        assert pr.imports_out(d, kept, kept) == [] and pr.imports_out(d, [], STAYS_OUT) == []
        assert pr.imports("def (") == [] and pr.imports("") == []


PKG_USERS = {"a.py": "from perfkit.regions import region\n", "b.py": "import os\nfrom perfkit.bench import run\n",
             "c.py": "from perfkit import bench, timer\n", "d.py": "import perfkit.timer\nimport perfkit\n",
             "e.py": "from perfkit.timer import EventRecorder\n"}
PKG_KEPT = ["teams/06-p/perfkit/__init__.py", "teams/06-p/perfkit/regions.py", "teams/06-p/perfkit/timer.py"]


def test_a_kept_package_does_not_hide_its_modules_that_stay_out():
    with tempfile.TemporaryDirectory() as d:
        kept = sorted("teams/06-p/code/" + f for f in PKG_USERS) + PKG_KEPT
        bench = "teams/06-p/perfkit/bench.py"
        files = kept + [bench]
        for f in files:
            os.makedirs(os.path.dirname(os.path.join(d, f)), exist_ok=True)
            with open(os.path.join(d, f), "w") as h:
                h.write(PKG_USERS.get(f.rsplit("/", 1)[1], "") if "/code/" in f else "")
        assert pr.imports_out(d, kept, files) == [
            "teams/06-p/code/b.py line 2 imports perfkit.bench", "teams/06-p/code/c.py line 1 imports perfkit.bench"]
        assert pr.imports_out(d, files, files) == []
        assert pr.imports_out(d, kept[:5], files) == [
            f"teams/06-p/code/{x}.py line {2 if x == 'b' else 1} imports perfkit" for x in "abcde"]
        assert pr.submodules("perfkit", ["region"], PKG_KEPT[:1], files) == {}
        assert pr.submodules("perfkit", ["bench", "timer"], PKG_KEPT[:1], files) == {
            "perfkit.bench": [bench], "perfkit.timer": [PKG_KEPT[2]]}


def test_scan_finds_each_kind():
    with tempfile.TemporaryDirectory() as d:
        bad = {"mail.txt": "a.person" + "@" + "mail.com", "key.txt": "one\n" + "AKIA" + "A" * 16,
               "pem.txt": "-----BEGIN " + "PRIVATE KEY-----", "home.txt": "/home" + "/someone/x",
               "link.txt": "https://x/y?X-Amz-Sig" + "nature=" + "0a" * 32,
               "ok.txt": "user" + "@" + "example.com /home/user/x"}
        for n, s in bad.items():
            with open(os.path.join(d, n), "w") as h:
                h.write(s)
        assert pr.scan(d, sorted(bad), pr.SECRETS) == {
            "access key": ["key.txt line 2"], "private key": ["pem.txt line 1"], "signed link": ["link.txt line 1"],
            "e-mail address": ["mail.txt line 1"]}
        assert pr.scan(d, sorted(bad), pr.TO_CLEAR) == {"home folder": ["home.txt line 1"]}


MODELS = ["A" "100", "H" "200", "NVIDIA " "H" "100", "GeFor" "ce R" "TX 3" "090", "R" "TX 4" "090 Ti", "Tes" "la T" "4",
          "Apple " "M" "1", "EP" "YC", "Kaggle T" "4", "p5" ".48xlarge", "Kaggle (2x T" "4)", "Kaggle (2× T" "4, float16)", "on 2\\u00d7 T" "4 for", "on an M" "1", "one L" "4", "a T" "4 (14.6 GB)", "(private, T" "4)",
          "T" "4 runtime", "M" "4 (10 cores", "GH" "200", "NVIDIA GeFor" "ce", "NVIDIA Tes" "la", "a DG" "X node",
          "Grace Hop" "per", "AMD Rade" "on", "Gau" "di 2", "TPU v" "4", "Core i" "7", "Grav" "iton3", "a Mac Stu" "dio"]
FINE = ["", "a GPU", "the CPU of one laptop", "page A1", "T4x and XL4", "a/T4", "step 100", "sha100a200", "width 300", "a licence goes with M4",
        "ADR 0001 M9", "an ARM CPU", "the core idea", "a TPU", "a Mac", "grace period", "core i/o", "the NVIDIA R" "8 rows"]
SHORT = ["speedup on T" "4:", "tests T" "4 and L" "4", "T" "4 recipe test 2", "| T" "4 | dies after", "both T" "4s", "(P" "4, floor)", '"T' '4"']
RULE = {"path": r"(^|[/_.-])kas([/_.-]|$)|kas_", "code": r"KASH" r"ead|^\s*def\s+\w*kas_"}


def test_hardware_names_are_found_and_types_are_not():
    with tempfile.TemporaryDirectory() as d:
        for i, text in enumerate(MODELS + FINE):
            with open(os.path.join(d, f"{i:02}.txt"), "w", encoding="utf-8") as h:
                h.write("one\n" + text + "\n")
        files = sorted(os.listdir(d))
        assert pr.hardware(d, files) == [f"{f} line 2" for f in files[:len(MODELS)]]


def test_a_short_model_name_is_found_unless_the_layout_lists_the_file():
    with tempfile.TemporaryDirectory() as d:
        for i, text in enumerate(SHORT + [MODELS[0]]):
            with open(os.path.join(d, f"{i}.txt"), "w") as h:
                h.write("one\n" + text + "\n")
        with open(os.path.join(d, "x.bin"), "wb") as h:
            h.write(b"\0 " + SHORT[2].encode())
        files = sorted(os.listdir(d))
        assert pr.hardware(d, files) == [f"{f} line 2" for f in files[:-1]]
        assert pr.hardware(d, files, files) == [f"{files[-2]} line 2"]  # a full name is found in a listed file too
        assert pr.hardware(d, files[-1:], ["gone.txt"]) == ["gone.txt is listed for a short word and does not go in"]
        assert pr.hardware(d, []) == []


def test_a_binary_file_with_a_hardware_name_by_chance_goes_in_only_by_name_and_sha256():
    with tempfile.TemporaryDirectory() as d:
        files = {"t.npz": b"PK\0\0" + MODELS[0].encode() + b"\0", "u.txt": ("one\n" + MODELS[0]).encode()}
        for f, data in files.items():
            with open(os.path.join(d, f), "wb") as h:
                h.write(data)
        kept, good = sorted(files), hashlib.sha256(files["t.npz"]).hexdigest()
        assert pr.hardware(d, kept) == ["t.npz line 1", "u.txt line 2"]
        assert pr.hardware(d, kept, (), {"t.npz": good}) == ["u.txt line 2"]
        assert pr.hardware(d, kept, (), {"t.npz": "0" * 64}) == ["t.npz does not have the sha256 of the layout", "u.txt line 2"]
        u = hashlib.sha256(files["u.txt"]).hexdigest()
        assert pr.hardware(d, ["u.txt"], (), {"u.txt": u}) == ["u.txt is allowed and is not a binary file"]
        assert pr.hardware(d, ["u.txt"], (), {"t.npz": good}) == ["t.npz is allowed and does not go in", "u.txt line 2"]


def test_the_files_allowed_for_a_hardware_name_by_chance_have_the_sha256_of_the_layout():
    root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(pr.__file__)), *[".."] * 4))
    with open(os.path.join(os.path.dirname(os.path.abspath(pr.__file__)), "layout.json"), encoding="utf-8") as h:
        allow = json.load(h).get("allow_hardware", {})
    for f, sha in allow.items():
        assert f.endswith(".npz"), f
        with open(os.path.join(root, f), "rb") as h:
            assert hashlib.sha256(h.read()).hexdigest() == sha, f


def test_held_back_files_are_found_by_path_and_by_code():
    with tempfile.TemporaryDirectory() as d:
        files = {"a/kas_x.py": "", "a/kas/x.md": "", "a/b.py": "x = 1\nhead = KASH" "ead()\n", "a/c.py": "def fold_kas_x():\n",
                 "a/d.md": "The text may name KASH" "ead.", "a/kasten.py": "x = 1"}
        for f, text in files.items():
            os.makedirs(os.path.dirname(os.path.join(d, f)), exist_ok=True)
            with open(os.path.join(d, f), "w") as h:
                h.write(text)
        assert pr.held_back(d, sorted(files), RULE) == ["a/b.py line 2", "a/c.py line 1", "a/kas/x.md (path)", "a/kas_x.py (path)"]
        assert pr.held_back(d, sorted(files), None) == [] and pr.held_back(d, [], RULE) == []


def test_a_large_file_goes_in_only_by_name_and_sha256():
    with tempfile.TemporaryDirectory() as d:
        sizes = {"at_limit.bin": 1_000_000, "big.bin": 1_000_001, "small.bin": 0}
        for f, n in sizes.items():
            with open(os.path.join(d, f), "wb") as h:
                h.write(b"x" * n)
        kept, good = sorted(sizes), hashlib.sha256(b"x" * 1_000_001).hexdigest()
        assert pr.large(d, kept, 1, {}) == ["big.bin is over 1 MB"]
        assert pr.large(d, kept, 1, {"big.bin": good}) == []
        assert pr.large(d, kept, 1, {"big.bin": "0" * 64}) == ["big.bin does not have the sha256 of the layout"]
        assert pr.large(d, ["small.bin"], 1, {"big.bin": good}) == ["big.bin is allowed and does not go in"]
        assert pr.large(d, [], 1, {}) == []


def test_the_allowed_tokenizer_has_the_sha256_of_the_tokenizer_release():
    root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(pr.__file__)), *[".."] * 4))
    with open(os.path.join(os.path.dirname(os.path.abspath(pr.__file__)), "layout.json"), encoding="utf-8") as h:
        allow = json.load(h)["allow_large"]
    with open(os.path.join(root, "teams/03-tokenizer/release/SHA256SUMS"), encoding="utf-8") as h:
        sums = dict(reversed(r.split()) for r in h if r.strip())
    assert list(allow) == ["teams/03-tokenizer/release/tokenizer.json"]
    assert allow["teams/03-tokenizer/release/tokenizer.json"] == sums["release/tokenizer.json"]


def test_left_out_files_and_compiled_files_stay_out():
    lay = dict(layout(t01_a=["code"]), left_out={"why": ["teams/01-a/code/y.py"]})
    files = ["teams/01-a/code/x.py", "teams/01-a/code/x.pyc", "teams/01-a/code/y.py"]
    assert pr.select(lay, files) == (["teams/01-a/code/x.py"], [])
    assert pr.select(lay, files[:1])[1] == ["left out and not on main: teams/01-a/code/y.py"]


def make_repo(d, files, left_out=(), smoke=(), commit=True):
    """A repository with one team folder, and its layout. Returns (root, layout file)."""
    root = os.path.join(d, "root")
    if not os.path.exists(root):
        subprocess.run(["git", "init", "-q", root], check=True)
    code = os.path.join(root, "teams", "01-a", "code")
    os.makedirs(code, exist_ok=True)
    for f in os.listdir(code):
        os.remove(os.path.join(code, f))
    for f, t in dict({"R.md": "read me"}, **files).items():
        with open(os.path.join(code, f), "wb") as h:
            h.write(t.encode("utf-8"))
    if commit:
        subprocess.run(["git", "-C", root, "-c", "core.autocrlf=false", "add", "-A"], check=True, capture_output=True)
        subprocess.run(["git", "-C", root, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q",
                        "--allow-empty", "-m", "t"], check=True)
    lay = {"teams": {"01-a": {"becomes": "x", "take": ["code"]}}, "max_file_mb": 5, "held_back": RULE,
           "root_files": {"README.md": "teams/01-a/code/R.md"}, "smoke": list(smoke),
           "left_out": {"why": ["teams/01-a/code/" + f for f in left_out]}}
    with open(os.path.join(d, "layout.json"), "w") as h:
        json.dump(lay, h)
    return root, os.path.join(d, "layout.json")


def run_tool(d, *args):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        code = pr.main(["--root", os.path.join(d, "root"), "--layout", os.path.join(d, "layout.json"), *args])
    return code, out.getvalue()


def test_the_exit_code_and_no_build_on_a_planted_file():
    planted = {"m.json": '{"gpu": "' + MODELS[3] + '"}', "kas_x.py": "x = 1", "big.bin": "x" * 5_000_001,
               "key.txt": "AKIA" + "A" * 16, "pem.txt": "-----BEGIN " + "PRIVATE KEY-----",
               "link.txt": "X-Amz-Sig" + "nature=" + "0a" * 32, "mail.txt": "a.person" + "@" + "mail.com"}
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "out")
        for f, t in planted.items():
            make_repo(d, {f: t})
            code, text = run_tool(d, "--out", out)
            assert code == 1 and "not built" in text and "FAIL" in text and not os.path.exists(out), f
            assert run_tool(d)[0] == 1, f
        make_repo(d, {"kas_x.py": "x = 1"}, left_out=["kas_x.py"])
        code, text = run_tool(d, "--out", out)
        assert code == 0 and "PASS" in text and os.path.exists(os.path.join(out, "SHA256SUMS"))


def test_a_kept_file_that_imports_a_left_out_file_is_listed_and_does_not_fail_the_check():
    with tempfile.TemporaryDirectory() as d:
        make_repo(d, {"x.py": "import gone\n", "gone.py": ""}, left_out=["gone.py"])
        code, text = run_tool(d, "--list")
        assert code == 0 and "kept Python files that import a module that stays out: 1\n" in text, text
        assert "teams/01-a/code/x.py line 1 imports gone" in text
        make_repo(d, {"x.py": "import gone\n", "gone.py": ""})
        assert "kept Python files that import a module that stays out: 0\n" in run_tool(d, "--list")[1]


def test_the_scrub_list_names_each_file_with_what_to_clean_and_its_line():
    files = {"hw.md": "one\nruns on " + MODELS[0] + "\n", "who.md": "x", "home.py": "p = '/home" + "/someone/x'\n",
             "kas_y.py": "x = 1", "ok.py": "a = 1\n", "arn.py": "r = 'arn:aws:iam::" + "0" * 12 + ":role/x'\n",
             "acct.md": "two\nAccountId: " + "1234" * 3 + "\n", "host.json": '{"host": "pop-' + 'os"}', "run.log": "loss 1.0\n",
             "note.md": "one\nDecided at 19:20 IST by Some Per" + "son.\n"}
    with tempfile.TemporaryDirectory() as d:
        make_repo(d, files)
        with open(os.path.join(d, "layout.json")) as h:
            lay = json.load(h)
        lay["left_out"] = {"a hardware name, until the owner team removes it": ["teams/01-a/code/hw.md"],
                           "a person's name, until the owner team removes it": ["teams/01-a/code/who.md"],
                           "held back until TSAI decides": ["teams/01-a/code/kas_y.py"]}
        with open(os.path.join(d, "layout.json"), "w") as h:
            json.dump(lay, h)
        with open(os.path.join(d, "patterns.json"), "w") as h:
            json.dump({"machine": [r"\bpop-" + "os\\b"], "names": ["Some Per" + "son"], "not_names": [], "skip_paths": []}, h)
        code, text = run_tool(d, "--scrub", os.path.join(d, "scrub.md"), "--patterns", os.path.join(d, "patterns.json"))
        scrub = pr.read(d, "scrub.md").decode("utf-8")
        assert code == 0 and "scrub list: 8 file(s)" in text, text
        for row in ("| `code/hw.md` | a hardware name | 2 |", "| `code/who.md` | a person's name | by hand |",
                    "| `code/home.py` | a home folder name | 1 |", "| `code/arn.py` | an account id or ARN, a fake account | 1 |",
                    "| `code/acct.md` | an account id or ARN | 2 |", "| `code/host.json` | a machine name | 1 |",
                    "| `code/note.md` | a person's name | 2 |", "| `code/note.md` | an IST time stamp | 2 |",
                    "| `01-a` | 1 | 2 | 1 | 2 | 1 | 1 | 1 | 1 |"):
            assert row in scrub, row
        assert "ok.py" not in scrub and "kas_y.py" not in scrub and "run.log" not in scrub
        code, text = run_tool(d, "--scrub", os.path.join(d, "scrub2.md"), "--patterns", os.path.join(d, "none.json"))
        assert code == 0 and "was not found" in pr.read(d, "scrub2.md").decode("utf-8")


def test_only_the_commit_goes_in_and_its_name_is_recorded():
    with tempfile.TemporaryDirectory() as d:
        root, _ = make_repo(d, {"x.py": "a = 1\n"})
        first = pr.commit_of(root, "HEAD")
        make_repo(d, {"x.py": "a = 2\n", "new.py": "b = 1\n"}, commit=False)
        assert run_tool(d, "--out", os.path.join(d, "one"))[0] == 0
        assert pr.read(os.path.join(d, "one"), "teams/01-a/code/x.py") == b"a = 1\n"
        assert not os.path.exists(os.path.join(d, "one", "teams/01-a/code/new.py"))
        assert pr.read(os.path.join(d, "one"), "SOURCE_COMMIT").decode().startswith(f"commit {first}\nlayout.json sha256 ")
        make_repo(d, {"x.py": "a = 3\n"})
        assert run_tool(d, "--commit", first, "--out", os.path.join(d, "two"))[0] == 0
        assert pr.read(os.path.join(d, "two"), "SHA256SUMS") == pr.read(os.path.join(d, "one"), "SHA256SUMS")
        assert b"  SOURCE_COMMIT\n" in pr.read(os.path.join(d, "two"), "SHA256SUMS")


def test_smoke():
    ok, bad = ["python", "-c", "open('made.txt', 'w')"], ["python", "-c", "raise SystemExit(3)"]
    with tempfile.TemporaryDirectory() as d:
        for n, (files, cmds, want) in enumerate((({"x.py": "a = 1"}, [ok], 0), ({"x.py": ""}, [], 0), ({"x.py": "a ="}, [ok], 1),
                                                 ({"x.py": "a = 1"}, [ok, bad], 1), ({}, [["no-such-program"]], 1))):
            make_repo(d, files, smoke=cmds)
            out = os.path.join(d, str(n))
            code, text = run_tool(d, "--out", out, "--smoke")
            assert code == want and text.strip().endswith("FAIL" if want else "PASS"), (n, text)
            assert not os.path.exists(os.path.join(out, "made.txt"))


def test_two_builds_in_two_processes_are_the_same():
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "src")
        for f in FILES + ["R.md"]:
            os.makedirs(os.path.dirname(os.path.join(src, f)), exist_ok=True)
            with open(os.path.join(src, f), "w") as h:
                h.write(f)
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import public_repo as p; "
                "p.build(sys.argv[2], sys.argv[4:], sys.argv[3], {'README.md': 'R.md'})")
        sums = []
        for out in ("one", "two"):
            subprocess.run([sys.executable, "-c", code, os.path.dirname(os.path.abspath(pr.__file__)), src,
                            os.path.join(d, out), *FILES], check=True)
            with open(os.path.join(d, out, "SHA256SUMS")) as h:
                sums.append(h.read())
        assert sums[0] == sums[1] and sums[0].count("\n") == 4 and "  README.md\n" in sums[0]
        try:
            pr.build(src, FILES, os.path.join(d, "one"), {})
        except SystemExit:
            return
        raise AssertionError("build wrote into a folder that is not empty")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for n, f in tests:
        f()
        print("pass ", n)
    print(f"{len(tests)} passed")
