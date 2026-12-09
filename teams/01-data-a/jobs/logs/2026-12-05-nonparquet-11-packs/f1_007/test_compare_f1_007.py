"""Tests of compare_f1_007.py on two small clean-job outputs built here.

Run: python -m pytest teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/f1_007 -q
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
AT, TAG, ZWJ = "@", "<EMAIL>", chr(0x200D)
FINEWEB, NOREPLY = f"email{AT}example.com", f"12345+dev{AT}users.noreply.github.com"
EXAMPLE, RESERVED = f"git{AT}gitlab.example.com", f"user{AT}host.test"
DOCS = {  # part -> (pack, [(text as v1.4 before the narrowing leaves it, text as the narrowed v1.4 leaves it)])
    "train/en-dclm/part-00000.parquet": ("en-dclm", [
        (f"write to {TAG} or {TAG}", f"write to {FINEWEB} or {TAG}"),
        ("plain text", "plain text"),
        (f"retina logo{AT}2x.png and a{ZWJ}b", f"retina logo{AT}2x.png and a{ZWJ}b")]),
    "train/cadj-commits/part-00000.parquet": ("cadj-commits", [
        (f"Signed-off-by: Dev <{TAG}>\nclone {TAG}:a/b.git, mail {TAG}",
         f"Signed-off-by: Dev <{NOREPLY}>\nclone {EXAMPLE}:a/b.git, mail {RESERVED}")]),
    "heldout/code-python/part-00000.parquet": ("code-python", [(f"# {TAG}", f"# {TAG}"), ("y = 2", "y = 2")]),
}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cmp = load(HERE / "compare_f1_007.py", "compare_f1_007")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def write_part(root, part, pack, texts):
    path = root / part
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"doc_id": [f"d{i}" for i in range(len(texts))], "text": texts, "pack_id": [pack] * len(texts)}), path)
    stem = part[:-len(".parquet")]
    (root / f"minhash/{stem}.sig.npy").parent.mkdir(parents=True, exist_ok=True)
    (root / f"minhash/{stem}.sig.npy").write_bytes(hashlib.sha256(" ".join(texts).encode()).digest())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_run(root, after, clean_sha):
    """A clean-job output: each part with its report, MinHash JSON and a signature file, the manifest and the records."""
    manifest = []
    for part, (pack, docs) in DOCS.items():
        texts = [d[after] for d in docs]
        sha = write_part(root, part, pack, texts)
        manifest.append({"part": part, "pack_id": pack, "output_sha256": sha})
        fixes = sum(TAG in t for t in texts)
        counts = {"DA-F1-007": {"drop": 0, "error": 0, "fix": fixes, "keep": len(texts) - fixes}}
        seconds = 0.5 if after else 0.7
        write_json(root / f"reports/{part}.json", {"seconds": seconds, "rows": len(texts), "rule_counts": counts})
        write_json(root / f"minhash/{part[:-len('.parquet')]}.json", {"seconds": seconds, "cleaned_part_sha256": sha})
    write_json(root / "cleaned_manifest.json", {"parts": manifest})
    write_json(root / "job_summary.json", {"clean_sha256": clean_sha if after else "a" * 64, "manifest_sha256": "m",
                                           "input_rows": 6, "output_rows": 6, "packages": {"pyarrow": "1"},
                                           "attempts": [{"python": "3.12"}]})
    (root / "rule_counts.csv").write_text("rule_id,fix\nDA-A1-004,1\nDA-F1-007," + ("2" if after else "3") + "\n", encoding="utf-8")
    return root


def runs(tmp_path):
    clean = tmp_path / "clean.py"
    clean.write_text("# the narrowed cleaner\n", encoding="utf-8")
    digest = hashlib.sha256(clean.read_bytes()).hexdigest()
    return write_run(tmp_path / "before", 0, digest), write_run(tmp_path / "after", 1, digest), clean


def replace_part(root, part, texts):
    """Write a part again with other texts, and its sha256 in the manifest."""
    sha = write_part(root, part, DOCS[part][0], texts)
    manifest = json.loads((root / "cleaned_manifest.json").read_text(encoding="utf-8"))
    for p in manifest["parts"]:
        if p["part"] == part:
            p["output_sha256"] = sha
    write_json(root / "cleaned_manifest.json", manifest)


def failed(report):
    return sorted(name for name, ok in report["checks"].items() if not ok)


PART_CHECK = "each part: the same rows, order and columns but text; the text differs only by kept example addresses"
TAG_CHECK = "in every pack, the earlier <EMAIL> count is the narrowed one plus the addresses kept"


def test_the_card_patterns_are_read_from_the_cleaner():
    assert cmp.KEEP.search("users.noreply.github.com") and cmp.KEEP.search("example.org") and cmp.KEEP.search("host.test")
    assert not cmp.KEEP.search("test.com") and not cmp.KEEP.search("domain.com") and not cmp.KEEP.search("email.com")
    assert cmp.FILE_END.search("2x.png") and cmp.EMAIL.search(f"a {FINEWEB} b").group(2) == "example.com"


def test_remask_masks_only_the_kept_example_addresses():
    text = f"{FINEWEB}, {RESERVED}, logo{AT}2x.png, {TAG}"
    assert cmp.remask(text) == (f"{TAG}, {TAG}, logo{AT}2x.png, {TAG}", [FINEWEB, RESERVED])
    assert [cmp.kind(x) for x in (FINEWEB, NOREPLY, EXAMPLE, RESERVED)] == ["fineweb", "noreply", "example", "reserved"]


def test_two_runs_that_differ_only_by_kept_example_addresses_pass(tmp_path):
    old, new, clean = runs(tmp_path)
    report = cmp.compare(old, new, clean)
    assert failed(report) == []
    dclm, commits, code = (report["packs"][p] for p in ("en-dclm", "cadj-commits", "code-python"))
    assert (dclm["text_differs"], dclm["kept"], dclm["kept_fineweb"], dclm["tag_before"], dclm["tag_after"]) == (1, 1, 1, 2, 1)
    assert (dclm["zwj_before"], dclm["zwj_after"]) == (1, 1)
    assert (commits["text_differs"], commits["kept"], commits["tag_before"], commits["tag_after"]) == (1, 3, 3, 0)
    assert (commits["kept_noreply"], commits["kept_example"], commits["kept_reserved"]) == (1, 1, 1)
    assert (code["text_differs"], code["kept"], code["tag_before"], code["tag_after"]) == (0, 0, 1, 1)
    assert report["totals"]["kept"] == 4 and report["totals"]["text_differs"] == 2
    assert report["files"]["kinds"] == {"cleaned part, text differs": 2, "cleaned part, identical": 1, "identical": 1,
                                        "of a part whose text differs": 6, "part JSON, seconds only": 2, "record of the run": 3}
    assert report["rule_counts"] == {"only_before": ["DA-F1-007,3"], "only_after": ["DA-F1-007,2"]}


def test_a_kept_registered_look_alike_fails(tmp_path):
    old, new, clean = runs(tmp_path)
    replace_part(new, "heldout/code-python/part-00000.parquet", [f"# x{AT}test.com", "y = 2"])
    assert failed(cmp.compare(old, new, clean)) == [PART_CHECK, TAG_CHECK]


def test_a_change_beyond_kept_addresses_fails(tmp_path):
    old, new, clean = runs(tmp_path)
    replace_part(new, "train/en-dclm/part-00000.parquet",
                 [f"write to {FINEWEB} or {TAG}", "plain test", f"retina logo{AT}2x.png and a{ZWJ}b"])
    assert failed(cmp.compare(old, new, clean)) == [PART_CHECK]


def test_a_lost_joiner_fails(tmp_path):
    old, new, clean = runs(tmp_path)
    replace_part(new, "train/en-dclm/part-00000.parquet", [f"write to {FINEWEB} or {TAG}", "plain text", f"retina logo{AT}2x.png and ab"])
    assert failed(cmp.compare(old, new, clean)) == ["U+202F, ZWNJ and ZWJ counts unchanged in every pack", PART_CHECK]


def test_another_rule_s_count_that_differs_fails(tmp_path):
    old, new, clean = runs(tmp_path)
    (new / "rule_counts.csv").write_text("rule_id,fix\nDA-A1-004,2\nDA-F1-007,2\n", encoding="utf-8")
    assert failed(cmp.compare(old, new, clean)) == ["rule_counts.csv differs only in DA-F1-007's row"]


def test_another_cleaner_fails(tmp_path):
    old, new, clean = runs(tmp_path)
    clean.write_text("# another cleaner\n", encoding="utf-8")
    assert failed(cmp.compare(old, new, clean)) == ["the narrowed run's cleaner is spec_v1_4/clean.py"]


def test_a_changed_file_of_an_unchanged_part_fails(tmp_path):
    old, new, clean = runs(tmp_path)
    (new / "minhash/heldout/code-python/part-00000.sig.npy").write_bytes(b"other")
    report = cmp.compare(old, new, clean)
    assert failed(report) == ["every other file identical or explained"]
    assert report["files"]["unexplained"] == ["minhash/heldout/code-python/part-00000.sig.npy"]


def test_a_part_that_does_not_match_its_manifest_fails(tmp_path):
    old, new, clean = runs(tmp_path)
    write_part(old, "heldout/code-python/part-00000.parquet", "code-python", [f"# {TAG}", "y = 3"])
    assert "the earlier v1.4's parts match its manifest" in failed(cmp.compare(old, new, clean))


def test_main_writes_the_report_and_exits_by_the_checks(tmp_path, capsys, monkeypatch):
    old, new, clean = runs(tmp_path)
    monkeypatch.setattr(cmp, "CLEAN", clean)
    assert cmp.main([str(old), str(new), "--out", str(tmp_path / "ok.json")]) == 0
    assert json.loads((tmp_path / "ok.json").read_text(encoding="utf-8"))["totals"]["kept"] == 4
    assert "PASS U+202F, ZWNJ and ZWJ counts unchanged in every pack" in capsys.readouterr().out
    replace_part(new, "heldout/code-python/part-00000.parquet", [f"# x{AT}test.com", "y = 2"])
    assert cmp.main([str(old), str(new), "--out", str(tmp_path / "bad.json")]) == 1
