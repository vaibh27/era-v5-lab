"""Tests of compare_u202f.py on two small clean-job outputs built here.

Run: python -m pytest teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/u202f -q
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
TEAM = HERE.parents[3]
NNBSP, ZWJ = chr(0x202F), chr(0x200D)
CARDS = ("DA-A1-007", "DA-A1-008", "DA-A1-009")
CARD_OF = {"en-dclm": "DA-A1-007", "sci-finepdfs": "DA-A1-009"}
DOCS = {  # part -> (pack, texts as v1.3 leaves them)
    "train/en-dclm/part-00000.parquet": ("en-dclm", [f"one{NNBSP}two", "plain text", f"a{ZWJ}b{NNBSP}c"]),
    "train/code-python/part-00000.parquet": ("code-python", [f"x = 1{NNBSP}# kept", "y = 2"]),
    "heldout/sci-finepdfs/part-00000.parquet": ("sci-finepdfs", ["no change here"]),
}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cmp = load(HERE / "compare_u202f.py", "compare_u202f")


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


def write_run(root, v14):
    """A clean-job output: each part with its report, MinHash JSON and a signature file, the manifest and the records."""
    manifest = []
    for part, (pack, texts) in DOCS.items():
        counts = {}
        if v14 and pack in cmp.CARD_PACKS:
            fixes = sum(NNBSP in t for t in texts)
            counts = {CARD_OF[pack]: {"drop": 0, "error": 0, "fix": fixes, "keep": len(texts) - fixes}}
            texts = [t.replace(NNBSP, " ") for t in texts]
        sha = write_part(root, part, pack, texts)
        manifest.append({"part": part, "pack_id": pack, "output_sha256": sha})
        seconds = 0.5 if v14 else 0.7
        write_json(root / f"reports/{part}.json", {"seconds": seconds, "rows": len(texts), "rule_counts": counts})
        write_json(root / f"minhash/{part[:-len('.parquet')]}.json", {"seconds": seconds, "cleaned_part_sha256": sha})
    write_json(root / "cleaned_manifest.json", {"parts": manifest})
    write_json(root / "job_summary.json", {"clean_sha256": "b" * 64 if v14 else "a" * 64, "manifest_sha256": "m", "input_rows": 6,
                                           "output_rows": 6, "packages": {"pyarrow": "1"}, "attempts": [{"python": "3.12"}]})
    (root / "rule_counts.csv").write_text("rule_id,fix\nDA-A1-004,1\n" + ("DA-A1-007,1\n" if v14 else ""), encoding="utf-8")
    return root


def runs(tmp_path):
    return write_run(tmp_path / "v13", False), write_run(tmp_path / "v14", True)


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


def test_the_card_packs_are_the_scopes_of_the_v1_4_cards():
    clean = load(TEAM / "spec_v1_4" / "clean.py", "clean_v14_for_compare")
    assert frozenset().union(*(clean.SCOPE[rid] for rid in CARDS)) == cmp.CARD_PACKS and cmp.CARD_IDS == CARDS


def test_two_runs_that_differ_only_by_the_cards_pass(tmp_path):
    report = cmp.compare(*runs(tmp_path))
    assert failed(report) == []
    dclm, code = report["packs"]["en-dclm"], report["packs"]["code-python"]
    assert (dclm["text_differs"], dclm["nnbsp_v13"], dclm["nnbsp_v14"], dclm["zwj_v13"], dclm["zwj_v14"]) == (2, 2, 0, 1, 1)
    assert (code["text_differs"], code["nnbsp_v13"], code["nnbsp_v14"]) == (0, 1, 1)
    assert report["files"]["kinds"] == {"cleaned part, text differs": 1, "cleaned part, identical": 2, "identical": 2,
                                        "of a part whose text differs": 3, "part JSON, seconds only": 3,
                                        "part report, seconds and the cards' counts (no fix or drop)": 1, "record of the run": 3}
    assert report["rule_counts"] == {"only_v13": [], "only_v14": ["DA-A1-007,1"]}


def test_a_card_that_fixed_a_document_of_an_unchanged_part_is_not_explained(tmp_path):
    old, new = runs(tmp_path)
    write_json(new / "reports/heldout/sci-finepdfs/part-00000.parquet.json",
               {"seconds": 0.5, "rows": 1, "rule_counts": {"DA-A1-009": {"drop": 0, "error": 0, "fix": 1, "keep": 0}}})
    report = cmp.compare(old, new)
    assert failed(report) == ["every other file identical or explained"]
    assert report["files"]["unexplained"] == ["reports/heldout/sci-finepdfs/part-00000.parquet.json"]


def test_a_change_beyond_the_mapping_fails(tmp_path):
    old, new = runs(tmp_path)
    replace_part(new, "train/en-dclm/part-00000.parquet", ["one two", "plain test", f"a{ZWJ}b c"])
    report = cmp.compare(old, new)
    assert failed(report) == ["each part: the same rows, order and columns but text; the text as the cards make it"]


def test_u202f_mapped_on_a_code_pack_fails(tmp_path):
    old, new = runs(tmp_path)
    replace_part(new, "train/code-python/part-00000.parquet", ["x = 1 # kept", "y = 2"])
    assert failed(cmp.compare(old, new)) == ["each part: the same rows, order and columns but text; the text as the cards make it",
                                            "text changes only on the English, math and science packs"]


def test_a_lost_joiner_fails(tmp_path):
    old, new = runs(tmp_path)
    replace_part(new, "train/en-dclm/part-00000.parquet", ["one two", "plain text", "ab c"])
    assert "ZWNJ and ZWJ counts unchanged in every pack" in failed(cmp.compare(old, new))


def test_a_u202f_left_on_a_card_pack_fails(tmp_path):
    old, new = runs(tmp_path)
    replace_part(new, "train/en-dclm/part-00000.parquet", [f"one{NNBSP}two", "plain text", f"a{ZWJ}b c"])
    assert "no U+202F left on the English, math and science packs" in failed(cmp.compare(old, new))


def test_a_changed_file_of_an_unchanged_part_fails(tmp_path):
    old, new = runs(tmp_path)
    (new / "minhash/train/code-python/part-00000.sig.npy").write_bytes(b"other")
    report = cmp.compare(old, new)
    assert failed(report) == ["every other file identical or explained"]
    assert report["files"]["unexplained"] == ["minhash/train/code-python/part-00000.sig.npy"]


def test_a_part_that_does_not_match_its_manifest_fails(tmp_path):
    old, new = runs(tmp_path)
    write_part(old, "heldout/sci-finepdfs/part-00000.parquet", "sci-finepdfs", ["no change here", "one more"])
    assert "v1.3's parts match its manifest" in failed(cmp.compare(old, new))


def test_part_of():
    assert cmp.part_of("minhash/train/en-dclm/part-00003.sig.npy") == "train/en-dclm/part-00003.parquet"
    assert cmp.part_of("reports/heldout/math-finemath/part-00000.parquet.json") == "heldout/math-finemath/part-00000.parquet"
    assert cmp.part_of("audit/train/en-dclm/part-00001.parquet.json") == "train/en-dclm/part-00001.parquet"
    assert cmp.part_of("train/en-dclm/part-00001.parquet") == "train/en-dclm/part-00001.parquet"
    assert cmp.part_of("job_summary.json") is None


def test_main_writes_the_report_and_exits_by_the_checks(tmp_path, capsys):
    old, new = runs(tmp_path)
    assert cmp.main([str(old), str(new), "--out", str(tmp_path / "ok.json")]) == 0
    assert json.loads((tmp_path / "ok.json").read_text(encoding="utf-8"))["packs"]["en-dclm"]["text_differs"] == 2
    assert "PASS ZWNJ and ZWJ counts unchanged in every pack" in capsys.readouterr().out
    replace_part(new, "train/en-dclm/part-00000.parquet", ["one two", "plain test", f"a{ZWJ}b c"])
    assert cmp.main([str(old), str(new), "--out", str(tmp_path / "bad.json")]) == 1
