"""Tests of compare_c1.py on small clean-job outputs built here, with stand-ins for the two cleaners and for #1463's C1RP.

Run: python -m pytest teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/c1_repair -q
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
V14 = HERE.parents[3] / "spec_v1_4" / "clean.py"
BROKEN, QUOTE, ZWJ = "\u00e2\u0080\u009d", "\u201d", "\u200d"  # a right quote read as Latin-1; the quote; a joiner
BROKEN_ZWJ = "\u00e2\u0080\u008d"  # a joiner read as Latin-1
LEFT = "\u00c2\u0085"  # a sequence with a C1 control the repair leaves: it gives U+0085, a control character

# Stand-ins: the repair turns BROKEN into QUOTE and BROKEN_ZWJ into ZWJ; the earlier cleaner drops a document that holds
# "spam" and makes "teh" "the". Each is what the real one is to the compare: a C1RP, a card and a cleaner.
C1RP = '''
REPAIRS = {"\\u00e2\\u0080\\u009d": "\\u201d", "\\u00e2\\u0080\\u008d": "\\u200d"}
def c1_repair_protected_parts(text):
    parts, rest = [], text
    while rest:
        at = min((rest.find(k), k) for k in REPAIRS if k in rest) if any(k in rest for k in REPAIRS) else (len(rest), None)
        if at[0]:
            parts.append((rest[:at[0]], None))
        if at[1] is None:
            break
        parts.append((REPAIRS[at[1]], ("cp1252", at[1])))
        rest = rest[at[0] + len(at[1]):]
    failed = [("cp1252", "\\u00c2\\u0085")] * text.count("\\u00c2\\u0085")
    return parts, failed
'''
BEFORE = '''
def clean(doc):
    if "spam" in doc["text"]:
        return ("drop", doc["text"])
    text = doc["text"].replace("teh", "the")
    return ("fix" if text != doc["text"] else "keep", text)
'''
NEW = C1RP + '''
SCOPE = {"DA-A3-003": frozenset({"en-dclm", "en-fineweb-edu", "en-nemotroncc", "en-nemotroncc-synth"}),
         "DA-A3-004": frozenset({"math-finemath", "math-megamath"})}
def _card():
    def medicine(doc):
        if doc.get("pack_id") not in SCOPE["DA-A3-003"] | SCOPE["DA-A3-004"]:
            return ("keep", doc["text"])
        out = "".join(p for p, _ in c1_repair_protected_parts(doc["text"])[0])
        return ("fix" if out != doc["text"] else "keep", out)
    return medicine
_RULE = {"DA-A3-003": _card, "DA-A3-004": _card}
'''
PARTS = {  # part -> (pack, the input documents (doc_id, text))
    "train/en-dclm/part-00000.parquet": ("en-dclm", [
        ("a", f"He said {BROKEN}yes{BROKEN} and left."), ("b", "plain teh text"), ("c", f"spam {BROKEN} here"),
        ("d", f"a {BROKEN_ZWJ} joiner and {LEFT} left"), ("e", "more plain text")]),
    "train/math-finemath/part-00000.parquet": ("math-finemath", [("m", "x = 1"), ("n", f"{LEFT} stays")]),
    "heldout/code-python/part-00000.parquet": ("code-python", [("p", f"# {BROKEN} in code"), ("q", "y = 2")]),
}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cmp = load(HERE / "compare_c1.py", "compare_c1")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def table(pack, docs):
    return pa.table({"doc_id": [d for d, _ in docs], "text": [t for _, t in docs], "pack_id": [pack] * len(docs)})


def clean_part(pack, docs, new, mods):
    """What a run of the earlier (new=False) or the new cleaner writes for a part: the kept documents in order."""
    out = []
    for doc_id, text in docs:
        doc = {"doc_id": doc_id, "text": text, "pack_id": pack}
        if new and pack in cmp.CARD_PACKS:
            doc["text"] = "".join(p for p, _ in mods["c1rp"].c1_repair_protected_parts(text)[0])
        action, got = mods["before"].clean(doc)
        if action != "drop":
            out.append((doc_id, got))
    return out


def write_run(root, new, mods, clean_sha):
    manifest = []
    for part, (pack, docs) in PARTS.items():
        kept = clean_part(pack, docs, new, mods)
        (root / part).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table(pack, kept), root / part)
        sha = hashlib.sha256((root / part).read_bytes()).hexdigest()
        manifest.append({"part": part, "pack_id": pack, "output_sha256": sha})
        counts = {"DA-E3-005": {"drop": 0, "error": 0, "fix": 0, "keep": len(kept)}}
        if new and pack in cmp.CARD_PACKS:
            rid = cmp.CARD_PACKS[pack]
            fixes = sum(any(k in t for k in (BROKEN, BROKEN_ZWJ)) for _, t in docs)
            counts[rid] = {"drop": 0, "error": 0, "fix": fixes, "keep": len(docs) - fixes}
        write_json(root / f"reports/{part}.json", {"seconds": 0.5 if new else 0.7, "rows": len(kept), "rule_counts": counts})
        write_json(root / f"minhash/{part[:-len('.parquet')]}.json", {"seconds": 0.5 if new else 0.7, "cleaned_part_sha256": sha})
    write_json(root / "cleaned_manifest.json", {"parts": manifest})
    write_json(root / "job_summary.json", {"clean_sha256": clean_sha, "manifest_sha256": "m", "input_rows": 9, "output_rows": 8,
                                           "packages": {"pyarrow": "1"}, "attempts": [{"python": "3.12"}]})
    (root / "rule_counts.csv").write_text("rule_id,fix\nDA-E3-005,0\n", encoding="utf-8")
    return root


def setup(tmp_path):
    (tmp_path / "c1rp.py").write_text(C1RP, encoding="utf-8")
    (tmp_path / "candidate_rules.py").write_text("", encoding="utf-8")  # its sha256 goes in the report
    (tmp_path / "before.py").write_text(BEFORE, encoding="utf-8")
    (tmp_path / "new.py").write_text(NEW, encoding="utf-8")
    mods = {"c1rp": load(tmp_path / "c1rp.py", "c1rp_stub"), "before": load(tmp_path / "before.py", "before_stub")}
    for part, (pack, docs) in PARTS.items():
        (tmp_path / "input" / part).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table(pack, docs), tmp_path / "input" / part)
    before_sha = hashlib.sha256((tmp_path / "before.py").read_bytes()).hexdigest()
    old = write_run(tmp_path / "old", False, mods, before_sha)
    new = write_run(tmp_path / "new", True, mods, "b" * 64)
    return old, new, mods


def run(tmp_path, old, new, *extra):
    out = tmp_path / "report.json"
    code = cmp.main([str(old), str(new), "--input", str(tmp_path / "input"), "--before-clean", str(tmp_path / "before.py"),
                     "--new-clean", str(tmp_path / "new.py"), "--c1rp", str(tmp_path / "c1rp.py"), "--out", str(out), *extra])
    return code, json.loads(out.read_text(encoding="utf-8"))


def failed(report):
    return sorted(name for name, ok in report["checks"].items() if not ok)


PART_CHECK = ("each part: the earlier run's rows, and each document with a C1 control as the earlier cleaner makes C1RP's "
              "output")


def test_the_card_packs_are_the_cleaner_s_scope():
    c = load(V14, "clean_v14_for_compare_c1")
    for rid in cmp.CARD_IDS:
        assert c.SCOPE[rid] == frozenset(p for p, r in cmp.CARD_PACKS.items() if r == rid), rid
        assert c._PIPELINES[{"DA-A3-003": "english", "DA-A3-004": "math"}[rid]][0] is c._RULE[rid], rid


def test_two_runs_that_differ_only_by_the_repair_pass_and_count_it(tmp_path):
    old, new, _ = setup(tmp_path)
    code, report = run(tmp_path, old, new)
    assert failed(report) == [] and code == 0
    dclm = report["packs"]["en-dclm"]
    assert (dclm["c1_documents"], dclm["repaired_documents"], dclm["documents_differ"]) == (3, 3, 2)
    assert (dclm["repairs_cp1252"], dclm["not_repaired"], dclm["zwj_restored"]) == (4, 1, 1)
    assert (dclm["zwj_earlier"], dclm["zwj_new"]) == (0, 1)
    assert (dclm["action keep -> fix"], dclm["action drop -> drop"]) == (2, 1)
    math, code_ = report["packs"]["math-finemath"], report["packs"]["code-python"]
    assert (math["c1_documents"], math.get("repaired_documents", 0), math.get("documents_differ", 0)) == (1, 0, 0)
    assert (code_["c1_documents"], code_.get("documents_differ", 0)) == (1, 0)
    assert report["files"]["unexplained"] == []


def test_a_changed_document_without_a_c1_control_fails(tmp_path):
    old, new, _ = setup(tmp_path)
    part = "train/en-dclm/part-00000.parquet"
    t = pq.read_table(new / part).to_pylist()
    t[1]["text"] = "plain then text"
    pq.write_table(pa.Table.from_pylist(t), new / part)
    assert PART_CHECK in failed(run(tmp_path, old, new)[1])


def test_a_repair_the_card_does_not_make_fails(tmp_path):
    old, new, _ = setup(tmp_path)
    part = "train/en-dclm/part-00000.parquet"
    t = pq.read_table(new / part).to_pylist()
    t[0]["text"] = t[0]["text"].replace(QUOTE, '"')
    pq.write_table(pa.Table.from_pylist(t), new / part)
    report = run(tmp_path, old, new)[1]
    assert PART_CHECK in failed(report)
    assert any("not the earlier cleaner's output on C1RP's output" in p for p in report["part_problems"][part])


def test_a_document_out_of_order_fails(tmp_path):
    old, new, _ = setup(tmp_path)
    part = "train/en-dclm/part-00000.parquet"
    t = pq.read_table(new / part).to_pylist()
    pq.write_table(pa.Table.from_pylist([t[1], t[0], *t[2:]]), new / part)
    report = run(tmp_path, old, new)[1]
    assert any("in order" in p for p in report["part_problems"][part])


def test_a_card_that_is_not_c1rp_fails(tmp_path):
    old, new, _ = setup(tmp_path)
    (tmp_path / "new.py").write_text(NEW.replace('return ("fix" if out', 'out = out.replace("\\u201d", "\\"")\n        return ("fix" if out'),
                                     encoding="utf-8")
    report = run(tmp_path, old, new)[1]
    assert any("the card's output is not C1RP's" in p for p in report["part_problems"]["train/en-dclm/part-00000.parquet"])


def test_a_changed_file_of_an_unchanged_part_fails(tmp_path):
    old, new, _ = setup(tmp_path)
    write_json(new / "minhash/heldout/code-python/part-00000.json", {"seconds": 0.5, "cleaned_part_sha256": "other"})
    report = run(tmp_path, old, new)[1]
    assert failed(report) == ["every other file identical or explained"]
    assert report["files"]["unexplained"] == ["minhash/heldout/code-python/part-00000.json"]


def test_another_earlier_cleaner_fails(tmp_path):
    old, new, _ = setup(tmp_path)
    (tmp_path / "before.py").write_text(BEFORE + "\n# another\n", encoding="utf-8")
    code, report = run(tmp_path, old, new)
    assert "the earlier cleaner is the earlier run's" in failed(report) and code == 1
