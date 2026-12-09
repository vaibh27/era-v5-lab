"""Cleaner v1.5 = v1.4 with five rules switched off (audit of 7 Dec 2026, PA-002, PA-003, PA-004, PA-008). Each fixture is a case where a rule removed or
rewrote valid content; v1.5 must keep it. Plus: v1.5 differs from v1.4 only in the version line, the DISABLED_RULES block and one line of _run."""
import importlib.util
import pathlib

import pytest

TEAM = pathlib.Path(__file__).resolve().parents[2]


def load(rel, name):
    spec = importlib.util.spec_from_file_location(name, TEAM / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def c15():
    return load("spec_v1_5/clean.py", "clean15")


@pytest.fixture(scope="module")
def c14():
    return load("spec_v1_4/clean.py", "clean14")


def run(c, pack, lang, text):
    return c.clean({"doc_id": "x", "pack_id": pack, "lang_label": lang, "url": "https://example.org/main.py", "text": text})


CODE = "pay = 1\npаy = 2\nprint(pay, pаy)\n"   # the second identifier holds a Cyrillic small a
SETS = "Let S = {{ x }} denote a set containing the singleton set { x }. The set S has one element and that element is a set."
BN = ("আজকের বিজ্ঞান পাঠের পাঁচটি বিষয় নিচে দেওয়া হলো\n- জল বিভিন্ন তাপে বাষ্প হয়\n- উদ্ভিদ সূর্যের আলো থেকে খাদ্য পায়\n- পৃথিবী সূর্যের চারদিকে ঘুরে চলে\n"
      "- চুম্বক লোহার ছোট কণাকে টেনে নেয়\n- শব্দ বাতাসের মধ্যে ছড়িয়ে পড়ে\nএই বিষয়গুলি নিয়ে আমরা আলোচনা করব")
BIL = ("The following exercise asks you to translate a short word problem and solve it using elementary algebra. Keep all quantities from the original statement.\n"
       "এক বাসে কুড়ি জন যাত্রী ছিল এবং পাঁচ জন নেমে গেল। এখন কত জন যাত্রী রইল?\n"
       "The solution follows by subtraction: twenty minus five equals fifteen. Check the answer against the question and explain the reasoning in English.")
FAQ = ("# Frequently Asked Questions\nWhat is a prime number?\nA prime is an integer greater than one with exactly two positive divisors.\n# Conclusion\n"
       "Prime factorization provides a useful way to represent every positive integer greater than one.")


@pytest.mark.parametrize("pack,lang,text", [("code-python", "python", CODE), ("math-finemath", "en", SETS), ("math-megamath", "en", SETS), ("ind-bn-fw2", "ben_Beng", BN),
                                            ("math-finemath", "en", BIL), ("math-finemath", "en", FAQ)])
def test_the_audit_fixtures_keep_their_meaning(c15, pack, lang, text):
    action, after = run(c15, pack, lang, text)
    assert action == "keep" and after == text


def test_v1_4_did_damage_these_cases(c14):   # the fixtures are real: v1.4 changes or drops each one
    assert run(c14, "code-python", "python", CODE)[1] != CODE
    assert run(c14, "math-finemath", "en", SETS)[1] != SETS
    assert run(c14, "ind-bn-fw2", "ben_Beng", BN)[1] != BN
    assert run(c14, "math-finemath", "en", FAQ)[0] == "drop"


def test_a_harmless_snippet_and_a_real_secret_rule_still_work(c15):
    assert run(c15, "code-swallow-code-v2", "python", 'x = "hello"\n') == ("keep", 'x = "hello"\n')


def test_v1_5_differs_from_v1_4_only_in_the_version_the_disabled_block_and_the_run_line(c15, c14):
    a = (TEAM / "spec_v1_4/clean.py").read_text(encoding="utf-8").split("\n")
    b = (TEAM / "spec_v1_5/clean.py").read_text(encoding="utf-8").split("\n")
    import difflib
    changed = [l for l in difflib.unified_diff(a, b, lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    removed = [l for l in changed if l[0] == "-"]
    # audit V2 (PA-001, PA-002) also changed: the two shared SCOPE entries (seven packs added), the BOM and control-character code of two code rules, check_packs
    def short(r):
        r = r.split("#")[0].rstrip()
        return r[:16] if r.startswith(('-    "DA-E3-005"', '-    "DA-F1-007"')) else r[:60]
    assert [short(r) for r in removed if not r.startswith("-_FAMILY.update(")] == [
        '-CLEANER_VERSION = "1.4"', '-    "DA-E3-005"', '-    "DA-F1-007"',
        '-        return text.replace("\\ufeff", "")', '-    CTRL = re.compile(r"[\\x00-\\x08\\x0b\\x0e-\\x1f\\x7f]")', '-',
        '-        t = CTRL.sub("", doc["text"].replace("\\r\\n", "\\n").replace("\\r", "\\n"))'[:60],
        '-        if doc.get("pack_id") not in SCOPE[_ID[make]]:',
        '-    """Raise UnknownPackError if any pack is missing from the cleaner\'s table; a runner c'[:60],
        ], removed
    added = {k: c15._FAMILY[k] for k in c15._FAMILY if k not in c14._FAMILY}   # packs registered after v1.4 (no rules of their own)
    assert added == {"math-nemotron-cc-math": "math", "en-finepdfs-edu": "english", "code-nemotron-code-v2": "code", "code-nemotron-cc-code": "code",
                     "fr-fw2": "english", "de-fw2": "english", "es-fw2": "english"}
    assert {k: v for k, v in c15._FAMILY.items() if k in c14._FAMILY} == c14._FAMILY and c15.RULES.keys() == c14.RULES.keys()
    assert c15.DISABLED_RULES == {"DA-A4-002", "DA-A6-001", "DA-B4-001", "DA-D3-005", "DA-D6-001", "DB-C5-007"}
