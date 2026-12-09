"""Tests of cleaner v1.3 (spec_v1_3/clean.py): keys masked on every pack (DA-E3-005), unknown packs refused, six packs registered, the pin.

Keys are built at run time from pieces, so no key sits in the repository.
Run: python -m pytest teams/01-data-a/spec_v1_3/tests -q
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import re
import sys
from pathlib import Path

import pytest

TEAM = Path(__file__).resolve().parents[2]
REPO = TEAM.parents[1]
V13 = TEAM / "spec_v1_3"
V12 = TEAM / "spec_v1_1"
SIX = ["cadj-notebooks", "cadj-stackexchange", "ind-ml-fw2", "ind-or-fw2", "ind-ta-fw2", "ind-ta-sangraha-s"]
V12_PIN = "d2fc1ee5182a92e124e340a35e6dac136f46a35211a3090a0a558c35be11e6b0"
V13_PIN = "5136c82d1fdd663fcbe40dea96f7fa641acde2c9b45df4e9107fc5ed22d9a45a"  # frozen R6 cleaner v1.3; pin of the corpus-v1 v1.3 run of record


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_builder():
    spec = importlib.util.spec_from_file_location("build_clean_v13", V13 / "build" / "build_clean.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def c():
    return load(V13 / "clean.py", "clean_v13")


@pytest.fixture(scope="module")
def old():
    return load(V12 / "clean.py", "clean_v12")


# A PEM body is 64-character lines of base64. A short made-up body would be left by a rule that drops short lines (DB-H3-001 on ind-sa-fw2
# removes Latin lines of 25 characters or more), which a real key's lines are not.
PEM_LINE = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC" + "Abc123XyZ789QrStUvWxYz0123456789"
PEM_BODY = "\n".join([PEM_LINE] * 3)


def keys():
    """One key of each type the rule knows, each built from pieces."""
    return {
        "aws": "AK" + "IA" + "A1B2C3D4E5F6G7H8",
        "github": "gh" + "p_" + "a1B2" * 8,
        "github_pat": "github" + "_pat_" + "a1B2c3D4" * 6,
        "google": "AI" + "za" + "x" * 35,
        "sk": "s" + "k-" + "a1B2c3D4e5" * 3,
        "slack": "xo" + "xb-" + "1234567890-abcdef",
        "pem": "-----BEGIN RSA PRIVATE " + "KEY-----\n" + PEM_BODY + "\n-----END RSA PRIVATE " + "KEY-----",
        "pem_cut": "-----BEGIN PRIVATE " + "KEY-----\n" + PEM_BODY,
    }


def secret_part(name, key):
    """What must not survive: the key, or for a PEM block its body."""
    return PEM_LINE if name.startswith("pem") else key


def doc(pack, text, lang="en"):
    return {"doc_id": "d", "text": text, "url": "", "lang_label": lang, "pack_id": pack}


# --- the file and its pin ---------------------------------------------------------------------------------------------
def test_clean_py_is_what_the_builder_makes_from_the_sheet(tmp_path):
    builder = load_builder()
    out = tmp_path / "clean.py"
    with contextlib.redirect_stdout(io.StringIO()):
        builder.build(V13 / "sheets" / "specv1_3.md", out)
    assert out.read_bytes() == (V13 / "clean.py").read_bytes(), "spec_v1_3/clean.py is out of date: rebuild it from sheets/specv1_3.md"


def test_spec_v1_3_cleaner_is_frozen():
    # pipeline/clean.json pins cleaner v1.4 since the pin move (#1557, #1558); cleaner v1.3 is checked by its own frozen sha256
    assert sha256(V13 / "clean.py") == V13_PIN


def test_spec_v1_1_and_its_cleaner_are_untouched():
    assert sha256(V12 / "clean.py") == V12_PIN


def test_the_version_is_1_3(c):
    assert c.CLEANER_VERSION == "1.3"


# --- the table ----------------------------------------------------------------------------------------------------------
def test_the_table_is_the_32_packs_of_v1_2_and_the_six_new_ones(c, old):
    assert set(c._FAMILY) == set(old._FAMILY) | set(SIX) and len(c._FAMILY) == 38 and not set(SIX) & set(old._FAMILY)
    assert all(c._FAMILY[p] == old._FAMILY[p] for p in old._FAMILY)  # no pack changed family


def test_every_pack_of_the_corpus_v1_job_is_in_the_table(c):
    staged = json.loads((TEAM / "jobs" / "2026-11-19-first-training" / "staged_packs_33.json").read_text(encoding="utf-8"))
    assert len(staged) == 33 and not set(staged) - set(c._FAMILY)
    assert set(SIX) <= set(staged)  # the six the v1.2 cleaner did not know are in that job


def test_the_key_rule_covers_exactly_the_table(c):
    assert c.SCOPE["DA-E3-005"] == frozenset(c._FAMILY)


# --- unknown packs are refused ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("pack", [None, "", "no-such-pack", "EN-DCLM", "en-dclm "])
def test_clean_raises_on_a_pack_that_is_not_in_the_table(c, pack):
    with pytest.raises(c.UnknownPackError, match="not in the cleaner's table"):
        c.clean(doc(pack, "Some text."))


def test_clean_raises_without_a_pack_id(c):
    with pytest.raises(c.UnknownPackError):
        c.clean({"doc_id": "d", "text": "Some text.", "lang_label": "en"})


def test_check_packs_names_every_unknown_pack_and_accepts_the_table(c):
    c.check_packs(sorted(c._FAMILY))
    c.check_packs([])
    with pytest.raises(c.UnknownPackError, match=r"2 pack\(s\) not in the cleaner's table: aaa-pack, zzz-pack"):
        c.check_packs(["en-dclm", "zzz-pack", "aaa-pack", "zzz-pack"])


def test_the_old_cleaner_passed_these_packs_through_and_this_one_does_not(c, old):
    for pack in SIX:
        assert old.clean(doc(pack, "Some text.")) == ("keep", "Some text.")  # v1.2: unknown pack, unchanged
        assert c.clean(doc(pack, "Some text.")) == ("keep", "Some text.")    # v1.3: registered, the shared rules only
    with pytest.raises(c.UnknownPackError):
        c.clean(doc("not-registered", "Some text."))


# --- keys on every pack -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(keys()))
def test_the_key_rule_masks_each_key_type_on_every_pack(c, name):
    key = keys()[name]
    for pack in sorted(c._FAMILY):
        text = f"Some text here.\n{key}\nEnd of the document."
        action, out = c._shared_e3_005()(doc(pack, text))
        assert action == "fix" and PLACEHOLDER in out and secret_part(name, key) not in out, (pack, name)


@pytest.mark.parametrize("name", sorted(keys()))
def test_no_key_survives_clean_on_any_pack(c, name):
    """Through the whole pipeline: the key is masked, or another rule removes it or the document; it is never kept as written."""
    key = keys()[name]
    for pack in sorted(c._FAMILY):
        action, out = c.clean(doc(pack, f"Some text here.\n{key}\nEnd of the document."))
        assert action == "drop" or secret_part(name, key) not in out, (pack, name)


# --- the placeholder (TSAI, #1342): exactly the 8 bytes <SECRET>, from every rule that masks a key, on every pack ----------
PLACEHOLDER = "<SECRET>"
OLD_PLACEHOLDER = "EXAMPLE_" + "SECRET"  # what cleaner v1.3 wrote before #1342's review; it must not appear any more


def test_the_placeholder_is_the_8_bytes_secret_in_angle_brackets():
    assert PLACEHOLDER.encode("utf-8") == b"<SECRET>" and len(PLACEHOLDER.encode("utf-8")) == 8


def test_the_old_placeholder_is_written_by_no_rule():
    assert OLD_PLACEHOLDER not in (V13 / "clean.py").read_text(encoding="utf-8")
    sheet = (V13 / "sheets" / "specv1_3.md").read_text(encoding="utf-8")
    code = "\n".join(re.findall(r"```python\n(.*?)```", sheet, re.S))  # the intro and the card text name the old string; the code does not
    assert OLD_PLACEHOLDER not in code


@pytest.mark.parametrize("name", sorted(keys()))
def test_a_masked_key_is_written_as_the_placeholder_on_every_pack_through_clean(c, name):
    """A document that clean() keeps has the placeholder where the key was, and never the old string or part of the key.
    Not kept: a document another rule drops (some Indic packs and sci-finepdfs drop a text with a Latin key), and ind-sa-fw2, where DB-H3-001
    deletes a Latin line of 25 or more characters before the key rule runs, so there is nothing left to mask."""
    key = keys()[name]
    for pack in sorted(c._FAMILY):
        action, out = c.clean(doc(pack, f"Some text here.\n{key}\nEnd of the document."))
        if action == "drop":  # clean() returns the text it was given for a dropped document
            continue
        assert OLD_PLACEHOLDER not in out and secret_part(name, key) not in out, (pack, name)
        if pack != "ind-sa-fw2":
            assert out.count(PLACEHOLDER) == 1, (pack, name)
            assert out.startswith("Some text here.\n" + PLACEHOLDER) and out.endswith("End of the document."), (pack, name)


def test_every_rule_that_masks_a_key_on_a_code_pack_writes_the_placeholder(c):
    """E3-003 (seeds), E3-004 (assigned values, Pusher, Stripe, SendGrid, JWT) and the key card, inside code, through clean()."""
    contexts = {
        "assigned": 'password = "' + "a1B2c3D4e5F6g7H8i9J0" + '"\n',
        "seed": 'secret = "JBSWY3DPEHPK3PXP"\n',
        "pusher": 'x = new Pusher("' + "0123456789abcdef0123" + '")\n',
        "stripe": 'k = "' + "sk" + "_live_" + "a1B2c3D4e5F6g7H8i9" + '"\n',
        "sendgrid": 'k = "' + "SG." + "a" * 16 + "." + "b" * 16 + '"\n',
        "jwt": 't = "' + "eyJ" + "a" * 12 + ".eyJ" + "b" * 12 + "." + "c" * 12 + '"\n',
        "aws": 'k = "' + keys()["aws"] + '"\n',
    }
    for pack in sorted(p for p in c._FAMILY if p.startswith("code-")):
        for name, line in contexts.items():
            action, out = c.clean(doc(pack, "def f():\n    pass\n\n" + line + "\nx = 1\n", "code"))
            assert action != "drop" and out.count(PLACEHOLDER) == 1 and OLD_PLACEHOLDER not in out, (pack, name)


def test_the_key_rule_writes_the_placeholder_and_the_placeholder_is_not_matched_again(c):
    for name, key in keys().items():
        once = c._shared_e3_005()(doc("en-dclm", f"x\n{key}\ny"))[1]
        assert PLACEHOLDER in once and c._shared_e3_005()(doc("en-dclm", once)) == ("keep", once), name


# --- e-mail addresses (TSAI, 4 Dec 2026): every address on every pack becomes <EMAIL> -------------------------------------
EMAIL = "<EMAIL>"
AT = "@"
LIG = tuple(map(chr, range(0xFB00, 0xFB07)))
# built at run time, so that no address is in this file
ADDRESSES = {
    "personal": "john.smith" + AT + "gmail.com",
    "role": "info" + AT + "acme-corp.com",
    "support": "support" + AT + "acme-corp.com",
    "example": "user" + AT + "example.com",
    "test_domain": "a" + AT + "host.invalid",
    "noreply": "12345+bob" + AT + "users.noreply.github.com",
    "github_remote": "git" + AT + "github.com",
    "edu": "prof.lee" + AT + "mit.edu",
    "upper": "John.Smith" + AT + "Gmail.COM",
    "plus_tag": "jo.rdan+tag" + AT + "mail-room.invalid",
    "ligature_local": "o\ufb03ce" + AT + "example.org",
    "ligature_tld": "info" + AT + "helsinki.\ufb01",
    "ligature_domain": "jordan" + AT + "mail\ufb01.sub.invalid",
}


def f1_007(c, pack, text):
    return c._shared_f1_007()(doc(pack, text))


def test_the_email_rule_is_the_last_shared_card_and_covers_the_table(c):
    assert [f.__name__ for f in c._SHARED] == ["_shared_e3_005", "_shared_f1_007"]
    assert c.SCOPE["DA-F1-007"] == frozenset(c._FAMILY) and len(c._FAMILY) == 38


@pytest.mark.parametrize("name", sorted(ADDRESSES))
def test_the_email_rule_replaces_each_kind_of_address_on_every_pack(c, name):
    address = ADDRESSES[name]
    for pack in sorted(c._FAMILY):
        action, out = f1_007(c, pack, f"Some text here. Write to {address} today.\nEnd of the document.")
        assert (action, out) == ("fix", f"Some text here. Write to {EMAIL} today.\nEnd of the document."), (pack, name)


@pytest.mark.parametrize("name", sorted(ADDRESSES))
def test_no_address_survives_clean_on_any_pack(c, name):
    """Through the whole cleaner: a kept document holds <EMAIL> where the address was and never the address. A document another rule drops
    is not kept (sci-finepdfs drops this English text). On ind-sa-fw2 `DB-H3-001` deletes a Latin line of 25 or more characters, address
    and all, before this rule runs: the address is gone, with nothing to mask."""
    address = ADDRESSES[name]
    for pack in sorted(c._FAMILY):
        action, out = c.clean(doc(pack, f"Some text here. Write to {address} today.\nEnd of the document."))
        if action == "drop":
            continue
        assert address not in out, (pack, name)
        assert EMAIL in out or pack == "ind-sa-fw2", (pack, name)


def test_every_ligature_in_every_place_of_an_address_is_masked_whole(c):
    for lig in LIG:
        for address in (lig + "jordan" + AT + "mail.invalid", "jor" + lig + "dan" + AT + "mail.invalid", "jordan" + AT + "mail" + lig + ".sub.invalid",
                        "jordan" + AT + "mail." + lig, "jordan" + AT + "mail" + lig + ".sub." + lig, "jordan" + AT + "mail.i" + lig):
            for pack in ("en-dclm", "code-go", "ind-hi-fw2", "cadj-notebooks"):
                assert f1_007(c, pack, f"x {address}.") == ("fix", f"x {EMAIL}."), (pack, address)


def test_the_email_rule_keeps_text_without_an_address_and_is_idempotent(c):
    for text in ("No address here, only a user@ and an @handle and a @decorator.", "a" + AT + "b", "pkg" + AT + "1.2.3", "x" + AT + "localhost", f"already {EMAIL} here"):
        assert f1_007(c, "en-dclm", text) == ("keep", text), text
    once = f1_007(c, "en-dclm", "x " + ADDRESSES["personal"] + " y " + ADDRESSES["ligature_tld"])[1]
    assert once == f"x {EMAIL} y {EMAIL}" and f1_007(c, "en-dclm", once) == ("keep", once)


def test_the_cards_pattern_is_the_ligature_matcher_of_f1_rule():
    """The card carries its own copy of the pattern, so that harm_test.py can run it alone; this keeps the copy equal to build/f1_rule.py's."""
    module = load(V13 / "build" / "f1_rule.py", "f1_rule_for_pattern")
    sheet = (V13 / "sheets" / "specv1_3.md").read_text(encoding="utf-8")
    block = re.findall(r"```python\n(.*?)```", sheet[sheet.index("## Medicine 366"):], re.S)[0]
    ns = {}
    exec(block, ns)
    assert ns["EMAIL"].pattern == module._F1_EMAIL_WITH_LIGATURES.pattern and ns["EMAIL"].flags == module._F1_EMAIL_WITH_LIGATURES.flags


FILE_NAMES = ["logo" + AT + "2x.png", "icon" + AT + "3x.jpg", "a" + AT + "b.svg", "sprite" + AT + "2x.GIF", "x" + AT + "y.css", "pkg" + AT + "scope.js", "v" + AT + "w.json"]
COUNTRY_ADDRESSES = ["prof" + AT + "univ.edu.py", "info" + AT + "firma.rs", "name" + AT + "site.md"]  # .py, .rs and .md are country domains


@pytest.mark.parametrize("name", FILE_NAMES)
def test_a_name_that_ends_like_a_file_is_not_an_address(c, name):
    for pack in sorted(c._FAMILY):
        text = f"See {name} for the image."
        assert f1_007(c, pack, text) == ("keep", text), (pack, name)
        assert f1_007(c, pack, text + " Write to " + ADDRESSES["role"]) == ("fix", f"See {name} for the image. Write to {EMAIL}"), (pack, name)


@pytest.mark.parametrize("address", COUNTRY_ADDRESSES)
def test_an_address_in_a_country_domain_that_is_also_a_file_ending_is_masked(c, address):
    for pack in ("en-dclm", "code-python", "ind-hi-fw2", "cadj-notebooks"):
        assert f1_007(c, pack, f"x {address} y") == ("fix", f"x {EMAIL} y"), (pack, address)


def test_the_file_endings_are_those_of_the_shared_f1_without_the_country_domains():
    module = load(V13 / "build" / "f1_rule.py", "f1_rule_for_file_end")
    sheet = (V13 / "sheets" / "specv1_3.md").read_text(encoding="utf-8")
    block = re.findall(r"```python\n(.*?)```", sheet[sheet.index("## Medicine 366"):], re.S)[0]
    ns = {}
    exec(block, ns)
    ends = lambda rx: set(re.search(r"\((.*?)\)\$", rx.pattern).group(1).split("|"))
    assert ends(ns["FILE_END"]) == ends(module._F1_FILE_END) - {"md", "py", "rs"}


def test_the_email_card_standalone_accepts_any_pack_as_harm_test_runs_it():
    sheet = (V13 / "sheets" / "specv1_3.md").read_text(encoding="utf-8")
    block = re.findall(r"```python\n(.*?)```", sheet[sheet.index("## Medicine 366"):], re.S)[0]
    ns = {}
    exec(block, ns)
    assert ns["medicine"](doc("en-dclm", "x " + ADDRESSES["role"])) == ("fix", f"x {EMAIL}")
    assert ns["medicine"](doc("ind-hi-fw2", "plain")) == ("keep", "plain")


def test_an_address_and_a_key_in_one_document_are_both_masked(c):
    key = keys()["aws"]
    for pack in sorted(c._FAMILY):
        action, out = c.clean(doc(pack, f"Some text here.\n{key}\nWrite to {ADDRESSES['role']} today.\nEnd of the document."))
        if action != "drop":
            assert key not in out and ADDRESSES["role"] not in out, pack


def test_text_without_an_address_is_cleaned_as_before_on_every_pack_v1_2_knew(c, old):
    """The older F1 rules are not changed: on a text with no address, v1.2 and v1.3 give the same result (the placeholder of keys apart)."""
    texts = ["Call us on 020 7946 0958 about the 12 Baker Street office.", "Dr. A. Kumar, 14 MG Road, Bengaluru 560001, phone 98450 12345.",
             "Subscribe to our newsletter\n", "x = 1\nprint(x)  # a comment\n"]
    for pack in sorted(old._FAMILY):
        for text in texts:
            assert c.clean(doc(pack, text)) == old.clean(doc(pack, text)), (pack, text)


# --- a PEM header with no END line: mask the header and its body, keep the rest ------------------------------------------
HEADER = "-----BEGIN RSA PRIVATE " + "KEY-----"


def key_rule(c, text, pack="code-python"):
    return c._shared_e3_005()(doc(pack, text))[1]


def test_a_pem_header_named_in_code_is_masked_and_the_code_after_it_is_kept(c):
    code = f'KEY_HEADER = "{HEADER}"\n\ndef load(path):\n    return open(path).read()\n\nclass Signer:\n    pass\n'
    out = key_rule(c, code)
    assert HEADER not in out
    assert out == code.replace(HEADER, "<SECRET>")


def test_a_pem_header_with_no_end_masks_its_body_lines_and_keeps_the_text_after(c):
    text = f"before\n{HEADER}\n{PEM_BODY}\nSome text that follows the cut key.\nmore text\n"
    out = key_rule(c, text)
    assert out == "before\n<SECRET>\nSome text that follows the cut key.\nmore text\n"
    assert PEM_LINE not in out


def test_a_pem_body_with_windows_line_ends_and_indent_is_masked(c):
    body = "\r\n".join("    " + PEM_LINE for _ in range(3))
    out = key_rule(c, f"x\r\n{HEADER}\r\n{body}\r\nafter\r\n")
    assert out == "x\r\n<SECRET>\r\nafter\r\n"


def test_an_old_encrypted_pem_with_no_end_masks_its_header_lines_and_body(c):
    text = f"{HEADER}\nProc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,0123456789ABCDEF\n\n{PEM_BODY}\nafter\n"
    assert key_rule(c, text) == "<SECRET>\nafter\n"


def test_a_pem_block_with_an_end_line_is_still_replaced_whole(c):
    text = f"a\n{HEADER}\n{PEM_BODY}\n-----END RSA PRIVATE " + "KEY-----\nb\n"
    assert key_rule(c, text) == "a\n<SECRET>\nb\n"


def test_two_pem_headers_with_no_end_are_both_masked(c):
    text = f"{HEADER}\n{PEM_LINE}\nmiddle text\n{HEADER}\n{PEM_LINE}\nend\n"
    assert key_rule(c, text) == "<SECRET>\nmiddle text\n<SECRET>\nend\n"


def test_a_text_without_a_key_is_untouched_by_the_key_rule(c):
    for pack in sorted(c._FAMILY):
        assert c._shared_e3_005()(doc(pack, "A sentence with sk- and AKIA and ghp_ in words, nothing more.")) == (
            "keep", "A sentence with sk- and AKIA and ghp_ in words, nothing more.")


def test_the_key_rule_is_idempotent(c):
    for name, key in keys().items():
        once = c._shared_e3_005()(doc("en-dclm", f"x\n{key}\ny"))[1]
        assert c._shared_e3_005()(doc("en-dclm", once)) == ("keep", once), name


def test_the_key_rule_runs_last_after_the_shared_f1(c):
    assert c._SHARED == (c._shared_e3_005, c._shared_f1_007)  # the key card, then the e-mail card
    assert "DA-E3-005" in c.SCOPE and c.RULES["E3"] is not None


def test_code_packs_still_mask_with_their_own_rules(c, old):
    key = keys()["aws"]
    for pack in ("code-go", "code-python"):
        text = f"token = '{key}'\n"
        action, out = old.clean(doc(pack, text, "code"))  # v1.2 wrote EXAMPLE_SECRET; v1.3 writes <SECRET> and nothing else differs
        assert (action, out.replace(OLD_PLACEHOLDER, PLACEHOLDER)) == c.clean(doc(pack, text, "code")) and PLACEHOLDER in out.replace(OLD_PLACEHOLDER, PLACEHOLDER)


# --- nothing else changes -----------------------------------------------------------------------------------------------
def test_a_text_without_a_key_is_cleaned_as_before_on_every_pack_v1_2_knew(c, old):
    texts = ["Hello world, this is plain text.  Contact us  today ...", "Area of a circle.\n", "Subscribe to our newsletter\n",
             "x = 1\nprint(x)  # a comment\n", "Email me for details."]  # an address would now be <EMAIL>: see the e-mail tests below
    for pack in sorted(old._FAMILY):
        for text in texts:
            assert c.clean(doc(pack, text)) == old.clean(doc(pack, text)), (pack, text)


# --- registering a pack -------------------------------------------------------------------------------------------------
def test_a_pack_registered_in_the_builder_gets_the_key_rule_at_the_next_build(tmp_path):
    builder = load_builder()
    builder.NO_MEDICINE_PACKS = dict(builder.NO_MEDICINE_PACKS, **{"ind-new-pack": "indic"})
    out = tmp_path / "clean.py"
    with contextlib.redirect_stdout(io.StringIO()):
        builder.build(V13 / "sheets" / "specv1_3.md", out)
    new = load(out, "clean_extra")
    assert "ind-new-pack" in new._FAMILY and "ind-new-pack" in new.SCOPE["DA-E3-005"]
    action, text = new.clean(doc("ind-new-pack", "Some text.\n" + keys()["aws"]))
    assert action == "fix" and keys()["aws"] not in text
    with pytest.raises(new.UnknownPackError):
        new.clean(doc("another-new-pack", "Some text."))


def test_the_builder_refuses_a_shared_card_that_misses_a_pack(tmp_path):
    builder = load_builder()
    sheet = (V13 / "sheets" / "specv1_3.md").read_text(encoding="utf-8")
    assert sheet.count("\nSPEC_PACKS = EVERY_PACK\n") == 2  # the key card and the e-mail card
    narrow = tmp_path / "specv1_3.md"
    narrow.write_text(sheet.replace("\nSPEC_PACKS = EVERY_PACK\n", "\nSPEC_PACKS = {'en-dclm'}\n", 1), encoding="utf-8")  # the first: the key card
    with contextlib.redirect_stdout(io.StringIO()), pytest.raises(AssertionError, match="must cover every pack"):
        builder.build(narrow, tmp_path / "clean.py")


def test_the_key_card_standalone_accepts_any_pack_as_harm_test_runs_it():
    sheet = (V13 / "sheets" / "specv1_3.md").read_text(encoding="utf-8")
    block = re.findall(r"```python\n(.*?)```", sheet[sheet.index("## Medicine 365"):], re.S)[0]
    ns = {}
    exec(block, ns)
    key = keys()["sk"]
    assert ns["medicine"](doc("en-dclm", "x " + key)) == ("fix", "x <SECRET>")
    assert ns["medicine"](doc("ind-hi-fw2", "plain")) == ("keep", "plain")
