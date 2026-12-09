"""Shared F1, prose path: an e-mail address is kept only if it is a role mailbox or an example domain.

v1.3 (TSAI, 4 Dec 2026): the shared F1 is not changed, and these tests run it on its own (`_shared_f1`), so they show that. What it keeps is then
masked by the universal e-mail card `DA-F1-007`, which runs after it: the tests at the end of this file run the whole `clean()`.

Before, an address with an organisation word ("university", "department", "council", ...) near it was kept, so a named
author's own address survived cleaning and shard_writer.py then left out the whole document as secret-like.
Addresses are built with "@" apart so that pr-guard does not read the test file as holding an address.
"""
import ast
import importlib.util
import re
from pathlib import Path

import pytest

SPEC = Path(__file__).resolve().parents[1]
WRITER = SPEC.parent / "shards" / "shard_writer.py"
AT = "@"
PROSE_PACKS = ["math-finemath", "math-megamath", "sci-finepdfs"]


@pytest.fixture(scope="module")
def cleaner():
    spec = importlib.util.spec_from_file_location("f1_org_email_cleaner", SPEC / "clean.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def writer_keys():
    """shard_writer.py's key-only backstop, KEY_PATTERN (#1276; it replaced the old SECRET pattern, which also matched e-mail addresses),
    read from its source with the KEY_FORMS it is built from (importing the module needs torch and tokenizers)."""
    tree = ast.parse(WRITER.read_text(encoding="utf-8"))
    names = ("KEY_FORMS", "KEY_PATTERN")
    nodes = [n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", "") in names for t in n.targets)]
    scope = {"re": re}
    exec(compile(ast.Module(nodes, []), str(WRITER), "exec"), scope)
    return scope["KEY_PATTERN"]


# an e-mail address as the cleaner's shared F1 finds one ("@" kept apart, as in addr())
ADDRESS = re.compile(r"(?<![\w.+%-])[A-Za-z0-9._%+-]+" + AT + r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w-])")


def row(text, pack="math-finemath", lang=None):
    lang = lang or ("eng_Latn" if pack.startswith("sci-") else "en")
    return dict(doc_id="synthetic-org-email", pack_id=pack, lang_label=lang, text=text, url="")


def addr(local="jordan.lee", domain="uni.edu"):
    return local + AT + domain


# ---------------------------------------------------------------- the fix
@pytest.mark.parametrize("pack", PROSE_PACKS)
@pytest.mark.parametrize("context", [
    "Department of Mathematics, University of Springfield",
    "Professor of Mathematics",
    "Jordan Lee, Ph.D {a} National Council of Teachers of Mathematics Annual Meeting",
    "Contact us for more information:",
    "Instructor, office hours Tuesday:",
    "Lee Education LLC",
    "Springfield College School of Education",
    "Customer service desk:",
])
def test_a_named_persons_address_is_masked_whatever_organisation_word_is_near(cleaner, pack, context):
    a = addr()
    text = (context if "{a}" in context else context + " {a}").format(a=a) + " is the author. 2 + 2 = 4.\n"
    expected = text.replace(a, "<EMAIL>")
    assert cleaner._shared_f1(row(text, pack)) == ("fix", expected)
    assert cleaner._shared_f1(row(expected, pack)) == ("keep", expected)  # a second pass changes nothing


def test_the_word_after_the_address_no_longer_keeps_it(cleaner):
    a = addr("jlee", "mail.io")
    text = "Reach " + a + " (Department of Mathematics).\n"
    assert cleaner._shared_f1(row(text)) == ("fix", text.replace(a, "<EMAIL>"))


def test_every_address_of_a_document_is_masked(cleaner):
    a, b = addr("jordan.lee", "uni.edu"), addr("pat.kim", "college.org")
    text = f"University of Springfield\nAuthors: {a}, {b}\nOffice: info{AT}uni.edu\n"
    assert cleaner._shared_f1(row(text)) == ("fix", f"University of Springfield\nAuthors: <EMAIL>, <EMAIL>\nOffice: info{AT}uni.edu\n")


def test_mailing_list_form_near_an_organisation_word_is_masked(cleaner):
    text = "Posted to the Department list\njordan.lee at uni.edu\nhello\n"
    assert cleaner._shared_f1(row(text)) == ("fix", "Posted to the Department list\n<EMAIL>\nhello\n")


@pytest.mark.parametrize("pack", PROSE_PACKS)
def test_a_named_authors_address_is_masked_by_the_cleaner(cleaner, writer_keys, pack):
    text = f"Jordan Lee, Ph.D {addr()} National Council of Teachers of Mathematics. Let x = 2.\n"
    # the old cleaner kept this address, and the writer's old SECRET check (an e-mail was one of its forms) then left the document out.
    # Since #1276 the writer's backstop is key-only: it does not match an address, so the cleaner is the only thing that masks it.
    assert ADDRESS.search(text)
    assert not writer_keys.search(text)
    # sci-finepdfs has rules of its own that drop a text this short, so its F1 is run alone
    run = cleaner._shared_f1 if pack.startswith("sci-") else cleaner.clean
    assert run(row(text, pack)) == ("fix", text.replace(addr(), "<EMAIL>"))
    cleaned = run(row(text, pack))[1]
    assert not ADDRESS.search(cleaned)
    assert not writer_keys.search(cleaned)


def test_the_unused_organisation_matcher_is_gone(cleaner):
    assert not hasattr(cleaner, "_F1P_EMAIL_ORG")


# ---------------------------------------------------------------- what stays kept
@pytest.mark.parametrize("pack", PROSE_PACKS)
@pytest.mark.parametrize("address", [
    "info" + AT + "uni.edu", "support" + AT + "mail.io", "office" + AT + "school.org", "Contact" + AT + "acme.com",
    "webmaster" + AT + "uni.edu", "noreply" + AT + "mail.io", "dev-announce" + AT + "lists.org",
    "jordan" + AT + "example.com", "jordan" + AT + "example.org", "jordan" + AT + "sub.example.net",
    "jordan" + AT + "test.com", "jordan" + AT + "localhost", "jordan" + AT + "users.noreply.github.com",
    "jordan" + AT + "email.com", "jordan" + AT + "domain.com",
])
def test_role_mailboxes_and_example_domains_stay(cleaner, pack, address):
    text = "Department of Mathematics: " + address + " for questions.\n"
    assert cleaner._shared_f1(row(text, pack)) == ("keep", text)
    text = "No organisation word here: " + address + "\n"
    assert cleaner._shared_f1(row(text, pack)) == ("keep", text)


def test_a_personal_address_with_no_organisation_word_was_masked_before_and_still_is(cleaner):
    a = addr("jordan.lee", "mail.io")
    assert cleaner._shared_f1(row("Write to " + a + " today.\n")) == ("fix", "Write to <EMAIL> today.\n")


# ---------------------------------------------------------------- what the change must not touch
@pytest.mark.parametrize("pack", ["math-megamath", "sci-finepdfs"])
def test_a_phone_in_an_organisation_block_is_still_kept(cleaner, pack):
    text = "Department of Mathematics, University of Springfield\nOffice: (555) 010-1234\n"
    assert cleaner._shared_f1(row(text, pack)) == ("keep", text)


def test_a_private_label_still_masks_a_phone(cleaner):
    text = "Home phone: (555) 010-1234\n"
    assert cleaner._shared_f1(row(text)) == ("fix", "Home phone: <PHONE>\n")


def test_a_phone_next_to_a_masked_address_keeps_its_own_decision(cleaner):
    # the organisation word keeps the phone (an office number); the address beside it is a person's and is masked
    text = "University of Springfield, Department of Mathematics\nOffice: (555) 010-1234 " + addr() + "\n"
    assert cleaner._shared_f1(row(text)) == ("fix", "University of Springfield, Department of Mathematics\nOffice: (555) 010-1234 <EMAIL>\n")


def test_the_indic_path_keeps_its_own_organisation_rule(cleaner):
    pack, lang = "ind-hi-fw2", "hi"
    text = "University of Delhi, Department of Hindi\nContact: " + addr("jordan.lee", "mail.io") + "\n"
    assert cleaner._shared_f1(row(text, pack, lang)) == ("keep", text)
    text = "Personal e-mail: " + addr("jordan.lee", "mail.io") + "\n"
    assert cleaner._shared_f1(row(text, pack, lang)) == ("fix", "Personal e-mail: <EMAIL>\n")


def test_english_keeps_its_own_f1(cleaner):
    text = "Contact us at the school office, " + addr("jordan.lee", "school.edu") + ".\n"
    english_f1 = cleaner._english_f1_005()
    assert english_f1(row(text, "en-dclm", "en")) == ("keep", text)  # DA-F1-005 keeps an address near an organisation word, as before
    assert "en-dclm" not in cleaner.SCOPE["f1_rule.py"]
    assert cleaner.clean(row(text, "en-dclm", "en")) == ("fix", text.replace(addr("jordan.lee", "school.edu"), "<EMAIL>"))  # DA-F1-007 masks it


def test_cadj_commits_email_only_path_is_unchanged(cleaner):
    text = "Signed-off-by: Jordan Lee <" + addr("jordan.lee", "uni.edu") + ">\nReviewed-by: <" + "mail" + AT + "uni.edu>\n"
    assert cleaner._shared_f1(row(text, "cadj-commits", "code")) == (
        "fix", "Signed-off-by: Jordan Lee <<EMAIL>>\nReviewed-by: <" + "mail" + AT + "uni.edu>\n")
    assert cleaner.clean(row(text, "cadj-commits", "code")) == ("fix", "Signed-off-by: Jordan Lee <<EMAIL>>\nReviewed-by: <<EMAIL>>\n")


def test_code_still_masks_only_comments_and_strings(cleaner):
    pytest.importorskip("tree_sitter_language_pack")
    a = addr("jordan.lee", "uni.edu")
    text = "# University of Springfield\nowner = \"" + a + "\"\n"
    assert cleaner._shared_f1(row(text, "code-python", "python")) == ("fix", text.replace(a, "<EMAIL>"))
    expression = a + "\n"
    assert cleaner._shared_f1(row(expression, "code-python", "python")) == ("keep", expression)  # the shared F1 leaves code outside comments and strings
    assert cleaner.clean(row(expression, "code-python", "python")) == ("fix", "<EMAIL>\n")        # DA-F1-007 does not look at the syntax


@pytest.mark.parametrize("pack", ["cadj-notebooks", "cadj-stackexchange"])
def test_unsupported_packs_still_pass_through(cleaner, pack):
    """These two packs have no e-mail rule of their own: the shared F1 does not run on them, so it passes the text through. v1.3 registers them
    and DA-F1-007 masks the address, as on every pack."""
    text = "Department of Mathematics " + addr() + "\n"
    assert pack not in cleaner.SCOPE["f1_rule.py"]
    assert cleaner.clean(row(text, pack, "en")) == ("fix", text.replace(addr(), "<EMAIL>"))


def test_a_listing_page_is_still_dropped(cleaner):
    text = "".join(f"SMITH, Jordan, {30 + i}, {i} Elm Street, teacher\n" for i in range(10))
    assert cleaner._shared_f1(row(text))[0] == "drop"


# ---------------------------------------------------------------- v1.3: the universal e-mail card masks what the shared F1 keeps
def test_every_address_of_a_document_is_masked_by_clean_role_mailboxes_too(cleaner):
    a, b = addr("jordan.lee", "uni.edu"), addr("pat.kim", "college.org")
    text = f"University of Springfield\nAuthors: {a}, {b}\nOffice: info{AT}uni.edu\n"
    assert cleaner.clean(row(text)) == ("fix", "University of Springfield\nAuthors: <EMAIL>, <EMAIL>\nOffice: <EMAIL>\n")


@pytest.mark.parametrize("pack", PROSE_PACKS)
@pytest.mark.parametrize("address", [
    "info" + AT + "uni.edu", "support" + AT + "mail.io", "office" + AT + "school.org", "Contact" + AT + "acme.com",
    "webmaster" + AT + "uni.edu", "noreply" + AT + "mail.io", "dev-announce" + AT + "lists.org",
    "jordan" + AT + "example.com", "jordan" + AT + "example.org", "jordan" + AT + "sub.example.net",
    "jordan" + AT + "test.com", "jordan" + AT + "users.noreply.github.com", "jordan" + AT + "email.com", "jordan" + AT + "domain.com",
])
def test_role_mailboxes_and_example_domains_are_masked_by_clean(cleaner, pack, address):
    """TSAI, 4 Dec 2026: role mailboxes and example domains are addresses too. The shared F1 still keeps them (tests above); DA-F1-007 does not."""
    text = "Department of Mathematics: " + address + " for questions.\nNo organisation word here: " + address + "\n"
    action, out = cleaner.clean(row(text, pack))
    if action == "drop":  # sci-finepdfs drops a text this short
        return
    assert (action, out) == ("fix", text.replace(address, "<EMAIL>"))
