"""Regression cases from #1049 for the shared email matcher's spans."""

import importlib.util
from pathlib import Path

import pytest


LIGATURES = tuple(map(chr, range(0xFB00, 0xFB07)))


@pytest.fixture(scope="module")
def email_pattern():
    path = Path(__file__).resolve().parents[1] / "build" / "f1_rule.py"
    spec = importlib.util.spec_from_file_location("v13_f1_rule", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._F1_EMAIL_WITH_LIGATURES


@pytest.mark.parametrize("ligature", LIGATURES)
@pytest.mark.parametrize("local,domain", [
    ("{}jordan", "mail.invalid"),
    ("jor{}dan", "mail.invalid"),
    ("jordan", "mail{}.sub.invalid"),
    ("jordan", "mail.{}"),
    ("jordan", "mail{}.sub.{}"),
    ("jordan", "mail.i{}"),
])
def test_masks_the_whole_address(email_pattern, ligature, local, domain):
    address = local.replace("{}", ligature) + "@" + domain.replace("{}", ligature)
    prefix = "ﬁ formula x² = ½. Personal: "
    suffix = " (ﬃ, Ａ, café)."
    text = prefix + address + suffix
    match, = email_pattern.finditer(text)
    assert match.span() == (len(prefix), len(prefix) + len(address))
    assert match.group() == address
    assert email_pattern.sub("<EMAIL>", text) == prefix + "<EMAIL>" + suffix


def test_multiple_addresses_and_existing_placeholder(email_pattern):
    addresses = (
        ("oﬃce", "example.com"),
        ("info", "helsinki.ﬁ"),
        ("jordan", "example.org"),
        ("jo.rdan+tag", "mail-room.invalid"),
    )
    text = " ".join(f"<{local}@{domain}>" for local, domain in addresses)
    text += "\n<EMAIL> ﬀﬁﬂﬃﬄﬅﬆ"
    expected = " ".join(["<<EMAIL>>"] * len(addresses)) + "\n<EMAIL> ﬀﬁﬂﬃﬄﬅﬆ"
    assert email_pattern.sub("<EMAIL>", text) == expected
    assert email_pattern.sub("<EMAIL>", expected) == expected


@pytest.mark.parametrize("local,domain", [
    ("jordan", "mail"),
    ("jordan", "ﬁ"),
    ("jordan", "mail.ﬁ1"),
    ("jordan", "mail.io.ﬁ1"),
    ("jordan", "mail.1"),
    ("jordan", "mail.α"),
    ("αλφαjordan", "mail.ﬁ"),
    ("jordan", "mail.ﬁαλφα"),
])
def test_rejects_incomplete_domains_and_matches_inside_other_unicode_words(email_pattern, local, domain):
    text = f"{local}@{domain}"
    assert email_pattern.sub("<EMAIL>", text) == text


def test_sentence_punctuation_is_outside_the_match(email_pattern):
    text = "Contact: " + "oﬃce" + "@" + "mail.ﬁ."
    assert email_pattern.sub("<EMAIL>", text) == "Contact: <EMAIL>."
