"""The note's test code, run as written. Only this header is added: the imports, test_clean_v1_3.py's `AT` and `doc` as they
are there, and a `c` fixture that loads main's clean.py (unchanged) with VARIANT=v13 or with the suggested card (VARIANT=B)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f1_007_candidate as cand  # noqa: E402

AT = "@"


@pytest.fixture(scope="module")
def c():
    return cand.load(os.environ["VARIANT"])


def doc(pack, text, lang="en"):
    return {"doc_id": "d", "text": text, "url": "", "lang_label": lang, "pack_id": pack}


STUCK = [  # an address touching the next or previous character: masked
    ("math-megamath", "en", "Oct 28, 2013 1:31:54 PM jane.roe" + AT + "gmail.com0Re: The thread", "jane.roe" + AT + "gmail.com"),
    ("cadj-commits", "Python", "bzr revid: mrx" + AT + "tinyerp.com-20110204091248-wnzm7ft6cx3v34", "mrx" + AT + "tinyerp.com"),
    ("ind-gu-fw2", "guj_Gujr", "તમે અમારો someone" + AT + "example.orgને ઈમેઈલ કરીને", "someone" + AT + "example.org"),
    ("ind-ta-fw2", "tam_Taml", "இருந்தால், someone" + AT + "example.org-க்கு மின்னஞ்சல்", "someone" + AT + "example.org"),
    ("ind-bn-fw2", "ben_Beng", "প্রকাশিত। ইমেইলfeedback" + AT + "example.org. Bangla", "feedback" + AT + "example.org"),
    ("en-fineweb-edu", "en", "please contact 가입머니editor" + AT + "actionbioscience.org for reprint", "editor" + AT + "actionbioscience.org"),
    ("ind-hi-hplt", "hin_Deva", "profile/12345678901234567890noreply" + AT + "blogger.com0tag:blogger.com", "noreply" + AT + "blogger.com"),
]
KEEP = [  # not addresses: kept as they are
    ("code-python", "python", "out = h" + AT + "self.fc1(x)\n", "h" + AT + "self.fc1"),
    ("code-python", "python", "predicted = X" + AT + "self.coef_\n", "X" + AT + "self.coef_"),
    ("code-python", "python", "y = x" + AT + "self.W2\n", "x" + AT + "self.W2"),
    ("code-rust", "rust", "/// [timestamp] <- id" + AT + "id.msg_name(args)\n", "id" + AT + "id.msg_name"),
    ("cadj-stackexchange", "", "![logo](img/logo" + AT + "2x.png)", "logo" + AT + "2x.png"),
    ("cadj-commits", "Python", "bump jquery" + AT + "3.6.0.min.js", "jquery" + AT + "3.6.0.min.js"),
    ("cadj-stackexchange", "", "sudo mv /etc/systemd/system/getty" + AT + "tty1.service.d/a.conf", "getty" + AT + "tty1.service.d"),
    ("code-python", "python", "@property\ndef name(self):\n    return 1\n", "@property"),
    ("code-js-ts", "javascript", 'import x from "@babel/core";\n', "@babel/core"),
    ("en-dclm", "en", "Connect to postgres" + AT + "localhost on port 5432.", "postgres" + AT + "localhost"),
]

@pytest.mark.parametrize("pack, lang, text, address", STUCK)
def test_an_address_touching_the_next_or_previous_character_is_masked(c, pack, lang, text, address):
    action, out = c.clean(doc(pack, text, lang))
    assert action == "fix" and address not in out and "<EMAIL>" in out

@pytest.mark.parametrize("pack, lang, text, kept", KEEP)
def test_code_and_file_names_with_an_at_are_kept(c, pack, lang, text, kept):
    assert kept in c.clean(doc(pack, text, lang))[1]
