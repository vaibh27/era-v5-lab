# Spec v1.4 cards: the medicines cleaner v1.4 changes in or adds to the spec v1.3 sheet

`../build/build_clean.py` reads the spec v1.3 sheet and then these cards.

- **Medicine 366, `DA-F1-007`** (e-mail addresses) replaces the sheet's medicine 366, which has the same number and ID:
  the builder leaves the sheet's card out and runs this one in its place, last on every pack. It is the v1.3 card
  narrowed with TSAI's option A (#1449, comment 7458903718, 6 Dec 2026): an address at a reserved example name is kept.
- **Medicines 367 to 369** are numbered on from the sheet's last medicine and run at the head of their family, after
  medicines 370 and 371 on the English and math packs. They map `U+202F` (narrow no-break space) to a plain space on the
  English, math and science packs (#1463, question 3). Their checks are in #1463: on every sample-v0 document that holds
  a `U+202F`, the card changes only that character, and the v1.3 rules after it give their own output with that mapping.
- **Medicines 370 and 371** repair broken UTF-8 that holds a C1 control on the English and math packs (#1463, question
  2, TSAI's option 1, protected). They are numbered on after 369 but run first in their family, before the `U+202F`
  card: the builder's FIRST names them.


## Medicine 366 — shared / F1 / `DA-F1-007`

**Consolidation:** Spec v1.3's medicine 366, narrowed in v1.4. TSAI's choice on #1449 (comment 7458903718, 6 Dec 2026,
Rohan agreed to narrow the rule): option A, keep example and placeholder domains; role mailboxes, `.gov` and `.mil` stay
redacted. The matcher, the file endings and the replacement text are v1.3's.

1. **Disease:** F1 personal data, e-mail addresses only. The older F1 rules keep an address that is a role mailbox, an
   example domain or on an organisation's page, and the code, cadj-notebooks, cadj-stackexchange and four Indic packs
   have no e-mail rule at all.
2. **Medicine:** Every e-mail address becomes `<EMAIL>`, on every pack, as in v1.3, apart from an address at a reserved
   example name, which is kept: `example.com`, `example.org`, `example.net` and any name under them, any name under the
   reserved top-level domains `.example`, `.test`, `.invalid` and `.localhost` (RFC 2606, RFC 6761), and GitHub's no-reply
   addresses at `users.noreply.github.com`. No person's mailbox is at these names; FineWeb writes `email@example.com` and
   `firstname.lastname@example.org` in place of the addresses it removed. Role mailboxes (`info@`, `support@`) at any
   other domain, `.gov` and `.mil` addresses are masked, as in v1.3. `test.com`, `domain.com` and `email.com` are written as placeholders too, but
   anyone can register a name there and `email.com` is a webmail service, so an address there is masked. A name that ends
   like a file (`logo@2x.png`) is not an address and stays, as in v1.3.

```python
RULE_ID = "DA-F1-007"
SOURCE_RULE_ID = "DA-F1-007"
CODE = "F1"
ACTION = "fix"
STAGE = "40"
STATUS = "CANDIDATE"
SOURCE = "spec v1.3's DA-F1-007, narrowed with TSAI's option A (#1449)"
import re

# v1.3's pattern, the same as _F1_EMAIL_WITH_LIGATURES in spec_v1_3/build/f1_rule.py (test_clean_v1_4.py keeps the three equal): a single ligature counts as at least two TLD letters.
EMAIL = re.compile(
    r"(?<![\w.+%-])([A-Za-z0-9._%+\ufb00-\ufb06-]+)"
    r"@([A-Za-z0-9\ufb00-\ufb06-]+(?:\.[A-Za-z0-9\ufb00-\ufb06-]+)*"
    r"\.(?:[A-Za-z\ufb00-\ufb06]{2,}|[\ufb00-\ufb06]))(?![\w-]|\.[\w-])"
)

# A domain that ends like a file is an image or asset name, not an address (retina images such as logo@2x.png, npm-style names). This is the list of
# _F1_FILE_END in spec_v1_3/build/f1_rule.py without md, py and rs, which are also country domains (Moldova, Paraguay, Serbia): an address there is masked.
FILE_END = re.compile(r"(?i)\.(js|ts|go|java|c|h|cpp|hpp|css|html|json|png|jpg|svg|gif)$")

# Option A: the reserved example names (RFC 2606, RFC 6761) and GitHub's no-reply addresses. Registered look-alikes such as test.com, domain.com and email.com are not on it.
KEEP = re.compile(r"(?i)(?:^|\.)(?:example\.(?:com|org|net)|example|test|invalid|localhost|users\.noreply\.github\.com)$")

def _mask(match):
    domain = match.group(2)
    return match.group() if FILE_END.search(domain) or KEEP.search(domain) else "<EMAIL>"

def medicine_f1(doc):
    t = doc["text"]
    if "@" in t:  # an address holds an @
        t = EMAIL.sub(_mask, t)
    return ("fix" if t != doc["text"] else "keep", t)

class _EveryPack:
    """Stands for every pack in the cleaner's table. build_clean.py replaces `SPEC_PACKS = EVERY_PACK` with that table's SCOPE entry,
    so a pack registered later gets this rule without a change here; run on its own (harm_test.py) it accepts any pack name."""
    def __contains__(self, pack):
        return isinstance(pack, str)

EVERY_PACK = _EveryPack()
SPEC_PACKS = EVERY_PACK

def medicine(doc):
    if doc.get("pack_id") not in SPEC_PACKS:
        return ("keep", doc["text"])
    return medicine_f1(doc)
```

3. **Action:** fix. **Runs on:** every pack in the cleaner's table (49 at v1.4), last (after the family's rules, the
   shared F1 and `DA-E3-005`), as in v1.3. **Docs it touches:** 25 of the 19,000 sample documents, #1449's count for
   option A (v1.3's card: 165; the 112 of sci-finepdfs and the 23 of the Indic FineWeb-2 packs held only FineWeb's
   placeholders); none of the 19,000 holds an address at `test.com`, `domain.com` or `email.com`. On tokenizer sample v0,
   3,484 of 1,444,766 documents (v1.3's card: 7,528); 4,078 output documents differ from v1.3's card's, by 9,400 kept
   addresses. On the 11 packs' test parts, 2 sci-pes2o documents, as with v1.3's card.
4. **Harm test:** gold documents changed or dropped by this rule alone: 3 of 4,768 (33 packs with a gold set; v1.3's
   card: 4): cadj-commits 1 of 413 (a role mailbox) and en-nemotroncc 2 of 129 (two organisations' contact addresses,
   on no role list). ind-bn-fw2's one is spared (a FineWeb placeholder), so ind-bn-fw2 goes back to 2 changed or dropped
   of 227, within the 1% limit. en-nemotroncc's 2 are under TSAI's gold waiver (#1449).
5. **Side effects:** An address at a reserved example name is kept, where v1.3 masked it: FineWeb's placeholders, an
   example address in documentation or code (`user@example.com`, or an address at a name under it, such as
   `gitlab.example.com`), and a GitHub no-reply address in a commit, which names a GitHub account. An address at a
   registered look-alike (`test.com`, `domain.com`, `email.com`) is masked, as in v1.3. Every other address is masked as
   in v1.3, and no phone, address or drop decision changes.
6. **Spec v1.4:** status CANDIDATE, reviewer pending. Idempotent: `<EMAIL>` holds no `@`, and a kept address is kept
   again.


## Medicine 367 — english / A1 / `DA-A1-007`

1. **Disease:** A1, `U+202F` where the text means a plain space. Sample v0: en-dclm 34 documents, 365 characters; the
   other three English packs hold none (#1463).

2. **Medicine:** `U+202F` becomes `U+0020`, before the family's other rules.

```python
RULE_ID = "DA-A1-007"
CODE = "A1"
ACTION = "fix"
STATUS = "CANDIDATE"
SPEC_PACKS = {'en-dclm', 'en-fineweb-edu', 'en-nemotroncc', 'en-nemotroncc-synth'}


def medicine(doc):
    if doc.get("pack_id") not in SPEC_PACKS:
        return ("keep", doc["text"])
    text = doc["text"].replace(chr(0x202F), " ")
    return ("fix" if text != doc["text"] else "keep", text)
```

3. **Action:** fix. **Runs on:** the four English packs, after `DA-A3-003` and before the family's other rules.
4. **Harm test:** a second reader's before-and-after review of changed sample documents, with ZWNJ and ZWJ counts
   unchanged (#1463, question 6). The 20 en-dclm rows of #1463's `fixtures_team1.json` are not read yet. The documents the
   card changes hold no joiner. The four gold sets pass and hold no `U+202F` (#1463).
5. **Side effects:** where `U+202F` grouped digits or kept a mark next to a word, a line can now break there.
6. **Spec v1.4:** status CANDIDATE, reviewer pending. Idempotent: the output holds no `U+202F`.


## Medicine 368 — math / A1 / `DA-A1-008`

1. **Disease:** A1, `U+202F` where the text means a plain space. Sample v0: math-finemath 11 documents, 90 characters,
   of which cleaner v1.3 leaves 45; math-megamath holds none (#1463).

2. **Medicine:** `U+202F` becomes `U+0020`, before the family's other rules.

```python
RULE_ID = "DA-A1-008"
CODE = "A1"
ACTION = "fix"
STATUS = "CANDIDATE"
SPEC_PACKS = {'math-finemath', 'math-megamath'}


def medicine(doc):
    if doc.get("pack_id") not in SPEC_PACKS:
        return ("keep", doc["text"])
    text = doc["text"].replace(chr(0x202F), " ")
    return ("fix" if text != doc["text"] else "keep", text)
```

3. **Action:** fix. **Runs on:** the two math packs, after `DA-A3-004` and before the family's other rules.
4. **Harm test:** a second reader's before-and-after review of changed sample documents, with ZWNJ and ZWJ counts
   unchanged (#1463, question 6). The 11 math-finemath rows of #1463's `fixtures_team1.json` are not read yet. The
   documents the card changes hold no joiner. The two gold sets pass and hold no `U+202F` (#1463).
5. **Side effects:** where `U+202F` grouped digits or kept a mark next to a word, a line can now break there.
6. **Spec v1.4:** status CANDIDATE, reviewer pending. Idempotent: the output holds no `U+202F`.


## Medicine 369 — sci / A1 / `DA-A1-009`

1. **Disease:** A1, `U+202F` where the text means a plain space. Sample v0: sci-finepdfs 16 documents, 40 characters
   (#1463).

2. **Medicine:** `U+202F` becomes `U+0020`, before the family's other rules.

```python
RULE_ID = "DA-A1-009"
CODE = "A1"
ACTION = "fix"
STATUS = "CANDIDATE"
SPEC_PACKS = {'sci-finepdfs'}


def medicine(doc):
    if doc.get("pack_id") not in SPEC_PACKS:
        return ("keep", doc["text"])
    text = doc["text"].replace(chr(0x202F), " ")
    return ("fix" if text != doc["text"] else "keep", text)
```

3. **Action:** fix. **Runs on:** sci-finepdfs, first.
4. **Harm test:** a second reader's before-and-after review of changed sample documents, with ZWNJ and ZWJ counts
   unchanged (#1463, question 6). The 16 sci-finepdfs rows of #1463's `fixtures_team1.json` are not read yet. The
   documents the card changes hold no joiner. The gold set (202 documents) passes and holds no `U+202F` (#1463).
5. **Side effects:** where `U+202F` grouped digits or kept a mark next to a word, a line can now break there.
6. **Spec v1.4:** status CANDIDATE, reviewer pending. Idempotent: the output holds no `U+202F`.


## Medicine 370 — english / A3 / `DA-A3-003`

1. **Disease:** A3, UTF-8 that was read through a one-byte code page, where a broken sequence holds a C1 control
   (`U+0080` to `U+009F`): `”` is the bytes `E2 80 9D`, which read as Latin-1 or cp1252 give `â`, `U+0080`, `U+009D`.
   `DA-A2-008` deletes the C1 controls and leaves the `â`, and `DA-A3-002` (ftfy) cannot repair a sequence that has lost
   them. Sample v0 (#1463): en-dclm 221 documents hold a C1 control, en-nemotroncc 28, en-nemotroncc-synth 7 (10
   controls, none repairable); en-fineweb-edu none. The card repairs 618 sequences in en-dclm and 3 in en-nemotroncc.

2. **Medicine:** TSAI's option 1, protected (#1463, comment 7459798936): repair each broken sequence as a whole,
   before the family's other rules. The card makes one pass for each reading, in this order: cp1252 (with the five bytes
   cp1252 leaves undefined let through, as ftfy does), ISO-8859-7 (Greek) and cp874 (Thai). In a pass, a sequence is a
   UTF-8 lead byte and the 1, 2 or 3 continuation bytes it needs, as that reading shows them; a C1 control is always its
   own byte. A sequence is repaired only if it holds a C1 control, decodes as strict UTF-8 and gives no control character
   and no unassigned code point; a later pass reads only the text between the repairs before it, so each repair reaches
   the output as it was made. The code is #1463's `C1RP` (`c1_repair_option1.py` and `candidate_rules.py`, `27764dff`).
   **Still broken (TSAI, #1463, row R021):** after the repairs, if the text still holds a C1 control, or a mojibake lead pair
   (`Ã` or `Â` followed by a C1 control or by `U+00A0`), the card repairs nothing in that document. It returns the text as it came
   in, so v1.3's rules decide, and v1.3's action stands (a document v1.3 drops is still dropped). A document that is still
   broken after the repair is not kept. Test cases: R021 (`Ã`, `U+0083`, `â`, `U+0080`, `U+009A`, `Ã`, `U+0082`, `Â`, `U+00A0`,
   garbled more than once) stays as it came in; a garble of one layer is repaired and kept.

```python
RULE_ID = "DA-A3-003"
CODE = "A3"
ACTION = "fix"
STATUS = "CANDIDATE"
SPEC_PACKS = {'en-dclm', 'en-fineweb-edu', 'en-nemotroncc', 'en-nemotroncc-synth'}
import re
import unicodedata

# #1463's C1RP (c1_repair_option1.py, with candidate_rules.py's readings, sequences and checks), at 27764dff.
READINGS = ("cp1252", "iso8859_7", "cp874")  # one pass each, in this order
C1 = re.compile("[\u0080-\u009f]")
# What is still broken after a repair (TSAI, #1463, R021): a C1 control, or a mojibake lead pair: Ã or Â and then a C1 control or U+00A0.
STILL_BROKEN = re.compile("[\u0080-\u009f]|[\u00c3\u00c2][\u0080-\u009f\u00a0]")


def _table(reading):
    """{code point: byte} for the bytes 0x80 to 0xFF as the reading shows them, plus the C1 controls as their own bytes."""
    table = {}
    for b in range(0x80, 0x100):
        try:
            table[ord(bytes([b]).decode(reading))] = b
        except UnicodeDecodeError:  # undefined in this reading: the code point of the same number
            table[b] = b
    for b in range(0x80, 0xA0):
        table.setdefault(b, b)
    return table


def _sequence(table):
    """One UTF-8 sequence as the table's reading shows it: a lead byte and the continuation bytes it needs."""
    def chars(lo, hi):
        return "[" + "".join(re.escape(chr(c)) for c, b in sorted(table.items()) if lo <= b <= hi) + "]"
    cont = chars(0x80, 0xBF)
    return re.compile(f"{chars(0xC2, 0xDF)}{cont}|{chars(0xE0, 0xEF)}{cont}{{2}}|{chars(0xF0, 0xF4)}{cont}{{3}}")


TABLES = {r: _table(r) for r in READINGS}
SEQUENCES = {r: _sequence(TABLES[r]) for r in READINGS}


def _repair(seq, reading):
    """What a sequence stands for as strict UTF-8; None if it does not decode, or gives a control character or an
    unassigned code point."""
    try:
        out = seq.translate(TABLES[reading]).encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return None
    return None if any(unicodedata.category(c) in ("Cc", "Cn") for c in out) else out


def medicine(doc):
    if doc.get("pack_id") not in SPEC_PACKS:
        return ("keep", doc["text"])
    text = doc["text"]
    if not C1.search(text):  # only a sequence with a C1 control is repaired
        return ("keep", text)
    parts = [(text, False)]  # (piece, repaired); a later pass reads only the pieces not repaired
    for reading in READINGS:
        pattern, new = SEQUENCES[reading], []
        for piece, repaired in parts:
            if repaired:
                new.append((piece, True))
                continue
            pos = 0
            for m in pattern.finditer(piece):
                out = _repair(m.group(), reading) if C1.search(m.group()) else None
                if out is not None:
                    new += [(piece[pos:m.start()], False), (out, True)]
                    pos = m.end()
            new.append((piece[pos:], False))
        parts = [part for part in new if part[0]]
    out = "".join(piece for piece, _ in parts)
    if out != text and STILL_BROKEN.search(out):  # still broken after the repair: not repaired, v1.3's action stands
        return ("keep", text)
    return ("fix" if out != text else "keep", out)
```

3. **Action:** fix. **Runs on:** the four English packs, first: before `DA-A1-007`, so a `U+202F` a repair restores is
   mapped too, and before `DA-A2-008` deletes the C1 controls.
4. **Harm test:** a second reader's before-and-after review of changed sample documents, with ZWNJ and ZWJ counts
   unchanged (#1463, question 6). The 22 English `C1R` rows of #1463's `fixtures_team1.json` (en-dclm 21, one of them
   the action row, en-nemotroncc 1) are not read yet; the card gives each row's repair. The gold sets hold no C1 control
   (#1463), so they pass without testing the card.
5. **Side effects:** a repair restores what the text held before it broke: quotes, dashes, `€`, `™`, accented letters
   and words of other scripts. ftfy (`DA-A3-002`) still runs where it finds a mojibake marker, and makes every quote of
   such a document straight. A C1 control the card cannot repair (in en-dclm 1,314 of 2,193) is left for `DA-A2-008`, as
   in v1.3. One en-dclm document v1.3 drops (`fb9ef791d9f8f1ae`) is kept with its repairs (#1463).
6. **Spec v1.4:** status CANDIDATE, reviewer pending. A second run can read a first run's repairs, which the passes of
   one run do not: in `Ã`, `U+009D`, `U+0081`, the cp1252 pass repairs `Ý` and leaves `U+0081`, and a second run's
   cp874 pass reads the two as one sequence (#1463). On sample v0, a second run changes no document
   (`jobs/logs/2026-12-05-nonparquet-11-packs/c1_repair/`).


## Medicine 371 — math / A3 / `DA-A3-004`

1. **Disease:** A3, UTF-8 that was read through a one-byte code page, where a broken sequence holds a C1 control
   (`U+0080` to `U+009F`). In math-finemath most are math letters and symbols read as Greek or Thai: `𝑥` (`U+1D465`) is
   the bytes `F0 9D 91 A5`, which read as Greek give `π`, two C1 controls and one more sign. `DA-A3-001` encodes with
   strict cp1252, which has no `U+009D`, so a sequence that holds one stays. Sample v0 (#1463): math-finemath 261
   documents hold a C1 control; math-megamath none. The card repairs 7,805 sequences in math-finemath (Greek 5,895,
   Thai 1,433, cp1252 477).

2. **Medicine:** TSAI's option 1, protected (#1463, comment 7459798936): repair each broken sequence as a whole,
   before the family's other rules. The card makes one pass for each reading, in this order: cp1252 (with the five bytes
   cp1252 leaves undefined let through, as ftfy does), ISO-8859-7 (Greek) and cp874 (Thai). In a pass, a sequence is a
   UTF-8 lead byte and the 1, 2 or 3 continuation bytes it needs, as that reading shows them; a C1 control is always its
   own byte. A sequence is repaired only if it holds a C1 control, decodes as strict UTF-8 and gives no control character
   and no unassigned code point; a later pass reads only the text between the repairs before it, so each repair reaches
   the output as it was made. The code is #1463's `C1RP` (`c1_repair_option1.py` and `candidate_rules.py`, `27764dff`).
   **Still broken (TSAI, #1463, row R021):** after the repairs, if the text still holds a C1 control, or a mojibake lead pair
   (`Ã` or `Â` followed by a C1 control or by `U+00A0`), the card repairs nothing in that document. It returns the text as it came
   in, so v1.3's rules decide, and v1.3's action stands (a document v1.3 drops is still dropped). A document that is still
   broken after the repair is not kept. Test cases: R021 (`Ã`, `U+0083`, `â`, `U+0080`, `U+009A`, `Ã`, `U+0082`, `Â`, `U+00A0`,
   garbled more than once) stays as it came in; a garble of one layer is repaired and kept.

```python
RULE_ID = "DA-A3-004"
CODE = "A3"
ACTION = "fix"
STATUS = "CANDIDATE"
SPEC_PACKS = {'math-finemath', 'math-megamath'}
import re
import unicodedata

# #1463's C1RP (c1_repair_option1.py, with candidate_rules.py's readings, sequences and checks), at 27764dff.
READINGS = ("cp1252", "iso8859_7", "cp874")  # one pass each, in this order
C1 = re.compile("[\u0080-\u009f]")
# What is still broken after a repair (TSAI, #1463, R021): a C1 control, or a mojibake lead pair: Ã or Â and then a C1 control or U+00A0.
STILL_BROKEN = re.compile("[\u0080-\u009f]|[\u00c3\u00c2][\u0080-\u009f\u00a0]")


def _table(reading):
    """{code point: byte} for the bytes 0x80 to 0xFF as the reading shows them, plus the C1 controls as their own bytes."""
    table = {}
    for b in range(0x80, 0x100):
        try:
            table[ord(bytes([b]).decode(reading))] = b
        except UnicodeDecodeError:  # undefined in this reading: the code point of the same number
            table[b] = b
    for b in range(0x80, 0xA0):
        table.setdefault(b, b)
    return table


def _sequence(table):
    """One UTF-8 sequence as the table's reading shows it: a lead byte and the continuation bytes it needs."""
    def chars(lo, hi):
        return "[" + "".join(re.escape(chr(c)) for c, b in sorted(table.items()) if lo <= b <= hi) + "]"
    cont = chars(0x80, 0xBF)
    return re.compile(f"{chars(0xC2, 0xDF)}{cont}|{chars(0xE0, 0xEF)}{cont}{{2}}|{chars(0xF0, 0xF4)}{cont}{{3}}")


TABLES = {r: _table(r) for r in READINGS}
SEQUENCES = {r: _sequence(TABLES[r]) for r in READINGS}


def _repair(seq, reading):
    """What a sequence stands for as strict UTF-8; None if it does not decode, or gives a control character or an
    unassigned code point."""
    try:
        out = seq.translate(TABLES[reading]).encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return None
    return None if any(unicodedata.category(c) in ("Cc", "Cn") for c in out) else out


def medicine(doc):
    if doc.get("pack_id") not in SPEC_PACKS:
        return ("keep", doc["text"])
    text = doc["text"]
    if not C1.search(text):  # only a sequence with a C1 control is repaired
        return ("keep", text)
    parts = [(text, False)]  # (piece, repaired); a later pass reads only the pieces not repaired
    for reading in READINGS:
        pattern, new = SEQUENCES[reading], []
        for piece, repaired in parts:
            if repaired:
                new.append((piece, True))
                continue
            pos = 0
            for m in pattern.finditer(piece):
                out = _repair(m.group(), reading) if C1.search(m.group()) else None
                if out is not None:
                    new += [(piece[pos:m.start()], False), (out, True)]
                    pos = m.end()
            new.append((piece[pos:], False))
        parts = [part for part in new if part[0]]
    out = "".join(piece for piece, _ in parts)
    if out != text and STILL_BROKEN.search(out):  # still broken after the repair: not repaired, v1.3's action stands
        return ("keep", text)
    return ("fix" if out != text else "keep", out)
```

3. **Action:** fix. **Runs on:** the two math packs, first: before `DA-A1-008`, so a `U+202F` a repair restores is
   mapped too, and before `DA-A3-001`.
4. **Harm test:** a second reader's before-and-after review of changed sample documents, with ZWNJ and ZWJ counts
   unchanged (#1463, question 6). The 20 math-finemath `C1R` rows of #1463's `fixtures_team1.json` are not read yet;
   the card gives each row's repair. The repair restores 5 broken ZWJ in 3 math-finemath documents, which v1.3 keeps:
   whether "counts unchanged" allows them is open with TSAI (#1463). The gold sets hold no C1 control (#1463).
5. **Side effects:** a repair restores the math letter or symbol the text held before it broke. In the math-finemath
   documents v1.3 keeps, 24 of 7,357 repaired characters go with what a later rule removes (`DA-C2-001` 14 in repeated
   passages, `DA-D3-005` 7 in lines of other scripts, `DA-A1-005` 3 `U+200B`). A C1 control the card cannot repair is
   left as in v1.3 (#1463: 17,188 after v1.3, 680 after the card and v1.3).
6. **Spec v1.4:** status CANDIDATE, reviewer pending. A second run can read a first run's repairs, which the passes of
   one run do not: in `Ã`, `U+009D`, `U+0081`, the cp1252 pass repairs `Ý` and leaves `U+0081`, and a second run's
   cp874 pass reads the two as one sequence (#1463). On sample v0, a second run changes no document
   (`jobs/logs/2026-12-05-nonparquet-11-packs/c1_repair/`).
