"""Candidate rules of #1463 for Team 1's packs (questions 2 and 3), to be harm-tested before TSAI rules on them. They are
not in the cleaner. Each takes a text and returns ("keep" | "fix", new_text), the shared format harm_test.py runs:

    python3 -I teams/01-data-a/harmtest/harm_test.py --pack <pack.parquet> --gold <pack_gold.csv> \
        --rules teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/candidate_rules.py --rule C1R

C1R (question 2; math and English): repairs UTF-8 that was read as a one-byte code page and holds a C1 control, one
whole sequence at a time. It makes one pass for each reading, in this order:
  cp1252     Latin-1 and cp1252 (a C1 control, and each of the five bytes cp1252 leaves undefined, is its own byte);
  iso8859_7  Greek (math-finemath's 4-byte math letters such as U+1D465 read this way start with U+03C0);
  cp874      Thai.
In a pass, a sequence is a UTF-8 lead byte as that reading shows it and the 1, 2 or 3 continuation bytes it needs, each
as that reading shows it; a C1 control is always its own byte, and a byte the reading leaves undefined is the code
point of the same number. A sequence is changed only if it holds a C1 control, decodes as strict UTF-8, and gives no
control character and no unassigned code point; anything else is left as it is.

C1R2 (question 2, option 2; the same packs): C1R, and in a document where a reading's pass repaired at least one
sequence with a C1 control, that reading's sequences without one too (same decoding and the same checks). A repaired
sequence is not read again by a later pass. Its sequences with a C1 control are C1R's.

NNBSP (question 3; English, math and science): maps U+202F (narrow no-break space) to U+0020. Nothing else changes.
"""
import re
import unicodedata

READINGS = ("cp1252", "iso8859_7", "cp874")
C1 = re.compile("[\u0080-\u009f]")


def _table(reading):
    """{code point: byte} for the bytes 0x80 to 0xFF as the reading shows them, plus the C1 controls as their own bytes."""
    table = {}
    for b in range(0x80, 0x100):
        try:
            table[ord(bytes([b]).decode(reading))] = b
        except UnicodeDecodeError:          # undefined in this reading: the code point of the same number
            table[b] = b
    for b in range(0x80, 0xA0):
        table.setdefault(b, b)
    return table


def _sequence(table):
    """A regex for one UTF-8 sequence as the table's reading shows it: a lead and the continuation bytes it needs."""
    def chars(lo, hi):
        return "[" + "".join(re.escape(chr(c)) for c, b in sorted(table.items()) if lo <= b <= hi) + "]"
    cont = chars(0x80, 0xBF)
    return re.compile(f"{chars(0xC2, 0xDF)}{cont}|{chars(0xE0, 0xEF)}{cont}{{2}}|{chars(0xF0, 0xF4)}{cont}{{3}}")


TABLES = {r: _table(r) for r in READINGS}
SEQUENCES = {r: _sequence(TABLES[r]) for r in READINGS}


def decode(seq, reading):
    """What seq, read as `reading`, stands for as strict UTF-8; None if it does not decode or gives a control character
    or an unassigned code point."""
    try:
        out = seq.translate(TABLES[reading]).encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return None
    return None if any(unicodedata.category(c) in ("Cc", "Cn") for c in out) else out


def repair(seq, reading):
    """What seq, read as `reading`, stands for; None if it is not to be changed (C1R: only with a C1 control)."""
    return decode(seq, reading) if C1.search(seq) else None


def c1_repair_steps(text):
    """(the repaired text, [(reading, sequence, repaired text or None)] for every sequence with a C1 control met)."""
    met = []
    for reading in READINGS:
        def one(m, reading=reading):
            seq = m.group()
            if not C1.search(seq):
                return seq
            out = repair(seq, reading)
            met.append((reading, seq, out))
            return seq if out is None else out
        text = SEQUENCES[reading].sub(one, text)
    return text, met


def c1_repair(text):
    new = c1_repair_steps(text)[0]
    return ("fix" if new != text else "keep", new)


def c1_repair_document_parts(text):
    """C1R2 step by step: (parts, not_decoded). parts is the new text in order, as (piece, None) for text left as it is
    and (new, (reading, sequence, has_c1)) for each repair; not_decoded is [(reading, sequence, has_c1)] for each
    sequence the rule tried and left."""
    parts, failed = [(text, None)], []
    for reading in READINGS:
        pattern = SEQUENCES[reading]
        broken = any(C1.search(m.group()) and decode(m.group(), reading) is not None
                     for piece, done in parts if done is None for m in pattern.finditer(piece))
        new = []
        for piece, done in parts:
            if done is not None:                # a repair: not read again
                new.append((piece, done))
                continue
            pos = 0
            for m in pattern.finditer(piece):
                seq = m.group()
                has_c1 = bool(C1.search(seq))
                if not (has_c1 or broken):
                    continue
                out = decode(seq, reading)
                if out is None:
                    failed.append((reading, seq, has_c1))
                    continue
                new += [(piece[pos:m.start()], None), (out, (reading, seq, has_c1))]
                pos = m.end()
            new.append((piece[pos:], None))
        parts = [p for p in new if p[0]]
    return parts, failed


def c1_repair_document(text):
    new = "".join(piece for piece, _ in c1_repair_document_parts(text)[0])
    return ("fix" if new != text else "keep", new)


def nnbsp_to_space(text):
    new = text.replace("\u202f", " ")
    return ("fix" if new != text else "keep", new)


RULES = {"C1R": c1_repair, "C1R2": c1_repair_document, "NNBSP": nnbsp_to_space}
