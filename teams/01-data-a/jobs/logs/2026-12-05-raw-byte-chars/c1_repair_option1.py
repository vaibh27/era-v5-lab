"""The C1 repair TSAI chose for #1463 (option 1, comment 7459798936): C1R of candidate_rules.py, with each repaired
sequence protected from the later passes. Not in the cleaner.

C1R makes one pass for each reading (cp1252, iso8859_7, cp874) over the whole text, so a later pass reads the
characters an earlier pass made: a repaired character next to a C1 control the earlier pass left can become part of a
later reading's sequence. C1RP makes the same passes, but a pass reads only the text between the repairs of the
passes before it, so a repaired sequence reaches the output as it was repaired. Each sequence is found, decoded and
checked as C1R does it (candidate_rules: SEQUENCES, C1, repair).

Where no later pass reads a repaired character, C1RP's output is C1R's; c1r_protection_check.py compares the two.
Each rule takes a text and returns ("keep" | "fix", new_text), the format harm_test.py runs:

    python3 -I teams/01-data-a/harmtest/harm_test.py --pack <pack.parquet> --gold <pack_gold.csv> \
        --rules teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/c1_repair_option1.py --rule C1RP
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import candidate_rules as cr  # noqa: E402


def c1_repair_protected_parts(text):
    """C1RP step by step: (parts, not_decoded). parts is the new text in order, as (piece, None) for text left as it
    is and (new, (reading, sequence)) for each repair; not_decoded is [(reading, sequence)] for each sequence with a
    C1 control the rule left (not strict UTF-8, or it would give a control character or an unassigned code point)."""
    parts, failed = [(text, None)], []
    for reading in cr.READINGS:
        pattern = cr.SEQUENCES[reading]
        new = []
        for piece, done in parts:
            if done is not None:                # a repair: not read again
                new.append((piece, done))
                continue
            pos = 0
            for m in pattern.finditer(piece):
                seq = m.group()
                if not cr.C1.search(seq):
                    continue
                out = cr.repair(seq, reading)
                if out is None:
                    failed.append((reading, seq))
                    continue
                new += [(piece[pos:m.start()], None), (out, (reading, seq))]
                pos = m.end()
            new.append((piece[pos:], None))
        parts = [p for p in new if p[0]]
    return parts, failed


def c1_repair_protected(text):
    new = "".join(piece for piece, _ in c1_repair_protected_parts(text)[0])
    return ("fix" if new != text else "keep", new)


RULES = {"C1RP": c1_repair_protected}
