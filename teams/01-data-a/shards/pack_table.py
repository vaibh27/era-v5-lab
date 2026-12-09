"""What a shard manifest says about a pack: language, script, domain and capability lane, and for a table that gives
them the pack's licence and where that licence is recorded, from pack_table.json or the job's own pack table.

  row("code-go")  ->  {"language": "go", "script": "Latn", "domain": "code", "lane": "code",
                       "license": "other (per-file permissive Stack licences; ...)", "license_source": "...licence_table.md@..."}
  row("code-go", load(<a table without licences>))  ->  the first four only

A pack that is not in the table, or has a null field (a licence that is not settled is null), is an error: nothing is
guessed, because a manifest never changes after it is written. The lane is one of LANES, in every table.
"""
import json
from pathlib import Path

TABLE = Path(__file__).with_name("pack_table.json")
FIELDS = ("language", "script", "domain", "lane")
LICENCE = ("license", "license_source")  # optional: a row has both or neither (pack_table.json and the job's table have both)
LANES = ("code", "code-adjacent", "english", "indic", "math", "science")  # TSAI, 16 Nov 2026 (job request PR #47)


class PackTableError(Exception):
    pass


def load(path=TABLE):
    """The table as {pack_id: row}; every row has exactly FIELDS, with or without both LICENCE fields, each a non-empty
    string or null."""
    packs = json.loads(Path(path).read_text(encoding="utf-8"))["packs"]
    for pack, r in packs.items():
        if not isinstance(r, dict) or set(FIELDS) - set(r) or set(r) - set(FIELDS) not in (set(), set(LICENCE)):
            got = sorted(r) if isinstance(r, dict) else type(r).__name__
            raise PackTableError(f"{path}: {pack} has fields {got}, expected {sorted(FIELDS)}, with or without "
                                 f"{' and '.join(LICENCE)}")
        for field, value in r.items():
            if value is not None and not (isinstance(value, str) and value):
                raise PackTableError(f"{path}: {pack}.{field} must be a non-empty string or null, not {value!r}")
        if r["lane"] is not None and r["lane"] not in LANES:
            raise PackTableError(f"{path}: {pack}.lane is {r['lane']!r}, expected one of {', '.join(LANES)} or null")
    return packs


def row(pack_id, table=None):
    """The pack's row, with no null field (the licence fields too, when the table has them); PackTableError says what
    is missing."""
    table = load() if table is None else table
    if pack_id not in table:
        raise PackTableError(f"{pack_id} is not in pack_table.json")
    missing = [f for f in (*FIELDS, *LICENCE) if f in table[pack_id] and table[pack_id][f] is None]
    if missing:
        raise PackTableError(f"{pack_id} has no {' or '.join(missing)} in pack_table.json")
    return dict(table[pack_id])


CODE_LANGUAGE_NOT_ONE = ("code",)  # a code pack that mixes programming languages has the language "code": no single one


def programming_language(pack_id, table=None):
    """The programming language of a code pack (python, go, ...), else None: a pack of another lane, and a code pack that
    mixes languages (its language is "code"), have none."""
    r = row(pack_id, table)
    return r["language"] if r["lane"] == "code" and r["language"] not in CODE_LANGUAGE_NOT_ONE else None


SOURCE_LIST = Path(__file__).resolve().parents[2] / "02-data-b" / "supply" / "source_list_v1.csv"
_STATUS = {}


def source_status(pack_id):
    """The pack's `status` in source_list_v1.csv ("" when the list or the pack is not there)."""
    if not _STATUS and SOURCE_LIST.is_file():
        import csv
        with open(SOURCE_LIST, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                _STATUS.setdefault(r["pack_id"], r.get("status") or "")
        _STATUS.setdefault("", "")
    return _STATUS.get(pack_id, "")


def translation_provenance(pack_id, status=None):
    """"translated" for a pack whose id says translated or is a Sangraha synthetic (translated) pack (-sangraha-s), or
    whose source-list status says translated; else "native"."""
    status = source_status(pack_id) if status is None else status
    return "translated" if "translated" in pack_id or pack_id.endswith("-sangraha-s") or "translated" in status.lower() else "native"
