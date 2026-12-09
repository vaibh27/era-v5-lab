"""Tests for pack_table.py and pack_table.json (the real table, plus made-up tables for the errors).

  python -m pytest teams/01-data-a/shards/tests/test_pack_table.py
"""
import csv
import json
import re
import sys
from pathlib import Path

import pytest

SHARDS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SHARDS))
sys.path.insert(0, str(SHARDS.parent / "spec_v1"))
import pack_table  # noqa: E402

SCRIPT = {"bn": "Beng", "gu": "Gujr", "hi": "Deva", "kn": "Knda", "ml": "Mlym", "mr": "Deva", "or": "Orya", "sa": "Deva",
          "ta": "Taml", "te": "Telu", "pa": "Guru", "as": "Beng", "ne": "Deva", "mai": "Deva", "gom": "Deva", "doi": "Deva",
          "brx": "Deva", "mni": "Beng"}
# The 11 non-parquet packs added on 5 Dec 2026 (TSAI; teams/02-data-b/supply/non_parquet_v1.csv, #1402), with their family
# The five registered packs outside the new Indic languages (7 Dec 2026, the registration PR): licence columns of the source list too
SOURCE_LIST_PACKS = {"code-ling-coder-sqa", "code-stack-v3", "en-finephrase", "en-smollm-cosmopedia-v2", "math-open-web-math", "math-nemotron-cc-math", "en-finepdfs-edu", "code-nemotron-code-v2", "code-nemotron-cc-code", "fr-fw2", "de-fw2", "es-fw2"}
NEW_LANGS_SOURCE = re.compile(r"https://huggingface\.co/datasets/[\w./-]+@[0-9a-f]{40} \(card license: [\w.-]+\); same dataset as .*")
NON_PARQUET = {"ind-pa-indiccorp": "indic", "ind-as-indiccorp": "indic", "ind-ne-indiccorp": "indic", "ind-mai-indiccorp": "indic",
               "ind-gom-indiccorp": "indic", "ind-doi-indiccorp": "indic", "ind-brx-indiccorp": "indic",
               "code-swallow-code-v2": "code", "code-opc-annealing": "code", "math-swallow-math-v2": "math", "sci-pes2o": "sci"}


@pytest.fixture(scope="module")
def table():
    return pack_table.load()


def test_table_has_the_38_week2_packs_the_11_non_parquet_packs_and_the_27_registered(table):
    kinds = {k: sorted(p for p in table if p.startswith(k + "-")) for k in ("cadj", "code", "en", "ind", "math", "sci", "fr", "de", "es")}
    assert [len(v) for v in kinds.values()] == [3, 12, 7, 51, 5, 2, 1, 1, 1]
    assert sum(len(v) for v in kinds.values()) == len(table) == 83
    assert set(NON_PARQUET) <= set(table) and {p: table[p]["domain"] for p in NON_PARQUET} == NON_PARQUET


def test_domain_agrees_with_clean_py(table):
    clean = pytest.importorskip("clean")
    for pack, family in clean._FAMILY.items():
        assert table[pack]["domain"] == family, pack


def test_indic_rows_follow_the_pack_name(table):
    for pack, r in table.items():
        if pack.startswith("ind-"):
            lang = pack.split("-")[1]
            assert (r["language"], r["script"], r["domain"]) == (lang, SCRIPT[lang], "indic"), pack


def test_code_rows_follow_the_pack_name(table):
    # the two non-parquet code packs are not named after a language: swallow-code-v2 is Python only, opc-annealing mixes them
    language = {"code-swallow-code-v2": "python", "code-opc-annealing": "code", "code-ling-coder-sqa": "code", "code-stack-v3": "code",
                "code-nemotron-code-v2": "code", "code-nemotron-cc-code": "code"}
    for pack, r in table.items():
        if pack.startswith("code-"):
            assert {k: r[k] for k in pack_table.FIELDS} == {"language": language.get(pack, pack[5:]), "script": "Latn",
                                                             "domain": "code", "lane": "code"}, pack


def test_row_matches_the_committed_sample():
    """The sample manifest was written before the table had licences, so only the four fields are compared."""
    sample = json.loads((SHARDS / "sample" / "code-go-train-000000.json").read_text(encoding="utf-8"))
    r = pack_table.row("code-go")
    assert {k: r[k] for k in pack_table.FIELDS} == {k: sample[v] for k, v in (
        ("language", "language"), ("script", "script"), ("domain", "domain"), ("lane", "capability_lane"))}


LICENCE_SOURCE = re.compile(r"teams/10-post-training/licences/licence_table\.md@[0-9a-f]{40} \(Stage 0\)")
SOURCE_LIST = SHARDS.parents[1] / "02-data-b" / "supply" / "source_list_v1.csv"
SOURCE_LIST_SOURCE = re.compile(r"teams/02-data-b/supply/source_list_v1\.csv@[0-9a-f]{40} \(licence_source: (.*)\)")


def test_every_pack_has_a_licence_and_where_it_is_recorded(table):
    """Lab rule 1 (TSAI, 28 Nov 2026): the licence and its source are kept for every pack; the source is the Stage 0 row of
    Team 10's licence table at a pinned revision. row() gives both, so every shard manifest records them. The 11 non-parquet
    packs have no row in Team 10's table yet: their source is the pack's licence columns in the source list at a commit."""
    with SOURCE_LIST.open(encoding="utf-8", newline="") as f:
        source_list = {r["pack_id"]: r for r in csv.DictReader(f)}
    for pack, r in table.items():
        assert set(pack_table.LICENCE) <= set(r), pack
        assert isinstance(r["license"], str) and r["license"].strip(), pack
        if pack in SOURCE_LIST_PACKS or pack in NON_PARQUET:
            match = SOURCE_LIST_SOURCE.fullmatch(r["license_source"])
            assert match and match.group(1) == source_list[pack]["licence_source"], (pack, r["license_source"])
            assert r["license"] == source_list[pack]["licence"], pack
        elif NEW_LANGS_SOURCE.fullmatch(r["license_source"]):  # the new Indic languages (new_langs_v1_pack_table.json): the card at a revision
            assert pack.startswith("ind-"), pack
        else:
            assert LICENCE_SOURCE.fullmatch(r["license_source"]), (pack, r["license_source"])
        assert pack_table.row(pack, table)["license"] == r["license"], pack


def test_every_pack_has_a_lane_from_the_agreed_six(table):
    assert pack_table.LANES == ("code", "code-adjacent", "english", "indic", "math", "science")
    assert {pack: r["lane"] for pack, r in table.items() if r["lane"] not in pack_table.LANES} == {}


def test_lane_counts_and_rule(table):
    lane_of = {"cadj": "code-adjacent", "code": "code", "en": "english", "ind": "indic", "math": "math", "sci": "science", "fr": "english", "de": "english", "es": "english"}
    for pack, r in table.items():
        assert r["lane"] == lane_of[pack.split("-")[0]], pack
    counts = {lane: sum(r["lane"] == lane for r in table.values()) for lane in pack_table.LANES}
    assert counts == {"code": 12, "code-adjacent": 3, "english": 10, "indic": 51, "math": 5, "science": 2}


def test_a_null_lane_is_refused(tmp_path):
    table = table_of(tmp_path, {"en-dclm": {**LICENSED, "lane": None}})
    with pytest.raises(pack_table.PackTableError, match="en-dclm has no lane"):
        pack_table.row("en-dclm", table)


@pytest.mark.parametrize("lane", ["general_language", "code_adjacent", "indic_hi", "general", "test", "Code"])
def test_a_lane_outside_the_agreed_six_is_refused_in_every_table(tmp_path, lane):
    with pytest.raises(pack_table.PackTableError, match="en-dclm.lane is .* expected one of code, code-adjacent"):
        table_of(tmp_path, {"en-dclm": {**LICENSED, "lane": lane}})


def test_an_unknown_pack_is_refused(table):
    with pytest.raises(pack_table.PackTableError, match="no-such-pack is not in pack_table.json"):
        pack_table.row("no-such-pack", table)


def test_row_is_a_copy(table):
    pack_table.row("code-go", table)["lane"] = "changed"
    assert table["code-go"]["lane"] == "code"


@pytest.mark.parametrize("bad, message", [
    ({"language": "go", "script": "Latn", "domain": "code"}, "has fields"),
    ({"language": "go", "script": "Latn", "domain": "code", "lane": "code", "x": "y"}, "has fields"),
    ({"language": "", "script": "Latn", "domain": "code", "lane": "code"}, "non-empty string or null"),
    ({"language": "go", "script": 7, "domain": "code", "lane": "code"}, "non-empty string or null"),
])
def test_a_malformed_row_is_refused(tmp_path, bad, message):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"packs": {"code-go": bad}}), encoding="utf-8")
    with pytest.raises(pack_table.PackTableError, match=message):
        pack_table.load(path)


LICENSED = {"language": "go", "script": "Latn", "domain": "code", "lane": "code",
            "license": "apache-2.0", "license_source": "licence_table.md at fb7d5e6"}


def table_of(tmp_path, rows):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"_comment": "a job's pack table", "packs": rows}), encoding="utf-8")
    return pack_table.load(path)


def test_a_table_with_licences_gives_them_in_the_row(tmp_path):
    """The shard job's table: a row also names the pack's licence and where that licence is recorded."""
    table = table_of(tmp_path, {"code-go": LICENSED, "en-dclm": {k: LICENSED[k] for k in pack_table.FIELDS}})
    assert pack_table.row("code-go", table) == LICENSED
    assert set(pack_table.row("en-dclm", table)) == set(pack_table.FIELDS)  # a row without them stays as it was


@pytest.mark.parametrize("field", ["license", "license_source", "lane"])
def test_a_null_licence_is_refused_like_a_null_lane(tmp_path, field):
    table = table_of(tmp_path, {"code-go": {**LICENSED, field: None}})
    with pytest.raises(pack_table.PackTableError, match=f"code-go has no {field} in pack_table.json"):
        pack_table.row("code-go", table)


@pytest.mark.parametrize("licence", ["CC-BY-NC-4.0", "CC-BY-ND-4.0", "CC-BY-NC-ND-4.0",
                                     "unstated (no LICENSE file in repo, checked 28 Nov)"])
def test_nc_nd_and_unstated_licences_are_accepted_and_kept(tmp_path, licence):
    """Lab rule 1 (TSAI, 28 Nov 2026): NC, ND and unstated are allowed, and the licence column is kept. Each is a
    recorded value that reaches the manifest unchanged; only a null (not looked up) is refused, as above. Where an
    unstated licence was looked for goes in the licence text, as Team 10 writes it; the source stays the Stage 0 row."""
    source = "teams/10-post-training/licences/licence_table.md@fc90ca045d54b1d37b92bd2d38ca3be64a697bdf (Stage 0)"
    r = {**LICENSED, "license": licence, "license_source": source}
    assert LICENCE_SOURCE.fullmatch(source)
    assert pack_table.row("code-go", table_of(tmp_path, {"code-go": r})) == r


@pytest.mark.parametrize("drop", ["license", "license_source"])
def test_a_licence_without_where_it_is_recorded_is_refused(tmp_path, drop):
    with pytest.raises(pack_table.PackTableError, match="has fields .*with or without license and license_source"):
        table_of(tmp_path, {"code-go": {k: v for k, v in LICENSED.items() if k != drop}})


def test_a_row_that_is_not_an_object_is_refused(tmp_path):
    with pytest.raises(pack_table.PackTableError, match="code-go has fields str"):
        table_of(tmp_path, {"code-go": "go"})
