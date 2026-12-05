"""What a missing url looks like to the two consumers of the url column (TK's third point on #1242): dedup rule 2 (rank_key,
through read_urls) and H3's url-key pairing (url_keys, url_pairs), for the four ways a part can say "no url": a null, an
empty string, and the placeholder text of TSAI's 30 Nov ruling for the attribution rows, with and without a "url: " prefix.
All data here is made up.

What the tests show (so what staging writes). A null and an empty string are the same to both: rule 2 ranks the copy as
having no url, and H3 builds no key. The placeholder text is a non-empty string: rank_key counts it as a known url (a long
copy with the placeholder then ties with a copy that has a real url on rule 2 and wins on length, which is wrong), while H3
is safe with it (it is not scheme://host..., so no key and no pair). So staged parts carry null for a missing url, never the
placeholder; the placeholder is written only by the attribution table builder (pipeline/attribution_v1.py) for its rows.

  python3 -B -m pytest teams/01-data-a/dedup/tests/test_missing_url.py
"""
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")
pytest.importorskip("torch")
import pyarrow.parquet as pq  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import dedup  # noqa: E402
import h3  # noqa: E402
import test_dedup as td  # noqa: E402  (make_run, run, the repo fixture)
import test_h3 as th  # noqa: E402  (a made-up H3 sample, the fake encoder)
from h3_signals import url_keys  # noqa: E402
from test_dedup import repo  # noqa: E402,F401  (fixture)

REAL = "https://example.org/p"
NULL, EMPTY, PLACEHOLDER, PREFIXED = None, "", "not in source data", "url: not in source data"
MISSING = [NULL, EMPTY, PLACEHOLDER, PREFIXED]
IDS = ["null", "empty", "placeholder", "prefixed placeholder"]
STORED_AS_NO_URL = [NULL, EMPTY]


# ---- dedup rule 2: rank_key, fed by read_urls

@pytest.mark.parametrize("value", MISSING, ids=IDS)
def test_read_urls_gives_a_null_and_an_empty_string_the_url_empty_and_keeps_any_text(tmp_path, value):
    part = tmp_path / "train" / "en-a" / "part-00000.parquet"
    part.parent.mkdir(parents=True)
    pq.write_table(pa.table({"doc_id": ["a", "b"], "url": pa.array([value, REAL], pa.string())}), part)
    docs = {0: {"split": "train", "part": "en-a/part-00000.parquet", "row_in_part": 0, "doc_id": "a"},
            1: {"split": "train", "part": "en-a/part-00000.parquet", "row_in_part": 1, "doc_id": "b"}}
    urls, parts, without = dedup.read_urls(tmp_path, docs)
    assert (parts, without) == (1, 0) and urls[1] == REAL
    assert urls[0] == (value or "")      # a null becomes "": the same as an empty string


def test_read_urls_reads_a_part_whose_url_column_is_all_null_and_so_stored_as_the_null_type(tmp_path):
    part = tmp_path / "train" / "en-a" / "part-00000.parquet"
    part.parent.mkdir(parents=True)
    pq.write_table(pa.table({"doc_id": ["a", "b"], "url": pa.nulls(2)}), part)
    assert pa.types.is_null(pq.read_schema(part).field("url").type)
    docs = {r: {"split": "train", "part": "en-a/part-00000.parquet", "row_in_part": r, "doc_id": "ab"[r]} for r in (0, 1)}
    assert dedup.read_urls(tmp_path, docs) == ({0: "", 1: ""}, 1, 0)


@pytest.mark.parametrize("value, ranks_as_known", [(NULL, False), (EMPTY, False), (PLACEHOLDER, True), (PREFIXED, True), (REAL, True)],
                         ids=["null", "empty", "placeholder", "prefixed placeholder", "real url"])
def test_rank_key_counts_only_a_null_or_empty_url_as_unknown(value, ranks_as_known):
    doc = {"row": 0, "words": 10, "pack": "en-a", "split": "train", "part": "p", "doc_id": "a"}
    key = dedup.rank_key(doc, {"en-a": 0}, {0: value})
    assert key[0] == (0 if ranks_as_known else 1)      # rule 2's key: a lower key wins
    assert dedup.rank_key(doc, {"en-a": 0}, None)[0] == 0   # no inputs at all: nothing is unknown, every copy ties


def survivor(repo, value):
    """Two copies of one document: the long one has `value` as its url, the short one a real url. (survivor, rule)."""
    td.make_run(repo, [("long", "en-a", "train", 300), ("short", "en-a", "train", 100)], [(0, 1, "H2", 0.9, "")])
    part = repo / "clean/train/en-a"
    part.mkdir(parents=True)
    pq.write_table(pa.table({"doc_id": ["long", "short"], "url": pa.array([value, REAL], pa.string())}), part / "part-00000.parquet")
    _, log = td.run(repo, inputs="clean")
    (removed,) = log.values()
    return removed["kept_id"], removed["priority_rule"]


@pytest.mark.parametrize("value", STORED_AS_NO_URL, ids=["null", "empty"])
def test_a_copy_with_no_url_loses_rule_2_to_a_copy_with_a_real_url(repo, value):
    assert survivor(repo, value) == ("short", 2)


@pytest.mark.parametrize("value", [PLACEHOLDER, PREFIXED], ids=["placeholder", "prefixed placeholder"])
def test_the_placeholder_text_in_a_part_is_ranked_as_a_real_url_so_staging_must_write_null(repo, value):
    """The wrong ranking TK asked about: with the text in the part the long copy ties with the real-url copy on rule 2 and
    wins on length (rule 3), where a null makes the real-url copy win. This documents what rank_key does today (it is not
    changed here); it is why staged parts carry null."""
    assert survivor(repo, value) == ("long", 3)


# ---- H3: the url key and the url pairs

@pytest.mark.parametrize("value", MISSING, ids=IDS)
def test_h3_builds_no_url_key_from_a_missing_url_of_any_of_the_four_forms(value):
    keys = url_keys(pa.array([value, value, REAL, REAL], pa.string())).to_pylist()
    assert keys[:2] == [None, None] and keys[2] == keys[3] and keys[2] is not None      # only the real url has a key


@pytest.mark.parametrize("value", MISSING, ids=IDS)
def test_h3_makes_no_url_pairs_among_documents_whose_url_is_missing(value):
    keys = url_keys(pa.array([value] * 6 + [REAL, REAL], pa.string()))
    a, b, groups, over = h3.url_pairs(keys, 20)
    assert sorted(zip(a.tolist(), b.tolist())) == [(6, 7)] and (groups, over) == (1, 0)    # the six missing ones pair with nothing


@pytest.mark.parametrize("value", MISSING, ids=IDS)
def test_an_h3_run_over_parts_whose_every_url_is_missing_finds_no_url_pair(tmp_path, monkeypatch, value):
    """Every document of the made-up sample gets `value` as its url (an all-null column too, which parquet stores as the null
    type): no url group, no url pair, and the pairs found by the embeddings are the same as with the sample's own urls."""
    parts = {name: [(d, t, value) for d, t, _ in docs] for name, docs in th.SAMPLE.items()}
    cfg = tmp_path / "h3_missing.json"
    cfg.write_text(json.dumps({"inputs": th.make_sample(tmp_path, parts), "out": "out/t", **th.BASE}))
    out, summary = th.run(monkeypatch, tmp_path, cfg)
    assert summary["url"] == {"groups_with_2_or_more": 0, "groups_over_url_group_max": 0, "pairs": 0}
    assert set(th.match_ids(out / "h3_matches.csv")) == {("e1", "h1"), ("e2", "h5")}
    if value is NULL:
        part = pq.read_table(tmp_path / "inputs/raw/en-x/Part_1/part-00000.parquet")
        assert pa.types.is_null(part.schema.field("url").type)      # the all-null column really was the null type


def test_control_the_samples_real_urls_still_make_a_url_pair(tmp_path, monkeypatch):
    out, summary = th.run(monkeypatch, tmp_path, th.make_config(tmp_path))
    assert summary["url"]["pairs"] == 1


def test_the_decision_is_documented_where_required_columns_is():
    pipeline = HERE.parents[1] / "pipeline"
    for path in (pipeline / "README.md", pipeline / "clean_job.py", pipeline / "stage_args.py",
                 HERE.parents[1] / "jobs" / "2026-11-19-first-training" / "README.md"):
        text = path.read_text(encoding="utf-8")
        assert "not in source data" in text and "null" in text and "rank" in text, path.name
