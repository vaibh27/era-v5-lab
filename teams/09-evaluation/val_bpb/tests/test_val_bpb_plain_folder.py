"""val_bpb.py with a plain byte table folder (the final dictionary's format, #1510), read by Team 5's Artifacts (#1528).

1. No change for p1536: its npz rows written as a plain table folder (no repeated row) give the same table content
   hash and the same numbers as the npz, in shard and text mode. Only the table's recorded hash and format differ.
2. The final dictionary's form, small (plain_table_fixture.py): rows that repeat an earlier row are in
   duplicate_rows.tsv and not in tokenizer.json, four forced rows among them, as in indic3. Shards from a stand-in for
   the production encoder score the repeated forced ids; the header records the table listing's sha256 (Team 5's
   table_file_sha256), duplicate_rows.tsv and its sha256, and the bytes per row.
3. Wrong input stops the run: a folder without --duplicate-rows or --pos-dim, an npz with either, --pos-dim not the
   model's ke_max_pos, a duplicate_rows.tsv that misses a row.

Nothing in val_bpb.py or Team 5's code is patched. CPU only, about a minute.

  python -m pytest -q teams/09-evaluation/val_bpb/tests/test_val_bpb_plain_folder.py
"""
import json
import math
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import val_bpb  # noqa: E402
from plain_table_fixture import (  # noqa: E402
    POS, REPEATED_FORCED, TEXTS_PLAIN, TOKENIZER, ForcedFirst, counts_prior, dictionary_rows, export, listing_sha256,
    p1536_rows, sha256_bytes, write_config, write_npz)
from test_val_bpb import REPO, write_packs, write_shards  # noqa: E402

pytest.importorskip("torch")
BATCH = ["--max-batch-tokens", "64"]


def run(out: Path, *args, config: Path, tokenizer: Path, tok_sha: str, table: Path):
    val_bpb.main([*args, *(['--allow-flat-shards'] if '--shards' in args else []), "--repo", str(REPO), "--model-config", str(config), "--tokenizer", str(tokenizer),
                  "--tokenizer-sha256", tok_sha, "--byte-table", str(table), "--random-init", *BATCH,
                  "--out", str(out)])
    return json.loads((out / "val_bpb.json").read_text(encoding="utf-8"))


def folder_flags(table: Path, pos=POS):
    return ["--duplicate-rows", str(table / "duplicate_rows.tsv"), "--pos-dim", str(pos)]


def numbers(doc):
    keep = ("pack", "bits", "bpb", "scored_tokens", "utf8_bytes", "ids_above_p1536")
    return [{k: row.get(k) for k in keep} for row in doc["result"]["packs"]], doc["result"]["all"]


# --- 1. p1536: plain folder == npz ---------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def p1536(tmp_path_factory):
    root = tmp_path_factory.mktemp("p1536")
    rows = p1536_rows()
    tok, dups = export(root / "table", rows)
    assert dups == {} and tok.read_bytes() == TOKENIZER.read_bytes()  # p1536 has no repeated row
    return dict(root=root, rows=rows, table=root / "table", tok=tok, sha=sha256_bytes(tok.read_bytes()),
                config=write_config(root / "config.json"))


def test_p1536_folder_gives_the_npz_rows_and_content_hash(p1536):
    import numpy as np

    t5 = val_bpb.Team5(REPO)
    a = type("A", (), dict(tokenizer=TOKENIZER, byte_table=REPO / val_bpb.BYTE_TABLE,
                           tokenizer_sha256=val_bpb.P1536_SHA256))()
    npz = val_bpb.load_artifacts(t5, a, {"vocab_size": 131072})
    a.byte_table, a.duplicate_rows, a.pos_dim = p1536["table"], p1536["table"] / "duplicate_rows.tsv", POS
    plain = val_bpb.load_artifacts(t5, a, {"vocab_size": 131072})
    assert np.array_equal(plain.bytes, npz.bytes) and np.array_equal(plain.lengths, npz.lengths)
    assert plain.table_content_sha == npz.table_content_sha
    assert plain.table_file_sha == listing_sha256(p1536["table"]) != npz.table_file_sha
    assert plain.identity()["duplicate_rows_sha256"] == sha256_bytes((p1536["table"] / "duplicate_rows.tsv").read_bytes())
    assert "duplicate_rows_sha256" not in npz.identity()


@pytest.mark.parametrize("mode", ["--shards", "--packs"])
def test_p1536_folder_scores_the_same_numbers_as_the_npz(tmp_path, p1536, mode):
    """The same p1536 tokenizer.json for both runs, so only the table format differs."""
    write_npz(tmp_path / "table.npz", p1536["rows"], p1536["sha"])
    inputs = tmp_path / "in"
    if mode == "--shards":
        write_shards(inputs, ForcedFirst(p1536["rows"], {}, p1536["sha"]))
    else:
        write_packs(inputs)
    kw = dict(config=p1536["config"], tokenizer=p1536["tok"], tok_sha=p1536["sha"])
    npz = run(tmp_path / "npz", mode, str(inputs), table=tmp_path / "table.npz", **kw)
    plain = run(tmp_path / "plain", mode, str(inputs), *folder_flags(p1536["table"]), table=p1536["table"], **kw)
    assert numbers(npz) == numbers(plain)
    h, g = npz["header"], plain["header"]
    assert h["byte_table_sha256"] == sha256_bytes((tmp_path / "table.npz").read_bytes())
    assert not {"byte_table_format", "duplicate_rows", "duplicate_rows_sha256", "pos_dim"} & set(h)  # npz: as before
    assert g["byte_table_sha256"] == listing_sha256(p1536["table"])
    assert (g["byte_table_format"], g["duplicate_rows"], g["pos_dim"]) == ("plain", "duplicate_rows.tsv", POS)
    assert g["duplicate_rows_sha256"] == sha256_bytes((p1536["table"] / "duplicate_rows.tsv").read_bytes())
    md = (tmp_path / "plain" / "val_bpb.md").read_text(encoding="utf-8")
    assert f"duplicate rows `duplicate_rows.tsv` sha256 `{g['duplicate_rows_sha256']}`" in md


# --- 2. the final dictionary's form --------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def dic(tmp_path_factory):
    root = tmp_path_factory.mktemp("dictionary")
    rows, forced = dictionary_rows()
    tok, dups = export(root / "table", rows)
    sha = sha256_bytes(tok.read_bytes())
    vocab = len(rows)
    config = write_config(root / "config.json", vocab_size=vocab, kas_prior=counts_prior(root, vocab, sha))
    encoder = ForcedFirst(rows, forced, sha)
    shards = root / "shards"
    write_shards(shards, encoder, texts_by_pack=TEXTS_PLAIN)
    return dict(root=root, rows=rows, table=root / "table", tok=tok, sha=sha, dups=dups, forced=forced, config=config,
                encoder=encoder, shards=shards)


def test_the_dictionary_has_indic3s_four_repeated_forced_rows(dic):
    repeated = {dic["forced"][r] for r in REPEATED_FORCED}
    assert repeated <= set(dic["dups"]) and len(dic["dups"]) > len(repeated)
    spec = json.loads(dic["tok"].read_text(encoding="utf-8"))
    assert not set(dic["forced"].values()) & {t["id"] for t in spec["added_tokens"]}  # form A: no forced added token
    vocab_ids = set(spec["model"]["vocab"].values())
    assert {i for r, i in dic["forced"].items() if r not in REPEATED_FORCED} <= vocab_ids and not repeated & vocab_ids
    assert spec["model"]["vocab"]["Ġ<PHONE>"] == dic["forced"][b" <PHONE>"]


def test_shards_score_the_repeated_forced_ids_through_team5_artifacts(tmp_path, dic):
    doc = run(tmp_path / "out", "--shards", str(dic["shards"]), *folder_flags(dic["table"]), config=dic["config"],
              tokenizer=dic["tok"], tok_sha=dic["sha"], table=dic["table"])
    h, res = doc["header"], doc["result"]
    assert h["vocab_size"] == len(dic["rows"]) and h["byte_table_format"] == "plain" and h["pos_dim"] == POS
    assert h["byte_table_sha256"] == listing_sha256(dic["table"])
    assert h["duplicate_rows_sha256"] == sha256_bytes((dic["table"] / "duplicate_rows.tsv").read_bytes())
    ids = {pack: [dic["encoder"].encode(t) for t in texts] for pack, texts in TEXTS_PLAIN.items()}
    scored = {t for docs in ids.values() for d in docs for t in d}
    assert {dic["forced"][r] for r in REPEATED_FORCED} <= scored  # the repeated forced ids really are scored
    for row in res["packs"]:
        texts = TEXTS_PLAIN[row["pack"]]
        assert row["utf8_bytes"] == sum(len(t.encode("utf-8")) for t in texts)
        assert row["scored_tokens"] == sum(len(d) + 1 for d in ids[row["pack"]])
        assert row["ids_above_p1536"] == sum(t >= val_bpb.P1536_VOCAB for d in ids[row["pack"]] for t in d) > 0
        assert math.isfinite(row["bpb"]) and row["bpb"] > 0


def test_the_duplicate_list_can_sit_in_another_folder(tmp_path, dic):
    table, docs = tmp_path / "byte_table", tmp_path / "docs"  # #1510 keeps it in docs/, beside package/
    shutil.copytree(dic["table"], table)
    docs.mkdir()
    (table / "duplicate_rows.tsv").rename(docs / "duplicate_rows.tsv")
    doc = run(tmp_path / "out", "--shards", str(dic["shards"]), "--duplicate-rows", str(docs / "duplicate_rows.tsv"),
              "--pos-dim", str(POS), config=dic["config"], tokenizer=dic["tok"], tok_sha=dic["sha"], table=table)
    assert doc["header"]["duplicate_rows"] == "duplicate_rows.tsv"


# --- 3. wrong input stops the run ----------------------------------------------------------------------------------

def test_a_folder_needs_both_flags(tmp_path, dic):
    kw = dict(config=dic["config"], tokenizer=dic["tok"], tok_sha=dic["sha"], table=dic["table"])
    for k, flags in enumerate(([], ["--pos-dim", str(POS)], ["--duplicate-rows", str(dic["table"] / "duplicate_rows.tsv")])):
        with pytest.raises(ValueError, match="A plain byte table needs duplicate_rows .* and pos_dim"):
            run(tmp_path / f"out{k}", "--shards", str(dic["shards"]), *flags, **kw)


def test_an_npz_takes_neither_flag(tmp_path, dic):
    kw = dict(config=write_config(tmp_path / "p1536.json"), tokenizer=TOKENIZER, tok_sha=val_bpb.P1536_SHA256,
              table=REPO / val_bpb.BYTE_TABLE)
    for k, flags in enumerate((folder_flags(dic["table"]), ["--pos-dim", str(POS)])):
        with pytest.raises(ValueError, match="duplicate_rows and pos_dim are inputs of a plain byte table folder"):
            run(tmp_path / f"out{k}", "--shards", str(dic["shards"]), *flags, **kw)


def test_pos_dim_must_be_the_models_ke_max_pos(tmp_path, dic):
    with pytest.raises(SystemExit, match=f"--pos-dim {POS + 8} differs from the model config's ke_max_pos {POS}"):
        run(tmp_path / "out", "--shards", str(dic["shards"]), *folder_flags(dic["table"], POS + 8),
            config=dic["config"], tokenizer=dic["tok"], tok_sha=dic["sha"], table=dic["table"])


def test_a_duplicate_list_that_misses_a_row_stops_the_run(tmp_path, dic):
    table = tmp_path / "table"
    shutil.copytree(dic["table"], table)
    lines = (table / "duplicate_rows.tsv").read_text(encoding="utf-8").splitlines()
    (table / "duplicate_rows.tsv").write_text("\n".join([lines[0]] + lines[2:]) + "\n", encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match=f"duplicate_rows.tsv lists {len(lines) - 2:,} repeated rows, the table has "
                                         f"{len(lines) - 1:,}"):
        run(tmp_path / "out", "--shards", str(dic["shards"]), *folder_flags(table), config=dic["config"],
            tokenizer=dic["tok"], tok_sha=dic["sha"], table=table)
