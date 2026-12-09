"""Team 9's 10 val_bpb plain-byte-table cases, run with Team 5's Artifacts (#1528) as the loader.

    python -B -m pytest -p no:cacheprovider -q teams/09-evaluation/val_bpb/tests/test_val_bpb_artifacts_1528.py

The cases are those of Team 9's own tests (fork branch g9-plain-byte-table 989ad2f8,
val_bpb/tests/test_val_bpb_plain_table.py); each test here keeps that test's name. val_bpb.py on main passes only a
.npz to Artifacts, so a fixture patches two of its functions, in this file only, the way the scorers' folder option
will: load_artifacts gives a folder to Artifacts with duplicate_rows= and pos_dim= (the model config's ke_max_pos), and
the byte table sha256 of a folder is Artifacts' table_file_sha256 (the sha256 of its byte_table.sha256 listing).
Artifacts and the rest of val_bpb.py run as they are.

1. p1536: its npz table written as a plain table (no repeated rows) gives the same fields and the same numbers.
2. The final dictionary's form, small: p1536, then learned units, the 12 forced rows and extra rows, by the rule of
   TSAI's export scripts (#1510 head d41713dc, form A). Repeated rows (four forced rows among them) are in
   duplicate_rows.tsv and not in tokenizer.json; every other row is a vocab piece at its own id ("Ġ<PHONE>").

CPU only, about a minute.
"""
import hashlib
import json
import math
import re
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import val_bpb  # noqa: E402
from test_val_bpb import EOS, REPO, TEXTS, TINY, write_packs, write_shards  # noqa: E402

pytest.importorskip("torch")
sys.path.insert(0, str(REPO / val_bpb.HARNESS05))
from week2.artifacts import Artifacts, plain_table_listing  # noqa: E402

TOKENIZER = REPO / "teams/03-tokenizer/release/tokenizer.json"
POS = TINY["ke_max_pos"]
PLACEHOLDERS = ("<EMAIL>", "<PHONE>", "<ADDRESS>", "<NAME>", "<ID>", "<SECRET>")
FORCED_ROWS = [p.encode() for p in PLACEHOLDERS] + [b" " + p.encode() for p in PLACEHOLDERS]
REPEATED_FORCED = (b"<EMAIL>", b"<NAME>", b" <EMAIL>", b" <NAME>")
LEARNED = [b" monsoon", b" Kerala", b"<EMAIL>", b" farmers", b"<NAME>", b" <EMAIL>", b" <NAME>", b" return", b"the",
           " ನಗರ".encode(), b" monsoon", b"e"]
EXTRA = ["ಬೆಂಗಳೂರು".encode(), " ರಾಜಧಾನಿ".encode(), b" Kerala", "ಬೆಂಗಳೂರು".encode()]
TEXTS_PLAIN = {pack: list(texts) for pack, texts in TEXTS.items()}
TEXTS_PLAIN["en-dclm"].append("<EMAIL> wrote to <NAME> at <EMAIL>, id:<ID>. Reply to  <SECRET>; <email> stays.")
TEXTS_PLAIN["code-python"].append('send("<EMAIL>", to=<PHONE>, cc=(<NAME>), bcc= <NAME>)\n')
BATCH = ["--max-batch-tokens", "64"]
DUPLICATE_ROWS = {}  # table folder -> its duplicate_rows.tsv when it is not in the folder


@pytest.fixture(autouse=True)
def folder_input(monkeypatch):
    """What the scorers' folder option does: a folder goes to Artifacts with duplicate_rows= and pos_dim=."""
    npz_load, file_sha = val_bpb.load_artifacts, val_bpb.sha256_file

    def load_artifacts(t5, a, m):
        table = Path(a.byte_table)
        if not table.is_dir():
            return npz_load(t5, a, m)
        return t5.Artifacts(a.tokenizer, table, expected_tokenizer_sha=a.tokenizer_sha256,
                            expected_vocab=m["vocab_size"],
                            duplicate_rows=DUPLICATE_ROWS.get(table, table / "duplicate_rows.tsv"),
                            pos_dim=m["ke_max_pos"])

    def sha256_file(path):
        path = Path(path)
        if not path.is_dir():
            return file_sha(path)
        rows = (path / "byte_table_lengths.u8").stat().st_size
        return hashlib.sha256(plain_table_listing(path, rows).encode("ascii")).hexdigest()

    monkeypatch.setattr(val_bpb, "load_artifacts", load_artifacts)
    monkeypatch.setattr(val_bpb, "sha256_file", sha256_file)
    yield
    DUPLICATE_ROWS.clear()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def byte_level():
    alphabet = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars, extra = alphabet.copy(), 0
    for b in range(256):
        if b not in alphabet:
            alphabet.append(b)
            chars.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(alphabet, chars)}


def p1536_rows():
    import numpy as np

    with np.load(REPO / val_bpb.BYTE_TABLE, allow_pickle=False) as z:
        b, n = z["bytes"], z["lengths"]
        return [b[i, : int(n[i])].tobytes() for i in range(len(n))]


def export(folder: Path, rows):
    """TSAI's export rule (#1510, form A): the plain table, and a tokenizer.json with p1536's entries plus one
    byte-level vocab piece at its own id per new distinct row above them, forced rows included; repeats in
    duplicate_rows.tsv."""
    import numpy as np

    folder.mkdir(parents=True)
    lengths = np.array([len(r) for r in rows], dtype=np.uint8)
    offsets = np.zeros(len(rows) + 1, dtype="<u4")
    offsets[1:] = np.cumsum(lengths.astype(np.uint64))
    files = {"byte_table_lengths.u8": lengths.tobytes(), "byte_table_bytes.bin": b"".join(rows),
             "byte_table_offsets.u32": offsets.tobytes()}
    for name, data in files.items():
        (folder / name).write_bytes(data)
    (folder / "byte_table.sha256").write_text(
        f"rows {len(rows)}\n" + "".join(f"{sha256_bytes(d)}  {n}\n" for n, d in files.items()), encoding="utf-8",
        newline="\n")
    spec = json.loads(TOKENIZER.read_text(encoding="utf-8"))
    base = len(spec["model"]["vocab"])
    to_char = byte_level()
    first, dups = {}, []
    for i, r in enumerate(rows):
        if r in first:
            dups.append((i, first[r]))
        else:
            first[r] = i
    tok = folder.parent / f"{folder.name}_tokenizer.json"
    (folder / "duplicate_rows.tsv").write_text(
        "id\tfirst_id_with_same_bytes\n" + "".join(f"{i}\t{j}\n" for i, j in dups), encoding="utf-8", newline="\n")
    if len(rows) == base:  # nothing above p1536: the release file itself, byte for byte (its sha256 is p1536's)
        tok.write_bytes(TOKENIZER.read_bytes())
        return tok, dict(dups)
    for i in range(base, len(rows)):
        if first[rows[i]] != i:
            continue
        spec["model"]["vocab"]["".join(to_char[b] for b in rows[i])] = i
    tok.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8", newline="\n")
    return tok, dict(dups)


class ForcedFirst:
    """Stands in for the production encoder (TSAI's rule): the forced strings first, leftmost and longest, never merged;
    between them a greedy longest match over the first id of every other row."""

    def __init__(self, rows, forced: dict, tokenizer_sha: str):
        self.tokenizer_sha, self.forced = tokenizer_sha, forced
        alternatives = sorted(forced, key=len, reverse=True)
        self.pattern = re.compile(b"|".join(map(re.escape, alternatives))) if alternatives else None
        reserved = set(forced.values())
        self.lookup = {}
        for i, r in enumerate(rows):
            if i not in reserved:
                self.lookup.setdefault(r, i)

    def greedy(self, raw):
        ids, i = [], 0
        while i < len(raw):
            n = next(n for n in range(min(POS, len(raw) - i), 0, -1) if raw[i:i + n] in self.lookup)
            ids.append(self.lookup[raw[i:i + n]])
            i += n
        return ids

    def encode(self, text):
        raw, ids, start = text.encode("utf-8"), [], 0
        for m in self.pattern.finditer(raw) if self.pattern else ():
            ids += self.greedy(raw[start:m.start()]) + [self.forced[m.group()]]
            start = m.end()
        return ids + self.greedy(raw[start:])


def counts_prior(root: Path, vocab: int, tok_sha: str) -> dict:
    """A unigram counts file of the vocabulary's size (Team 5's KAS reads p1536's 131,072-id file unless told)."""
    spec = json.loads(TOKENIZER.read_text(encoding="utf-8"))
    specials = sorted(t["id"] for t in spec["added_tokens"])
    counts = {"tokenizer_sha256": tok_sha, "vocab_size": vocab, "total": [1] * vocab, "eos_id": EOS,
              "special_ids": specials,
              "summary": {"tokens": vocab, "ids_seen": vocab, "ids_zero": 0, "special_ids_seen": len(specials), "docs": 1},
              "sources": {"synthetic": {"sha256": "0" * 64, "bytes": 0, "docs": 1, "tokens": vocab}}}
    path = root / "counts.json"
    path.write_text(json.dumps(counts), encoding="utf-8", newline="\n")
    return {"path": str(path), "sha256": sha256_bytes(path.read_bytes()), "tokenizer_sha256": tok_sha}


def write_npz(path: Path, rows, tok_sha: str):
    """Team 4's format-v2 raw table of the same rows."""
    import numpy as np

    b = np.zeros((len(rows), POS), dtype=np.uint8)
    n = np.array([len(r) for r in rows], dtype=np.int16)
    for i, r in enumerate(rows):
        b[i, : len(r)] = np.frombuffer(r, dtype=np.uint8)
    h = hashlib.sha256(f"ke2-table-v2|raw|{POS}|".encode())
    h.update(b.tobytes())
    h.update(n.tobytes())
    np.savez(path, bytes=b, lengths=n, pos_dim=np.int64(POS), kind=np.str_("raw"), format_version=np.int64(2),
             tokenizer_sha256=np.str_(tok_sha), table_sha256=np.str_(h.hexdigest()), n_truncated=np.int64(0),
             n_empty_rows=np.int64(0))


def run(out: Path, *args, config: Path, tokenizer: Path, tok_sha: str, table: Path):
    val_bpb.main([*args, *(['--allow-flat-shards'] if '--shards' in args else []), "--repo", str(REPO), "--model-config", str(config), "--tokenizer", str(tokenizer),
                  "--tokenizer-sha256", tok_sha, "--byte-table", str(table), "--random-init", *BATCH,
                  "--out", str(out)])
    return json.loads((out / "val_bpb.json").read_text(encoding="utf-8"))


def write_config(path: Path, **model):
    path.write_text(json.dumps({"config": {"model": {**TINY, **model}}}), encoding="utf-8")
    return path


def numbers(doc):
    keep = ("pack", "bits", "bpb", "scored_tokens", "utf8_bytes", "ids_above_p1536")
    return [{k: row.get(k) for k in keep} for row in doc["result"]["packs"]], doc["result"]["all"]


def listing_sha(folder: Path) -> str:
    return sha256_bytes((folder / "byte_table.sha256").read_bytes())


# --- 1. p1536: plain folder == npz ---------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def p1536(tmp_path_factory):
    root = tmp_path_factory.mktemp("p1536")
    rows = p1536_rows()
    tok, dups = export(root / "table", rows)
    assert dups == {} and tok.read_bytes() == TOKENIZER.read_bytes()  # p1536 has no repeated row
    return dict(root=root, rows=rows, table=root / "table", tok=tok, sha=sha256_bytes(tok.read_bytes()),
                config=write_config(root / "config.json"))


def test_p1536_plain_table_gives_team5_fields(p1536):
    t5 = val_bpb.Team5(REPO)
    a = type("A", (), dict(tokenizer=TOKENIZER, byte_table=REPO / val_bpb.BYTE_TABLE,
                           tokenizer_sha256=val_bpb.P1536_SHA256))()
    team5 = val_bpb.load_artifacts(t5, a, {"vocab_size": 131072})
    a.byte_table, a.tokenizer, a.tokenizer_sha256 = p1536["table"], p1536["tok"], p1536["sha"]
    plain = val_bpb.load_artifacts(t5, a, {"vocab_size": 131072, "ke_max_pos": POS})
    import numpy as np

    assert np.array_equal(plain.bytes, team5.bytes) and np.array_equal(plain.lengths, team5.lengths)
    assert plain.lengths.dtype == team5.lengths.dtype and plain.bytes.dtype == team5.bytes.dtype
    assert plain.table_content_sha == team5.table_content_sha
    assert (plain.bos_id, plain.pad_id, plain.eos_id, plain.pos_dim, plain.normalize_input) == \
        (team5.bos_id, team5.pad_id, team5.eos_id, team5.pos_dim, team5.normalize_input)
    assert plain.identity()["table_file_sha256"] == listing_sha(p1536["table"])
    text = TEXTS["ind-kn-sangraha-v"][0] + TEXTS["code-python"][0]
    assert plain.encode(text) == team5.encode(text)


@pytest.mark.parametrize("mode", ["--shards", "--packs"])
def test_p1536_plain_table_scores_the_same_numbers_as_the_npz(tmp_path, p1536, mode):
    """The same p1536 tokenizer.json for both runs, so only the table format differs."""
    tok = p1536["tok"]
    write_npz(tmp_path / "table.npz", p1536["rows"], p1536["sha"])
    inputs = tmp_path / "in"
    if mode == "--shards":
        write_shards(inputs, ForcedFirst(p1536["rows"], {}, p1536["sha"]))
    else:
        write_packs(inputs)
    kw = dict(config=p1536["config"], tokenizer=tok, tok_sha=p1536["sha"])
    npz = run(tmp_path / "npz", mode, str(inputs), table=tmp_path / "table.npz", **kw)
    plain = run(tmp_path / "plain", mode, str(inputs), table=p1536["table"], **kw)
    assert numbers(npz) == numbers(plain)
    assert npz["header"]["byte_table_sha256"] == sha256_bytes((tmp_path / "table.npz").read_bytes())
    assert plain["header"]["byte_table_sha256"] == listing_sha(p1536["table"])


# --- 2. the final dictionary's form ----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def dic(tmp_path_factory):
    root = tmp_path_factory.mktemp("dictionary")
    rows = p1536_rows()
    forced_start = len(rows) + len(LEARNED)
    rows = rows + LEARNED + FORCED_ROWS + EXTRA
    tok, dups = export(root / "table", rows)
    sha = sha256_bytes(tok.read_bytes())
    forced = {r: forced_start + k for k, r in enumerate(FORCED_ROWS)}
    vocab = len(rows)
    config = write_config(root / "config.json", vocab_size=vocab, kas_prior=counts_prior(root, vocab, sha))
    encoder = ForcedFirst(rows, forced, sha)
    shards = root / "shards"
    write_shards(shards, encoder, texts_by_pack=TEXTS_PLAIN)
    return dict(root=root, rows=rows, table=root / "table", tok=tok, sha=sha, dups=dups, forced=forced, config=config,
                encoder=encoder, shards=shards)


def load(dic, **kw):
    args = dict(expected_tokenizer_sha=dic["sha"], expected_vocab=len(dic["rows"]),
                duplicate_rows=dic["table"] / "duplicate_rows.tsv", pos_dim=POS)
    args.update(kw)
    return Artifacts(dic["tok"], dic["table"], **args)


def test_the_dictionary_has_indic3s_four_repeated_forced_rows(dic):
    repeated = {dic["forced"][r] for r in REPEATED_FORCED}
    assert repeated <= set(dic["dups"]) and len(dic["dups"]) > len(repeated)
    spec = json.loads(dic["tok"].read_text(encoding="utf-8"))
    assert not set(dic["forced"].values()) & {t["id"] for t in spec["added_tokens"]}  # form A: no forced added token
    vocab_ids = set(spec["model"]["vocab"].values())
    assert {i for r, i in dic["forced"].items() if r not in REPEATED_FORCED} <= vocab_ids and not repeated & vocab_ids
    assert spec["model"]["vocab"]["Ġ<PHONE>"] == dic["forced"][b" <PHONE>"]
    art = load(dic)  # and Artifacts gives every one of them its bytes
    for r, i in dic["forced"].items():
        assert art.bytes[i, : art.lengths[i]].tobytes() == r


def test_shards_score_the_repeated_forced_ids_over_the_stored_bytes(tmp_path, dic):
    doc = run(tmp_path / "out", "--shards", str(dic["shards"]), config=dic["config"], tokenizer=dic["tok"],
              tok_sha=dic["sha"], table=dic["table"])
    h, res = doc["header"], doc["result"]
    assert h["vocab_size"] == len(dic["rows"]) and h["byte_table_sha256"] == listing_sha(dic["table"])
    ids = {pack: [dic["encoder"].encode(t) for t in texts] for pack, texts in TEXTS_PLAIN.items()}
    scored = {t for docs in ids.values() for d in docs for t in d}
    assert {dic["forced"][r] for r in REPEATED_FORCED} <= scored  # the repeated forced ids really are scored
    for row in res["packs"]:
        texts = TEXTS_PLAIN[row["pack"]]
        assert row["utf8_bytes"] == sum(len(t.encode("utf-8")) for t in texts)
        assert row["scored_tokens"] == sum(len(d) + 1 for d in ids[row["pack"]])
        assert row["ids_above_p1536"] == sum(t >= val_bpb.P1536_VOCAB for d in ids[row["pack"]] for t in d) > 0
        assert math.isfinite(row["bpb"]) and row["bpb"] > 0


def test_team5_artifacts_stops_on_the_same_dictionary(tmp_path, dic):
    """The dictionary as a .npz: Artifacts' npz path still reads every row from tokenizer.json, so it stops."""
    write_npz(tmp_path / "table.npz", dic["rows"], dic["sha"])
    with pytest.raises(ValueError, match="hole in id space|Vocabulary mismatch"):
        run(tmp_path / "out", "--shards", str(dic["shards"]), config=dic["config"], tokenizer=dic["tok"],
            tok_sha=dic["sha"], table=tmp_path / "table.npz")


def test_text_mode_refuses_above_p1536_even_when_hf_reaches_a_learned_piece(tmp_path, dic):
    """Form A: p1536's ignore_merges gives a word that is a whole learned piece (" monsoon") its dictionary id, while
    splitting placeholders into p1536 pieces. Above p1536 both text modes (--packs and --jsonl) refuse tokenizer.json
    ids outright and point to --shards, even when HF reaches a learned piece above p1536."""
    kw = dict(config=dic["config"], tokenizer=dic["tok"], tok_sha=dic["sha"], table=dic["table"])
    art = load(dic)
    spec = json.loads(dic["tok"].read_text(encoding="utf-8"))
    assert all(art.tokenizer.token_to_id(p) == i for p, i in spec["model"]["vocab"].items())
    ids = {t for texts in TEXTS_PLAIN.values() for text in texts for t in art.encode(text)}
    assert dic["rows"].index(b" monsoon") in ids and not ids & set(dic["forced"].values())

    reach = {pack: TEXTS_PLAIN[pack] for pack in ("en-dclm", "ind-kn-sangraha-v")}
    write_packs(tmp_path / "packs", reach)
    with pytest.raises(SystemExit, match="above p1536's .* Score production-encoded shards with --shards"):
        run(tmp_path / "out", "--packs", str(tmp_path / "packs"), **kw)

    write_packs(tmp_path / "code", {"code-python": TEXTS_PLAIN["code-python"]})
    with pytest.raises(SystemExit, match="code-python.jsonl: .* above p1536's .* Score production-encoded shards with --shards"):
        run(tmp_path / "out2", "--packs", str(tmp_path / "code"), **kw)

    jsonl = tmp_path / "heldout.jsonl"
    jsonl.write_text("".join(json.dumps({"id": f"d{i}", "text": t}) + "\n"
                             for i, t in enumerate(TEXTS_PLAIN["en-dclm"])), encoding="utf-8")
    sources = tmp_path / "sources.jsonl"
    sources.write_text("".join(json.dumps({"id": f"d{i}", "slice": "en-dclm"}) + "\n"
                               for i in range(len(TEXTS_PLAIN["en-dclm"]))), encoding="utf-8")
    with pytest.raises(SystemExit, match="heldout.jsonl: .* above p1536's .* Score production-encoded shards with --shards"):
        run(tmp_path / "out3", "--jsonl", str(jsonl), "--sources", str(sources), **kw)


def test_a_bad_duplicate_list_stops_the_run(tmp_path, dic):
    table = tmp_path / "table"
    shutil.copytree(dic["table"], table)
    lines = (table / "duplicate_rows.tsv").read_text(encoding="utf-8").splitlines()
    (table / "duplicate_rows.tsv").write_text("\n".join([lines[0]] + lines[2:]) + "\n", encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match=rf"duplicate_rows.tsv lists {len(dic['dups']) - 1:,} repeated rows, the table "
                                         rf"has {len(dic['dups']):,}"):
        run(tmp_path / "out", "--shards", str(dic["shards"]), config=dic["config"], tokenizer=dic["tok"],
            tok_sha=dic["sha"], table=table)


def test_the_duplicate_list_can_be_given_from_another_folder(tmp_path, dic):
    table, docs = tmp_path / "table", tmp_path / "docs"
    shutil.copytree(dic["table"], table)
    docs.mkdir()
    (table / "duplicate_rows.tsv").rename(docs / "duplicate_rows.tsv")
    DUPLICATE_ROWS[table] = docs / "duplicate_rows.tsv"
    kw = dict(config=dic["config"], tokenizer=dic["tok"], tok_sha=dic["sha"])
    moved = run(tmp_path / "out", "--shards", str(dic["shards"]), table=table, **kw)
    here = run(tmp_path / "here", "--shards", str(dic["shards"]), table=dic["table"], **kw)
    assert numbers(moved) == numbers(here)


def test_a_plain_table_needs_ke_max_pos_and_duplicate_rows_needs_a_folder(tmp_path, dic):
    """Team 9's loader: a folder needs ke_max_pos (pos_dim), and --duplicate-rows goes only with a folder. In Artifacts
    the same two rules are its pos_dim= and duplicate_rows= inputs (val_bpb's options for them are the scorers' part)."""
    with pytest.raises(ValueError, match=r"needs duplicate_rows .* and pos_dim"):
        load(dic, pos_dim=None)
    with pytest.raises(ValueError, match=r"needs duplicate_rows .* and pos_dim"):
        load(dic, duplicate_rows=None)
    with pytest.raises(ValueError, match="inputs of a plain byte table folder"):
        Artifacts(TOKENIZER, REPO / val_bpb.BYTE_TABLE, expected_tokenizer_sha=val_bpb.P1536_SHA256,
                  expected_vocab=131072, duplicate_rows=dic["table"] / "duplicate_rows.tsv")
