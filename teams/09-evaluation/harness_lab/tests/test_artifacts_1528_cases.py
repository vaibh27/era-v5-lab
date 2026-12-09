"""Team 9's 30 plain-byte-table loader cases, run against Team 5's Artifacts (#1528).

    python -B -m pytest -p no:cacheprovider -q teams/09-evaluation/harness_lab/tests/test_artifacts_1528_cases.py
    python -B teams/09-evaluation/harness_lab/tests/test_artifacts_1528_cases.py     # prints each case's message

The cases are those of Team 9's own loader tests (fork branch g9-plain-byte-table 989ad2f8,
harness_lab/tests/test_plain_byte_table.py); each test here keeps that test's name. The loader is now Team 5's
Artifacts(tokenizer, <folder>, duplicate_rows=, pos_dim=) from teams/05-architecture/harness/week2/artifacts.py, called
as it is; nothing is patched.

A small dictionary stands in for indic3, written by the rule of TSAI's export scripts (#1510 head d41713dc,
package/export_byte_table.py and export_tokenizer_json.py, form A): a byte-level base with BOS, PAD and EOS, learned
units, the 12 forced rows, then extra rows. Some rows repeat an earlier row's bytes, four forced rows among them
(<EMAIL>, <NAME>, " <EMAIL>", " <NAME>", as in indic3). A repeated row has no tokenizer.json entry and is listed in
duplicate_rows.tsv; every other row above the base is a vocab piece at its own id ("Ġ<PHONE>"), no added token.

The 9 cases where Artifacts did not do what the Team 9 loader did (#1528) were fixed by Team 5's #1576 (byte_table.sha256
is read, a missing duplicate_rows.tsv stops with ValueError, and the stops name the id or row), so every case here must
pass; none is marked xfail. CPU only, a few seconds.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("tokenizers")
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "teams/05-architecture/harness"))
from week2.artifacts import Artifacts  # noqa: E402
from week2.raw_vocab import raw_token_bytes  # noqa: E402

POS = 32
LENGTHS, BYTES, OFFSETS = "byte_table_lengths.u8", "byte_table_bytes.bin", "byte_table_offsets.u32"
TABLE_FILES = (LENGTHS, BYTES, OFFSETS)
SHA_FILE = "byte_table.sha256"
DUPLICATES_FILE = "duplicate_rows.tsv"
BOS, PAD, EOS = "<|begin_of_text|>", "<|pad|>", "<|endoftext|>"
SPECIALS = (BOS, PAD, EOS)
PLACEHOLDERS = ("<EMAIL>", "<PHONE>", "<ADDRESS>", "<NAME>", "<ID>", "<SECRET>")
FORCED_ROWS = [p.encode() for p in PLACEHOLDERS] + [b" " + p.encode() for p in PLACEHOLDERS]
REPEATED_FORCED = (b"<EMAIL>", b"<NAME>", b" <EMAIL>", b" <NAME>")  # indic3's four (TSAI, G3 6 Dec 15:33)
LEARNED = [b"hello", b" world", b"the", b" the", b"<EMAIL>", b"a", b"the", b"<NAME>", b" <EMAIL>", b"xyzq", b" <NAME>",
           b"\xe0\xa4\xa8"]  # "a" repeats a base byte; the second "the" repeats the first
EXTRA = ["नम".encode(), "स्ते".encode(), b"hello", "नम".encode(), b" \xe0\xa4\xa8"]


def byte_level_encoder():
    """byte -> GPT-2 byte-level character."""
    alphabet = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars, extra = alphabet.copy(), 0
    for b in range(256):
        if b not in alphabet:
            alphabet.append(b)
            chars.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(alphabet, chars)}


ENC = byte_level_encoder()


def piece(raw: bytes) -> str:
    return "".join(ENC[b] for b in raw)


def base():
    """A byte-level base like p1536's: one piece per byte, then BOS, PAD, EOS as pieces and as special added tokens.
    ignore_merges as in p1536: HF gives a word that is a whole vocab piece that piece's id."""
    rows = [bytes([b]) for b in range(256)] + [s.encode() for s in SPECIALS]
    vocab = {piece(bytes([b])): b for b in range(256)}
    added = []
    for k, s in enumerate(SPECIALS, 256):
        vocab[s] = k
        added.append({"id": k, "content": s, "single_word": False, "lstrip": False, "rstrip": False,
                      "normalized": False, "special": True})
    spec = {"version": "1.0", "truncation": None, "padding": None, "added_tokens": added, "normalizer": None,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
            "post_processor": None,
            "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
            "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                      "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
                      "vocab": vocab, "merges": []}}
    return rows, spec


def write_table(d: Path, rows, sha_rows=None):
    """TSAI's export_byte_table.py layout. sha_rows: the row count written in byte_table.sha256 (default: the real one)."""
    d.mkdir(parents=True, exist_ok=True)
    lengths = np.array([len(r) for r in rows], dtype=np.uint8)
    offsets = np.zeros(len(rows) + 1, dtype="<u4")
    offsets[1:] = np.cumsum(lengths.astype(np.uint64))
    (d / LENGTHS).write_bytes(lengths.tobytes())
    (d / OFFSETS).write_bytes(offsets.tobytes())
    (d / BYTES).write_bytes(b"".join(rows))
    reseal(d, len(rows) if sha_rows is None else sha_rows)


def reseal(d: Path, n: int | None = None):
    """Rewrite byte_table.sha256 for the files as they are now (to test checks after the hash check)."""
    if n is None:
        n = int((d / SHA_FILE).read_text().split()[1])
    lines = [f"rows {n}"] + [f"{hashlib.sha256((d / f).read_bytes()).hexdigest()}  {f}" for f in TABLE_FILES]
    (d / SHA_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def build(root: Path, learned=LEARNED, extra=EXTRA, forced_form="piece"):
    """The dictionary in indic3's layout (base, learned, 12 forced, extra), exported by TSAI's rule. forced_form:
    "piece" (a vocab piece "Ġ<PHONE>" at its own id, the rule: form A), "plain-added" (added token " <PHONE>", the old
    form), "bytelevel-added" (added token "Ġ<PHONE>") or "space-piece" (a vocab piece with a literal space)."""
    rows, spec = base()
    n_base = len(rows)
    forced_start = n_base + len(learned)
    rows = rows + list(learned) + FORCED_ROWS + list(extra)
    first, dups = {}, []
    for i, r in enumerate(rows):
        if r in first:
            dups.append((i, first[r]))
        else:
            first[r] = i
    for i in range(n_base, len(rows)):
        if first[rows[i]] != i:
            continue
        if forced_form != "piece" and forced_start <= i < forced_start + len(FORCED_ROWS):
            content = rows[i].decode()
            if forced_form == "space-piece" and content.startswith(" "):
                spec["model"]["vocab"][content] = i
                continue
            if forced_form == "bytelevel-added":
                content = content.replace(" ", "Ġ")
            spec["added_tokens"].append({"id": i, "content": content, "single_word": False, "lstrip": False,
                                         "rstrip": False, "normalized": False, "special": False})
        else:
            spec["model"]["vocab"][piece(rows[i])] = i
    table = root / "table"
    write_table(table, rows)
    tok = root / "tokenizer.json"
    tok.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8", newline="\n")
    (table / DUPLICATES_FILE).write_text(
        "id\tfirst_id_with_same_bytes\n" + "".join(f"{i}\t{j}\n" for i, j in dups), encoding="utf-8", newline="\n")
    forced = {r: forced_start + k for k, r in enumerate(FORCED_ROWS)}
    return dict(root=root, table=table, tokenizer=tok, rows=rows, dups=dict(dups), forced=forced, spec=spec,
                sha=hashlib.sha256(tok.read_bytes()).hexdigest())


def load(b, **kw):
    args = dict(expected_tokenizer_sha=b["sha"], expected_vocab=len(b["rows"]),
                duplicate_rows=b["table"] / DUPLICATES_FILE, pos_dim=POS)
    args.update(kw)
    return Artifacts(b["tokenizer"], b["table"], **args)


def rows_of(art):
    return [art.bytes[i, : art.lengths[i]].tobytes() for i in range(len(art.lengths))]


def hf_id_mismatches(art, spec):
    """(id, string, HF id) for every tokenizer.json entry whose HF id is not the file's (Team 9's loader listed these)."""
    entries = [(p, i) for p, i in spec["model"]["vocab"].items()] + [(t["content"], t["id"]) for t in spec["added_tokens"]]
    return sorted({(i, s, art.tokenizer.token_to_id(s)) for s, i in entries if art.tokenizer.token_to_id(s) != i})


@pytest.fixture
def dic(tmp_path):
    return build(tmp_path)


# --- the rule, read correctly -------------------------------------------------------------------------------------------

def test_every_row_including_the_repeated_ones_has_its_bytes(dic):
    art = load(dic)
    rows = dic["rows"]
    assert art.bytes.shape == (len(rows), POS) and art.bytes.dtype == np.uint8
    assert art.lengths.dtype == np.int16 and art.lengths.tolist() == [len(r) for r in rows]
    assert rows_of(art) == rows
    for i in range(len(rows)):
        assert not art.bytes[i, art.lengths[i]:].any()
    assert art.tokenizer.get_vocab_size(with_added_tokens=True) + len(dic["dups"]) == len(rows)


def test_four_forced_rows_are_repeats_and_the_other_eight_vocab_pieces_at_their_own_ids(dic):
    art = load(dic)
    forced = dic["forced"]
    repeated = {forced[r] for r in REPEATED_FORCED}
    assert repeated <= set(dic["dups"]) and len(repeated) == 4
    for r in REPEATED_FORCED:
        i = forced[r]
        assert dic["rows"][dic["dups"][i]] == r  # the first id with the same bytes: a learned unit
        assert art.bytes[i, : art.lengths[i]].tobytes() == r
        assert art.tokenizer.id_to_token(i) is None  # no entry of its own
    assert not set(forced.values()) & {t["id"] for t in dic["spec"]["added_tokens"]}
    vocab = dic["spec"]["model"]["vocab"]
    others = {r: i for r, i in forced.items() if r not in REPEATED_FORCED}
    assert len(others) == 8
    for r, i in others.items():
        assert vocab[piece(r)] == i and art.tokenizer.token_to_id(piece(r)) == i
        assert art.bytes[i, : art.lengths[i]].tobytes() == r
    assert vocab["Ġ<PHONE>"] == forced[b" <PHONE>"] and art.lengths[forced[b" <PHONE>"]] == 8
    assert hf_id_mismatches(art, dic["spec"]) == []


def test_fields_match_team5_artifacts(dic):
    art = load(dic)
    assert (art.bos_id, art.pad_id, art.eos_id) == (256, 257, 258)
    assert art.pos_dim == POS and art.normalize_input is False
    ident = art.identity()
    keys = {"tokenizer_sha256", "table_file_sha256", "table_content_sha256", "vocab_size", "pos_dim", "bos_id", "pad_id",
            "duplicate_rows_sha256"}
    assert keys <= set(ident) and ident["vocab_size"] == len(dic["rows"])
    json.dumps(ident)  # Team 5's window cache key needs it as JSON
    h = hashlib.sha256(f"ke2-table-v2|raw|{POS}|".encode())
    h.update(art.bytes.tobytes())
    h.update(art.lengths.tobytes())
    assert ident["table_content_sha256"] == h.hexdigest()
    assert ident["table_file_sha256"] == hashlib.sha256((dic["table"] / SHA_FILE).read_bytes()).hexdigest()
    assert ident["duplicate_rows_sha256"] == hashlib.sha256((dic["table"] / DUPLICATES_FILE).read_bytes()).hexdigest()


def test_no_layout_value_is_fixed_in_the_loader(tmp_path):
    """Another size and other positions for the forced rows load the same way."""
    b = build(tmp_path, learned=[b"q", b"<NAME>", b"zz"] * 3, extra=[b"k" * 32, b"zz"])
    art = load(b)
    assert len(art.lengths) == len(b["rows"]) and art.lengths.max() == 32
    assert rows_of(art) == b["rows"] and b["forced"][b"<NAME>"] in b["dups"]


def test_duplicate_list_elsewhere_is_given_by_path(dic, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (dic["table"] / DUPLICATES_FILE).rename(docs / DUPLICATES_FILE)
    assert rows_of(load(dic, duplicate_rows=docs / DUPLICATES_FILE)) == dic["rows"]
    with pytest.raises(ValueError, match="duplicate_rows.tsv"):
        load(dic)  # the old path: the file is not there


def test_old_added_token_form_is_renumbered_by_hf_so_encode_refuses(tmp_path):
    """The old form (forced rows as added tokens with a plain space, before TSAI's 19:22 change): HF gives the k-th
    added token that is not in the vocab the number len(vocab) + k. Artifacts loads it (it checks the file's ids, not
    HF's); encode() refuses."""
    dic = build(tmp_path, forced_form="plain-added")
    art = load(dic)
    vocab = dic["spec"]["model"]["vocab"]
    added_only = [i for r, i in sorted(dic["forced"].items(), key=lambda x: x[1]) if r not in REPEATED_FORCED]
    hf = {i: len(vocab) + k for k, i in enumerate(added_only)}
    assert [art.tokenizer.token_to_id(dic["rows"][i].decode()) for i in added_only] == [hf[i] for i in added_only]
    assert hf_id_mismatches(art, dic["spec"]) == [(i, dic["rows"][i].decode(), hf[i]) for i in added_only if hf[i] != i]
    assert len(hf_id_mismatches(art, dic["spec"])) == 6
    with pytest.raises(ValueError, match="does not reconstruct"):
        art.encode("hello <PHONE>")


def test_encode_rebuilds_the_text_when_hf_agrees(dic):
    art = load(dic)
    text = "hello world <PHONE>, नमस्ते"
    ids = art.encode(text)
    assert b"".join(art.bytes[i, : art.lengths[i]].tobytes() for i in ids) == text.encode()
    assert dic["rows"].index(b"hello") in ids
    assert not set(ids) & set(dic["forced"].values())


def test_rows_equal_team5_raw_token_bytes_on_the_renumbered_spec(dic):
    """TSAI's check_exports.py method: the ids with an entry, renumbered 0..n-1, through Team 5's own reader."""
    art = load(dic)
    s = dic["spec"]
    id2piece = {i: p for p, i in s["model"]["vocab"].items()}
    added = {t["id"]: t["content"] for t in s["added_tokens"]}
    kept = [i for i in range(len(dic["rows"])) if i not in dic["dups"]]
    vocab2, added2 = {}, []
    for k, i in enumerate(kept):
        if i in added:
            added2.append({"id": k, "content": added[i]})
        else:
            vocab2[id2piece[i]] = k
    got = raw_token_bytes({"model": {"vocab": vocab2}, "added_tokens": added2}, len(kept), max_bytes=POS)
    assert [art.bytes[i, : art.lengths[i]].tobytes() for i in kept] == list(got)


# --- bad input stops -----------------------------------------------------------------------------------------------------

def edit_duplicates(b, fn):
    p = b["table"] / DUPLICATES_FILE
    lines = p.read_text(encoding="utf-8").splitlines()
    p.write_text("\n".join(fn(lines)) + "\n", encoding="utf-8", newline="\n")


def edit_tokenizer(b, fn):
    spec = json.loads(b["tokenizer"].read_text(encoding="utf-8"))
    fn(spec)
    b["tokenizer"].write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8", newline="\n")
    b["sha"] = hashlib.sha256(b["tokenizer"].read_bytes()).hexdigest()


def edit_table(b, name, fn, sealed=True):
    p = b["table"] / name
    p.write_bytes(fn(bytearray(p.read_bytes())))
    if sealed:
        reseal(b["table"])


def first_dup(b):
    return min(b["dups"])


def unique_learned(b, raw):
    return b["rows"].index(raw)


# case -> (break it, what the stop should name: an id or row number, or None). The id is what Team 9's loader named.
CASES = {
    "duplicate list misses a line": (
        lambda b: edit_duplicates(b, lambda ls: [ls[0]] + ls[2:]), first_dup),
    "duplicate list has an extra line": (
        lambda b: edit_duplicates(b, lambda ls: ls + [f"{unique_learned(b, b'xyzq')}\t1"]),
        lambda b: unique_learned(b, b"xyzq")),
    "duplicate list has a wrong first id": (
        lambda b: edit_duplicates(b, lambda ls: [re.sub(r"\t\d+$", "\t1", ln) if ln.startswith(f"{first_dup(b)}\t")
                                                 else ln for ln in ls]), first_dup),
    "a forced repeat listed twice": (
        lambda b: edit_duplicates(b, lambda ls: ls + [f"{b['forced'][b'<EMAIL>']}\t{b['dups'][b['forced'][b'<EMAIL>']]}"]),
        lambda b: b["forced"][b"<EMAIL>"]),
    "duplicate list header": (
        lambda b: edit_duplicates(b, lambda ls: ["id,first"] + ls[1:]), None),
    "duplicate list line is not two ids": (
        lambda b: edit_duplicates(b, lambda ls: ls + ["300 12"]), lambda b: f"line {len(b['dups']) + 2}"),
    "a repeated forced row also in tokenizer.json": (
        lambda b: edit_tokenizer(b, lambda s: s["added_tokens"].append(
            {"id": b["forced"][b"<EMAIL>"], "content": "<EMAIL>", "single_word": False, "lstrip": False,
             "rstrip": False, "normalized": False, "special": False})),
        lambda b: b["forced"][b"<EMAIL>"]),
    "an id in neither file": (
        lambda b: edit_tokenizer(b, lambda s: s["model"]["vocab"].pop(piece(b"xyzq"))),
        lambda b: unique_learned(b, b"xyzq")),
    "an id beyond the table in tokenizer.json": (
        lambda b: edit_tokenizer(b, lambda s: s["model"]["vocab"].__setitem__("zzzz", len(b["rows"]))),
        lambda b: len(b["rows"])),
    "one table byte changed": (
        lambda b: edit_table(b, BYTES, lambda d: d[:-1] + b"!", sealed=False), lambda b: len(b["rows"]) - 1),
    "one table byte changed, hashes rewritten": (
        lambda b: edit_table(b, BYTES, lambda d: d.replace(b"xyzq", b"xyzr")), lambda b: unique_learned(b, b"xyzq")),
    "rows in the sha file differ from the vocabulary": (
        lambda b: reseal(b["table"], len(b["rows"]) + 1), None),
    "sha file names another file": (
        lambda b: (b["table"] / SHA_FILE).write_text((b["table"] / SHA_FILE).read_text().replace(BYTES, "bytes.bin")),
        None),
    "offsets do not match lengths": (
        lambda b: edit_table(b, LENGTHS, lambda d: d[:270] + bytes([d[270] + 1]) + d[271:]), lambda b: 270),
    "a row of 0 bytes": (
        lambda b: write_table(b["table"], b["rows"][:5] + [b""] + b["rows"][6:]), lambda b: 5),
    "bytes file cut short": (
        lambda b: edit_table(b, BYTES, lambda d: d[:-3]), None),
    "a table file is missing": (
        lambda b: (b["table"] / OFFSETS).unlink(), lambda b: OFFSETS),
    "another tokenizer.json": (
        lambda b: b.__setitem__("sha", "0" * 64), None),
}

@pytest.mark.parametrize("case", sorted(CASES))
def test_bad_input_stops_and_names_the_id(dic, case):
    CASES[case][0](dic)
    with pytest.raises(ValueError):
        load(dic)


@pytest.mark.parametrize("case", sorted(c for c in CASES if CASES[c][1] is not None))
def test_the_stop_names_the_id_or_row(dic, case):
    """The second half of each case above: the message names what Team 9's loader named (#1528's body: each failure
    names the file, the row or the id)."""
    break_it, named = CASES[case]
    break_it(dic)
    with pytest.raises(ValueError) as e:
        load(dic)
    assert re.search(rf"(?<![\w.]){re.escape(str(named(dic)))}(?![\w])", str(e.value)), str(e.value)


def test_a_row_longer_than_pos_dim_stops(dic):
    with pytest.raises(ValueError, match=r"Token ID 256 has 17 bytes, exceeding pos_dim 4"):
        load(dic, pos_dim=4)


@pytest.mark.parametrize("form, message", [
    ("bytelevel-added", r"row mismatch at ID 278"),
    ("space-piece", r"Token ID 278 contains a non-ByteLevel character"),
], ids=["added token Ġ<PHONE>", "vocab piece with a literal space"])
def test_a_leading_space_forced_row_in_the_wrong_form_stops(tmp_path, form, message):
    """TSAI's rule (form A): a leading-space forced row is the vocab piece "Ġ<PHONE>" (id 278 here)."""
    b = build(tmp_path, forced_form=form)
    assert b["forced"][b" <PHONE>"] == 278
    with pytest.raises(ValueError, match=message):
        load(b)


def test_command_line_reports_pass_and_fail(dic):
    """Team 9's loader had a command line (PASS with the counts, FAIL on a wrong vocabulary size). Artifacts has none;
    the same two checks through the class."""
    art = load(dic)
    assert len(art.lengths) - art.tokenizer.get_vocab_size(with_added_tokens=True) == len(dic["dups"])
    assert hf_id_mismatches(art, dic["spec"]) == []
    with pytest.raises(ValueError, match="Invalid table shape"):
        load(dic, expected_vocab=7)


def report(root: Path):
    """Each bad-input case: does Artifacts stop, and with what message."""
    print(f"{'case':48} | Artifacts")
    for case in sorted(CASES):
        b = build(root / re.sub(r"\W+", "_", case))
        CASES[case][0](b)
        try:
            load(b)
            got = "LOADS (no stop)"
        except Exception as e:  # noqa: BLE001 - the report shows every outcome
            got = f"{type(e).__name__}: {e}"
        print(f"{case:48} | {got}")


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        report(Path(tmp))
