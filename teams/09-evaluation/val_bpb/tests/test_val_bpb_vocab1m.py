"""val_bpb.py on a vocabulary of the production size: TSAI's final dictionary indic3 (G3, 6 Dec 13:42), V = 1,287,967.

The dictionary files are not public yet, so the dictionary here is synthetic, in indic3's layout: p1536's 131,072 ids first
(ids 0-131,071; its reserved block 130,725-131,071 and the EOS 130,822 stay where they are), then 1,000,000 learned units
(131,072-1,131,071), then the 12 forced rows (1,131,072-1,131,083: <EMAIL>, <PHONE>, <ADDRESS>, <NAME>, <ID>, <SECRET>, then
the same six with one leading space), then 156,883 extra Indic rows (1,131,084-1,287,966). The head pads V to
1,288,064; that padding is the model's, not the table's, so the table and the tokenizer.json have exactly V rows.
A forced row's bytes are its text (" <EMAIL>" is 8 bytes). The dictionary's units join the end of one word, a space and
the start of the next, so they cross the tokenizer's word boundaries as joined units do;
filler units bring the dictionary to its full size. The Indic rows start with Indic-script units from the Kannada test
document (substrings of its words that are not p1536 pieces, longest first), so the encoder really emits ids above
1,131,083; Indic filler
rows bring the block to its size.

Everything under val_bpb.py is the real code, nothing is monkeypatched in the shard test: Team 5's Artifacts checks every
row of the byte table against the tokenizer.json, the KAS model is built from the table, and its unigram prior comes from a
counts file of the same size (model.kas_prior). The shards are encoded by a stand-in for the production encoder that
follows TSAI's rule: the forced strings first, leftmost, each with an optional single leading space, never merged with
neighbours; a greedy longest match over the other rows between them. So dictionary ids and forced ids really are scored.
The forced rows are vocab pieces of the tokenizer.json at their ids (" <EMAIL>" as the ByteLevel piece "Ġ<EMAIL>", one of
the two forms Team 5's row check accepts with the leading space, test_team5_reads_a_leading_space_row_as_an_added_token_or_
a_bytelevel_piece); the six without a leading space are also added tokens. Added tokens alone would not work in indic3's
layout: the HF tokenizer numbers an added token that is not in its vocab from the vocab's size, which in indic3's gap is an
Indic row (#1503's layout had the forced rows at the end, where the two numbers agree).

  python -m pytest -q teams/09-evaluation/val_bpb/tests/test_val_bpb_vocab1m.py
  python teams/09-evaluation/val_bpb/tests/test_val_bpb_vocab1m.py <folder>   (writes the inputs, for a run by hand)

Settings (environment): VAL_BPB_TEST_VOCAB, the vocabulary size (default 1,287,967, indic3), VAL_BPB_TEST_EXTRA, the
forced rows (12, the default, or 0), and VAL_BPB_TEST_INDIC, the extra Indic rows after them (default 156,883). The rest is
the learned dictionary (1,000,000 with the defaults). VAL_BPB_TEST_VOCAB=1131084 VAL_BPB_TEST_INDIC=0 gives #1503's
layout, and VAL_BPB_TEST_VOCAB=1131072 VAL_BPB_TEST_INDIC=0 VAL_BPB_TEST_EXTRA=0 gives #1445's. CPU only: about 40 s and
3 GiB on a CPU machine.
"""
import hashlib
import json
import math
import os
import re
import sys
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import val_bpb  # noqa: E402
from test_val_bpb import EOS, REPO, TEXTS, TINY, write_packs, write_shards  # noqa: E402

BASE = val_bpb.P1536_VOCAB
VOCAB = int(os.environ.get("VAL_BPB_TEST_VOCAB", 1_287_967))     # indic3 (TSAI, G3 6 Dec 13:42)
EXTRA = int(os.environ.get("VAL_BPB_TEST_EXTRA", 12))
INDIC = int(os.environ.get("VAL_BPB_TEST_INDIC", 156_883))
DICTIONARY = VOCAB - BASE - EXTRA - INDIC                         # the learned units: 1,000,000 with the defaults
FIRST_FORCED = BASE + DICTIONARY                                  # 1,131,072
FIRST_INDIC = FIRST_FORCED + EXTRA                                # 1,131,084
POS = 32
BATCH = ["--max-batch-tokens", "64"]  # keeps the exact head's logits near 64 x VOCAB floats on a CPU

# TSAI's forced rows, in id order (lab G, 6 Dec 03:27). Case and brackets are exact; PAN, AADHAAR, GUID, LANDLINE, KEY and
# PASSWORD are not forced rows.
PLACEHOLDERS = ("<EMAIL>", "<PHONE>", "<ADDRESS>", "<NAME>", "<ID>", "<SECRET>")
FORCED_ROWS = [p.encode() for p in PLACEHOLDERS] + [b" " + p.encode() for p in PLACEHOLDERS]
if EXTRA not in (0, len(FORCED_ROWS)):
    raise ValueError(f"VAL_BPB_TEST_EXTRA is {EXTRA}: the forced rows are 12 (TSAI's list) or 0 (#1445's layout)")
FORCED = {raw: FIRST_FORCED + k for k, raw in enumerate(FORCED_ROWS[:EXTRA])}

# The shared test texts plus placeholder text, so forced ids are scored and their bytes counted: with and without the
# leading space, two spaces before one (only one space joins the row), and look-alikes that are not forced rows.
TEXTS_1M = {pack: list(texts) for pack, texts in TEXTS.items()}
TEXTS_1M["en-dclm"].append("<EMAIL> wrote to <NAME> at <EMAIL>, id:<ID>. Reply to  <SECRET>; <email> and <KEY> stay.")
TEXTS_1M["code-python"].append('send("<EMAIL>", to=<PHONE>)\n')


def byte_level():
    """GPT-2's byte-to-character map, the inverse of Team 5's raw_vocab alphabet."""
    alphabet = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars, extra = alphabet.copy(), 0
    for b in range(256):
        if b not in alphabet:
            alphabet.append(b)
            chars.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(alphabet, chars)}


def joined_units(known: set) -> list:
    """Units across word boundaries: the last a characters of a word, the space and the first b of the next."""
    units, seen = [], set()
    for texts in TEXTS_1M.values():
        for text in texts:
            for p, ch in enumerate(text):
                if ch != " " or p == 0 or text[p - 1].isspace():
                    continue
                for a, b in ((1, 2), (2, 3), (3, 1), (2, 1), (4, 4)):
                    raw = text[max(0, p - a):p + 1 + b].encode("utf-8")
                    if 3 <= len(raw) <= POS and raw not in known and raw not in seen:
                        seen.add(raw)
                        units.append(raw)
    return units


def indic_word_units(known: set) -> list:
    """Indic-script units inside words of the Kannada test document: every substring of a word of 2 or more characters,
    longest first, that is not a p1536 piece. They go to the Indic block, so its ids are what the encoder emits there."""
    units, seen = [], set()
    for text in TEXTS_1M["ind-kn-sangraha-v"]:
        for word in text.split():
            for n in range(len(word), 1, -1):
                for s in range(0, len(word) - n + 1):
                    raw = word[s:s + n].encode("utf-8")
                    if len(raw) <= POS and raw not in known and raw not in seen:
                        seen.add(raw)
                        units.append(raw)
    return units


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build(root: Path) -> SimpleNamespace:
    """The synthetic production tokenizer.json, raw byte table, unigram counts and model config, written under root."""
    import numpy as np

    if DICTIONARY < 1:
        raise ValueError(f"VAL_BPB_TEST_VOCAB {VOCAB} leaves no dictionary above p1536, {EXTRA} forced "
                         f"and {INDIC} Indic rows")
    with np.load(REPO / val_bpb.BYTE_TABLE, allow_pickle=False) as z:
        base_bytes, base_lengths = z["bytes"], z["lengths"]
    spec = json.loads((REPO / "teams/03-tokenizer/release/tokenizer.json").read_text(encoding="utf-8"))
    added = {t["id"] for t in spec["added_tokens"]}
    known = {base_bytes[i, : int(base_lengths[i])].tobytes() for i in range(BASE)} | set(FORCED)

    indic_units = indic_word_units(known)[:INDIC]
    known |= set(indic_units)
    units = joined_units(known)[:DICTIONARY]
    n_joined = len(units)
    k = 0
    while len(units) < DICTIONARY:
        raw = f"~u{k:07d}~".encode()
        k += 1
        if raw not in known:
            units.append(raw)
    extras = list(FORCED)
    learned = set(units)
    n_indic_real = len(indic_units)
    k = 0
    while len(indic_units) < INDIC:
        raw = f"\u0c95\u0ccd{k:07d}".encode()                        # Kannada "ಕ್" + digits: a filler Indic row
        k += 1
        if raw not in known and raw not in learned:
            indic_units.append(raw)

    rows = np.zeros((VOCAB, POS), dtype=np.uint8)
    lengths = np.zeros(VOCAB, dtype=np.int16)
    rows[:BASE], lengths[:BASE] = base_bytes, base_lengths
    for i, raw in enumerate(units + extras + indic_units, BASE):
        rows[i, : len(raw)] = np.frombuffer(raw, dtype=np.uint8)
        lengths[i] = len(raw)

    to_char = byte_level()
    vocab = spec["model"]["vocab"]
    for i, raw in enumerate(units, BASE):
        vocab["".join(to_char[b] for b in raw)] = i
    for i, raw in enumerate(indic_units, FIRST_INDIC):              # ordinary vocab pieces, like the learned units
        vocab["".join(to_char[b] for b in raw)] = i
    for i, raw in enumerate(extras, FIRST_FORCED):
        # indic3 puts the forced rows in a gap (Indic rows follow them), and the HF tokenizer numbers an added token that
        # is not in its vocab from the vocab's size, not from its "id": in a gap that lands on an Indic row. So every
        # forced row is a vocab piece at its id (ByteLevel: " <EMAIL>" is "Ġ<EMAIL>", which Team 5 reads as 8 bytes), and
        # the six without a leading space are also added tokens with the same text, so HF matches them first. An added
        # token "Ġ<EMAIL>" would be read by Team 5 as its literal 10 bytes (test_team5_reads_...).
        piece = "".join(to_char[b] for b in raw)
        vocab[piece] = i
        if not raw.startswith(b" "):
            spec["added_tokens"].append({"id": i, "content": piece, "single_word": False, "lstrip": False,
                                         "rstrip": False, "normalized": False, "special": False})
    tokenizer = root / "tokenizer.json"
    tokenizer.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8", newline="\n")
    tok_sha = sha256_bytes(tokenizer.read_bytes())

    table = root / "raw_table.npz"
    write_table(table, rows, lengths, tok_sha)

    specials = sorted(added)  # the forced rows are text, not special ids
    counts = {"tokenizer_sha256": tok_sha, "vocab_size": VOCAB, "total": [1] * VOCAB, "eos_id": EOS,
              "special_ids": specials,
              "summary": {"tokens": VOCAB, "ids_seen": VOCAB, "ids_zero": 0, "special_ids_seen": len(specials), "docs": 1},
              "sources": {"synthetic": {"sha256": "0" * 64, "bytes": 0, "docs": 1, "tokens": VOCAB}}}
    counts_path = root / "counts.json"
    counts_path.write_text(json.dumps(counts), encoding="utf-8", newline="\n")
    prior = {"path": str(counts_path), "sha256": sha256_bytes(counts_path.read_bytes()), "tokenizer_sha256": tok_sha}

    config = root / "config.json"
    config.write_text(json.dumps({"config": {"model": {**TINY, "vocab_size": VOCAB, "kas_prior": prior}}}), encoding="utf-8")
    no_prior = root / "config_no_prior.json"
    no_prior.write_text(json.dumps({"config": {"model": {**TINY, "vocab_size": VOCAB}}}), encoding="utf-8")

    reserved = set(added) | set(FORCED.values())
    encoder = ForcedFirstEncoder(rows, lengths, reserved, FORCED, tok_sha)
    return SimpleNamespace(root=root, tokenizer=tokenizer, tokenizer_sha=tok_sha, table=table, config=config,
                           no_prior=no_prior, rows=rows, lengths=lengths, encoder=encoder, joined=n_joined,
                           indic_real=n_indic_real)


def write_table(path: Path, rows, lengths, tok_sha: str):
    """Team 4's format-v2 raw table, with the content hash Team 5's Artifacts recomputes."""
    import numpy as np

    h = hashlib.sha256(f"ke2-table-v2|raw|{POS}|".encode())
    h.update(np.ascontiguousarray(rows).tobytes())
    h.update(np.ascontiguousarray(lengths).tobytes())
    np.savez(path, bytes=rows, lengths=lengths, pos_dim=np.int64(POS), kind=np.str_("raw"),
             format_version=np.int64(2), tokenizer_sha256=np.str_(tok_sha), table_sha256=np.str_(h.hexdigest()),
             n_truncated=np.int64(0), n_empty_rows=np.int64(0))


class ForcedFirstEncoder:
    """Stands in for the production encoder, by TSAI's rule (lab G, 6 Dec 03:27): the forced strings are matched first,
    leftmost, each with an optional single leading space, and never merged with neighbours; the text between them is a
    greedy longest match over every ordinary row, dictionary units included."""

    def __init__(self, rows, lengths, reserved, forced, tok_sha):
        self.tokenizer_sha = tok_sha
        self.forced = dict(forced)
        # Longest first, so at a space " <EMAIL>" is tried before anything shorter; finditer takes the leftmost match.
        alternatives = sorted(self.forced, key=len, reverse=True)
        self.pattern = re.compile(b"|".join(map(re.escape, alternatives))) if alternatives else None
        self.lookup = {}
        for i in range(len(lengths)):
            if i not in reserved:
                self.lookup.setdefault(rows[i, : int(lengths[i])].tobytes(), i)

    def greedy(self, raw):
        ids, i = [], 0
        while i < len(raw):
            for n in range(min(POS, len(raw) - i), 0, -1):
                t = self.lookup.get(raw[i:i + n])
                if t is not None:
                    ids.append(t)
                    i += n
                    break
            else:
                raise ValueError(f"byte {raw[i]} has no row")
        return ids

    def encode(self, text):
        raw, ids, start = text.encode("utf-8"), [], 0
        for m in self.pattern.finditer(raw) if self.pattern else ():
            ids += self.greedy(raw[start:m.start()]) + [self.forced[m.group()]]
            start = m.end()
        return ids + self.greedy(raw[start:])


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    pytest.importorskip("torch")
    b = build(tmp_path_factory.mktemp("vocab"))
    b.shards = b.root / "shards"
    write_shards(b.shards, b.encoder, texts_by_pack=TEXTS_1M)
    return b


@pytest.fixture(scope="module")
def loaded(big):
    """Team 5's Artifacts for the synthetic tokenizer and table, loaded once through val_bpb's own loader."""
    a = SimpleNamespace(tokenizer=big.tokenizer, byte_table=big.table, tokenizer_sha256=big.tokenizer_sha)
    return val_bpb.load_artifacts(val_bpb.Team5(REPO), a, {"vocab_size": VOCAB})


def run(tmp_path, big, *args, config=None, table=None):
    # --max-batch-tokens has no default: 4096 (Team 5's EVAL_BATCH_TOKENS, the old default) unless a test gives its own
    out = tmp_path / f"out{len(list(tmp_path.glob('out*')))}"
    val_bpb.main(["--max-batch-tokens", "4096", *args, *(['--allow-flat-shards'] if '--shards' in args else []), "--repo", str(REPO), "--model-config", str(config or big.config),
                  "--tokenizer", str(big.tokenizer),
                  "--tokenizer-sha256", big.tokenizer_sha, "--byte-table", str(table or big.table), "--random-init",
                  "--out", str(out)])
    return json.loads((out / "val_bpb.json").read_text(encoding="utf-8")), (out / "val_bpb.md").read_text(encoding="utf-8")


def cached(monkeypatch, loaded):
    monkeypatch.setattr(val_bpb, "load_artifacts", lambda t5, a, m: loaded)


def expected_counts(big):
    ids = {pack: [big.encoder.encode(t) for t in texts] for pack, texts in TEXTS_1M.items()}
    raw = {pack: sum(len(t.encode("utf-8")) for t in texts) for pack, texts in TEXTS_1M.items()}
    return ids, raw


def row_bytes(big, i):
    return big.rows[i, : int(big.lengths[i])].tobytes()


def test_the_synthetic_vocabulary_has_the_production_layout(big):
    assert len(big.lengths) == VOCAB and big.rows.shape == (VOCAB, POS)
    assert big.joined > 50  # units the test texts really use, before the filler
    assert int(big.lengths.min()) >= 1 and int(big.lengths.max()) <= POS
    ids, _ = expected_counts(big)
    used = [t for docs in ids.values() for doc in docs for t in doc]
    assert sum(BASE <= t < BASE + DICTIONARY for t in used) > 0, "the encoder used no dictionary id"
    for pack, docs in ids.items():
        assert any(BASE <= t < BASE + DICTIONARY for doc in docs for t in doc), f"{pack}: no dictionary id"


@pytest.mark.skipif(EXTRA == 0, reason="no forced rows in #1445's layout")
def test_the_forced_rows_are_tsais_twelve_and_the_encoder_matches_them_first(big):
    first = FIRST_FORCED
    if (VOCAB, EXTRA, INDIC) in ((1_287_967, 12, 156_883), (1_131_084, 12, 0)):   # indic3 and #1503's layout
        assert first == 1_131_072
    assert [row_bytes(big, i) for i in range(first, first + EXTRA)] == FORCED_ROWS
    assert row_bytes(big, first + 6) == b" <EMAIL>" and big.lengths[first + 6] == 8
    enc = big.encoder.encode
    assert enc("<EMAIL>") == [first] and enc(" <EMAIL>") == [first + 6]  # TSAI's two examples, 1131072 and 1131078
    assert enc("id:<ID>") == enc("id:") + [first + 4]
    assert enc("  <SECRET>") == enc(" ") + [first + 11]  # one optional space, not two
    assert enc("<EMAIL><PHONE>") == [first, first + 1]
    for text in ("<email>", "<KEY>", "< EMAIL>", "<EMAIL"):  # exact case and brackets; KEY is not a forced row
        assert not set(enc(text)) & set(FORCED.values()), text
    # Never merged with neighbours: the dictionary has units that cross into a placeholder ("to <NA"), and a plain longest
    # match would use them; the forced rule keeps " <NAME>" whole.
    assert b"to <NA" in big.encoder.lookup
    plain = copy(big.encoder)
    plain.lookup = {**big.encoder.lookup, **FORCED}  # a longest match that treats the forced rows as ordinary rows
    assert plain.greedy(b"to <NAME>")[0] == big.encoder.lookup[b"to <NA"]
    assert first + 9 not in plain.greedy(b"to <NAME>") and enc("to <NAME>") == enc("to") + [first + 9]
    # Each scored doc decodes to its own bytes through the table, forced rows included.
    ids, _ = expected_counts(big)
    for pack, texts in TEXTS_1M.items():
        for text, doc in zip(texts, ids[pack]):
            assert b"".join(row_bytes(big, t) for t in doc) == text.encode("utf-8")
    used = {t for docs in ids.values() for doc in docs for t in doc if t in FORCED.values()}
    assert used == {first, first + 1, first + 4, first + 6, first + 9, first + 11}


@pytest.mark.skipif(INDIC == 0, reason="no extra Indic rows in #1503's or #1445's layout")
def test_indic3_layout_puts_the_indic_rows_after_the_forced_rows_and_the_encoder_uses_them(big):
    """indic3 (TSAI, G3 6 Dec 13:42): learned 131,072-1,131,071, forced 1,131,072-1,131,083, Indic 1,131,084-1,287,966."""
    if (VOCAB, EXTRA, INDIC) == (1_287_967, 12, 156_883):
        assert (DICTIONARY, FIRST_FORCED, FIRST_INDIC, VOCAB - 1) == (1_000_000, 1_131_072, 1_131_084, 1_287_966)
    assert FIRST_INDIC + INDIC == VOCAB and len(big.lengths) == VOCAB
    assert big.indic_real > 10                                         # real Kannada units, before the filler
    indic_rows = [row_bytes(big, i) for i in range(FIRST_INDIC, VOCAB)]
    assert len(set(indic_rows)) == INDIC                               # every Indic row distinct
    assert all("\u0c80" <= r.decode("utf-8")[0] <= "\u0cff" for r in indic_rows)   # each starts in the Kannada block
    ids, _ = expected_counts(big)
    kn = [t for doc in ids["ind-kn-sangraha-v"] for t in doc]
    assert any(t >= FIRST_INDIC for t in kn), "the encoder used no Indic row on the Kannada doc"
    for pack in ("en-dclm", "code-python"):                            # Indic rows are Kannada only
        assert not any(t >= FIRST_INDIC for doc in ids[pack] for t in doc), pack
    for text, doc in zip(TEXTS_1M["ind-kn-sangraha-v"], ids["ind-kn-sangraha-v"]):
        assert b"".join(row_bytes(big, t) for t in doc) == text.encode("utf-8")   # decodes to its own bytes


def test_team5_reads_a_leading_space_row_as_an_added_token_or_a_bytelevel_piece():
    """How the tokenizer.json stores " <EMAIL>" decides whether Team 5's row check passes: an added token's text is its
    bytes, and a vocab piece is read through the ByteLevel alphabet, where a space is written U+0120. A vocab piece with a
    literal space is refused: the space is not a ByteLevel character."""
    val_bpb.Team5(REPO)  # puts Team 5's harness on the path
    from week2.raw_vocab import raw_token_bytes

    def row(spec):
        return raw_token_bytes({"model": {"vocab": {}}, "added_tokens": [], **spec}, 1, max_bytes=POS)[0]

    added = {"id": 0, "content": " <EMAIL>", "single_word": False, "lstrip": False, "rstrip": False,
             "normalized": False, "special": False}
    assert row({"added_tokens": [added]}) == b" <EMAIL>"
    assert row({"model": {"vocab": {"Ġ<EMAIL>": 0}}}) == b" <EMAIL>"
    # An added token's text is taken literally: "Ġ<EMAIL>" as an added token is 10 bytes, not the 8-byte forced row.
    assert row({"added_tokens": [dict(added, content="Ġ<EMAIL>")]}) == "Ġ<EMAIL>".encode() != b" <EMAIL>"
    with pytest.raises(ValueError, match="Token ID 0 contains a non-ByteLevel character"):
        row({"model": {"vocab": {" <EMAIL>": 0}}})


def test_shards_score_dictionary_ids_with_the_stored_bytes(tmp_path, big):
    """The real loading path, nothing patched: bytes are n_raw_bytes, every text id plus one EOS per doc is scored,
    forced rows included (val_bpb also checks each doc's table bytes against n_bytes)."""
    doc, md = run(tmp_path, big, "--shards", str(big.shards), *BATCH)
    ids, raw = expected_counts(big)
    h, res = doc["header"], doc["result"]
    assert h["vocab_size"] == VOCAB and h["max_batch_tokens"] == 64 and h["rule"] == "production"
    for row in res["packs"]:
        pack = row["pack"]
        assert row["utf8_bytes"] == raw[pack]
        assert row["scored_tokens"] == sum(len(d) + 1 for d in ids[pack])
        assert row["ids_above_p1536"] == sum(t >= BASE for d in ids[pack] for t in d) > 0
        assert math.isfinite(row["bpb"]) and row["bpb"] > 0
        if EXTRA:
            assert any(t in FORCED.values() for d in ids[pack] for t in d) == (pack in ("en-dclm", "code-python"))
        if INDIC:
            assert any(t >= FIRST_INDIC for d in ids[pack] for t in d) == (pack == "ind-kn-sangraha-v")
    assert res["all"]["ids_above_p1536"] == sum(r["ids_above_p1536"] for r in res["packs"])
    assert f"vocabulary {VOCAB:,} ids" in md


def test_lab_rule_scores_one_token_fewer_per_doc_on_the_same_bytes(tmp_path, big, monkeypatch, loaded):
    cached(monkeypatch, loaded)
    prod, _ = run(tmp_path, big, "--shards", str(big.shards), *BATCH)
    lab, _ = run(tmp_path, big, "--shards", str(big.shards), "--rule", "lab", *BATCH)
    for p, l in zip(prod["result"]["packs"], lab["result"]["packs"]):
        assert l["utf8_bytes"] == p["utf8_bytes"]
        assert l["scored_tokens"] == p["scored_tokens"] - p["docs"]
        assert l["ids_above_p1536"] == p["ids_above_p1536"]


def test_batch_size_does_not_change_the_bits(tmp_path, big, monkeypatch, loaded):
    cached(monkeypatch, loaded)
    small, _ = run(tmp_path, big, "--shards", str(big.shards), "--max-batch-tokens", "16")
    large, _ = run(tmp_path, big, "--shards", str(big.shards), "--max-batch-tokens", "256")
    assert small["header"]["max_batch_tokens"] == 16 and large["header"]["max_batch_tokens"] == 256
    for s, l in zip(small["result"]["packs"], large["result"]["packs"]):
        assert s["scored_tokens"] == l["scored_tokens"]
        assert s["bits"] == pytest.approx(l["bits"], rel=1e-6)


def test_an_id_beyond_the_table_is_named(tmp_path, big, monkeypatch, loaded):
    cached(monkeypatch, loaded)

    class Beyond:
        tokenizer_sha = big.tokenizer_sha

        def encode(self, text):
            return big.encoder.encode(text) + [VOCAB]  # one id past the last row

    shards = tmp_path / "beyond"
    write_shards(shards, Beyond(), texts_by_pack={"en-dclm": TEXTS_1M["en-dclm"]})
    with pytest.raises(ValueError, match=f"token id {VOCAB} is not below the table's {VOCAB:,} rows"):
        run(tmp_path, big, "--shards", str(shards), *BATCH)


@pytest.mark.parametrize("case", ["dictionary unit, one byte changed", "forced row without its leading space"])
def test_a_wrong_dictionary_or_forced_row_stops_the_run(tmp_path, big, case):
    """Team 5's Artifacts compares every table row with the tokenizer.json: a bad row is refused, not scored."""
    rows, lengths = big.rows.copy(), big.lengths.copy()
    if case.startswith("dictionary"):
        bad_id = BASE + 5
        rows[bad_id, 0] ^= 0x01
    else:
        if not EXTRA:
            pytest.skip("no forced rows in #1445's layout")
        bad_id = FORCED[b" <EMAIL>"]
        rows[bad_id] = 0
        rows[bad_id, :7] = list(b"<EMAIL>")
        lengths[bad_id] = 7
    bad = tmp_path / "bad_table.npz"
    write_table(bad, rows, lengths, big.tokenizer_sha)
    with pytest.raises(ValueError, match=f"row mismatch at ID {bad_id}"):
        run(tmp_path, big, "--shards", str(big.shards), *BATCH, table=bad)


def test_a_model_of_another_vocabulary_needs_its_own_unigram_prior(tmp_path, big):
    with pytest.raises(SystemExit, match="model.kas_prior"):
        run(tmp_path, big, "--shards", str(big.shards), *BATCH, config=big.no_prior)


@pytest.mark.parametrize("texts", ["plain", "with placeholders"])
def test_text_mode_refuses_a_tokenizer_that_gives_no_dictionary_ids(tmp_path, big, monkeypatch, loaded, texts):
    """Above p1536 the HF tokenizer.json cannot give the production encoder's ids, so text modes refuse it and point
    to production-encoded shards (--shards), even when placeholder text produces added-token ids above p1536."""
    cached(monkeypatch, loaded)
    packs = {"en-dclm": TEXTS_1M["en-dclm"]} if texts == "with placeholders" else TEXTS  # the guard works per pack
    if texts == "with placeholders" and EXTRA:
        assert loaded.encode(TEXTS_1M["en-dclm"][-1])[0] == FORCED[b"<EMAIL>"]
    write_packs(tmp_path, packs)
    with pytest.raises(SystemExit, match="does not give the production encoder's ids.*Score production-encoded shards with --shards"):
        run(tmp_path, big, "--packs", str(tmp_path / "Cap1-packs"), *BATCH)


if __name__ == "__main__":  # write the synthetic inputs, for a run of val_bpb.py by hand (logs/vocab1m_cpu.log)
    if len(sys.argv) != 2:
        sys.exit("usage: python test_val_bpb_vocab1m.py <empty folder>")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    made = build(out)
    write_shards(out / "shards", made.encoder, texts_by_pack=TEXTS_1M)
    print(f"vocabulary {VOCAB:,} ids (dictionary {DICTIONARY:,}, forced rows {EXTRA}, Indic rows {INDIC:,}, "
          f"{made.indic_real} of them real Kannada units); in {out.name}: tokenizer.json "
          f"(sha256 {made.tokenizer_sha}), raw_table.npz, counts.json, config.json, shards/")
