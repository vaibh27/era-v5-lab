"""Plain byte table of the mixture loader: TSAI's gap 2 from KE2's real-shard run (G6, 7 Dec). CPU only, no download.

`byte_table: {folder, sha256, dictionary_manifest}` reads a dictionary's plain byte table (byte_table_lengths.u8,
byte_table_bytes.bin, byte_table_offsets.u32 and their byte_table.sha256, #1510) with Team 5's reader (#1528), and
ties it to the shards' dictionary: `sha256` pins byte_table.sha256, and the dictionary's MANIFEST.json must hash to
`shards.dictionary_sha256`, with vocab_size = the table's rows and eos_token_id = the shards' EOS, and the pin must be
the one configs/mixture/byte_table_pins.json lists for that dictionary.
Team 4's .npz form (p1536) is unchanged.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from dataio.mixture import loader as ml
from dataio.mixture import config as mc
from dataio.mixture.config import manifest_digest
from test_mixture_loader import EOS_ID, Corpus, byte_lengths

V = 131072
FILES = ("byte_table_lengths.u8", "byte_table_bytes.bin", "byte_table_offsets.u32")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_manifest(path: Path, vocab_size=V, eos=EOS_ID, version="g6-test") -> str:
    """A dictionary MANIFEST.json with a correct dictionary_sha256 (#1510's digest rule); returns that sha."""
    m = {"dictionary_version": version, "vocab_size": vocab_size, "eos_token_id": eos, "files": {},
         "built_with_encoder_sha256": "e" * 64}
    m["dictionary_sha256"] = manifest_digest(m)
    path.write_text(json.dumps(m, indent=1))
    return m["dictionary_sha256"]


def write_table(folder: Path, lengths) -> str:
    """The three plain-table files (rows = the fixture's byte lengths, any bytes) and byte_table.sha256; returns the
    sha256 of byte_table.sha256 (the pin)."""
    folder.mkdir(parents=True, exist_ok=True)
    lengths = np.asarray(lengths, dtype=np.uint8)
    offsets = np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)]).astype("<u4")
    data = np.random.default_rng(0).integers(0, 256, size=int(offsets[-1]), dtype=np.uint8).tobytes()
    blobs = dict(zip(FILES, (lengths.tobytes(), data, offsets.tobytes())))
    for name, blob in blobs.items():
        (folder / name).write_bytes(blob)
    listing = f"rows {len(lengths)}\n" + "".join(f"{_sha(blobs[n])}  {n}\n" for n in FILES)
    (folder / "byte_table.sha256").write_text(listing)
    return _sha(listing.encode())


def pin_corpus(c: Corpus, dictionary_sha256: str) -> None:
    """Make the fixture's shards name another dictionary, as the shard writer would: manifests and header slots."""
    for path in sorted(c.root.glob("*-*-[0-9]*.json")):
        m = json.loads(path.read_text())
        bin_path = c.root / f"{m['shard_id']}.bin"
        raw = bytearray(bin_path.read_bytes())
        raw[12:44] = bytes.fromhex(dictionary_sha256)
        bin_path.write_bytes(bytes(raw))
        path.write_text(json.dumps(dict(m, dictionary_sha256=dictionary_sha256, payload_sha256=_sha(bytes(raw)))))


def write_pins(path: Path, pairs: dict, **fields) -> None:
    """A byte_table_pins.json with these {dictionary_sha256: table pin} pairs (and the same extra fields in each)."""
    path.write_text(json.dumps({d: {"byte_table_sha256": p, **fields} for d, p in pairs.items()}))


@pytest.fixture
def plain(tmp_path, monkeypatch):
    """A corpus pinned to a test dictionary, with that dictionary's manifest and plain byte table, and the pair in a
    test pins file (the committed one lists the real dictionaries only)."""
    c = Corpus(tmp_path / "shards")
    dsha = write_manifest(tmp_path / "MANIFEST.json")
    pin_corpus(c, dsha)
    pin = write_table(tmp_path / "bt", byte_lengths(np.arange(V)))
    write_pins(tmp_path / "pins.json", {dsha: pin})
    monkeypatch.setattr(mc, "BYTE_TABLE_PINS", tmp_path / "pins.json")
    spec = {"folder": str(tmp_path / "bt"), "sha256": pin, "dictionary_manifest": str(tmp_path / "MANIFEST.json")}

    def config(**kw):
        cfg = c.config(**kw)
        cfg["shards"]["dictionary_sha256"] = dsha
        cfg["byte_table"] = dict(spec)
        return cfg

    return c, dsha, pin, config, tmp_path


def test_plain_table_gives_the_same_batches_as_the_npz(plain):
    c, dsha, pin, config, _ = plain
    folder = ml.MixtureLoader(config())
    npz_cfg = config()
    npz_cfg["byte_table"] = str(c.byte_table)                 # Team 4's .npz with the same lengths
    npz = ml.MixtureLoader(npz_cfg)
    for _ in range(3):
        assert np.array_equal(folder.next().numpy(), npz.next().numpy())
    bt = folder.header()["byte_table"]
    assert (bt["sha256"], bt["dictionary_sha256"], bt["rows"]) == (pin, dsha, V)
    assert folder.config_sha256 != npz.config_sha256           # the table is part of the run's identity


def test_pin_must_match_the_listing(plain):
    _, _, pin, config, tmp = plain
    cfg = config()
    cfg["byte_table"]["sha256"] = _sha(b"another listing")
    with pytest.raises(ValueError, match="byte_table.sha256 pins"):
        ml.MixtureLoader(cfg)


def test_files_must_match_the_listing(plain):
    _, _, _, config, tmp = plain
    path = tmp / "bt" / "byte_table_bytes.bin"
    raw = bytearray(path.read_bytes())
    raw[0] ^= 0xFF                                            # same size, one byte changed
    path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="byte_table_bytes.bin: sha256 .*, byte_table.sha256 says"):
        ml.MixtureLoader(config())


def test_offsets_must_agree_with_lengths(plain):
    """A listing that matches broken files: Team 5's reader still refuses the offsets."""
    _, dsha, _, config, tmp = plain
    lengths = byte_lengths(np.arange(V)).astype(np.uint8)
    pin = write_table(tmp / "bt", lengths)
    off = np.fromfile(tmp / "bt" / FILES[2], dtype="<u4")
    off[5] += 1
    off.tofile(tmp / "bt" / FILES[2])
    listing = f"rows {V}\n" + "".join(f"{_sha((tmp / 'bt' / n).read_bytes())}  {n}\n" for n in FILES)
    (tmp / "bt" / "byte_table.sha256").write_text(listing)
    cfg = config()
    cfg["byte_table"]["sha256"] = _sha(listing.encode())
    assert pin != cfg["byte_table"]["sha256"]
    write_pins(tmp / "pins.json", {dsha: cfg["byte_table"]["sha256"]})   # the pair is listed: the reader's check is reached
    with pytest.raises(ValueError, match="offsets do not agree"):
        ml.MixtureLoader(cfg)


def test_manifest_must_hash_to_its_dictionary_sha(plain):
    _, _, _, config, tmp = plain
    m = json.loads((tmp / "MANIFEST.json").read_text())
    (tmp / "MANIFEST.json").write_text(json.dumps(dict(m, vocab_size=V + 1)))   # body edited, sha kept
    with pytest.raises(ValueError, match="is not the sha256 of its body"):
        ml.MixtureLoader(config())


def test_table_of_another_dictionary_is_refused(plain):
    """A valid manifest and table of another dictionary, with the shards still on theirs."""
    _, dsha, _, config, tmp = plain
    other = write_manifest(tmp / "MANIFEST.json", version="another dictionary")
    assert other != dsha
    with pytest.raises(ValueError, match=f"dictionary {other}, the shards use {dsha}"):
        ml.MixtureLoader(config())


@pytest.mark.parametrize("field, value, match", [("vocab_size", V + 7, "the dictionary's vocab_size is"),
                                                  ("eos_token_id", EOS_ID + 1, "eos_token_id")])
def test_rows_and_eos_must_match_the_dictionary(plain, field, value, match):
    c, _, pin, config, tmp = plain
    kw = {"vocab_size": V, "eos": EOS_ID, field.replace("eos_token_id", "eos"): value}
    dsha = write_manifest(tmp / "MANIFEST.json", **kw)
    pin_corpus(c, dsha)
    write_pins(tmp / "pins.json", {dsha: pin})               # the pair is listed: the rows / EOS check is reached
    cfg = config()
    cfg["shards"]["dictionary_sha256"] = dsha
    with pytest.raises(ValueError, match=match):
        ml.MixtureLoader(cfg)


def test_byte_table_keys_are_required(plain):
    _, _, _, config, _ = plain
    for key in ("folder", "sha256", "dictionary_manifest"):
        cfg = config()
        cfg["byte_table"].pop(key)
        with pytest.raises(ValueError, match=rf"byte_table: missing \['{key}'\]"):
            ml.MixtureLoader(cfg)


def test_listing_format(plain):
    _, _, _, config, tmp = plain
    path = tmp / "bt" / "byte_table.sha256"
    good = path.read_text()
    for bad, match in ((good.replace("rows", "lines"), "first line must be 'rows <V>'"),
                       ("\n".join(good.splitlines()[:-1]) + "\n", r"no sha256 for \['byte_table_offsets.u32'\]"),
                       (good + good.splitlines()[1] + "\n", "once each")):
        path.write_text(bad)
        cfg = config()
        cfg["byte_table"]["sha256"] = _sha(bad.encode())
        with pytest.raises(ValueError, match=match):
            ml.MixtureLoader(cfg)


def test_without_tokenizers_the_error_names_it(plain, monkeypatch):
    """Team 5's artifacts.py imports tokenizers at the top. Without it the dictionary checks still run first, and the
    folder form then stops with a message naming tokenizers; the .npz form never imports Team 5's reader."""
    import builtins
    import sys
    c, dsha, _, config, tmp = plain
    real = builtins.__import__

    def no_tokenizers(name, *args, **kwargs):
        if name.split(".")[0] == "tokenizers":
            raise ModuleNotFoundError("No module named 'tokenizers'", name="tokenizers")
        return real(name, *args, **kwargs)

    for mod in [m for m in sys.modules if m == "tokenizers" or m.startswith(("tokenizers.", "harness.week2"))]:
        monkeypatch.delitem(sys.modules, mod)
    monkeypatch.setattr(builtins, "__import__", no_tokenizers)
    with pytest.raises(RuntimeError, match="needs 'tokenizers', which is not installed"):
        ml.MixtureLoader(config())
    other = write_manifest(tmp / "MANIFEST.json", version="another dictionary")
    with pytest.raises(ValueError, match=f"dictionary {other}, the shards use {dsha}"):
        ml.MixtureLoader(config())                            # refused before any import
    npz_cfg = config()
    npz_cfg["byte_table"] = str(c.byte_table)
    ml.MixtureLoader(npz_cfg).next()


def test_another_table_of_the_same_size_is_refused(plain):
    """Review of #1549: a well-formed table with the same rows and EOS but other byte lengths (a rebuild with other
    forced rows keeps both), pinned in the config, passes every file check; only the committed pair refuses it."""
    _, dsha, pin, config, tmp = plain
    lengths = byte_lengths(np.arange(V)).astype(np.uint8)
    other = lengths.copy()
    other[1000:1010] = np.minimum(other[1000:1010] + 1, 255)
    other_pin = write_table(tmp / "bt2", other)
    cfg = config()
    cfg["byte_table"].update(folder=str(tmp / "bt2"), sha256=other_pin)
    with pytest.raises(ValueError, match=f"is not the byte table of dictionary {dsha}: pins.json lists {pin}"):
        ml.MixtureLoader(cfg)
    write_pins(tmp / "pins.json", {dsha: other_pin})          # once the pair is committed, that table is the one
    ml.MixtureLoader(cfg).next()


def test_a_dictionary_without_a_pin_is_refused(plain):
    _, dsha, _, config, tmp = plain
    write_pins(tmp / "pins.json", {})
    with pytest.raises(ValueError, match=f"dictionary {dsha} has no byte table pin"):
        ml.MixtureLoader(config())


def test_committed_pins_match_the_dictionary_files_on_main():
    """The committed pair for indic3 is #1510's: the digest of its MANIFEST.json and the sha256 of its byte_table.sha256
    (main's copy in teams/04-ke2/tests/data)."""
    pins = mc.read_byte_table_pins(mc.BYTE_TABLE_PINS)
    listing = mc.TEAM5.parent / "04-ke2" / "tests" / "data" / "byte_table_1510_indic3.sha256"
    indic3 = "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584"
    assert pins[indic3]["byte_table_sha256"] == _sha(listing.read_bytes())
    assert listing.read_text().splitlines()[0] == "rows 1287967"


def test_listing_must_be_team5s_text(plain):
    """A listing with the right rows and sha256 lines in another order, or with a blank line, is refused: the text must
    be what Team 5's format_table_listing writes (#1528), the same as #1510's docs/byte_table.sha256."""
    _, dsha, _, config, tmp = plain
    path = tmp / "bt" / "byte_table.sha256"
    head, *lines = path.read_text().splitlines()
    for bad in (head + "\n" + "\n".join(reversed(lines)) + "\n", head + "\n\n" + "\n".join(lines) + "\n"):
        path.write_text(bad)
        pin = _sha(bad.encode())
        write_pins(tmp / "pins.json", {dsha: pin})
        cfg = config()
        cfg["byte_table"]["sha256"] = pin
        with pytest.raises(ValueError, match="not the text Team 5's format_table_listing writes"):
            ml.MixtureLoader(cfg)


def test_main_listing_is_team5s_text():
    """Main's copy of #1510's byte_table.sha256 is exactly what format_table_listing writes for its rows and files."""
    _, _, format_listing = mc._team5_plain_table()
    listing = mc.TEAM5.parent / "04-ke2" / "tests" / "data" / "byte_table_1510_indic3.sha256"
    rows, shas = mc.read_listing(listing.read_text(), FILES, str(listing))
    assert listing.read_text() == format_listing(rows, shas)


def test_pin_entry_rows_and_version_are_checked(plain):
    """Review of #1559: rows and dictionary_version written beside a pin are checked, not only kept as notes."""
    _, dsha, pin, config, tmp = plain
    write_pins(tmp / "pins.json", {dsha: pin}, rows=V, dictionary_version="g6-test")
    ml.MixtureLoader(config()).next()                         # the fixture's values: accepted
    write_pins(tmp / "pins.json", {dsha: pin}, rows=V + 1)
    with pytest.raises(ValueError, match=f"lists rows {V + 1}, its byte_table.sha256 says {V}"):
        ml.MixtureLoader(config())
    write_pins(tmp / "pins.json", {dsha: pin}, dictionary_version="another")
    with pytest.raises(ValueError, match="lists dictionary_version 'another', its MANIFEST.json says 'g6-test'"):
        ml.MixtureLoader(config())
    write_pins(tmp / "pins.json", {dsha: pin}, row=V)          # a misspelt field is refused, not ignored
    with pytest.raises(ValueError, match=r"unknown keys \['row'\]"):
        ml.MixtureLoader(config())


def test_pin_pair_is_checked_before_the_files_are_read(plain):
    """Review of #1559: a pin that is not the dictionary's is refused before any table file is hashed, so a broken
    file of the wrong table gives the pin error."""
    _, dsha, _, config, tmp = plain
    other_pin = write_table(tmp / "bt2", byte_lengths(np.arange(V)).astype(np.uint8)[::-1].copy())
    (tmp / "bt2" / "byte_table_bytes.bin").write_bytes(b"broken")
    cfg = config()
    cfg["byte_table"].update(folder=str(tmp / "bt2"), sha256=other_pin)
    with pytest.raises(ValueError, match=f"is not the byte table of dictionary {dsha}"):
        ml.MixtureLoader(cfg)


def test_committed_pins_entry_matches_the_dictionary_manifest():
    """The committed indic3 entry's rows and dictionary_version are #1510's (main's copy of its MANIFEST.json)."""
    entry = mc.read_byte_table_pins(mc.BYTE_TABLE_PINS)["12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584"]
    manifest = json.loads((mc.TEAM5.parent / "04-ke2" / "tests" / "data" / "manifest_1510_indic3.json").read_text())
    assert manifest_digest(manifest) == "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584"
    assert (entry["rows"], entry["dictionary_version"]) == (manifest["vocab_size"], manifest["dictionary_version"])
