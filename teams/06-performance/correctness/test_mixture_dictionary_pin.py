"""Dictionary pin of the mixture loader: TSAI's gap 1 from KE2's real-shard run (G6, 7 Dec). CPU only, no download.

The shards config names the run's dictionary (`shards.dictionary_sha256`, required, no default). A shard is read
only when its manifest's `dictionary_sha256` and its .bin header slots 3-10 (Team 1's R5 layout) both name that
dictionary, and its manifest names the encoder binary (`encoder_sha256`), one encoder for the whole run.
The main case: a shard made with another dictionary on the same p1536 base tokenizer passes the old
`tokenizer_sha256` check, and must now be refused.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from dataio.loader import HEADER_BYTES
from dataio.mixture import loader as ml
from dataio.mixture.shards import header_sha256, read_shard, read_shards
from test_mixture_loader import DICT_SHA256, ENCODER_SHA256, EOS_ID, P1536_SHA256, Corpus

OTHER_DICT = hashlib.sha256(b"g6 test dictionary, another build on the same p1536").hexdigest()
SHARD = "en-web-train-000000"


def _manifest(root: Path, sid: str = SHARD) -> tuple[Path, dict]:
    path = root / f"{sid}.json"
    return path, json.loads(path.read_text())


def _set_header(root: Path, sha: str | None, sid: str = SHARD) -> None:
    """Rewrite the .bin header slots 3-10 in place (same size): a sha256, or zeros for None."""
    slots = np.zeros(8, dtype="<i4") if sha is None else np.frombuffer(bytes.fromhex(sha), dtype="<i4")
    with (root / f"{sid}.bin").open("r+b") as f:
        f.seek(12)                                                  # slot 3 = byte 12
        f.write(slots.tobytes())


def _read(root: Path, tokenizer=P1536_SHA256, dictionary=DICT_SHA256, sid: str = SHARD):
    return read_shard(root / f"{sid}.json", tokenizer, EOS_ID, dictionary_sha256=dictionary)


def _another_dictionary(root: Path, tokenizer: str, sid: str = SHARD) -> None:
    """Make one shard look like the writer made it with OTHER_DICT: manifest and header name it, and the manifest's
    tokenizer_sha256 is `tokenizer` (the p1536 file, or the dictionary itself in dictionary mode)."""
    path, m = _manifest(root, sid)
    path.write_text(json.dumps(dict(m, tokenizer_sha256=tokenizer, dictionary_sha256=OTHER_DICT)))
    _set_header(root, OTHER_DICT, sid)


def test_pinned_shards_are_read(tmp_path):
    c = Corpus(tmp_path)
    shards = read_shards(tmp_path, P1536_SHA256, EOS_ID, dictionary_sha256=DICT_SHA256)
    assert {s.dictionary_sha256 for s in shards} == {DICT_SHA256}
    assert {s.encoder_sha256 for s in shards} == {ENCODER_SHA256}
    assert header_sha256(tmp_path / f"{SHARD}.bin") == DICT_SHA256
    pins = ml.MixtureLoader(c.config()).header()["pins"]
    assert pins == {"dictionary_sha256": DICT_SHA256, "encoder_sha256": ENCODER_SHA256}


def test_another_dictionary_same_p1536_is_refused(tmp_path):
    """TSAI's test: same p1536 file in tokenizer_sha256, another dictionary. The tokenizer check alone passes."""
    c = Corpus(tmp_path)
    _another_dictionary(tmp_path, tokenizer=P1536_SHA256)
    assert _manifest(tmp_path)[1]["tokenizer_sha256"] == P1536_SHA256     # what the old check compared
    with pytest.raises(ValueError, match=rf"shard {SHARD} .*made with dictionary '{OTHER_DICT}'.*expected {DICT_SHA256}"):
        _read(tmp_path)
    with pytest.raises(ValueError, match="made with dictionary"):
        ml.MixtureLoader(c.config())


def test_another_dictionary_in_dictionary_mode_is_refused(tmp_path):
    """Team 1's dictionary mode (#1536, #1540): tokenizer_sha256 is the dictionary's sha too. The error names the
    dictionary, not the tokenizer, because the dictionary is checked first."""
    Corpus(tmp_path)
    for sid in [p.stem for p in tmp_path.glob("*-train-*.json")]:
        path, m = _manifest(tmp_path, sid)
        path.write_text(json.dumps(dict(m, tokenizer_sha256=DICT_SHA256)))
    assert _read(tmp_path, tokenizer=DICT_SHA256).dictionary_sha256 == DICT_SHA256
    _another_dictionary(tmp_path, tokenizer=OTHER_DICT)
    with pytest.raises(ValueError, match="made with dictionary"):
        _read(tmp_path, tokenizer=DICT_SHA256)


def test_header_must_name_the_dictionary(tmp_path):
    Corpus(tmp_path)
    _set_header(tmp_path, OTHER_DICT)                               # the manifest still names the right one
    with pytest.raises(ValueError, match=f"header slots 3-10 hold dictionary {OTHER_DICT}, expected {DICT_SHA256}"):
        _read(tmp_path)
    _set_header(tmp_path, None)                                     # written before R5: no sha in the header
    with pytest.raises(ValueError, match="header slots 3-10 are zero"):
        _read(tmp_path)
    _set_header(tmp_path, DICT_SHA256)
    assert _read(tmp_path).dictionary_sha256 == DICT_SHA256
    assert (tmp_path / f"{SHARD}.bin").stat().st_size == HEADER_BYTES + 4 * _manifest(tmp_path)[1]["token_count"]


def test_manifest_must_name_dictionary_and_encoder(tmp_path):
    Corpus(tmp_path)
    path, m = _manifest(tmp_path)
    for key in ("dictionary_sha256", "encoder_sha256"):
        path.write_text(json.dumps({k: v for k, v in m.items() if k != key}))
        with pytest.raises(ValueError, match=key):
            _read(tmp_path)
    path.write_text(json.dumps(dict(m, encoder_sha256="f88045b1")))   # a short prefix is not a pin
    with pytest.raises(ValueError, match="encoder_sha256 must be a sha256"):
        _read(tmp_path)


def test_one_encoder_per_run(tmp_path):
    Corpus(tmp_path)
    path, m = _manifest(tmp_path)
    other = hashlib.sha256(b"another encoder binary").hexdigest()
    path.write_text(json.dumps(dict(m, encoder_sha256=other)))
    assert _read(tmp_path).encoder_sha256 == other                  # one shard alone is fine
    with pytest.raises(ValueError, match="shards name 2 encoders"):
        read_shards(tmp_path, P1536_SHA256, EOS_ID, dictionary_sha256=DICT_SHA256)


def test_config_requires_the_pin(tmp_path):
    c = Corpus(tmp_path)
    cfg = c.config()
    cfg["shards"].pop("dictionary_sha256")
    with pytest.raises(ValueError, match=r"shards: missing \['dictionary_sha256'\]"):
        ml.MixtureLoader(cfg)
    for bad in (DICT_SHA256.upper(), DICT_SHA256[:12], None):
        cfg = c.config()
        cfg["shards"]["dictionary_sha256"] = bad
        with pytest.raises(ValueError, match="shards.dictionary_sha256 must be a sha256"):
            ml.MixtureLoader(cfg)


def test_pin_is_checked_at_every_start_with_a_cache(tmp_path):
    """The verified-shard marker skips only the costly checks: a header changed in place (same size) is refused on
    the next start even with an index cache."""
    c = Corpus(tmp_path / "shards")
    cache = tmp_path / "cache"
    read_shards(tmp_path / "shards", P1536_SHA256, EOS_ID, cache=cache, dictionary_sha256=DICT_SHA256)
    _set_header(tmp_path / "shards", OTHER_DICT)
    with pytest.raises(ValueError, match="header slots 3-10 hold dictionary"):
        read_shards(c.root, P1536_SHA256, EOS_ID, cache=cache, dictionary_sha256=DICT_SHA256)
