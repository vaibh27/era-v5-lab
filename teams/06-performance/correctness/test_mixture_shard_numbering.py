"""Shard numbering for streamed parts: the mixture loader side of TSAI's 4 Dec decision. CPU only, no download.

TSAI (G6, 4 Dec 21:19 IST): `make-queue` gives each queue part a block of 16 shard numbers, from part_index * 16;
the writer refuses a part that makes more than 16 shards; no part tag in the shard id; the loader takes the gaps.
Here one pack is written by two workers: part 0 makes shard 000000, part 1 makes shards 000016 and 000017.
"""
from __future__ import annotations

import json
import shutil

import pytest
import torch

from dataio.mixture import loader as ml
from dataio.mixture.shards import manifest_sha256, read_shards
from test_mixture_loader import DICT_SHA256, EOS_ID, P1536_SHA256, PACKS, Corpus, check_pieces

PACK = "code-go"
DOCS = [40, 30, 20]                                     # docs per shard: part 0 one shard, part 1 two
NUMBERS = {0: 0, 1: 16, 2: 17}                          # written as 000000, 000001, 000002; renumbered per part
GAPPED = [f"{PACK}-train-{n:06d}" for n in NUMBERS.values()]


def renumber(src, old_sid, dst, new_sid):
    """Move one shard into folder dst as new_sid; the manifest's shard_id and file names follow, bytes unchanged."""
    dst.mkdir(parents=True, exist_ok=True)
    for ext in (".bin", ".idx.npy"):
        shutil.move(src / f"{old_sid}{ext}", dst / f"{new_sid}{ext}")
    m = json.loads((src / f"{old_sid}.json").read_text())
    m.update(shard_id=new_sid, payload_uri=f"{new_sid}.bin", index_uri=f"{new_sid}.idx.npy")
    (dst / f"{new_sid}.json").write_text(json.dumps(m, indent=1))
    (src / f"{old_sid}.json").unlink()


def streamed(tmp_path, numbers=NUMBERS):
    """The fixture corpus with PACK's shards moved into two worker folders (part 0 in w0, part 1 in w1)."""
    c = Corpus(tmp_path / "store", packs=dict(PACKS, **{PACK: ("code", "go", DOCS)}))
    for written, new in numbers.items():
        part = 0 if written == 0 else 1
        renumber(c.root, f"{PACK}-train-{written:06d}", c.root / f"w{part}", f"{PACK}-train-{new:06d}")
    return c


def test_gapped_numbers_load_and_read_every_doc(tmp_path):
    c = streamed(tmp_path)
    shards = read_shards([c.root], P1536_SHA256, EOS_ID, dictionary_sha256=DICT_SHA256)
    assert [s.shard_id for s in shards if s.pack_id == PACK] == GAPPED
    loader = ml.MixtureLoader(c.config())
    assert loader.tables[PACK].docs == sum(DOCS)
    assert sorted(loader._epoch(PACK, 0)[0]) == list(range(sum(DOCS)))
    for n in range(6):                                  # every piece matches its stored doc
        check_pieces(c, loader.next(), loader, n)


def test_gaps_change_the_shard_list_only_not_the_batches(tmp_path):
    """The same bytes numbered 000000-000002 in one folder, or 000000 / 000016-000017 in two: same doc order, same
    batches; only the shard-list sha256 differs (the ids are in it)."""
    plain = Corpus(tmp_path / "plain", packs=dict(PACKS, **{PACK: ("code", "go", DOCS)}))
    a, b = ml.MixtureLoader(plain.config()), ml.MixtureLoader(streamed(tmp_path).config())
    assert a.manifest != b.manifest
    for n in range(6):
        assert torch.equal(a.global_batch(n), b.global_batch(n))


def test_worker_folder_order_does_not_matter(tmp_path):
    c = streamed(tmp_path)
    w0, w1 = c.root / "w0", c.root / "w1"
    pins = dict(dictionary_sha256=DICT_SHA256)
    fwd, rev = read_shards([w0, w1], P1536_SHA256, EOS_ID, **pins), read_shards([w1, w0], P1536_SHA256, EOS_ID, **pins)
    assert [s.shard_id for s in fwd] == [s.shard_id for s in rev] == GAPPED
    assert manifest_sha256(fwd) == manifest_sha256(rev)


def test_two_parts_numbered_from_000000_are_refused(tmp_path):
    """Without the block rule both workers start at 000000."""
    c = Corpus(tmp_path / "store", packs=dict(PACKS, **{PACK: ("code", "go", DOCS[:2])}))
    renumber(c.root, f"{PACK}-train-000000", c.root / "w0", f"{PACK}-train-000000")
    renumber(c.root, f"{PACK}-train-000001", c.root / "w1", f"{PACK}-train-000000")
    with pytest.raises(ValueError, match=rf"shard_id found more than once: \['{PACK}-train-000000'\]"):
        read_shards([c.root], P1536_SHA256, EOS_ID, dictionary_sha256=DICT_SHA256)
    with pytest.raises(ValueError, match="shard_id found more than once"):
        ml.MixtureLoader(c.config())


def test_renumbering_inside_a_run_refuses_the_resume(tmp_path):
    """No renumbering inside a run or across a resume: the state's shard-list sha256 no longer matches."""
    c = streamed(tmp_path)
    loader = ml.MixtureLoader(c.config())
    for _ in range(3):
        loader.next()
    state = loader.state_dict()
    renumber(c.root / "w1", f"{PACK}-train-000017", c.root / "w1", f"{PACK}-train-000018")   # same bytes
    with pytest.raises(ValueError, match="is not this loader's shard list"):
        ml.MixtureLoader(c.config()).load_state_dict(state)
