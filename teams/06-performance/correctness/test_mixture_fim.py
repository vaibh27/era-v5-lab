"""Fill-in-the-middle at load time (config `fim`) on the synthetic shard-v1 corpus. CPU only, no download."""
from __future__ import annotations

import numpy as np
import pytest

from dataio.mixture import fim as fim_mod
from dataio.mixture import loader as ml
from test_mixture_loader import EOS_ID, Corpus

IDS = (EOS_ID + 1, EOS_ID + 2, EOS_ID + 3)   # prefix, suffix, middle: not ids of any document


def cfg(c, rate=1.0, **kw):
    out = c.config()
    out["fim"] = {"packs": ["code-py"], "rate": rate, "spm_rate": 0.5, "prefix_id": IDS[0], "suffix_id": IDS[1], "middle_id": IDS[2], **kw}
    return out


@pytest.fixture
def c(tmp_path):
    return Corpus(tmp_path / "c")


def test_table_length_grows_by_three_per_rewritten_doc_only_in_the_chosen_pack(c):
    base, L = ml.MixtureLoader(c.config()), ml.MixtureLoader(cfg(c))
    sel = L._fim_sel["code-py"]
    assert sel.all() and set(L._fim_sel) == {"code-py"}
    assert (L.tables["code-py"].length == base.tables["code-py"].length + 3).all()
    for p in c.names:
        if p != "code-py":
            assert (L.tables[p].length == base.tables[p].length).all()


def test_rows_of_a_rewritten_pack_match_the_transform_of_the_stored_doc(c):
    L = ml.MixtureLoader(cfg(c))
    checked = 0
    for n in range(6):
        lay = L.layout(n)
        batch = L.rows(lay, range(lay.stage.rows)).astype(np.int64)
        for j in range(len(lay.length)):
            if L.packs[int(lay.pack[j])] != "code-py":
                continue
            pack, d = "code-py", int(lay.doc[j])
            off, m, col, row = int(lay.off[j]), int(lay.length[j]), int(lay.col[j]), int(lay.row[j])
            full = fim_mod.apply(c.docs[pack][d], seed=7, pack=pack, doc=d, prefix_id=IDS[0], suffix_id=IDS[1], middle_id=IDS[2],
                                 spm_rate=0.5, eos_id=EOS_ID)
            assert len(full) == len(c.docs[pack][d]) + 3
            assert batch[row, 1, col:col + m].tolist() == full[off:off + m].tolist()
            prev = L.bos if off == 0 else int(full[off - 1])
            assert int(batch[row, 0, col]) == prev
            assert batch[row, 0, col + 1:col + m].tolist() == full[off:off + m - 1].tolist()
            checked += 1
    assert checked > 10


def test_rate_zero_gives_the_same_batches_as_no_fim(c):
    base, L = ml.MixtureLoader(c.config()), ml.MixtureLoader(cfg(c, rate=0.0))
    assert L.config_sha256 != base.config_sha256   # the setting is in the fingerprint
    for n in range(4):
        assert ml.batch_sha256(L.global_batch(n)) == ml.batch_sha256(base.global_batch(n))


def test_no_fim_key_keeps_the_fingerprint(c):
    base = ml.MixtureLoader(c.config())
    assert "fim_sha256" not in base.config and base.fim is None


@pytest.mark.parametrize("bad", [{"rate": 2.0}, {"prefix_id": IDS[1]}, {"packs": ["nope"]}, {"extra": 1}, {"suffix_id": 10 ** 7}])
def test_bad_fim_settings_are_refused(c, bad):
    with pytest.raises((ValueError, KeyError)):
        ml.MixtureLoader(cfg(c, **bad))


def test_resume_with_another_fim_setting_is_refused(c):
    a = ml.MixtureLoader(cfg(c, rate=1.0))
    for _ in range(3):
        a.next()
    st = a.state_dict()
    b = ml.MixtureLoader(cfg(c, rate=0.5))
    with pytest.raises(Exception):
        b.load_state_dict(st)


def _same_count_different_docs(n_docs, rate=0.5):
    """Two FIM seeds that select the same NUMBER of documents but not the same documents: the stale-cache case."""
    masks = {s: fim_mod.selected_mask(s, "code-py", n_docs, rate) for s in range(1, 200)}
    for a in masks:
        for b in masks:
            if a < b and masks[a].sum() == masks[b].sum() and (masks[a] != masks[b]).any():
                return a, b
    raise AssertionError("no seed pair found")


def test_two_seeds_on_one_cache_dir_do_not_share_cache_files(c, tmp_path):
    base = ml.MixtureLoader(c.config())
    s1, s2 = _same_count_different_docs(base.tables["code-py"].docs)
    cache = tmp_path / "cache"

    def make(seed, use_cache):
        out = cfg(c, rate=0.5, seed=seed)
        if use_cache:
            out["runtime"]["index_cache_dir"] = str(cache)
        return ml.MixtureLoader(out)

    def run(seed, use_cache):
        L = make(seed, use_cache)
        return [ml.batch_sha256(L.global_batch(n)) for n in range(6)]
    fresh = {s: run(s, False) for s in (s1, s2)}
    first = run(s1, True)
    second = run(s2, True)          # same selected count, other documents, same cache folder
    assert first == fresh[s1]
    assert second == fresh[s2]
    assert fresh[s1] != fresh[s2]


def test_loader_reads_source_ids_linear_in_the_emitted_fim_tokens(c):
    """V2-LD-007: the loader no longer reads and rewrites the whole document for each window."""
    L = ml.MixtureLoader(cfg(c))
    emitted = 0
    for n in range(6):
        lay = L.layout(n)
        L.rows(lay, range(lay.stage.rows))
        emitted += sum(int(lay.length[j]) for j in range(len(lay.length)) if L.packs[int(lay.pack[j])] == "code-py")
    pieces = sum(1 for n in range(6) for j in range(len(L.layout(n).length)) if L.packs[int(L.layout(n).pack[j])] == "code-py")
    assert 0 < L.fim_src_ids[0] <= emitted + 2 * pieces   # window ids + one previous id + one EOS probe per piece
