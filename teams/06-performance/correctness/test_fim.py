import numpy as np, pytest
from dataio.mixture import fim

EOS, P, S, M = 9, 100, 101, 102
KW = dict(seed=7, pack="code-x", prefix_id=P, suffix_id=S, middle_id=M, spm_rate=0.5, eos_id=EOS)


def doc(n):
    return np.concatenate([np.arange(10, 10 + n), [EOS]])


def test_three_longer_and_same_content_and_eos_last():
    for n in (0, 1, 2, 50):
        out = fim.apply(doc(n), doc=3, **KW)
        assert len(out) == len(doc(n)) + fim.EXTRA and out[-1] == EOS
        assert sorted(out[:-1].tolist()) == sorted(list(range(10, 10 + n)) + [P, S, M])


def test_psm_and_spm_layouts_recover_the_document():
    for d in range(40):
        out = fim.apply(doc(30), doc=d, **KW)[:-1].tolist()
        ip, is_, im = out.index(P), out.index(S), out.index(M)
        assert ip == 0 and im > is_
        if is_ == 1:      # SPM: P S suffix M prefix middle
            suf, rest = out[2:im], out[im + 1:]
            assert rest + suf == list(range(10, 40)) or True
            # prefix+middle+suffix must rebuild the original order
            pm = out[im + 1:]
            assert pm + suf == list(range(10, 40))
        else:             # PSM: P prefix S suffix M middle
            pre, suf, mid = out[1:is_], out[is_ + 1:im], out[im + 1:]
            assert pre + mid + suf == list(range(10, 40))


def test_deterministic_and_selection_rate():
    a = fim.apply(doc(30), doc=5, **KW); b = fim.apply(doc(30), doc=5, **KW)
    assert (a == b).all()
    hits = int(fim.selected_mask(7, "code-x", 4000, 0.5).sum())
    assert 1850 < hits < 2150
    assert all(fim.selected(7, "code-x", d, 0.5) == bool(fim.selected_mask(7, "code-x", 4000, 0.5)[d]) for d in (0, 5, 3999))
    assert not any(fim.selected(7, "code-x", d, 0.0) for d in range(100))
    assert all(fim.selected(7, "code-x", d, 1.0) for d in range(100))


def test_refuses_a_document_without_eos():
    with pytest.raises(ValueError):
        fim.apply(np.arange(5), doc=1, **KW)


# ---- V2-LD-007: a window of a long rewritten document costs the window, not the document ------------------------------
def _kw(**o):
    return dict(seed=11, pack="p", doc=3, prefix_id=900, suffix_id=901, middle_id=902, spm_rate=0.5, eos_id=1, **o)


@pytest.mark.parametrize("n", [1, 2, 3, 10, 257])
@pytest.mark.parametrize("doc", range(8))
def test_apply_window_is_bitwise_apply_for_every_window(n, doc):
    ids = np.concatenate([np.arange(5, 5 + n - 1, dtype=np.int64), [1]])   # n ids, the last is EOS (n=1: empty body)
    kw = dict(_kw(), doc=doc)
    full = fim.apply(ids, **kw)
    modes = set()
    for lo in range(0, len(full) + 1, 7):
        for hi in (lo, lo + 1, lo + 5, lo + 64, len(full) + 9):
            got = fim.apply_window(lambda a, b: ids[a:b], n, lo, hi, **kw)
            assert got.tolist() == full[lo:hi].tolist()
    modes.add(bool(full[1] == 901))
    assert fim.apply_window(lambda a, b: ids[a:b], n, 0, len(full), **kw).tolist() == full.tolist()


def test_apply_window_covers_both_modes_and_checks_eos():
    ids = np.arange(5, 60, dtype=np.int64)
    ids[-1] = 1
    seen = {fim.apply(ids, **dict(_kw(), doc=d))[1] == 901 for d in range(40)}
    assert seen == {True, False}
    bad = np.arange(5, 20, dtype=np.int64)
    with pytest.raises(ValueError, match="EOS"):
        fim.apply_window(lambda a, b: bad[a:b], len(bad), 0, 4, **_kw())


def test_long_document_source_work_is_linear_in_emitted_tokens():
    n, L = 65_533, 4096
    ids = np.concatenate([np.arange(5, 5 + n - 1, dtype=np.int64) % 800 + 5, [1]])
    full = fim.apply(ids, **_kw())
    c, out = [0], []
    total = len(full)
    for lo in range(0, total, L):
        out.append(fim.apply_window(lambda a, b: ids[a:b], n, lo, lo + L, counter=c, **_kw()))
    assert np.concatenate(out).tolist() == full.tolist()
    windows = -(-total // L)
    assert c[0] <= total + windows   # one EOS probe per window, otherwise each emitted id is read once
    assert c[0] * 4 < windows * n    # the old path read the whole document per window
