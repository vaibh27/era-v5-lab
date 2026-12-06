"""Per-document weights (`--doc-weights`): drop, fractional keep by a seeded hash, determinism, regression against the stream without a
file, lane shares, unmatched ids, w > 1, the repeat report."""
import hashlib
import json
from collections import Counter

import numpy as np
import pytest

from common import discover_shards
from conftest import BOS, LANE_PACKS, write_synthetic_shards
from mixture import (DocWeights, MixtureSampler, MixWeights, PackStream, doc_hash_key, doc_uniform, load_doc_weights, load_weights)

W = {"english": 0.5, "code": 0.22, "code-adjacent": 0.05, "math": 0.08, "science": 0.07, "indic": 0.08}


def mix(lanes=W):
    return MixWeights("t", dict(lanes), None, (), "x", "x")


def write_csv(path, rows, header="doc_id,weight"):
    path.write_text(header + "\n" + "".join(f"{d},{w}\n" for d, w in rows))
    return path


def sampler(root, dw=None, seed=1, rows=4, seq=256, weights=None, **kw):
    return MixtureSampler(discover_shards(root, "train"), weights or mix(), seed=seed, rows=rows, seq_len=seq, bos_id=BOS, doc_weights=dw, **kw)


def pack(root, name, seed, dw=None):
    return PackStream(name, [s for s in discover_shards(root, "train") if s.pack_id == name], seed, dw)


def digest(s, steps=40):
    h = hashlib.sha256()
    for _ in range(steps):
        b = s.next_batch()
        for a in (b.inputs, b.targets, b.seg):
            h.update(np.ascontiguousarray(a).tobytes())
        h.update(json.dumps([b.lane_tokens, b.pack_tokens, b.docs_started, b.pack_epochs, b.ready_tokens], sort_keys=True).encode())
    return h.hexdigest()


def recording(s):
    """Wrap every pack's next_doc: the (pack, token bytes) of each served document, in order."""
    log = {k: [] for k in s.packs}
    for k, p in s.packs.items():
        orig = p.next_doc
        p.next_doc = (lambda orig=orig, k=k: (lambda d: (log[k].append(d.astype("<u4").tobytes()), d)[1])(orig()))
    return log


def ids_of(docs, pack_name):
    return {d.astype("<u4").tobytes(): f"{pack_name}-{i}" for i, d in enumerate(docs[pack_name])}


# ---------------------------------------------------------------------------------------------------------- the file
def test_reads_csv_and_parquet_the_same(tmp_path):
    import pandas as pd
    rows = [("a", 0.0), ("b", 0.5), ("c", 1.0), ("d", 1)]
    c = load_doc_weights(write_csv(tmp_path / "w.csv", rows))
    pd.DataFrame({"doc_id": [r[0] for r in rows], "weight": [float(r[1]) for r in rows], "extra": 1}).to_parquet(tmp_path / "w.parquet")
    p = load_doc_weights(tmp_path / "w.parquet")
    assert c.weights == p.weights == {"a": 0.0, "b": 0.5, "c": 1.0, "d": 1.0}
    assert c.counts() == {"rows": 4, "weight_0": 1, "weight_between_0_and_1": 1, "weight_1": 2}
    assert len(c.sha256) == 64 and c.sha256 != p.sha256


@pytest.mark.parametrize("rows, match", [
    ([("a", 1.5)], "above 1"), ([("a", 1.0000001)], "above 1"), ([("a", -0.1)], "not a number >= 0"), ([("a", "nan")], "not a number"),
    ([("a", "x")], "not a number"), ([("a", 0.5), ("a", 0.5)], "more than once"), ([("", 0.5)], "doc_id"), ([], "no rows")])
def test_refuses_bad_files(tmp_path, rows, match):
    with pytest.raises(ValueError, match=match):
        load_doc_weights(write_csv(tmp_path / "w.csv", rows))


def test_refuses_missing_columns(tmp_path):
    with pytest.raises(ValueError, match="need columns doc_id,weight"):
        load_doc_weights(write_csv(tmp_path / "w.csv", [("a", 1)], header="id,w"))


# ------------------------------------------------------------------------------------------------------------ drop
def test_a_dropped_document_is_never_served(synth_train, tmp_path):
    root, docs = synth_train
    ident = ids_of(docs, "en-a")
    drop = {f"en-a-{i}" for i in range(0, 300, 3)}
    dw = load_doc_weights(write_csv(tmp_path / "w.csv", [(d, 0) for d in sorted(drop)]))
    ps = pack(root, "en-a", 5, dw)
    n_kept = 300 - len(drop)
    for epoch in range(3):
        got = [ident[ps.next_doc().astype("<u4").tobytes()] for _ in range(n_kept)]
        assert ps.epoch == epoch and len(set(got)) == n_kept and not set(got) & drop  # each kept doc once per epoch, no dropped one
    # through the sampler as well, over many batches (the english lane draws en-a and en-b)
    s = sampler(root, dw)
    log = recording(s)
    for _ in range(80):
        s.next_batch()
    served = {ident[x] for x in log["en-a"] if x in ident}
    assert len(log["en-a"]) > 100 and served and not served & drop


def test_the_order_of_the_kept_documents_is_the_order_without_the_file(synth_train, tmp_path):
    root, docs = synth_train
    ident = ids_of(docs, "en-a")
    dw = load_doc_weights(write_csv(tmp_path / "w.csv", [(f"en-a-{i}", 0) for i in range(0, 300, 4)]))
    full, thin = pack(root, "en-a", 9), pack(root, "en-a", 9, dw)
    seq_full = [ident[full.next_doc().astype("<u4").tobytes()] for _ in range(300)]
    seq_thin = [ident[thin.next_doc().astype("<u4").tobytes()] for _ in range(225)]
    assert seq_thin == [d for d in seq_full if int(d.rsplit("-", 1)[1]) % 4 != 0]


# ------------------------------------------------------------------------------------------------------ fractional
def test_fractional_weights_keep_about_w_of_the_documents_over_many_epochs(synth_train, tmp_path):
    root, _ = synth_train
    dw = load_doc_weights(write_csv(tmp_path / "w.csv", [(f"math-a-{i}", 0.3 if i < 100 else 0.8) for i in range(200)]))
    ps = pack(root, "math-a", 3, dw)
    kept = np.array([ps._epoch_keep(e) for e in range(300)])  # epochs x docs
    assert kept[:, :100].mean() == pytest.approx(0.3, abs=0.01) and kept[:, 100:].mean() == pytest.approx(0.8, abs=0.01)
    assert abs(kept[:, :100].mean(axis=0) - 0.3).max() < 0.1  # no document is far from its weight over 300 epochs
    assert len({tuple(r) for r in kept[:20]}) == 20  # the epochs differ from each other
    # what the pack serves in an epoch is exactly the epoch's kept set
    for e in range(4):
        n = int(ps._epoch_keep(e).sum())
        ps.next_doc()  # the first draw of the epoch starts it
        assert len(ps.perm) == n and ps.epoch == e and (e or ps.epoch0_docs == n)
        for _ in range(n - 1):
            ps.next_doc()


def test_the_keep_decision_is_a_function_of_seed_doc_id_and_epoch_only(synth_train, tmp_path):
    root, _ = synth_train
    dw = load_doc_weights(write_csv(tmp_path / "w.csv", [(f"math-a-{i}", 0.5) for i in range(200)]))
    a, b, c = pack(root, "math-a", 3, dw), pack(root, "math-a", 3, dw), pack(root, "math-a", 4, dw)
    for e in range(5):
        assert np.array_equal(a._epoch_keep(e), b._epoch_keep(e))
    assert not np.array_equal(a._epoch_keep(0), c._epoch_keep(0)) and not np.array_equal(a._epoch_keep(0), a._epoch_keep(1))
    k = np.array([doc_hash_key(f"d{i}") for i in range(2000)], dtype=np.uint64)
    u = doc_uniform(k, 7, 2)
    assert np.array_equal(u, doc_uniform(k.copy(), 7, 2)) and u.min() >= 0 and u.max() < 1 and u.mean() == pytest.approx(0.5, abs=0.03)
    assert doc_uniform(k[:1], 7, 2)[0] == u[0]  # alone or in a batch of keys: the same value
    # the fixed value of one (seed, doc_id, epoch): it must not change between machines or versions
    assert doc_uniform(np.array([doc_hash_key("doc-1")], dtype=np.uint64), 1234, 0)[0] == pytest.approx(0.7655274990979611, abs=0)


def test_the_decision_does_not_depend_on_the_mix(synth_train, tmp_path):
    """Two arms with the same seed and file: every pack serves the same documents in the same order (one run is a prefix of the other)."""
    root, docs = synth_train
    rows = [(f"{p}-{i}", 0.0 if i % 5 == 0 else 0.6 if i % 5 == 1 else 1.0) for p in ("en-a", "en-b", "code-a", "math-a") for i in range(100)]
    dw = load_doc_weights(write_csv(tmp_path / "w.csv", rows))
    other = {"english": 0.3, "code": 0.42, "code-adjacent": 0.05, "math": 0.08, "science": 0.07, "indic": 0.08}
    logs = []
    for lanes, steps in ((W, 120), (other, 70)):
        s = sampler(root, dw, seed=2, weights=mix(lanes))
        logs.append(recording(s))
        for _ in range(steps):
            s.next_batch()
    for k in logs[0]:
        a, b = logs[0][k], logs[1][k]
        m = min(len(a), len(b))
        assert m > 5 and a[:m] == b[:m], k


# ----------------------------------------------------------------------------------------------- determinism, regression
def test_same_file_same_seed_same_stream_and_another_seed_differs(synth_train, tmp_path):
    root, _ = synth_train
    dw = load_doc_weights(write_csv(tmp_path / "w.csv", [(f"en-a-{i}", 0.0 if i % 3 == 0 else 0.5) for i in range(300)]))
    d1, d2 = digest(sampler(root, dw, seed=4)), digest(sampler(root, dw, seed=4))
    assert d1 == d2 and digest(sampler(root, dw, seed=5)) != d1
    assert digest(sampler(root, None, seed=4)) != d1  # and the file changes the stream


GOLDEN_SHARDS = "94e3fc06128ee4eb"  # sha256[:16] of the synthetic train .bin files (see tests/conftest.py, seed 1)
GOLDEN_STREAM = "c09bc1c68fd712167f80438a5c7a2bcd97814a6d4eb0894be784a87555486157"  # first 60 batches, seed 7, 4 x 256, mix W, recorded with mixture.py before doc weights


def test_without_a_file_the_stream_is_the_one_from_before_doc_weights(synth_train):
    root, _ = synth_train
    h = hashlib.sha256()
    for p in sorted(root.glob("*.bin")):
        h.update(p.read_bytes())
    if h.hexdigest()[:16] != GOLDEN_SHARDS:
        pytest.skip("the synthetic shards differ on this numpy: the golden stream does not apply")
    assert digest(sampler(root, None, seed=7), steps=60) == GOLDEN_STREAM


def test_a_file_of_all_ones_or_of_ids_not_named_changes_nothing(synth_train, tmp_path):
    root, docs = synth_train
    base = digest(sampler(root, None, seed=7), steps=60)
    ones = load_doc_weights(write_csv(tmp_path / "ones.csv", [(f"{p}-{i}", 1) for p, ds in docs.items() for i in range(len(ds))]))
    assert digest(sampler(root, ones, seed=7), steps=60) == base
    few = load_doc_weights(write_csv(tmp_path / "few.csv", [(f"en-a-{i}", 1.0) for i in range(5)]))
    assert digest(sampler(root, few, seed=7, max_unmatched_frac=1.0), steps=60) == base


def test_ids_that_match_nothing_at_weight_zero_change_nothing_with_the_override(synth_train, tmp_path):
    """A file whose ids match no document (another split / shard set) gives the stream of no file, when the 1% refusal is overridden."""
    root, _ = synth_train
    base = digest(sampler(root, None, seed=7), steps=60)
    ghost = load_doc_weights(write_csv(tmp_path / "ghost.csv", [(f"ghost-{i}", 0.0) for i in range(50)]))
    with pytest.raises(ValueError, match="match no document"):
        sampler(root, ghost, seed=7)  # refused by default
    s = sampler(root, ghost, seed=7, max_unmatched_frac=1.0)
    assert s.unmatched_ids == 50 and digest(s, steps=60) == base


# ---------------------------------------------------------------------------------------------------------- shares
def test_lane_shares_stay_those_of_the_mix_file(synth_train, tmp_path):
    root, docs = synth_train
    rows = [(f"{p}-{i}", 0.0 if i % 2 == 0 else 0.7) for p in ("en-a", "code-a", "math-a") for i in range(len(docs[p]))]
    dw = load_doc_weights(write_csv(tmp_path / "w.csv", rows))
    s = sampler(root, dw, rows=8, seq=256)
    tot, pk, n = Counter(), Counter(), 8 * 256
    for t in range(1, 151):
        b = s.next_batch()
        tot.update(b.lane_tokens)
        pk.update(b.pack_tokens)
        assert abs(b.lane_tokens["indic"] - 0.08 * n) <= 1.0  # Indic still exact per batch
    for lane, w in W.items():
        assert tot[lane] / (n * 150) == pytest.approx(w, abs=0.004), lane
    # pack shares inside english follow the tokens left after the expected removals (en-a lost about 65% of its documents, en-b nothing)
    left = {k: s.packs[k].available_tokens for k in ("en-a", "en-b")}
    assert pk["en-a"] / (pk["en-a"] + pk["en-b"]) == pytest.approx(left["en-a"] / sum(left.values()), abs=0.03)
    assert left["en-a"] < 0.5 * s.packs["en-a"].token_count


# ----------------------------------------------------------------------------------------------------------- refusals
def test_unmatched_doc_ids_above_one_percent_are_refused_and_counted(synth_train, tmp_path):
    root, _ = synth_train
    real = [(f"en-a-{i}", 0.0) for i in range(100)]
    dw = load_doc_weights(write_csv(tmp_path / "w.csv", real + [(f"ghost-{i}", 0.0) for i in range(5)]))  # 5 of 105 = 4.8%
    with pytest.raises(ValueError, match=r"5 of its 105 doc_ids \(4\.76%\) match no document"):
        sampler(root, dw)
    s = sampler(root, dw, max_unmatched_frac=1.0)  # the override
    assert s.unmatched_ids == 5
    ok = load_doc_weights(write_csv(tmp_path / "ok.csv", [(f"en-a-{i}", 0.0) for i in range(299)] + [("ghost", 0.0)]))  # 1 of 300: allowed
    assert sampler(root, ok).unmatched_ids == 1


def test_a_file_that_drops_a_whole_pack_or_lane_is_refused(synth_train, tmp_path):
    root, docs = synth_train
    dw = load_doc_weights(write_csv(tmp_path / "w.csv", [(f"math-a-{i}", 0) for i in range(len(docs["math-a"]))]))
    with pytest.raises(ValueError, match="drops every document"):
        sampler(root, dw)


def test_an_epoch_that_keeps_no_document_starts_the_next_one(synth_train, tmp_path):
    """Tiny fractional weights can keep nothing in an epoch: the pack goes on to the next epoch instead of indexing an empty permutation."""
    from conftest import write_synthetic_shards as w
    w(tmp_path / "s", {"p": ("code", 10, 30)}, "train", seed=1)
    dw = load_doc_weights(write_csv(tmp_path / "w.csv", [(f"p-{i}", 0.05) for i in range(10)]))  # about 0.5 documents per epoch
    for seed in range(6):
        ps = pack(tmp_path / "s", "p", seed, dw)
        for _ in range(100):
            ps.next_doc()  # no IndexError
        assert ps.epoch >= 100 // 10  # most epochs hold 0 or 1 document: the pack went through many empty epochs
    assert ps.epoch0_docs in (0, 1)


def test_a_pack_that_can_never_serve_a_document_is_refused_with_its_name(tmp_path, monkeypatch):
    import mixture
    from conftest import write_synthetic_shards as w
    w(tmp_path / "s", {"tiny-pack": ("code", 10, 30)}, "train", seed=1)
    dw = load_doc_weights(write_csv(tmp_path / "w.csv", [(f"tiny-pack-{i}", 1e-15) for i in range(10)]))
    monkeypatch.setattr(mixture, "MAX_EMPTY_EPOCHS", 50)
    with pytest.raises(ValueError, match=r"pack tiny-pack: 50 epochs in a row kept no document"):
        pack(tmp_path / "s", "tiny-pack", 1, dw)


def test_parquet_reads_only_the_two_columns_and_refuses_a_null_doc_id(tmp_path):
    import pandas as pd
    pd.DataFrame({"doc_id": ["a", "b"], "weight": [0.0, 1.0], "text": ["x", "y"]}).to_parquet(tmp_path / "ok.parquet")
    assert load_doc_weights(tmp_path / "ok.parquet").weights == {"a": 0.0, "b": 1.0}
    pd.DataFrame({"doc_id": ["a", None], "weight": [0.0, 1.0]}).to_parquet(tmp_path / "null.parquet")
    with pytest.raises(ValueError, match="1 row.*null doc_id"):
        load_doc_weights(tmp_path / "null.parquet")
    pd.DataFrame({"id": ["a"], "weight": [0.0]}).to_parquet(tmp_path / "cols.parquet")
    with pytest.raises(ValueError, match="need columns doc_id,weight"):
        load_doc_weights(tmp_path / "cols.parquet")


def test_docs_parquet_is_needed_and_must_line_up(tmp_path):
    write_synthetic_shards(tmp_path / "s", {"p": ("code", 10, 30)}, "train", seed=1)
    dw = load_doc_weights(write_csv(tmp_path / "w.csv", [("p-0", 0)]))
    (tmp_path / "s" / "p-train-000000.docs.parquet").rename(tmp_path / "moved")
    with pytest.raises(FileNotFoundError, match="docs.parquet"):
        pack(tmp_path / "s", "p", 1, dw)
    import pandas as pd
    pd.DataFrame({"doc_id": ["p-0"], "n_tokens": [3]}).to_parquet(tmp_path / "s" / "p-train-000000.docs.parquet")
    with pytest.raises(ValueError, match="do not line up"):
        pack(tmp_path / "s", "p", 1, dw)


# ------------------------------------------------------------------------------------------------------- the report
def test_report_counts_and_the_repeat_warning(synth_train, tmp_path):
    root, docs = synth_train
    n = len(docs["en-a"])
    dw = load_doc_weights(write_csv(tmp_path / "w.csv", [(f"en-a-{i}", 0 if i < n // 2 else 0.5) for i in range(n)]))
    s = sampler(root, dw)
    total_tokens = sum(len(d) for ds in docs.values() for d in ds)
    small = s.doc_weights_report(10_000)
    assert not small["warnings"] and not any(r["repeats"] for r in small["lanes"].values())
    rep = s.doc_weights_report(2 * total_tokens)
    ea = rep["packs"]["en-a"]
    assert ea["docs"] == n and ea["docs_dropped"] == n // 2 and ea["docs_fractional"] == n - n // 2 and ea["docs_full"] == 0
    assert ea["tokens_available_expected"] == pytest.approx(sum(len(d) for d in docs["en-a"][n // 2:]) * 0.5, rel=1e-9)
    assert ea["docs_kept_epoch0"] <= n - n // 2 and ea["tokens_available_epoch0"] > 0
    en = rep["lanes"]["english"]
    assert en["repeats"] and en["asked_tokens"] == pytest.approx(0.5 * 2 * total_tokens) and en["tokens_total"] == ea["tokens_total"] + rep["packs"]["en-b"]["tokens_total"]
    assert any("lane english would REPEAT" in w for w in rep["warnings"])
    # the lane asked for less than the pack holds in total but more than is left after the weights: the file causes the repeat
    asked = (en["tokens_available_expected"] + en["tokens_total"]) / 2
    rep2 = s.doc_weights_report(int(asked / 0.5))
    assert rep2["lanes"]["english"]["repeats"] and not rep2["lanes"]["english"]["repeats_without_file"]
    assert any("the file causes this repeat" in w for w in rep2["warnings"])
