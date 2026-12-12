"""R2: per-part signature files (part_signature.py) and the global drop list (global_dedup.py), on made-up data.

The reference is today's path, minhash_overlap.py then dedup.py, on the same cleaned parts: the global job must give the
same documents, the same qualifying pairs and the same remove list while reading only the signature files.

  python3 -B -m pytest teams/01-data-a/dedup/tests/test_global_dedup.py -q
"""
import csv
import json
import os
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("pygments")
pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

DEDUP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEDUP))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dedup  # noqa: E402
import global_dedup as gd  # noqa: E402
import minhash_overlap as mh  # noqa: E402
import part_signature as ps  # noqa: E402
from test_minhash_overlap import config, run_mh, sample, write  # noqa: E402

PACKS = ["code-go", "en-a", "en-b", "math-x"]


def sign_all(root, parts, out="out/sig", settings=None):
    """Sign every cleaned part, as the clean job does when it writes them."""
    base = root / "inputs" / "cleaned"
    for name in parts:
        ps.sign_cleaned_part((str(base / name), name, name.split("/")[0], str(root / out), settings or {}))
    return out


def gd_config(root, **over):
    p = root / "gd.json"
    p.write_text(json.dumps({"signatures": "out/sig", "out": "out/gd", "inputs": "inputs/cleaned", "pack_order": PACKS,
                             "default_licence_usable": True, "allow_no_manifest": True, **over}))
    return p


def run_gd(monkeypatch, root, cfg_path):
    monkeypatch.setattr(gd, "REPO", root)
    monkeypatch.setattr(dedup, "REPO", root)
    return gd.run(gd.load_config(cfg_path))


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def both(tmp_path, monkeypatch):
    """(global job summary, its out folder, v1's dedup out folder, v1's overlap out folder)."""
    parts = sample()
    write(tmp_path, parts)
    v1_out, _ = run_mh(monkeypatch, tmp_path, config(tmp_path, "mh", "out/mh", workers=1))
    monkeypatch.setattr(dedup, "REPO", tmp_path)
    dedup.run({**dedup.DEFAULTS, "results": "out/mh", "inputs": "inputs/cleaned", "out": "out/v1dedup",
               "pack_order": PACKS, "default_licence_usable": True})
    sign_all(tmp_path, parts)
    summary = run_gd(monkeypatch, tmp_path, gd_config(tmp_path))
    return summary, tmp_path / "out/gd", tmp_path / "out/v1dedup", v1_out


def test_same_documents_pairs_and_remove_list_as_minhash_overlap_and_dedup(both):
    summary, out, v1dedup, v1 = both
    assert pq.read_table(out / "overlap/overlap_docs.parquet").equals(pq.read_table(v1 / "overlap_docs.parquet"))
    assert (out / "overlap/overlap_matches.csv").read_bytes() == (v1 / "overlap_matches.csv").read_bytes()
    assert (out / "dedup/remove_list.csv").read_bytes() == (v1dedup / "remove_list.csv").read_bytes()
    assert summary["documents_dropped"] > 0 and summary["status"] == "complete"


def test_one_drop_list_with_reason_and_kept_copy(both):
    summary, out, v1dedup, _ = both
    drops = read_csv(out / "drop_list.csv")
    removed = read_csv(v1dedup / "remove_list.csv")
    assert [(d["pack_id"], d["split"], d["part"], d["row_in_part"], d["doc_id"]) for d in drops] == \
           [(r["pack_id"], r["split"], r["part"], r["row_in_part"], r["doc_id"]) for r in removed]
    assert {d["reason"] for d in drops} <= {"H1", "H2", "licence"} and {"H1", "H2"} <= {d["reason"] for d in drops}
    assert all(d["kept_doc_id"] for d in drops if d["reason"] in ("H1", "H2"))
    assert not any(d["split"] == "heldout" for d in drops)
    assert all(summary["invariants"].values())
    assert summary["documents_in"] == summary["documents_kept"] + summary["documents_dropped"]


def test_the_global_job_reads_no_text(both, tmp_path, monkeypatch):
    """Without "inputs", the cleaned parts are never opened: the result is the same (no url decides here, no mixed pairs)."""
    summary, out, _, _ = both
    import shutil
    shutil.rmtree(tmp_path / "out/gd")
    moved = tmp_path / "gone"
    (tmp_path / "inputs").rename(moved)
    again = run_gd(monkeypatch, tmp_path, gd_config(tmp_path, inputs=""))
    assert again["documents_dropped"] == summary["documents_dropped"]
    assert again["mixed_code_text_pairs_unresolved"] == 0


def test_a_changed_signature_file_is_refused(both, tmp_path, monkeypatch):
    stem = ps.stem_of(tmp_path / "out/sig", "train/en-a/part-00000.parquet")
    arr = np.load(stem.with_suffix(".sig.npy"))
    arr[0, 0] ^= 1
    np.save(stem.with_suffix(".sig.npy"), arr)
    with pytest.raises(gd.Fatal, match="do not match their .json"):
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path, out="out/gd2"))


def test_parts_signed_with_other_settings_are_refused(tmp_path, monkeypatch):
    parts = sample()
    write(tmp_path, parts)
    names = list(parts)
    sign_all(tmp_path, {n: parts[n] for n in names[:2]})
    sign_all(tmp_path, {n: parts[n] for n in names[2:]}, settings={"seed": 1})
    with pytest.raises(gd.Fatal, match="differ from"):
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path))


def test_bands_must_divide_hashes_and_too_many_documents_stop_before_lsh(tmp_path, monkeypatch):
    parts = sample()
    write(tmp_path, parts)
    sign_all(tmp_path, parts)
    with pytest.raises(gd.Fatal, match="multiple of bands"):
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path, bands=30))
    monkeypatch.setattr(gd, "MAX_ROWS", 5)
    with pytest.raises(gd.Fatal, match="overflow"):
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path))


def test_other_bands_still_find_the_planted_groups(both, tmp_path, monkeypatch):
    """21 x 6 needs 126 hashes (#1143); 16 x 8 runs on the same 128-hash files."""
    summary, out, _, _ = both
    again = run_gd(monkeypatch, tmp_path, gd_config(tmp_path, bands=16, out="out/gd16"))
    assert again["documents_dropped"] == summary["documents_dropped"]


def test_signatures_are_those_of_minhash_overlap_step_1(tmp_path, monkeypatch):
    """The signature files hold exactly minhash_overlap.py's per-part work files (same hashes, same layout)."""
    parts = sample()
    write(tmp_path, parts)
    run_mh(monkeypatch, tmp_path, config(tmp_path, "mh", "out/mh", workers=1))
    sign_all(tmp_path, parts)
    for name in parts:
        split, part = name.split("/", 1)
        work = mh.part_stem(tmp_path / "out/mh/work", split, part)
        sig = ps.stem_of(tmp_path / "out/sig", name)
        for sfx in (".sig.npy", ".csig.npy", ".code.npy"):
            assert np.array_equal(np.load(work.with_suffix(sfx)), np.load(sig.with_suffix(sfx))), (name, sfx)
        a, b = np.load(work.with_suffix(".docs.npz"), allow_pickle=True), np.load(sig.with_suffix(".docs.npz"), allow_pickle=True)
        for k in a.files:
            assert np.array_equal(a[k], b[k]), (name, k)


def test_a_partly_written_part_is_not_finished(tmp_path):
    parts = sample()
    write(tmp_path, parts)
    sign_all(tmp_path, parts)
    name = next(iter(parts))
    assert ps.verify(tmp_path / "out/sig", name) is not None
    ps.stem_of(tmp_path / "out/sig", name).with_suffix(".wsh.npy").unlink()
    assert ps.verify(tmp_path / "out/sig", name) is None


@pytest.mark.parametrize("bad", [{"k": 4}, {"hashes": 0}, {"bands": 4}, "x"])
def test_bad_signature_settings_are_refused(bad):
    with pytest.raises(ValueError):
        ps.check_settings(bad)


# --- review follow-ups (#1298) -------------------------------------------------------------------------------------

def mixed_sample(code=False):
    """sample() plus a prose document that is a near copy of a math document with the same numbers (and one with other
    numbers): the math rule applies whenever one side is math, so the prose side's numbers must be known too."""
    import random
    from test_minhash_overlap import prose
    parts = sample()
    rng = random.Random(11)
    m = prose(rng, 90) + " so the total is 1250 and 36 remain"
    parts["train/math-x/part-00000.parquet"].append(("m9", m))
    parts["train/en-a/part-00000.parquet"].append(("a9", m + " ."))
    parts["train/en-b/part-00000.parquet"].append(("b9", m.replace("1250", "1251")))
    n = prose(rng, 90)                                                   # math x prose, no numbers on either side
    parts["train/math-x/part-00000.parquet"].append(("m8", n))
    parts["train/en-a/part-00000.parquet"].append(("a8", n + " ."))
    if code:                                                             # math x code: code pasted into a math part
        parts["train/math-x/part-00000.parquet"].append(("m7", parts["train/code-go/part-00000.parquet"][0][1]))
    return parts


def test_a_math_by_prose_pair_is_decided_as_today(tmp_path, monkeypatch):
    parts = mixed_sample()
    write(tmp_path, parts)
    v1, _ = run_mh(monkeypatch, tmp_path, config(tmp_path, "mh", "out/mh", workers=1))
    monkeypatch.setattr(dedup, "REPO", tmp_path)
    dedup.run({**dedup.DEFAULTS, "results": "out/mh", "inputs": "", "out": "out/v1dedup", "pack_order": PACKS,
               "default_licence_usable": True})
    sign_all(tmp_path, parts)
    run_gd(monkeypatch, tmp_path, gd_config(tmp_path, inputs=""))
    pairs = read_csv(tmp_path / "out/gd/overlap/overlap_matches.csv")
    assert (tmp_path / "out/gd/overlap/overlap_matches.csv").read_bytes() == (v1 / "overlap_matches.csv").read_bytes()
    assert (tmp_path / "out/gd/dedup/remove_list.csv").read_bytes() == (tmp_path / "out/v1dedup/remove_list.csv").read_bytes()
    assert any({p["pack_a"], p["pack_b"]} == {"en-a", "math-x"} for p in pairs)            # same numbers: a match
    assert not any({p["pack_a"], p["pack_b"]} == {"en-b", "math-x"} and p["rule"] == "H2" for p in pairs)  # other numbers


def test_the_number_digest_is_equal_exactly_when_the_numbers_are():
    d = ps.numbers_digest
    assert d("x 1 y 2 z 2") == d("2 a 1 b 2") and d("1 2") != d("1 2 2") and d("no numbers") == d("still none")


def manifest(root, parts, drop=None, change=None, complete=True):
    """A cleaned_manifest.json as clean_job.py writes it, for the cleaned parts under inputs/cleaned."""
    rows = []
    for name, docs in parts.items():
        if name == drop:
            continue
        p = root / "inputs/cleaned" / name
        rows.append({"part": name, "pack_id": name.split("/")[1], "split": name.split("/")[0], "status": "cleaned",
                     "output_rows": len(docs), "output_sha256": "0" * 64 if name == change else mh.sha256_file(p)})
    (root / "cm.json").write_text(json.dumps({"complete_sample": complete, "parts": rows}))
    return "cm.json"


def test_the_manifest_catches_a_missing_or_stale_part(tmp_path, monkeypatch):
    parts = sample()
    write(tmp_path, parts)
    sign_all(tmp_path, parts)
    s = run_gd(monkeypatch, tmp_path, gd_config(tmp_path, manifest=manifest(tmp_path, parts)))
    assert s["manifest_checked"]["parts"] == len(parts) and s["invariants"]["documents_in_equal_manifest_rows"]
    gone = "train/en-b/part-00000.parquet"
    stem = ps.stem_of(tmp_path / "out/sig", gone)
    stem.with_suffix(".json").rename(stem.with_suffix(".json.bak"))
    with pytest.raises(gd.Fatal, match="no .json"):                  # its other files are still there
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path, out="out/gd2", manifest=manifest(tmp_path, parts)))
    for f in stem.parent.glob(stem.name + ".*"):
        if not f.name.endswith(".bak"):
            f.unlink()
    with pytest.raises(gd.Fatal, match="missing="):                  # the part is gone altogether
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path, out="out/gd3", manifest=manifest(tmp_path, parts)))
    stem.with_suffix(".json.bak").unlink()
    sign_all(tmp_path, {gone: parts[gone]})
    with pytest.raises(gd.Fatal, match="other part sha256"):
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path, out="out/gd4", manifest=manifest(tmp_path, parts, change=gone)))


def test_without_a_manifest_the_summary_says_so(both):
    summary = both[0]
    assert summary["manifest_checked"].startswith("not checked")


def test_back_fill_signs_a_part_again_when_it_changed(tmp_path):
    parts = sample()
    write(tmp_path, parts)
    base = tmp_path / "inputs/cleaned"
    assert json.loads(_backfill(base, tmp_path / "sig"))["parts_signed"] == len(parts)
    assert json.loads(_backfill(base, tmp_path / "sig"))["parts_signed"] == 0
    name = "train/en-a/part-00000.parquet"
    write(tmp_path, {name: parts[name][:-1]})                       # the cleaned part changes
    assert json.loads(_backfill(base, tmp_path / "sig"))["parts_signed"] == 1
    assert ps.verify(tmp_path / "sig", name)["documents"] == len(parts[name]) - 1


def _backfill(inputs, out):
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ps.main(["--inputs", str(inputs), "--out", str(out), "--workers", "1"])
    return buf.getvalue().strip().splitlines()[-1]


def test_the_drop_list_names_the_kept_copy_split(both):
    _, out, _, _ = both
    drops = read_csv(out / "drop_list.csv")
    assert all(d["kept_split"] in ("train", "heldout") for d in drops if d["reason"] in ("H1", "H2"))
    assert any(d["kept_split"] == "heldout" for d in drops)          # sample(): a held-out copy survives


def test_21x6_runs_on_128_hash_files(both, tmp_path, monkeypatch):
    summary, _, _, _ = both
    again = run_gd(monkeypatch, tmp_path, gd_config(tmp_path, bands=21, rows_per_band=6, out="out/gd21"))
    assert again["lsh"]["bands"] == 21 and again["lsh"]["rows_per_band"] == 6
    assert again["documents_dropped"] == summary["documents_dropped"]
    with pytest.raises(gd.Fatal, match="exceeds"):
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path, bands=22, rows_per_band=6, out="out/gd22"))


def test_the_signer_spools_hashes_to_disk_and_cleans_up(tmp_path):
    signer = ps.PartSigner({}, spool_dir=tmp_path / "spool")
    for i in range(200):
        signer.add(i, "en-a", f"d{i}", " ".join(f"w{i}x{j}" for j in range(300)))
    assert not hasattr(signer, "word_blobs")                         # nothing kept per document but its signature
    for f in signer.spools.values():                                 # size through the open handle: Windows updates a
        f.flush()                                                     # directory listing's size only when a file is closed
    assert sum(os.fstat(f.fileno()).st_size for f in signer.spools.values()) >= 200 * 290 * 8
    assert len(list((tmp_path / "spool").iterdir())) == 4            # word and code hashes, word and code signatures
    signer.write(tmp_path / "sig", "train/en-a/part-00000.parquet", "train", "en-a", "0" * 64)
    assert not any((tmp_path / "spool").iterdir())
    rec = ps.verify(tmp_path / "sig", "train/en-a/part-00000.parquet")
    assert rec["format"] == "part_signature/3" and set(rec["versions"]) >= {"numpy", "pyarrow", "pygments", "python"}
    abandoned = ps.PartSigner({}, spool_dir=tmp_path / "spool")
    abandoned.add(0, "en-a", "x", "a b c d e f")
    abandoned.close()
    assert not any((tmp_path / "spool").iterdir())


def earlier_signer_files(docs, root, relative, pack, hashes=128):
    """The files the signer wrote before the memory change (a list and a NumPy array per document, then save_work):
    the reference the spooled signer must match byte for byte."""
    import hashlib
    a, b = mh.hash_params(hashes, ps.DEFAULT_SETTINGS["seed"])
    rows, ids, packs, words, nsh, shas, sigs, numd, urls, wsh = [], [], [], [], [], [], [], [], [], []
    code_rows, code_lines, code_sizes, code_sigs, code = [], [], [], [], []
    for row, p, doc_id, text, url in docs:
        key = ps.h1_key(text or "")
        blob, n_words = ps.shingles(key, 5)
        sh = np.frombuffer(blob, dtype=np.uint64)
        rows.append(row); ids.append(doc_id); packs.append(p); words.append(n_words); nsh.append(len(sh))
        shas.append(hashlib.sha256(key.encode("utf-8")).digest()); sigs.append(mh.signature(sh, a, b)); wsh.append(blob)
        numd.append(ps.numbers_digest(key)); urls.append(1 if url else 0)
        if ps.domain(p) == "code":
            cblob, lines = ps.code_shingles(text or "", p)
            code_rows.append(len(rows) - 1); code_lines.append(lines); code_sizes.append(len(cblob) // 8)
            code_sigs.append(mh.signature(np.frombuffer(cblob, dtype=np.uint64), a, b)); code.append(cblob)
    stem = ps.stem_of(root, relative)
    mh.save_work(stem, hashes, rows, ids, packs, words, nsh, shas, [np.stack(sigs).T] if rows else [], code_rows,
                 code_lines, code_sizes, [np.stack(code_sigs).T] if code_sigs else [], code)
    ps.fixed_zip_times(stem.with_suffix(".docs.npz"))
    np.save(stem.with_suffix(".wsh.npy"), np.frombuffer(b"".join(wsh), dtype=np.uint64))
    np.save(stem.with_suffix(".numd.npy"), np.array(numd, dtype="S16"))
    np.save(stem.with_suffix(".url.npy"), np.array(urls, dtype=np.uint8))
    return {sfx: mh.sha256_file(stem.with_suffix(sfx)) for sfx in ps.SUFFIXES}


@pytest.mark.parametrize("pack,n", [("en-a", 50), ("code-go", 40), ("math-x", 7), ("en-a", 0)])
@pytest.mark.parametrize("block", [3, ps.SIG_BLOCK])
def test_the_spooled_signer_writes_the_same_bytes_as_before(tmp_path, pack, n, block):
    import random
    rng = random.Random(7)
    words = "alpha beta gamma delta 12 3.5 नमस्ते भारत x y z the of and 2024".split()
    def text(i):
        if ps.domain(pack) == "code":
            return "\n".join(f"def f{i}_{j}(a, b):\n    return a + b * {j}  # c" for j in range(rng.randint(1, 30)))
        return " ".join(rng.choice(words) for _ in range(rng.randint(0, 400)))
    docs = [(2 * r + 1, pack, f"id{r}", text(r), rng.choice(["", "http://u", None])) for r in range(n)]
    relative = f"train/{pack}/part-00000.parquet"
    signer = ps.PartSigner({}, spool_dir=tmp_path / "spool", sig_block=block)
    for d in docs:
        signer.add(*d)
    rec = signer.write(tmp_path / "new", relative, "train", pack, "0" * 64)
    assert rec["files"] == earlier_signer_files(docs, tmp_path / "old", relative, pack)


def test_the_signer_keeps_a_fraction_of_a_kilobyte_per_document_in_memory(tmp_path):
    """A production part can hold millions of documents: the signer must not keep a signature per document in memory
    (it kept about 5 to 7 KB per document before the signatures were spooled)."""
    import tracemalloc
    signer = ps.PartSigner({}, spool_dir=tmp_path / "spool", sig_block=256)
    tracemalloc.start()
    for i in range(2000):                                             # warm-up: the block buffer and first allocations
        signer.add(i, "en-a", f"doc-{i:08d}", f"w{i} a b c d e f g")
    before = tracemalloc.get_traced_memory()[0]
    for i in range(2000, 12000):
        signer.add(i, "en-a", f"doc-{i:08d}", f"w{i} a b c d e f g")
    grown = tracemalloc.get_traced_memory()[0] - before
    tracemalloc.stop()
    signer.close()
    assert grown / 10000 < 300, f"{grown / 10000:.0f} B per document"


def test_the_manifest_must_exist_be_complete_and_list_each_part_once(tmp_path, monkeypatch):
    parts = sample()
    write(tmp_path, parts)
    sign_all(tmp_path, parts)
    with pytest.raises(gd.Fatal, match="not found"):
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path, manifest="no-such.json"))
    with pytest.raises(gd.Fatal, match="not from a complete clean run"):
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path, manifest=manifest(tmp_path, parts, complete=False)))
    m = json.loads((tmp_path / manifest(tmp_path, parts)).read_text())
    m["parts"].append(m["parts"][0])
    (tmp_path / "cm.json").write_text(json.dumps(m))
    with pytest.raises(gd.Fatal, match="more than once"):
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path, manifest="cm.json"))


def test_the_summary_says_when_the_result_may_differ_from_the_single_machine_path(both, tmp_path, monkeypatch):
    summary, _, _, _ = both
    assert summary["same_as_single_machine_path"] is True and summary["invariants"]["no_kept_copy_dropped"]
    again = run_gd(monkeypatch, tmp_path, gd_config(tmp_path, bands=21, rows_per_band=6, out="out/gd21"))
    assert "126 of 128 hashes" in again["same_as_single_machine_path"]


def test_reread_text_must_be_the_part_that_was_signed(tmp_path, monkeypatch):
    parts = sample()
    go = parts["train/code-go/part-00000.parquet"][0][1]
    parts["train/en-a/part-00000.parquet"].append(("pasted", go))     # code pasted into a prose part: a text/code pair
    write(tmp_path, parts)
    sign_all(tmp_path, parts)
    s = run_gd(monkeypatch, tmp_path, gd_config(tmp_path))
    assert s["text_reread"]["documents"] > 0 and s["same_as_single_machine_path"] is True
    p = tmp_path / "inputs/cleaned/train/en-a/part-00000.parquet"
    pq.write_table(pq.read_table(p), p, compression="gzip")            # the same rows, but not the signed file
    with pytest.raises(gd.Fatal, match="not the part its signature files were made from"):
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path, out="out/gd5"))


def test_the_manifest_is_required_unless_explicitly_allowed(tmp_path, monkeypatch):
    parts = sample()
    write(tmp_path, parts)
    sign_all(tmp_path, parts)
    with pytest.raises(gd.Fatal, match="manifest is required"):
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path, allow_no_manifest=False))
    s = run_gd(monkeypatch, tmp_path, gd_config(tmp_path, allow_no_manifest=False, manifest=manifest(tmp_path, parts)))
    assert s["manifest_checked"]["parts"] == len(parts)


def with_urls(root, parts):
    """Give every cleaned part a url column: a url for some documents, empty for the others, so rule 2 has work to do."""
    import pyarrow as pa
    for name in parts:
        p = root / "inputs" / "cleaned" / name
        t = pq.read_table(p)
        urls = ["" if int(mh.hashlib.sha256(d.encode()).hexdigest(), 16) % 3 else f"https://example.org/{d}"
                for d in t["doc_id"].to_pylist()]
        pq.write_table(t.append_column("url", pa.array(urls, pa.string())), p)


def test_without_inputs_rule_2_decides_from_the_has_url_bytes(tmp_path, monkeypatch):
    """A streamed run has no cleaned parts: the has-url bytes give rule 2 what the url column gave it, so the drop list
    and the copy kept are the same as with inputs."""
    parts = sample()
    write(tmp_path, parts)
    with_urls(tmp_path, parts)
    sign_all(tmp_path, parts)
    a = run_gd(monkeypatch, tmp_path, gd_config(tmp_path, out="out/with_inputs"))
    b = run_gd(monkeypatch, tmp_path, gd_config(tmp_path, inputs="", out="out/no_inputs"))
    for f in ("drop_list.csv", "dedup/remove_list.csv", "dedup/dedup_log.jsonl"):
        assert (tmp_path / "out/no_inputs" / f).read_bytes() == (tmp_path / "out/with_inputs" / f).read_bytes(), f
    assert b["rule2_url_from"].startswith("signature files") and a["rule2_url_from"].startswith("cleaned parts")
    rule2 = [r for r in read_csv(tmp_path / "out/no_inputs/drop_list.csv") if r["priority_rule"] == "2"]
    assert rule2, "the sample must have a cluster that rule 2 decides"
    d = json.loads((tmp_path / "out/no_inputs/dedup/dedup_summary.json").read_text())
    assert d["rule2_url"]["status"] == "present" and d["rule2_url"]["parts_without_url"] == 0


def test_a_part_without_a_url_column_is_counted_as_dedup_counts_it(tmp_path, monkeypatch):
    parts = sample()
    write(tmp_path, parts)                                                  # no url column at all
    sign_all(tmp_path, parts)
    a = run_gd(monkeypatch, tmp_path, gd_config(tmp_path, out="out/with_inputs"))
    b = run_gd(monkeypatch, tmp_path, gd_config(tmp_path, inputs="", out="out/no_inputs"))
    da, db = (json.loads((tmp_path / o / "dedup/dedup_summary.json").read_text()) for o in ("out/with_inputs", "out/no_inputs"))
    assert da["rule2_url"] == db["rule2_url"] and db["rule2_url"]["status"] == "absent"
    assert (tmp_path / "out/no_inputs/drop_list.csv").read_bytes() == (tmp_path / "out/with_inputs/drop_list.csv").read_bytes()


def test_a_leftover_json_that_is_not_a_parts_record_is_refused(tmp_path, monkeypatch):
    parts = sample()
    write(tmp_path, parts)
    sign_all(tmp_path, parts)
    stem = ps.stem_of(tmp_path / "out/sig", "train/en-a/part-00000.parquet")
    stem.with_name(stem.name + ".nums.json").write_text("{}")         # what a format-1 signing left next to the part
    with pytest.raises(gd.Fatal, match="not a part's record"):
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path, inputs=""))


def test_parts_signed_with_other_library_versions_are_refused(tmp_path, monkeypatch):
    parts = sample()
    write(tmp_path, parts)
    sign_all(tmp_path, parts)
    p = ps.stem_of(tmp_path / "out/sig", "train/en-b/part-00000.parquet").with_suffix(".json")
    rec = json.loads(p.read_text())
    rec["versions"]["pygments"] = "0.0"
    p.write_text(json.dumps(rec))
    with pytest.raises(gd.Fatal, match="library versions"):
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path))


def test_a_manifest_needs_its_parts_list_and_a_complete_run(tmp_path, monkeypatch):
    parts = sample()
    write(tmp_path, parts)
    sign_all(tmp_path, parts)
    (tmp_path / "v.json").write_text(json.dumps({"version": 1, "files": []}))
    with pytest.raises(gd.Fatal, match="no \"parts\" list"):
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path, manifest="v.json"))
    m = json.loads((tmp_path / manifest(tmp_path, parts)).read_text())
    del m["complete_sample"]
    (tmp_path / "cm.json").write_text(json.dumps(m))
    with pytest.raises(gd.Fatal, match="complete_sample is not true"):
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path, manifest="cm.json"))


def test_a_back_fill_removes_spool_files_of_a_killed_worker(tmp_path):
    parts = sample()
    write(tmp_path, parts)
    spool = tmp_path / "sig" / ".spool"
    spool.mkdir(parents=True)
    (spool / "sig-wsh-dead.u64").write_bytes(b"\0" * 8)
    _backfill(tmp_path / "inputs/cleaned", tmp_path / "sig")
    assert list(spool.iterdir()) == []


def test_a_math_by_code_pair_is_decided_as_today_with_inputs(tmp_path, monkeypatch):
    """A text/code pair needs the math document's text under the code pack's lexer: with inputs it is read again and the
    result is today's; without inputs it is counted as unresolved, never decided another way."""
    parts = mixed_sample(code=True)
    write(tmp_path, parts)
    v1, _ = run_mh(monkeypatch, tmp_path, config(tmp_path, "mh", "out/mh", workers=1))
    monkeypatch.setattr(dedup, "REPO", tmp_path)
    dedup.run({**dedup.DEFAULTS, "results": "out/mh", "inputs": "inputs/cleaned", "out": "out/v1dedup", "pack_order": PACKS,
               "default_licence_usable": True})
    sign_all(tmp_path, parts)
    s = run_gd(monkeypatch, tmp_path, gd_config(tmp_path))
    assert s["text_reread"]["documents"] >= 1 and s["mixed_code_text_pairs_unresolved"] == 0
    assert (tmp_path / "out/gd/overlap/overlap_matches.csv").read_bytes() == (v1 / "overlap_matches.csv").read_bytes()
    assert (tmp_path / "out/gd/dedup/remove_list.csv").read_bytes() == (tmp_path / "out/v1dedup/remove_list.csv").read_bytes()
    pairs = read_csv(tmp_path / "out/gd/overlap/overlap_matches.csv")
    assert any({p["pack_a"], p["pack_b"]} == {"code-go", "math-x"} for p in pairs)
    again = run_gd(monkeypatch, tmp_path, gd_config(tmp_path, inputs="", out="out/gd_noinputs"))
    assert again["mixed_code_text_pairs_unresolved"] >= 1


def stream_store(root, parts, sig="out/sig", store="store"):
    """A streamed run's store as stream_v1.py leaves it (R7): out/<part id>/ holds the part's part manifest and its
    signature files, done/<part id>.json marks it finished, and queue.jsonl lists the parts. Built from signed parts."""
    import shutil
    s = root / store
    queue = []
    for name in parts:
        split, pack, file = name.split("/")
        pid = f"{pack}--{split}__{file}"
        rel = name[: -len(".parquet")]
        rec = json.loads((root / sig / f"{rel}.json").read_text())
        up = s / "out" / pid
        (up / "minhash" / rel).parent.mkdir(parents=True, exist_ok=True)
        files = {}
        for f in (root / sig / rel).parent.glob(Path(rel).name + ".*"):
            shutil.copyfile(f, up / "minhash" / rel.rsplit("/", 1)[0] / f.name)
            files[f.name[len(Path(rel).name):]] = mh.sha256_file(f)
        pm = up / "parts" / split / f"{pack}/{file}.json"
        pm.parent.mkdir(parents=True, exist_ok=True)
        pm.write_text(json.dumps({"schema": "part-provenance-v1", "mode": "streaming",
                                  "part": {"split": split, "part": f"{pack}/{file}", "pack_id": pack},
                                  "clean": {"cleaned_part_sha256": rec["cleaned_part_sha256"],
                                            "summary": {"output_rows": rec["documents"]}},
                                  "minhash": {"files": files, "path": f"minhash/{rel}"}}))
        (s / "done").mkdir(parents=True, exist_ok=True)
        (s / "done" / f"{pid}.json").write_text(json.dumps({"part": pid}))
        queue.append(json.dumps({"part": pid, "files": []}))
    (s / "queue.jsonl").write_text("\n".join(queue) + "\n")
    return s


def stream_config(root, **over):
    return gd_config(root, signatures=None, allow_no_manifest=False, store="store", queue="store/queue.jsonl", inputs="",
                     out="out/gd_stream", **over)


def test_a_streamed_run_gives_the_same_drop_list_as_the_signature_folder(tmp_path, monkeypatch):
    parts = sample()
    write(tmp_path, parts)
    sign_all(tmp_path, parts)
    stream_store(tmp_path, parts)
    a = run_gd(monkeypatch, tmp_path, gd_config(tmp_path, inputs=""))
    b = run_gd(monkeypatch, tmp_path, stream_config(tmp_path))
    for f in ("drop_list.csv", "dedup/remove_list.csv", "overlap/overlap_matches.csv"):
        assert (tmp_path / "out/gd_stream" / f).read_bytes() == (tmp_path / "out/gd" / f).read_bytes(), f
    assert b["manifest_checked"]["part_manifests"] == len(parts) == b["manifest_checked"]["queue_parts"]
    assert b["documents_in"] == a["documents_in"] and all(b["invariants"].values())


def test_a_queued_part_that_never_streamed_stops_the_job(tmp_path, monkeypatch):
    parts = sample()
    write(tmp_path, parts)
    sign_all(tmp_path, parts)
    s = stream_store(tmp_path, parts)
    lines = (s / "queue.jsonl").read_text().splitlines()
    (s / "queue.jsonl").write_text("\n".join(lines + [json.dumps({"part": "en-a--never", "files": []})]) + "\n")
    with pytest.raises(gd.Fatal, match="queued but not done=.*en-a--never"):
        run_gd(monkeypatch, tmp_path, stream_config(tmp_path))
    (s / "queue.jsonl").write_text("\n".join(lines[1:]) + "\n")           # an upload the queue does not list
    with pytest.raises(gd.Fatal, match="uploaded but not queued"):
        run_gd(monkeypatch, tmp_path, stream_config(tmp_path))


def test_a_part_manifest_must_match_its_signature_files(tmp_path, monkeypatch):
    parts = sample()
    write(tmp_path, parts)
    sign_all(tmp_path, parts)
    s = stream_store(tmp_path, parts)
    pm = next((s / "out").rglob("parts/**/*.parquet.json"))
    m = json.loads(pm.read_text())
    m["clean"]["cleaned_part_sha256"] = "0" * 64
    pm.write_text(json.dumps(m))
    with pytest.raises(gd.Fatal, match="do not match their part manifests"):
        run_gd(monkeypatch, tmp_path, stream_config(tmp_path))
    m["minhash"] = {"files": {}}
    pm.write_text(json.dumps(m))
    with pytest.raises(gd.Fatal, match="names no signature files"):
        run_gd(monkeypatch, tmp_path, stream_config(tmp_path))


def test_one_part_name_in_two_uploads_is_refused(tmp_path, monkeypatch):
    import shutil
    parts = sample()
    write(tmp_path, parts)
    sign_all(tmp_path, parts)
    s = stream_store(tmp_path, parts)
    first = sorted((s / "out").iterdir())[0]
    shutil.copytree(first, s / "out" / "copy--of-first")
    (s / "done" / "copy--of-first.json").write_text("{}")
    with open(s / "queue.jsonl", "a") as f:
        f.write(json.dumps({"part": "copy--of-first", "files": []}) + "\n")
    with pytest.raises(gd.Fatal, match="in two uploads"):
        run_gd(monkeypatch, tmp_path, stream_config(tmp_path))


def test_a_streamed_run_takes_store_and_queue_only(tmp_path):
    with pytest.raises(gd.Fatal, match="do not set signatures, manifest or allow_no_manifest"):
        gd.load_config(gd_config(tmp_path, store="store", queue="q.jsonl"))
    with pytest.raises(gd.Fatal, match="store needs queue"):
        gd.load_config(gd_config(tmp_path, signatures=None, allow_no_manifest=False, store="store"))
    with pytest.raises(gd.Fatal, match="queue is for a streamed run"):
        gd.load_config(gd_config(tmp_path, queue="q.jsonl"))


def test_write_atomic_leaves_the_old_file_or_the_whole_new_one(tmp_path):
    p = tmp_path / "drop_list.csv"
    gd.write_atomic(p, lambda f: f.write("old\n"))

    def breaks(f):
        f.write("half of the new")
        raise OSError("disk full")

    with pytest.raises(OSError):
        gd.write_atomic(p, breaks)
    assert p.read_text() == "old\n" and [x.name for x in tmp_path.iterdir()] == ["drop_list.csv"]
    gd.write_atomic(p, lambda f: f.write("new\n"))
    assert p.read_bytes() == b"new\n" and [x.name for x in tmp_path.iterdir()] == ["drop_list.csv"]


def test_a_rerun_that_stops_midway_leaves_no_complete_summary(tmp_path, monkeypatch):
    parts = sample()
    write(tmp_path, parts)
    sign_all(tmp_path, parts)
    first = run_gd(monkeypatch, tmp_path, gd_config(tmp_path))
    out = tmp_path / "out/gd"
    assert first["status"] == "complete" and (out / "global_dedup_summary.json").is_file()

    def stops(cfg, **kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(dedup, "run", stops)
    with pytest.raises(KeyboardInterrupt):
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path))
    assert not (out / "global_dedup_summary.json").exists()                  # no old "complete" next to new files
    assert not list(out.glob(".*.tmp"))


def test_a_part_signed_in_an_older_format_is_named_and_must_be_signed_again(tmp_path, monkeypatch):
    parts = sample()
    write(tmp_path, parts)
    sign_all(tmp_path, parts)
    p = ps.stem_of(tmp_path / "out/sig", "train/en-a/part-00000.parquet").with_suffix(".json")
    p.write_text(json.dumps(dict(json.loads(p.read_text()), format="part_signature/2")))
    with pytest.raises(gd.Fatal, match="train/en-a/part-00000: format part_signature/2, sign again with /3"):
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path))
    sign_all(tmp_path, {"train/en-a/part-00000.parquet": parts["train/en-a/part-00000.parquet"]}, out="out/sig")  # signing again
    assert run_gd(monkeypatch, tmp_path, gd_config(tmp_path))["status"] == "complete"


def rg_sample():
    """sample() with en-a's part cut into sub-parts by ranges of row groups, named <part>__rg<first>-<last>.parquet
    (__rg0000-0004: row groups 0 to 4), the last one holding a copy of a document of the first, so a duplicate pair
    spans two sub-parts of one source file."""
    parts = sample()
    docs = parts.pop("train/en-a/part-00000.parquet")
    parts["train/en-a/part-00000__rg0000-0004.parquet"] = docs[:3]
    parts["train/en-a/part-00000__rg0005-0009.parquet"] = docs[3:]
    parts["train/en-a/part-00000__rg0010-0010.parquet"] = [("a-copy", docs[0][1])]
    return parts


def test_sub_parts_named_with_an_rg_suffix_are_parts_like_any_other(tmp_path, monkeypatch):
    parts = rg_sample()
    write(tmp_path, parts)
    v1, _ = run_mh(monkeypatch, tmp_path, config(tmp_path, "mh", "out/mh", workers=1))
    monkeypatch.setattr(dedup, "REPO", tmp_path)
    dedup.run({**dedup.DEFAULTS, "results": "out/mh", "inputs": "inputs/cleaned", "out": "out/v1dedup", "pack_order": PACKS,
               "default_licence_usable": True})
    sign_all(tmp_path, parts)
    s = run_gd(monkeypatch, tmp_path, gd_config(tmp_path))
    assert (tmp_path / "out/gd/overlap/overlap_matches.csv").read_bytes() == (v1 / "overlap_matches.csv").read_bytes()
    assert (tmp_path / "out/gd/dedup/remove_list.csv").read_bytes() == (tmp_path / "out/v1dedup/remove_list.csv").read_bytes()
    drops = read_csv(tmp_path / "out/gd/drop_list.csv")
    named = {r["part"] for r in drops} | {r["kept_part"] for r in drops if r["kept_part"]}
    assert any("__rg0010-0010" in n for n in named) and all(n.endswith(".parquet") for n in named)
    assert {p["part"] for p in s["signature_parts"]} >= {f"train/en-a/part-00000__rg{r}.parquet"
                                                         for r in ("0000-0004", "0005-0009", "0010-0010")}
    stream_store(tmp_path, parts)                                         # the same parts streamed: the same drop list
    run_gd(monkeypatch, tmp_path, stream_config(tmp_path))
    assert (tmp_path / "out/gd_stream/drop_list.csv").read_bytes() == (tmp_path / "out/gd/drop_list.csv").read_bytes()


def test_the_summary_says_h3_is_not_applied_and_an_h3_setting_is_refused(tmp_path, monkeypatch):
    """TSAI, 4 Dec: the per-document drop list covers H1 and H2 only. Every summary says what is not applied, and why."""
    parts = sample()
    write(tmp_path, parts)
    sign_all(tmp_path, parts)
    s = run_gd(monkeypatch, tmp_path, gd_config(tmp_path))
    h3 = s["not_applied"]["H3"]
    assert h3.startswith("not applied") and "hi-en" in h3 and "H1" in h3 and "H2" in h3
    with pytest.raises(gd.Fatal, match="unknown keys.*h3"):
        gd.load_config(gd_config(tmp_path, h3={"matches": "h3_matches.csv", "remove": {"hi-en": True}}))


def test_signature_size_counts_each_file_and_the_has_url_file_is_one_byte_per_document(tmp_path, capsys):
    import signature_size
    parts = sample()
    write(tmp_path, parts)
    sign_all(tmp_path, parts)
    root = tmp_path / "out/sig"
    s = signature_size.sizes(root)
    assert s["parts"] == len(parts) and s["formats"] == {ps.FORMAT: len(parts)}
    on_disk = sum(f.stat().st_size for f in root.rglob("*") if f.is_file() and ".spool" not in f.parts)
    assert s["total"] == on_disk == sum(s["bytes"].values())
    # a .npy file is a 128-byte header and the array: one uint8 per document
    assert s["bytes"][".url.npy"] == s["documents"] + 128 * s["parts"]
    assert signature_size.main([str(root)]) == 0
    assert f"measured {s['bytes']['.url.npy']}" in capsys.readouterr().out
