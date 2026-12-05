"""R2: the clean job's "minhash" setting writes each cleaned part's MinHash signature files in the cleaning pass.

Made-up rows only; the real job and the real spec v1.1 clean.py, as in test_clean_job.py.

  python -m pytest teams/01-data-a/pipeline/tests/test_clean_job_minhash.py -q      (from the repository root)
"""
import json

import numpy as np
import pyarrow.parquet as pq
import pytest

import clean_job as job
from test_clean_job import interrupted, part, sample, same_output  # noqa: F401  (sample is a fixture)

ps = job.minhash_tools()


def same_signatures(root_a, root_b, relative):
    """Every file of the two signature sets holds the same values. docs.npz is compared by content: its zip entries carry
    a fixed time, but the clean pass and the back-fill can store its strings at different widths."""
    a, b = ps.stem_of(root_a, relative), ps.stem_of(root_b, relative)
    for sfx in (".sig.npy", ".csig.npy", ".code.npy", ".wsh.npy", ".numd.npy", ".url.npy"):
        assert a.with_suffix(sfx).read_bytes() == b.with_suffix(sfx).read_bytes(), (relative, sfx)
    x, y = np.load(a.with_suffix(".docs.npz"), allow_pickle=True), np.load(b.with_suffix(".docs.npz"), allow_pickle=True)
    assert x.files == y.files and all(np.array_equal(x[k], y[k]) for k in x.files), relative


def test_a_part_gets_signature_files_of_its_kept_documents_in_row_order(tmp_path):
    path, shard, rows = part(tmp_path)
    report = job.process_part(path, shard, tmp_path / "out", 2, minhash=True)
    cleaned = pq.read_table(tmp_path / "out" / shard["path"]).to_pylist()
    record = ps.verify(tmp_path / "out" / "minhash", shard["path"], True)
    assert record is not None and record["documents"] == len(cleaned) == report["output_rows"]
    assert record["cleaned_part_sha256"] == report["output_sha256"]
    assert report["minhash"]["files"] == record["files"]
    stem = ps.stem_of(tmp_path / "out" / "minhash", shard["path"])
    docs = np.load(stem.with_suffix(".docs.npz"), allow_pickle=True)
    assert docs["doc_id"].tolist() == [r["doc_id"] for r in cleaned]
    assert docs["row"].tolist() == list(range(len(cleaned)))
    # the same files as signing the cleaned part afterwards: the pass reads the text once, the result is the same
    ps.sign_cleaned_part((str(tmp_path / "out" / shard["path"]), shard["path"], "train", str(tmp_path / "after"), {}))
    assert ps.verify(tmp_path / "after", shard["path"]) is not None
    same_signatures(tmp_path / "out" / "minhash", tmp_path / "after", shard["path"])


def test_the_clean_pass_records_which_kept_documents_have_a_url(tmp_path):
    """Rule 2's has-url byte per kept document, from the part's url column: the same in the clean pass and the back-fill."""
    import pyarrow as pa
    path, shard, rows = part(tmp_path)
    t = pq.read_table(path)
    urls = [f"https://example.org/{i}" if i % 2 else "" for i in range(t.num_rows)]
    pq.write_table(t.set_column(t.schema.get_field_index("url"), "url", pa.array(urls, pa.string())), path)
    shard = dict(shard, bytes=path.stat().st_size, sha256=job.digest(path))
    job.process_part(path, shard, tmp_path / "out", 2, minhash=True)
    cleaned = pq.read_table(tmp_path / "out" / shard["path"]).to_pylist()
    record = ps.verify(tmp_path / "out" / "minhash", shard["path"], True)
    assert record["url_column"] is True and ".url.npy" in record["files"]
    stem = ps.stem_of(tmp_path / "out" / "minhash", shard["path"])
    assert np.load(stem.with_suffix(".url.npy")).tolist() == [1 if r["url"] else 0 for r in cleaned]
    assert 0 < sum(1 for r in cleaned if r["url"]) < len(cleaned)
    ps.sign_cleaned_part((str(tmp_path / "out" / shard["path"]), shard["path"], "train", str(tmp_path / "after"), {}))
    same_signatures(tmp_path / "out" / "minhash", tmp_path / "after", shard["path"])


def test_without_the_setting_no_signature_files_are_written(tmp_path):
    path, shard, rows = part(tmp_path)
    report = job.process_part(path, shard, tmp_path / "out", 2)
    assert "minhash" not in report and not (tmp_path / "out" / "minhash").exists()


def test_the_job_records_the_setting_and_a_resume_rechecks_the_files(sample, monkeypatch):
    tmp, shards, run = sample
    assert run(out="out/fresh", minhash=True) == 0
    summary = json.loads((tmp / "out/fresh/job_summary.json").read_text())
    assert summary["minhash"]["format"] == ps.FORMAT and summary["minhash"]["hashes"] == 128
    for s in shards:
        assert ps.verify(tmp / "out/fresh/minhash", s["path"], True) is not None
    interrupted(monkeypatch, lambda: run(minhash=True))
    with pytest.raises(job.JobError, match="another minhash"):
        run(resume=True)  # setting off now
    assert run(resume=True, minhash=True) == 0
    same_output(tmp / "out/job", tmp / "out/fresh")
    for s in shards:
        assert ps.verify(tmp / "out/job/minhash", s["path"], True) is not None
        same_signatures(tmp / "out/job/minhash", tmp / "out/fresh/minhash", s["path"])


def test_a_resume_refuses_a_finished_part_whose_signature_files_changed(sample, monkeypatch):
    tmp, shards, run = sample
    interrupted(monkeypatch, lambda: run(minhash=True))
    done = shards[0]["path"]
    stem = ps.stem_of(tmp / "out/job/minhash", done)
    np.save(stem.with_suffix(".numd.npy"), np.zeros(1, "S16"))
    with pytest.raises(job.JobError, match="MinHash signature files"):
        run(resume=True, minhash=True)


def test_several_workers_write_the_same_signature_files_as_one(sample):
    tmp, shards, run = sample
    assert run(out="out/one", minhash=True) == 0
    assert run(out="out/three", workers=3, minhash=True) == 0
    for s in shards:
        same_signatures(tmp / "out/one/minhash", tmp / "out/three/minhash", s["path"])


@pytest.mark.parametrize("bad", ["yes", 1, {"k": 4}, {"bands": 32}])
def test_bad_minhash_settings_are_refused_before_anything_is_written(sample, bad):
    tmp, shards, run = sample
    with pytest.raises(job.JobError):
        run(minhash=bad)
    assert not (tmp / "out").exists()


@pytest.mark.parametrize('failing', ['digest', 'row_count'])
def test_a_part_that_fails_after_it_is_published_leaves_no_spool_files(tmp_path, monkeypatch, failing):
    path, shard, _ = part(tmp_path)
    destination = tmp_path / 'out' / shard['path']
    real_digest, real_file = job.digest, job.pq.ParquetFile

    def digest(p):
        if failing == 'digest' and str(p) == str(destination):
            raise OSError('disk')
        return real_digest(p)

    def parquet_file(p, *args, **kwargs):
        if failing == 'row_count' and str(p) == str(destination):
            raise KeyboardInterrupt
        return real_file(p, *args, **kwargs)

    monkeypatch.setattr(job, 'digest', digest)
    monkeypatch.setattr(job.pq, 'ParquetFile', parquet_file)
    with pytest.raises((OSError, KeyboardInterrupt)):
        job.process_part(path, shard, tmp_path / 'out', 2, minhash=True)
    assert list((tmp_path / 'out' / 'minhash' / '.spool').iterdir()) == []


def test_a_resume_removes_spool_files_left_by_a_killed_worker(tmp_path):
    spool = tmp_path / 'minhash' / '.spool'
    spool.mkdir(parents=True)
    (spool / 'sig-wsh-abc.u64').write_bytes(b'\0' * 8)
    _, cleanup = job.plan_resume(tmp_path, [], 0, minhash={'hashes': 128})
    assert spool / 'sig-wsh-abc.u64' in cleanup
