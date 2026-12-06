"""Sampling must broaden coverage and keep original source identities."""
import io
import json
from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import stratified_sampling as sampling
from evidence_files import asset_report
from adapters import AdapterError


def parquet_bytes():
    buf = io.BytesIO()
    pq.write_table(pa.table({'text': [f'row {i}' for i in range(120)],
                            'url': [f'https://example.net/{i}' for i in range(120)],
                            'username': [f'attribution-author-{i}' for i in range(120)],
                            'user_url': [f'https://example.net/users/{i}' for i in range(120)]}),
                   buf, row_group_size=20)
    return buf.getvalue()


def test_seeded_groups_and_original_ordinals():
    raw = parquet_bytes()
    def read(seed):
        with pq.ParquetFile(io.BytesIO(raw)) as reader:
            return sampling.sample_reader(reader, fields=['text'], rows_per_group=3,
                groups_per_asset=3, seed=seed, identity='pinned/asset')
    rows, ordinals, groups = read(974)
    assert read(974) == (rows, ordinals, groups)
    assert read(975)[1] != ordinals
    assert len(groups) == 3 and len(rows) == 9
    assert ordinals == sorted(set(ordinals))
    assert [int(r['text'].split()[1]) for r in rows] == ordinals
    assert all(r['url'].endswith('/' + str(i)) for r, i in zip(rows, ordinals))
    assert all(r['username'] == f'attribution-author-{i}'
               and r['user_url'] == f'https://example.net/users/{i}' for r, i in zip(rows, ordinals))
    assert {g['row_group'] // 2 for g in groups} == {0, 1, 2}
    assert ordinals != list(range(9))


def test_single_file_source_samples_multiple_groups_and_replays(tmp_path, monkeypatch):
    from test_batch_onboarding import unit_catalog
    raw = parquet_bytes()
    class LocalRanges(io.BytesIO):
        def __init__(self, *args, **kwargs):
            super().__init__(raw)
            self.transferred, self.size = 0, len(raw)
        def read(self, n=-1):
            value = super().read(n)
            self.transferred += len(value)
            return value
    monkeypatch.setattr(sampling, 'RangeFile', LocalRanges)
    catalog = unit_catalog()
    pack = catalog['sources'][0]['packs'][0]
    pack['asset_paths'] = ['data/train-000.parquet']
    path = tmp_path / 'catalog.json'
    path.write_text(json.dumps(catalog))
    result = sampling.run(path, 'b2-unit', tmp_path / 'one', tmp_path / 'evidence',
        seed=974, assets=1, groups=2, rows=2)
    assert result['single_file_source'] and result['input_rows'] == 4
    report = asset_report(tmp_path / 'evidence', 0)
    assert len(report['acquisition']['row_group_selections']) == 2
    def forbid(*args, **kwargs):
        raise AssertionError('cache replay or invalid plan attempted remote reads')
    monkeypatch.setattr(sampling, 'RangeFile', forbid)
    replay = sampling.run(path, 'b2-unit', tmp_path / 'replay', tmp_path / 'replay-evidence',
        seed=974, assets=1, groups=2, rows=2, reuse_data=tmp_path / 'one')
    assert replay['remote_bytes_read'] == 0
    pack['asset_paths'].append('data/train-001.parquet')
    path.write_text(json.dumps(catalog))
    with pytest.raises(AdapterError, match='reviewed train assets'):
        sampling.run(path, 'b2-unit', tmp_path / 'bad', tmp_path / 'bad-evidence',
                     seed=974, assets=1, groups=2, rows=2)


def test_single_file_single_group_is_not_replaced_with_a_prefix(tmp_path, monkeypatch):
    from test_batch_onboarding import unit_catalog
    buf = io.BytesIO()
    pq.write_table(pa.table({'text': ['one', 'two', 'three']}), buf)
    raw = buf.getvalue()
    class LocalRanges(io.BytesIO):
        def __init__(self, *args, **kwargs):
            super().__init__(raw)
            self.transferred, self.size = 0, len(raw)
    monkeypatch.setattr(sampling, 'RangeFile', LocalRanges)
    catalog = unit_catalog()
    catalog['sources'][0]['packs'][0]['asset_paths'] = ['data/train.parquet']
    path = tmp_path / 'catalog.json'
    path.write_text(json.dumps(catalog))
    def forbid(*args, **kwargs):
        raise AssertionError('single-group plan attempted sample conversion')
    monkeypatch.setattr(sampling, 'sample_reader', forbid)
    with pytest.raises(AdapterError, match='multiple nonempty row groups'):
        sampling.run(path, 'b2-unit', tmp_path / 'raw', tmp_path / 'evidence',
                     seed=974, assets=1, groups=2, rows=2)
    assert not (tmp_path / 'evidence/summary.json').exists()


def test_multi_asset_pilot_identity_and_transfer_bounds(tmp_path, monkeypatch):
    from test_batch_onboarding import unit_catalog
    raw = parquet_bytes()
    reads = []
    class LocalRanges(io.BytesIO):
        def __init__(self, url, budget, shared, *, token):
            super().__init__(raw)
            self.budget, self.shared = budget, shared
            self.transferred, self.size = 0, len(raw)
            reads.append(url)
        def read(self, n=-1):
            count = min(n if n >= 0 else len(raw), len(raw) - self.tell())
            if count > self.budget - self.transferred:
                raise AdapterError('remote byte budget exceeded')
            self.shared.reserve(count)
            result = super().read(n)
            self.transferred += len(result)
            return result
    monkeypatch.setattr(sampling, 'RangeFile', LocalRanges)
    catalog = unit_catalog()
    pack = catalog['sources'][0]['packs'][0]
    pack['asset_paths'] = [f'data/train-{i}.parquet' for i in range(9)]
    path = tmp_path / 'catalog.json'
    path.write_text(json.dumps(catalog))
    summary = sampling.run(path, 'b2-unit', tmp_path / 'one', tmp_path / 'evidence',
        seed=974, assets=3, groups=3, rows=2, asset_mib=1, total_mib=1)
    assert len(reads) == 3 and len(set(reads)) == 3
    assert summary['input_rows'] == 18 and summary['remote_byte_reservations'] <= 1024 * 1024
    for index in range(3):
        report = asset_report(tmp_path / 'evidence', index)
        assert report['acquisition']['seed'] == 974
        assert report['acquisition']['upstream_row_ordinals'] != list(range(6))
        assert report['part_hash_schema_id_validation'] == 'PASS'
    sampling.run(path, 'b2-unit', tmp_path / 'two', tmp_path / 'evidence-two',
        seed=974, assets=3, groups=3, rows=2, asset_mib=1, total_mib=1)
    for index in range(3):
        assert (tmp_path / f'one/asset-{index:02d}/converted/manifest.json').read_bytes() == (
            tmp_path / f'two/asset-{index:02d}/converted/manifest.json').read_bytes()
    def no_remote(*args, **kwargs):
        raise AssertionError('cached replay must not read the network')
    monkeypatch.setattr(sampling, 'RangeFile', no_remote)
    replay = sampling.run(path, 'b2-unit', tmp_path / 'replay', tmp_path / 'replay-evidence',
        seed=974, assets=3, groups=3, rows=2, asset_mib=1, total_mib=1,
        reuse_data=tmp_path / 'one')
    assert replay['remote_bytes_read'] == 0 and replay['remote_byte_reservations'] == 0
    for index in range(3):
        assert (tmp_path / f'one/asset-{index:02d}/converted/manifest.json').read_bytes() == (
            tmp_path / f'replay/asset-{index:02d}/converted/manifest.json').read_bytes()
    with pytest.raises(AdapterError, match='identity/design mismatch'):
        sampling.run(path, 'b2-unit', tmp_path / 'wrong-seed', tmp_path / 'wrong-seed-evidence',
            seed=975, assets=3, groups=3, rows=2, reuse_data=tmp_path / 'one')
    with (tmp_path / 'one/asset-00/upstream_rows.jsonl').open('a') as stream:
        stream.write('\n')
    with pytest.raises(AdapterError, match='sample hash mismatch'):
        sampling.run(path, 'b2-unit', tmp_path / 'tampered', tmp_path / 'tampered-evidence',
            seed=974, assets=3, groups=3, rows=2, reuse_data=tmp_path / 'one')
    pack['asset_paths'].append('data/test-000.parquet')
    path.write_text(json.dumps(catalog))
    before = len(reads)
    with pytest.raises(AdapterError, match='reviewed train assets'):
        sampling.run(path, 'b2-unit', tmp_path / 'heldout', tmp_path / 'heldout-evidence', seed=974)
    assert len(reads) == before


def test_budget_is_not_replaced_with_prefix(tmp_path, monkeypatch):
    from test_batch_onboarding import unit_catalog
    catalog = unit_catalog()
    catalog['sources'][0]['packs'][0]['asset_paths'] = ['train/a.parquet', 'train/b.parquet']
    path = tmp_path / 'catalog.json'
    path.write_text(json.dumps(catalog))
    def refuse(*args, **kwargs):
        raise AdapterError('remote byte budget exceeded')
    monkeypatch.setattr(sampling, 'RangeFile', refuse)
    with pytest.raises(AdapterError, match='byte budget exceeded'):
        sampling.run(path, 'b2-unit', tmp_path / 'out', tmp_path / 'evidence', seed=974)
    assert not (tmp_path / 'evidence/summary.json').exists()


def test_explicit_sole_group_mode_and_replay(tmp_path, monkeypatch):
    from test_batch_onboarding import unit_catalog
    buf = io.BytesIO()
    pq.write_table(pa.table({'text': [f'row {i}' for i in range(100)]}), buf)
    raw = buf.getvalue()
    class LocalRanges(io.BytesIO):
        def __init__(self, *args, **kwargs):
            super().__init__(raw)
            self.transferred, self.size = 0, len(raw)
    monkeypatch.setattr(sampling, 'RangeFile', LocalRanges)
    catalog = unit_catalog()
    catalog['sources'][0]['packs'][0]['asset_paths'] = ['data/train.parquet']
    path = tmp_path / 'catalog.json'
    path.write_text(json.dumps(catalog))
    result = sampling.run(path, 'b2-unit', tmp_path / 'raw', tmp_path / 'evidence',
        seed=974, assets=1, groups=1, rows=4, single_group_source=True)
    assert result['input_rows'] == 4 and result['single_group_source']
    report = asset_report(tmp_path / 'evidence', 0)
    assert report['acquisition']['upstream_row_ordinals'] != list(range(4))
    replay = sampling.run(path, 'b2-unit', tmp_path / 'replay', tmp_path / 'replay-evidence',
        seed=974, assets=1, groups=1, rows=4, single_group_source=True, reuse_data=tmp_path / 'raw')
    assert replay['remote_bytes_read'] == 0
