"""Seeded Parquet sampling across reviewed training assets and row groups.

The design is stratified, not a uniform source sample. Compressed column chunks
may be much larger than the chosen rows; RangeFile enforces actual transfer caps.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random

from adapters import AdapterError, RangeFile, TransferBudget, hub_token, hub_url
import batch_onboarding as batch
import onboarding as b2
from cleaning_trial import load_cleaner
from source_profiles import PROFILE_NOTES
from inventory_intake import pretraining_blocker
from source_catalog import heldout_asset
from output_safety import protect_raw_directory


def rng_for(seed, identity):
    if type(seed) is not int or seed < 0:
        raise AdapterError('sampling seed must be a nonnegative integer')
    return random.Random(int.from_bytes(hashlib.sha256(f'{seed}:{identity}'.encode()).digest(), 'big'))


def spread(values, count, rng):
    """Choose one random member of each contiguous stratum, in sorted order."""
    if type(count) is not int or count < 1 or not values:
        raise AdapterError('nonempty strata and positive selection count required')
    count = min(count, len(values))
    return [rng.choice(values[i * len(values) // count:(i + 1) * len(values) // count])
            for i in range(count)]


def sample_reader(reader, *, fields, rows_per_group, groups_per_asset, seed, identity):
    """Sample original ordinals; decode batches without materializing entire groups."""
    import pyarrow as pa
    if not 1 <= rows_per_group <= 1000 or not 1 <= groups_per_asset <= 16:
        raise AdapterError('sampling limits outside supported bounds')
    names = set(reader.schema_arrow.names)
    if not set(fields) <= names:
        raise AdapterError('mapped fields absent from Parquet schema')
    provenance = {'metadata', 'url', 'username', 'user_url', 'source', 'license', 'licenses', 'repo_name', 'path',
                  'language', 'lang', 'ext', 'id', 'blob_id', 'hexsha', 'repo', 'issue_id',
                  'issue_number', 'max_stars_repo_path', 'max_stars_repo_name', 'max_stars_repo_licenses'}
    columns = sorted(set(fields) | (provenance & names))
    rng = rng_for(seed, identity)
    sizes = [reader.metadata.row_group(i).num_rows for i in range(reader.num_row_groups)]
    groups = spread([i for i, n in enumerate(sizes) if n], groups_per_asset, rng)
    rows, ordinals, selections = [], [], []
    for group in groups:
        chosen = sorted(rng.sample(range(sizes[group]), min(rows_per_group, sizes[group])))
        offset, cursor, found = sum(sizes[:group]), 0, 0
        for block in reader.iter_batches(batch_size=64, columns=columns, row_groups=[group]):
            local = [i - cursor for i in chosen if cursor <= i < cursor + block.num_rows]
            if local:
                rows.extend(block.take(pa.array(local, type=pa.int64())).to_pylist())
                found += len(local)
            cursor += block.num_rows
            if cursor > chosen[-1]:
                break
        if found != len(chosen):
            raise AdapterError('Parquet sampling row count differs from footer')
        original = [offset + i for i in chosen]
        ordinals.extend(original)
        selections.append({'row_group': group, 'group_rows': sizes[group],
                           'upstream_row_ordinals': original,
                           'compressed_group_bytes': sum(reader.metadata.row_group(group).column(i).total_compressed_size
                                                         for i in range(reader.metadata.row_group(group).num_columns))})
    return rows, ordinals, selections


def run(catalog, pack_id, output, evidence, *, seed, assets=3, groups=3, rows=4,
        asset_mib=16, total_mib=64, reuse_data=None, single_group_source=False):
    if output.exists() or evidence.exists():
        raise ValueError('use fresh sampling output/evidence directories')
    if not (1 <= assets <= 8 and 1 <= asset_mib <= 256 and 1 <= total_mib <= 1024
            and 1 <= groups <= 16 and 1 <= rows and groups * rows <= 1000):
        raise AdapterError('asset count/transfer limits outside supported bounds')
    document = b2.read_json(catalog)
    matches = [(s, p) for s in document['sources'] for p in s['packs'] if p['pack_id'] == pack_id]
    if len(matches) != 1:
        raise AdapterError('expected exactly one catalog pack')
    source, pack = matches[0]
    if reason := pretraining_blocker(source, pack):
        raise AdapterError(reason)
    paths = sorted(set(pack.get('asset_paths', [])))
    if single_group_source and not (len(paths) == assets == groups == 1):
        raise AdapterError('single-group mode requires the sole source asset and one requested group')
    single_file = len(paths) == assets == 1 and (groups >= 2 or single_group_source)
    if (pack['blockers'] or pack['upstream_split'] != 'train' or not paths
            or (assets == 1 and not single_file) or (len(paths) == 1 and not single_file)
            or not all(b2.nonblank(pack['metadata'].get(k)) for k in b2.FIELDS)
            or pack.get('routing', {}).get('policy') in batch.RECORD_POLICIES
            or any(not p.endswith('.parquet') or heldout_asset(p) for p in paths)):
        raise AdapterError('requires unblocked Parquet pack with multiple reviewed train assets; record templates require separate routing')
    chosen = spread(paths, assets, rng_for(seed, source['hub_id'] + source['revision'] + pack_id))
    cleaner = load_cleaner(batch.ROOT.parent / 'spec_v1_1/clean.py')
    shared = TransferBudget(total_mib * 1024 * 1024)
    protect_raw_directory(output)
    evidence.mkdir(parents=True)
    reports = []
    import pyarrow.parquet as pq
    for index, path in enumerate(chosen):
        design = {'seed': seed, 'assets': assets, 'groups': groups, 'rows_per_group': rows,
                  'policy': 'single-group-source-seeded-rows-v1' if single_group_source else 'stratified-parquet-v1'}
        if reuse_data is not None:
            cached = Path(reuse_data) / f'asset-{index:02d}'
            acquisition = b2.read_json(cached / 'acquisition.json')
            expected = {'hub_id': source['hub_id'], 'revision': source['revision'],
                        'asset_path': path, 'original_text_mapping': pack['text_mapping'],
                        'sampling_design': design, 'selected_assets': chosen}
            if any(acquisition.get(k) != v for k, v in expected.items()):
                raise AdapterError('cached stratified sampling identity/design mismatch')
            if (b2.sha256(cached / 'sample.parquet') != acquisition['sample_sha256']
                    or b2.sha256(cached / 'upstream_rows.jsonl') != acquisition['upstream_metadata_sha256']):
                raise AdapterError('cached stratified sample hash mismatch')
            with (cached / 'upstream_rows.jsonl').open(encoding='utf-8') as stream:
                records = [json.loads(line) for line in stream]
            sampled = [r['record'] for r in records]
            ordinals = [r['upstream_row_ordinal'] for r in records]
            planned = [i for g in acquisition['row_group_selections'] for i in g['upstream_row_ordinals']]
            if single_group_source and acquisition.get('source_nonempty_row_groups') != 1:
                raise AdapterError('single-group cache does not prove sole source row group')
            if single_file and not single_group_source and len(acquisition['row_group_selections']) < 2:
                raise AdapterError('single-file source requires multiple nonempty row groups')
            if len(sampled) != acquisition['rows'] or ordinals != acquisition['upstream_row_ordinals'] or ordinals != planned:
                raise AdapterError('cached stratified sample ordinals/count mismatch')
            acquisition = dict(acquisition, cache_reused=True,
                original_remote_bytes_read=acquisition.get('original_remote_bytes_read', acquisition['remote_bytes_read']),
                remote_bytes_read=0)
        else:
            token = hub_token() if source.get('authenticated_read') else None
            with RangeFile(hub_url(source['hub_id'], source['revision'], path),
                           asset_mib * 1024 * 1024, shared, token=token) as raw:
                with pq.ParquetFile(raw) as reader:
                    nonempty_groups = sum(reader.metadata.row_group(i).num_rows > 0 for i in range(reader.num_row_groups))
                    if single_group_source and nonempty_groups != 1:
                        raise AdapterError('single-group mode requires exactly one nonempty source row group')
                    if single_file and not single_group_source and nonempty_groups < 2:
                        raise AdapterError('single-file source requires multiple nonempty row groups')
                    sampled, ordinals, selection = sample_reader(reader, fields=pack['text_mapping']['fields'],
                        rows_per_group=rows, groups_per_asset=groups, seed=seed,
                        identity=source['hub_id'] + source['revision'] + path)
                acquisition = {'asset_path': path, 'remote_bytes_read': raw.transferred,
                    'remote_asset_bytes': raw.size, 'selection': 'seeded strata across train assets and Parquet groups; not uniform source sampling',
                    'seed': seed, 'selected_assets': chosen, 'row_group_selections': selection,
                    'sampling_design': design, 'source_nonempty_row_groups': nonempty_groups}
        candidate = deepcopy(pack)
        candidate['asset_path'] = path
        candidate.pop('row_group', None)
        if candidate['profile'] == 'preserve-v1':
            candidate['profile'] = 'preserve-f1-v2'
            candidate['cleaning_notes'] = PROFILE_NOTES['preserve-f1-v2']
        report = batch.execute_pack(source, candidate, output / f'asset-{index:02d}', cleaner,
            len(sampled), asset_mib * 1024 * 1024, shared,
            selection={'rows': sampled, 'ordinals': ordinals, 'acquisition': acquisition})
        reports.append(report)
    summary = {'pack_id': pack_id, 'seed': seed, 'selected_assets': chosen,
        'catalog_sha256': b2.sha256(catalog), 'asset_limit_bytes': asset_mib * 1024 * 1024,
        'total_limit_bytes': shared.limit, 'remote_byte_reservations': shared.reserved,
        'remote_bytes_read': sum(r['acquisition']['remote_bytes_read'] for r in reports),
        'sampling_design': design, 'cache_reused': reuse_data is not None,
        'single_file_source': single_file,
        'single_group_source': single_group_source,
        'sampler_sha256': b2.sha256(Path(__file__)),
        'input_rows': sum(r['input_rows'] for r in reports), 'production_ready': False,
        'note': 'New pilots are separate from historical consolidated totals. Large groups can exhaust budgets; no prefix fallback.'}
    batch.save_json(evidence / 'asset_reports.json', {'assets': reports})
    batch.save_json(evidence / 'summary.json', summary)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalog', type=Path, required=True)
    p.add_argument('--pack', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--evidence', type=Path, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--assets', type=int, default=3)
    p.add_argument('--groups', type=int, default=3)
    p.add_argument('--rows', type=int, default=4)
    p.add_argument('--asset-mib', type=int, default=16)
    p.add_argument('--total-mib', type=int, default=64)
    p.add_argument('--reuse-data', type=Path, help='Replay matching verified per-asset samples without network reads')
    p.add_argument('--single-group-source', action='store_true',
                   help='Explicit seeded-row mode only when the entire source is one file and one nonempty row group')
    a = p.parse_args()
    print(json.dumps(run(a.catalog, a.pack, a.out, a.evidence, seed=a.seed,
                         assets=a.assets, groups=a.groups, rows=a.rows,
                         asset_mib=a.asset_mib, total_mib=a.total_mib, reuse_data=a.reuse_data,
                         single_group_source=a.single_group_source)))
