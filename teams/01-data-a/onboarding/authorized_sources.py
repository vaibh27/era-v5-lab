"""Prepare bounded, schema-verified candidates using already granted Hub access.

Never requests access or accepts terms. Only explicitly reviewed source groups
are in scope. All classification and licence rows remain proposals.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

from adapters import AdapterError, RangeFile, TransferBudget, hub_token, hub_url
from batch_onboarding import prepare, save_json
from source_catalog import build_catalog
from record_routing import NOTEBOOK_POLICY, NOTEBOOK_SUBSET

HUBS = frozenset(('bigcode/starcoderdata', 'bigcode/the-stack-github-issues'))
NEMOTRON_HUB = 'nvidia/Nemotron-CC-Math-v1'
NEMOTRON_REVISION = '397a2502f2028c659ba411a6c4935b464a7f03aa'
SOURCE_GROUPS = {'bigcode': HUBS, 'nemotron-math': frozenset((NEMOTRON_HUB,))}
NEMOTRON_SELECTIONS = {'3': ('3/part_000056.parquet', 1),
                       '4plus': ('4plus/part_000045.parquet', 1)}
GATE = 'gated data access; no terms accepted by this tool'
STRUCTURED = 'structured source adapter needs schema inspection'


def configure_pack(source, pack, fields):
    """Use only the verified upstream prepared content; never rebuild raw events."""
    if source['hub_id'] == NEMOTRON_HUB:
        if (source['revision'] != NEMOTRON_REVISION or pack['subset'] not in NEMOTRON_SELECTIONS
                or fields.get('text') not in ('string', 'large_string')
                or pack['profile'] != 'math-shared-v1'):
            raise AdapterError('reviewed Nemotron math release requires its text column and math profile')
        if (pack['asset_path'], pack.get('row_group')) != NEMOTRON_SELECTIONS[pack['subset']]:
            raise AdapterError('reviewed Nemotron math selection requires its declared training asset and row group')
        pack = deepcopy(pack)
        pack['text_mapping'] = {'adapter': 'text', 'fields': ['text'], 'allow_blank': True}
        pack['metadata']['license'] = ('NVIDIA Data Agreement for Model Training; '
                                       'pinned card flags Phi-4 model-related obligations for review')
        pack['metadata']['license_source'] = (
            f'https://huggingface.co/datasets/{NEMOTRON_HUB}/blob/{NEMOTRON_REVISION}/LICENSE.md')
        pack['blockers'] = [b for b in pack['blockers'] if b != GATE]
        pack['metadata_status'] = 'proposed; pinned NVIDIA agreement and Phi-4 notice recorded; terms and rule transfer not approved'
        return pack
    if source['hub_id'] not in HUBS or fields.get('content') != 'string':
        raise AdapterError('reviewed source requires a string content column')
    pack = deepcopy(pack)
    pack['text_mapping'] = {'adapter': 'text', 'fields': ['content']}
    pack['blockers'] = [b for b in pack['blockers'] if b not in (GATE, STRUCTURED)]
    if source['hub_id'] == 'bigcode/the-stack-github-issues':
        pack['metadata']['language'] = 'en'
        pack['metadata']['license'] = ('other: The Stack terms of use; original repository '
                                       'licences apply (attribution where required)')
        pack['blockers'] = [b for b in pack['blockers'] if b != 'actual licence terms require verification']
    pack['metadata_status'] = ('proposed; prepared upstream content verified; classification and '
                               'original licence obligations require review')
    if source['hub_id'] == 'bigcode/starcoderdata' and pack['subset'] == NOTEBOOK_SUBSET:
        if fields.get('lang') != 'string':
            raise AdapterError('notebook script routing requires explicit string lang metadata')
        pack['asset_paths'] = [pack['asset_path']]
        pack['metadata']['language'] = None
        pack['routing'] = {'policy': NOTEBOOK_POLICY, 'kind': 'template',
                           'programming_language_field': 'lang', 'natural_language_field': None,
                           'note': 'Explicit script labels, checked against ext; unknowns remain unresolved.'}
        pack['metadata_status'] = 'template; per-record language/script populated during routing'
    pack['cleaning_notes'] += (' Preserve upstream content and special tokens verbatim except NFC '
                               'and blank guards. No event reconstruction or notebook kernel inference.')
    return pack


def prepare_authorized(discovery, output, *, schema_cache=None, source_group='bigcode'):
    from huggingface_hub import HfApi
    import pyarrow.parquet as pq

    if output.exists():
        raise ValueError('prepare output exists; use a fresh directory')
    if source_group not in SOURCE_GROUPS:
        raise AdapterError('unreviewed authorized source group')
    hubs = SOURCE_GROUPS[source_group]
    catalog = build_catalog(discovery)
    catalog['sources'] = [s for s in catalog['sources'] if s['hub_id'] in hubs]
    if {s['hub_id'] for s in catalog['sources']} != hubs:
        raise AdapterError('authorized source inventory incomplete')
    token = hub_token()
    api = HfApi(token=token)
    for hub in sorted(hubs):
        api.auth_check(repo_id=hub, repo_type='dataset')
    cached = {}
    if schema_cache is not None:
        document = json.loads(schema_cache.read_text())
        for item in document['assets']:
            key = (item['hub_id'], item['revision'], item['asset_path'])
            if key in cached:
                raise AdapterError('duplicate schema-cache asset identity')
            if item.get('status') == 'verified_content':
                cached[key] = item
    budget = TransferBudget(128 * 1024 * 1024)
    observed = []
    for source in catalog['sources']:
        source['authenticated_read'] = True
        source['access_verification'] = 'Hub dataset auth_check passed; no terms accepted by this tool'
        if source['hub_id'] == NEMOTRON_HUB:
            source['inventory_generator'] = source['generator']
            source['generator'] = 'Phi-4 (14B), according to pinned dataset card; model-related obligations require review'
            for pack in source['packs']:
                if (source['revision'] != NEMOTRON_REVISION or pack['subset'] not in NEMOTRON_SELECTIONS):
                    raise AdapterError('unreviewed Nemotron revision or subset')
                pack['asset_path'], pack['row_group'] = NEMOTRON_SELECTIONS[pack['subset']]
                pack['selection_note'] = ('Prefix of an explicitly selected smaller train row group; '
                                          'runner sets the row limit; not a source prefix or representative sample')
        for index, pack in enumerate(source['packs']):
            info = {'source_key': source['source_key'], 'hub_id': source['hub_id'],
                    'revision': source['revision'], 'asset_path': pack['asset_path']}
            try:
                prior = cached.get((source['hub_id'], source['revision'], pack['asset_path']))
                if prior is not None and prior.get('row_group') != pack.get('row_group'):
                    prior = None
                if prior is not None:
                    info.update({k: prior[k] for k in ('fields', 'row_groups', 'remote_asset_bytes')})
                    info.update(cache_reused=True, footer_remote_bytes=0,
                                original_footer_remote_bytes=prior.get('original_footer_remote_bytes', prior['footer_remote_bytes']))
                    if 'row_group' in prior:
                        info.update({k: prior[k] for k in ('row_group', 'upstream_row_offset',
                                                          'selected_row_group_rows', 'selected_row_group_compressed_bytes')})
                else:
                    with RangeFile(hub_url(source['hub_id'], source['revision'], pack['asset_path']),
                                   budget=8 * 1024 * 1024, shared_budget=budget, token=token) as raw:
                        reader = pq.ParquetFile(raw)
                        fields = {f.name: str(f.type) for f in reader.schema_arrow}
                        info.update(fields=fields, row_groups=reader.num_row_groups,
                                    footer_remote_bytes=raw.transferred, remote_asset_bytes=raw.size)
                        if 'row_group' in pack:
                            index_group = pack['row_group']
                            group = reader.metadata.row_group(index_group)
                            info.update(row_group=index_group,
                                        upstream_row_offset=sum(reader.metadata.row_group(i).num_rows for i in range(index_group)),
                                        selected_row_group_rows=group.num_rows,
                                        selected_row_group_compressed_bytes=sum(group.column(i).total_compressed_size
                                                                                for i in range(group.num_columns)))
                source['packs'][index] = configure_pack(source, pack, info['fields'])
                info['status'] = 'verified_content'
            except Exception as exc:
                # HTTP/Arrow messages may include signed URLs. Report types only.
                pack['blockers'] = [b for b in pack['blockers'] if b != GATE]
                pack['blockers'].append(f'schema inspection failed: {type(exc).__name__}; details suppressed')
                info.update(status='blocked', error_type=type(exc).__name__)
            observed.append(info)
            print(f"{source['dataset']}: {pack['subset']}: {info['status']}", flush=True)
    result = prepare(discovery, output, catalog=catalog)
    save_json(output / 'observed_schema.json', {
        'repositories': sorted(hubs), 'source_group': source_group, 'access': 'auth_check passed for all selected repositories',
        'terms_accepted_by_tool': False, 'remote_byte_reservations': budget.reserved,
        'remote_byte_limit': budget.limit, 'per_asset_byte_limit': 8 * 1024 * 1024, 'assets': observed,
        'schema_cache_sha256': hashlib.sha256(schema_cache.read_bytes()).hexdigest() if schema_cache else None,
        'note': 'Pinned train assets; selected row groups are explicit. No source text or credentials.'})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--discovery', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--schema-cache', type=Path, help='Reuse reviewed pinned schema evidence; access is still checked live')
    parser.add_argument('--source-group', choices=sorted(SOURCE_GROUPS), default='bigcode')
    args = parser.parse_args()
    try:
        print(prepare_authorized(args.discovery, args.out, schema_cache=args.schema_cache, source_group=args.source_group))
    except Exception as exc:
        parser.exit(2, f'Authorized preparation failed: {type(exc).__name__}; details suppressed\n')


if __name__ == '__main__':
    main()
