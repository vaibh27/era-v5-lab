"""Prepare all-source candidate metadata and execute bounded conversion/cleaning pilots."""
from __future__ import annotations

import argparse
from copy import deepcopy
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.error import HTTPError

import onboarding as b2
from adapters import AdapterError, TransferBudget, remote_rows, render_record
from cleaning_trial import PIN, flags, load_cleaner
from source_catalog import build_catalog
from source_profiles import PROFILE_NOTES, Profile, privacy_reference
from language_routing import validate_algebraic_records
from record_routing import RECORD_POLICIES, partition_records, validate_group, validate_template
from inventory_intake import pretraining_blocker
from output_safety import check_output, protect_raw_directory

ROOT = Path(__file__).resolve().parent


def save_json(path, value):
    check_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False)
        stream.write('\n')


def save_csv(path, rows, fields):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def prepare(discovery, output, *, catalog=None):
    if output.exists():
        raise ValueError('prepare output exists; use a fresh directory')
    catalog = build_catalog(discovery) if catalog is None else catalog
    output.mkdir(parents=True)
    save_json(output / 'source_catalog.json', catalog)
    routed_sources = [{'source_key': s['source_key'], 'dataset': s['dataset'],
                       'revision': s['revision'], **s['routing']}
                      for s in catalog['sources'] if 'routing' in s]
    if routed_sources:
        save_json(output / 'language_routing.json', {'sources': routed_sources})
    complete, metadata, blocked = {}, [], []
    for source in catalog['sources']:
        for pack in source['packs']:
            missing = [k for k in b2.FIELDS if not b2.nonblank(pack['metadata'][k])]
            if not missing:
                complete[pack['pack_id']] = pack['metadata']
            else:
                blocked.append({'source_key': source['source_key'], 'pack_id': pack['pack_id'],
                                'missing_fields': '; '.join(missing)})
            metadata.append({'source_key': source['source_key'], 'dataset': source['dataset'],
                             'pack_id': pack['pack_id'], **pack['metadata'],
                             'profile': pack['profile'], 'metadata_status': pack['metadata_status'],
                             'blockers': '; '.join(pack['blockers'])})
    # Candidate-only overlay; unresolved rows never enter a consumable table.
    table = output / 'pack_table.candidates.json'
    save_json(table, {'_note': 'Candidate review metadata; deliberately not a production pack table.',
                     'candidate_only': True, 'candidate_packs': complete})
    sys.path.insert(0, str(ROOT.parent / 'shards'))
    import pack_table
    for pack in complete:
        pack_table.row(pack, complete)
    cleaner = load_cleaner(ROOT.parent / 'spec_v1_1/clean.py')
    save_json(output / 'cleaning_profiles.json', {
        'cleaner_sha256': PIN, 'production_approved': False,
        'profiles': {name: {'rule_ids': (['B2-NFC-001', 'B2-BLANK-001', 'f1_rule.py']
                                       if name == 'preserve-f1-v2' else Profile(name, cleaner).rule_ids),
                            'notes': notes, 'requires_explicit_reference': name == 'preserve-f1-v2'}
                     for name, notes in PROFILE_NOTES.items()}})
    save_csv(output / 'pack_metadata.csv', metadata,
             ['source_key', 'dataset', 'pack_id', *b2.FIELDS, 'profile', 'metadata_status', 'blockers'])
    save_csv(output / 'metadata_blockers.csv', blocked, ['source_key', 'pack_id', 'missing_fields'])
    summary = {'source_rows': len(catalog['sources']), 'candidate_packs': len(metadata),
               'complete_candidate_metadata_rows': len(complete), 'incomplete_metadata_rows': len(blocked),
               'production_ready': False, 'accepted_sources': 0,
               'inventory_revision': catalog['inventory_revision']}
    save_json(output / 'preparation.json', summary)
    return summary


def verify_parts(root, manifest):
    """Verify physical schemas/IDs as well as the existing manifest contract."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    sys.path.insert(0, str(ROOT.parent / 'pipeline'))
    import clean_manifest
    path = root / 'manifest.json'
    expected = dict(Counter(x['split'] for x in manifest['shards']))
    clean_manifest.validate(path, b2.sha256(path), expected)
    ids, docs = set(), []
    for part in manifest['shards']:
        file = root / part['path']
        if not file.resolve().is_relative_to(root.resolve()):
            raise ValueError('part escapes output root')
        if file.stat().st_size != part['bytes'] or b2.sha256(file) != part['sha256']:
            raise ValueError('part hash/size mismatch')
        with pq.ParquetFile(file) as reader:
            if reader.schema_arrow.names != ['doc_id', 'pack_id', 'text', 'lang_label']:
                raise ValueError('unexpected converted schema')
            if any(field.type != pa.string() for field in reader.schema_arrow):
                raise ValueError('converted columns must all have string type')
            rows = reader.read().to_pylist()
        if len(rows) != part['rows']:
            raise ValueError('part row count mismatch')
        for row in rows:
            if (not isinstance(row['doc_id'], str) or not b2.SHA.fullmatch(row['doc_id'])
                    or row['doc_id'] in ids or row['pack_id'] != part['pack_id']
                    or not isinstance(row['text'], str) or not b2.nonblank(row['lang_label'])):
                raise ValueError('duplicate/missing ID or wrong pack')
            ids.add(row['doc_id'])
        docs.extend(rows)
    if len(docs) != manifest['total_docs']:
        raise ValueError('manifest total row mismatch')
    if provenance := manifest.get('document_provenance'):
        if provenance['path'] != 'document_provenance.local.jsonl':
            raise ValueError('unexpected document provenance path')
        path = root / provenance['path']
        if b2.sha256(path) != provenance['sha256']:
            raise ValueError('document provenance hash mismatch')
        with path.open(encoding='utf-8') as stream:
            records = [json.loads(line) for line in stream]
        if (len(records) != len(docs) or provenance['rows'] != len(docs)
                or any(r['doc_id'] != d['doc_id'] or r['pack_id'] != d['pack_id']
                       or not isinstance(r['metadata'], dict) for r, d in zip(records, docs))):
            raise ValueError('document provenance identity/count mismatch')
    return docs


def validate_routing(pack, rows):
    if pack.get('routing', {}).get('policy') in RECORD_POLICIES:
        return validate_group(pack, rows)
    return validate_algebraic_records(pack, rows)


def execute_pack(source, pack, output, cleaner, limit, asset_budget, shared_budget, reuse_data=None, selection=None):
    if reason := pretraining_blocker(source, pack):
        raise AdapterError(reason)
    if pack['profile'] == 'nemotron-sft-math-v4-v1' and (
            source['hub_id'] != 'nvidia/Nemotron-SFT-Math-v4'
            or source['revision'] != '84d42ad0cb960f07f951b9baa9ed2b46a5a18c66'
            or pack['pack_id'] != 'b2-nemotron-sft-math-v4'
            or pack['text_mapping'].get('adapter') != 'messages'
            or pack['text_mapping'].get('fields') != ['problem', 'messages']):
        raise AdapterError('Nemotron reasoning profile requires its pinned source, exact pack and messages mapping')
    import pyarrow as pa
    import pyarrow.parquet as pq
    started = time.perf_counter()
    if pack.get('routing'):
        validate_routing(pack, [])  # Reject unsafe paths before any input read.
    if pack.get('routing', {}).get('policy') in RECORD_POLICIES and selection is None:
        raise AdapterError('OPC generated groups must execute through their source template')
    cached = reuse_data / pack['pack_id'] if reuse_data else None
    if selection is not None:
        rows, acquisition = selection['rows'], dict(selection['acquisition'])
    elif cached and (cached / 'acquisition.json').is_file():
        acquisition = b2.read_json(cached / 'acquisition.json')
        expected = {'hub_id': source['hub_id'], 'revision': source['revision'],
                    'asset_path': pack['asset_path'], 'original_text_mapping': pack['text_mapping'],
                    'row_group': pack.get('row_group')}
        if any(acquisition.get(k) != v for k, v in expected.items()):
            raise AdapterError('cached sample identity/mapping mismatch')
        if b2.sha256(cached / 'sample.parquet') != acquisition['sample_sha256'] or b2.sha256(
                cached / 'upstream_rows.jsonl') != acquisition['upstream_metadata_sha256']:
            raise AdapterError('cached sample hash mismatch')
        with (cached / 'upstream_rows.jsonl').open(encoding='utf-8') as stream:
            rows = [json.loads(line)['record'] for line in stream]
        if len(rows) != acquisition['rows'] or len(rows) != limit:
            raise AdapterError('cached sample row limit differs; use a matching sample or fresh fetch')
        acquisition = dict(acquisition, cache_reused=True,
                           original_remote_bytes_read=acquisition.get('original_remote_bytes_read', acquisition['remote_bytes_read']),
                           remote_bytes_read=0)
    else:
        auth = {'authenticated': True} if source.get('authenticated_read') else {}
        if 'row_group' in pack:
            auth['row_group'] = pack['row_group']
        rows, acquisition = remote_rows(source['hub_id'], source['revision'], pack['asset_path'],
                                        pack['text_mapping']['fields'], limit,
                                        budget=asset_budget, shared_budget=shared_budget, **auth)
    if not rows:
        raise AdapterError('upstream sample is empty')
    routing_validation = validate_routing(pack, rows) if pack.get('routing') else None
    offset = acquisition.get('upstream_row_offset', 0)
    if type(offset) is not int or offset < 0:
        raise AdapterError('invalid upstream row offset')
    explicit_ordinals = selection is not None or 'row_group' in acquisition
    ordinals = selection['ordinals'] if selection is not None else list(range(offset, offset + len(rows)))
    if (len(ordinals) != len(rows) or any(type(i) is not int or i < 0 for i in ordinals)
            or ordinals != sorted(set(ordinals))):
        raise AdapterError('routed source ordinals must be unique, nonnegative and increasing')
    texts = [render_record(row, pack['text_mapping']) for row in rows]
    protect_raw_directory(output)
    # Retain original metadata/attribution locally, outside Git. Conversion is
    # projected from this sample; do not call its hash the whole upstream hash.
    provenance = output / 'upstream_rows.jsonl'
    with provenance.open('x', encoding='utf-8') as stream:
        for ordinal, row in zip(ordinals, rows):
            stream.write(json.dumps({'upstream_row_ordinal': ordinal, 'record': row},
                                    ensure_ascii=False, default=str, sort_keys=True) + '\n')
    staged = output / 'sample.parquet'
    staged_columns = {'text': texts}
    # The raw cache retains full records; conversion carries attribution through
    # an ID-keyed local sidecar without changing the production document schema.
    attribution_fields = {'metadata', 'url', 'username', 'user_url', 'source', 'license', 'licenses', 'repo_name',
        'path', 'repo', 'id', 'blob_id', 'hexsha', 'max_stars_repo_path',
        'max_stars_repo_name', 'max_stars_repo_licenses'}
    provenance_records = [json.loads(json.dumps(
        {k: v for k, v in row.items() if k in attribution_fields},
        ensure_ascii=False, sort_keys=True, default=str)) for row in rows]
    if explicit_ordinals:
        staged_columns['b2_upstream_row_ordinal'] = ordinals
    pq.write_table(pa.table(staged_columns), staged, compression='zstd')
    acquisition.update({'hub_id': source['hub_id'], 'revision': source['revision'],
                        'upstream_split': pack['upstream_split'], 'rows': len(rows),
                        'sample_sha256': b2.sha256(staged),
                        'upstream_metadata_sha256': b2.sha256(provenance),
                        'original_text_mapping': pack['text_mapping'],
                        'full_upstream_asset_sha256': None,
                        'identity_note': 'Sample hash is not a whole-asset checksum; IDs remain provisional.'})
    if routing_validation:
        acquisition['language_routing_validation'] = routing_validation
    if explicit_ordinals:
        acquisition.update(upstream_row_ordinals=ordinals,
                           identity_note='Candidate IDs use immutable upstream path and original row ordinal; staged checksum verifies data separately.')
    save_json(output / 'acquisition.json', acquisition)
    source_config = {'pack_id': pack['pack_id'], 'source_id': source['hub_id'],
                     'revision': source['revision'], 'upstream_split': 'train',
                     'access': source['access'], 'review_reference': source['inventory_record_url'],
                     'status': 'candidate', 'stage': 'pretraining', 'metadata': pack['metadata'],
                     'text_mapping': {'fields': ['text']},
                     'cleaning': {'status': 'proposed', 'reference_pack': {
                         'math': 'math-megamath', 'english': 'en-dclm', 'code': 'code-python',
                         'science': 'sci-finepdfs', 'code-adjacent': 'cadj-commits'}[pack['metadata']['lane']],
                                  'notes': pack['cleaning_notes']},
                     'acquisition': acquisition,
                     'pilot_asset': {'path': 'sample.parquet', 'sha256': b2.sha256(staged),
                                     'evidence_url': f"https://huggingface.co/datasets/{source['hub_id']}/blob/{source['revision']}/{pack['asset_path']}"}}
    if pack['text_mapping'].get('allow_blank'):
        source_config['text_mapping']['allow_blank'] = True
    if explicit_ordinals:
        source_config['upstream_asset_path'] = pack['asset_path']
        source_config['text_mapping']['row_ordinal_field'] = 'b2_upstream_row_ordinal'
    converted = output / 'converted'
    conversion = b2.convert(source_config, staged, b2.sha256(staged), converted,
                            fmt='parquet', split='train', limit=len(rows), part_rows=min(250, len(rows)),
                            pipeline_schema=True, allow_candidate_sample=True, provenance_records=provenance_records)
    docs = verify_parts(converted, b2.read_json(converted / 'manifest.json'))
    profile = Profile(pack['profile'], cleaner,
                      privacy=privacy_reference(pack['metadata']) if pack['profile'] == 'preserve-f1-v2' else None)
    retained, diagnostic = profile.run(docs)
    cleaned = output / 'cleaned'
    cleaned.mkdir()
    shards = []
    # Retain the exact first-pass candidate output. Never clean repeatedly to
    # hide non-idempotence. A later production approval is a separate gate.
    for offset in range(0, len(retained), 250):
        batch = retained[offset:offset + 250]
        relative = f"train/{pack['pack_id']}/part-{offset // 250:06d}.parquet"
        path = cleaned / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        schema = pa.schema([(key, pa.string()) for key in ('doc_id', 'pack_id', 'text', 'lang_label')])
        pq.write_table(pa.Table.from_pylist(batch, schema=schema), path, compression='zstd')
        shards.append({'path': relative, 'pack_id': pack['pack_id'], 'split': 'train', 'rows': len(batch),
                       'bytes': path.stat().st_size, 'sha256': b2.sha256(path)})
    manifest = {'shards': shards, 'total_docs': len(retained)}
    save_json(cleaned / 'manifest.json', manifest)
    if retained:
        verify_parts(cleaned, manifest)
    # Validate physical preservation properties already applied during staging.
    staging_alerts = Counter()
    for before, after in zip(texts, docs):
        staging_alerts.update(k for k, hit in flags(before, after['text']).items() if hit)
    elapsed = time.perf_counter() - started
    return {'status': 'executed_candidate', 'input_rows': len(rows), 'retained_rows': len(retained),
            'acquisition': acquisition, 'conversion': conversion,
            'converted_manifest_sha256': b2.sha256(converted / 'manifest.json'),
            'cleaned_manifest_sha256': b2.sha256(cleaned / 'manifest.json'),
            'part_hash_schema_id_validation': 'PASS', 'staging_alerts': dict(staging_alerts),
            'cleaning': diagnostic, 'cleaner_sha256': PIN,
            'elapsed_seconds': elapsed, 'input_rows_per_second': len(rows) / elapsed,
            'timing_scope': 'remote prefix read, staging, conversion, profile, diagnostic second pass and verification',
            'candidate_only': True, 'production_ready': False, 'sample_only': True}


def failure_result(exc):
    if isinstance(exc, HTTPError):
        return {'status': 'blocked', 'blockers': [f'HTTP {exc.code}; data access failed']}
    if isinstance(exc, (AdapterError, b2.OnboardingError)):
        return {'status': 'blocked', 'blockers': [str(exc)]}
    return {'status': 'error', 'blockers': [f'{type(exc).__name__}; details suppressed']}


def execute_record_template(source, template, output, cleaner, limit, asset_budget, shared, reuse_data):
    """Acquire once, account for every row, then convert each explicit label group."""
    if reason := pretraining_blocker(source, template):
        raise AdapterError(reason)
    validate_template(source, template)
    expected = {'hub_id': source['hub_id'], 'revision': source['revision'],
                'asset_path': template['asset_path'], 'requested_prefix_limit': limit,
                'original_text_mapping': template['text_mapping']}
    cached = reuse_data / 'source_samples' / template['pack_id'] if reuse_data else None
    if cached and (cached / 'acquisition.json').is_file():
        acquisition = b2.read_json(cached / 'acquisition.json')
        if any(acquisition.get(k) != v for k, v in expected.items()):
            raise AdapterError('OPC cached prefix identity/mapping mismatch')
        if b2.sha256(cached / 'upstream_rows.jsonl') != acquisition['prefix_records_sha256']:
            raise AdapterError('OPC cached prefix hash mismatch')
        with (cached / 'upstream_rows.jsonl').open(encoding='utf-8') as stream:
            stored = [json.loads(line) for line in stream]
        rows = [r['record'] for r in stored]
        if (len(rows) != acquisition['prefix_rows'] or len(rows) > limit
                or [r['upstream_row_ordinal'] for r in stored] != list(range(len(rows)))):
            raise AdapterError('OPC cached prefix row/ordinal mismatch')
        acquisition = dict(acquisition, cache_reused=True,
                           original_remote_bytes_read=acquisition.get('original_remote_bytes_read', acquisition['remote_bytes_read']),
                           remote_bytes_read=0)
    else:
        auth = {'authenticated': True} if source.get('authenticated_read') else {}
        rows, acquisition = remote_rows(source['hub_id'], source['revision'], template['asset_path'],
                                        template['text_mapping']['fields'], limit,
                                        budget=asset_budget, shared_budget=shared, **auth)
        acquisition.update(expected)
    if not rows:
        raise AdapterError('OPC upstream prefix is empty')
    folder = output / 'source_samples' / template['pack_id']
    protect_raw_directory(folder)
    with (folder / 'upstream_rows.jsonl').open('x', encoding='utf-8') as stream:
        for ordinal, row in enumerate(rows):
            stream.write(json.dumps({'upstream_row_ordinal': ordinal, 'record': row},
                                    ensure_ascii=False, sort_keys=True) + '\n')
    acquisition.update(prefix_records_sha256=b2.sha256(folder / 'upstream_rows.jsonl'),
                       prefix_rows=len(rows), full_upstream_asset_sha256=None)
    save_json(folder / 'acquisition.json', acquisition)
    groups, routing = partition_records(template, rows)
    results = []
    for pack, records in groups:
        selection = {'rows': [r for _, r in records], 'ordinals': [i for i, _ in records],
                     'acquisition': dict(acquisition, selection='label group from a bounded upstream prefix',
                                         remote_bytes_read=0,
                                         transfer_note='Source prefix acquired once; transfer counted in record_routing.json.')}
        try:
            result = execute_pack(source, pack, output / pack['pack_id'], cleaner,
                                  limit, asset_budget, shared, selection=selection)
        except Exception as exc:
            result = dict(failure_result(exc), input_rows=len(records))
        results.append((pack, result))
    if routing['unresolved_rows']:
        unresolved = deepcopy(template)
        unresolved['pack_id'] += '-unresolved'
        unresolved['blockers'] = sorted(routing['unresolved_reasons'])
        results.append((unresolved, {'status': 'blocked', 'input_rows': routing['unresolved_rows'],
                                    'blockers': unresolved['blockers'],
                                    'unresolved_ordinals': routing['unresolved_ordinals']}))
    routing.update(source_key=source['source_key'], asset_path=template['asset_path'],
                   acquisition=acquisition,
                   generated_packs=[{'pack_id': p['pack_id'], 'metadata': p['metadata'],
                                     'input_rows': r.get('input_rows', 0)} for p, r in results])
    return results, routing


def pack_report(source, pack):
    report = {'source_key': source['source_key'], 'dataset': source['dataset'],
              'hub_id': source['hub_id'], 'revision': source['revision'],
              'pack_id': pack['pack_id'], 'subset': pack['subset'], 'metadata': pack['metadata'],
              'metadata_status': pack['metadata_status'], 'profile': pack['profile'], 'production_ready': False}
    if pack.get('routing'):
        report['routing'] = pack['routing']
    return report


def run(catalog_path, output, evidence, *, limit=64, asset_mib=16, total_mib=256, packs=(), reuse_data=None,
        privacy_v2=False):
    if output.exists() or evidence.exists():
        raise ValueError('run output/evidence exists; use fresh directories')
    if not (1 <= limit <= 1000 and 1 <= asset_mib <= 256 and 1 <= total_mib <= 1024):
        raise ValueError('sample/transfer limits outside supported bounds')
    catalog = b2.read_json(catalog_path)
    if privacy_v2:
        for source in catalog['sources']:
            for pack in source['packs']:
                if pack['profile'] == 'preserve-v1':
                    pack['profile'] = 'preserve-f1-v2'
                    pack['cleaning_notes'] = PROFILE_NOTES['preserve-f1-v2']
    available = {p['pack_id'] for s in catalog['sources'] for p in s['packs']}
    if set(packs) - available:
        raise ValueError('requested pack absent from catalog')
    cleaner = load_cleaner(ROOT.parent / 'spec_v1_1/clean.py')
    shared = TransferBudget(total_mib * 1024 * 1024)
    output.mkdir(parents=True)
    evidence.mkdir(parents=True)
    reports, source_rows, record_routes, observed_packs = [], [], [], []
    for source in catalog['sources']:
        per_source = []
        for pack in source['packs']:
            report = pack_report(source, pack)
            if packs and pack['pack_id'] not in packs:
                report.update(status='not_run', blockers=['not selected in this run'])
            elif reason := pretraining_blocker(source, pack):
                report.update(status='blocked', blockers=[reason])
            elif pack['blockers']:
                report.update(status='blocked', blockers=pack['blockers'])
            elif pack.get('routing', {}).get('policy') in RECORD_POLICIES and pack['routing'].get('kind') == 'template':
                try:
                    generated, route = execute_record_template(source, pack, output, cleaner,
                        limit, asset_mib * 1024 * 1024, shared, reuse_data)
                except Exception as exc:
                    report.update(failure_result(exc))
                else:
                    record_routes.append(route)
                    for routed_pack, result in generated:
                        routed_report = dict(pack_report(source, routed_pack), **result)
                        save_json(evidence / f"{routed_pack['pack_id']}.json", routed_report)
                        reports.append(routed_report)
                        per_source.append(routed_report)
                        observed_packs.append(routed_pack)
                        print(json.dumps({'pack_id': routed_pack['pack_id'], 'status': result['status'],
                                          'input_rows': result.get('input_rows', 0),
                                          'blockers': result.get('blockers', [])}), flush=True)
                    continue
            else:
                try:
                    report.update(execute_pack(source, pack, output / pack['pack_id'], cleaner,
                                               limit, asset_mib * 1024 * 1024, shared, reuse_data))
                except (HTTPError, AdapterError, b2.OnboardingError) as exc:
                    reason = (f'HTTP {exc.code}; data access failed' if isinstance(exc, HTTPError) else str(exc))
                    report.update(status='blocked', blockers=[reason])
                except Exception as exc:
                    # Arrow/network exceptions can contain signed URLs or text.
                    report.update(status='error', blockers=[f'{type(exc).__name__}; details suppressed'])
            save_json(evidence / f"{pack['pack_id']}.json", report)
            reports.append(report)
            per_source.append(report)
            print(json.dumps({'pack_id': pack['pack_id'], 'status': report['status'],
                              'input_rows': report.get('input_rows', 0),
                              'blockers': report.get('blockers', [])}), flush=True)
        counts = Counter(p['status'] for p in per_source)
        source_rows.append({'source_key': source['source_key'], 'dataset': source['dataset'],
                            'hub_id': source['hub_id'], 'revision': source['revision'],
                            'packs': len(per_source), 'executed_packs': counts['executed_candidate'],
                            'blocked_packs': counts['blocked'], 'error_packs': counts['error'],
                            'not_run_packs': counts['not_run'],
                            'input_rows': sum(p.get('input_rows', 0) for p in per_source),
                            'blockers': '; '.join(sorted({b for p in per_source for b in p.get('blockers', [])})),
                            'status': 'all_packs_executed_candidate' if counts['executed_candidate'] == len(per_source)
                                      else 'partial_or_blocked'})
    save_csv(evidence / 'source_coverage.csv', source_rows, list(source_rows[0]))
    if record_routes:
        save_json(evidence / 'record_routing.json', {'templates': record_routes,
                                                   'note': 'All ordinals refer to the original source-asset prefix.'})
        save_json(evidence / 'observed_packs.json', {
            'purpose': 'Observed candidate metadata; replay through the original source templates.',
            'production_ready': False, 'packs': observed_packs})
        complete = {p['pack_id']: p['metadata'] for p in reports
                    if all(b2.nonblank(v) for v in p['metadata'].values())}
        table_path = evidence / 'pack_table.candidates.json'
        save_json(table_path, {'_note': 'Candidate review metadata; deliberately not a production pack table.',
                               'candidate_only': True, 'candidate_packs': complete})
        sys.path.insert(0, str(ROOT.parent / 'shards'))
        import pack_table
        for ident in complete:
            pack_table.row(ident, complete)
        save_csv(evidence / 'pack_metadata.csv', [
            {'pack_id': p['pack_id'], **p['metadata'], 'subset': p['subset'],
             'natural_language': p.get('routing', {}).get('natural_language'),
             'metadata_status': p['metadata_status']} for p in reports],
             ['pack_id', *b2.FIELDS, 'subset', 'natural_language', 'metadata_status'])
    statuses = Counter(p['status'] for p in reports)
    summary = {'inventory_revision': catalog['inventory_revision'], 'catalog_sha256': b2.sha256(catalog_path),
               'source_rows': len(source_rows), 'candidate_packs': len(reports), 'pack_statuses': dict(statuses),
               'fully_executed_source_rows': sum(s['status'] == 'all_packs_executed_candidate' for s in source_rows),
               'sample_rows_per_pack_limit': limit, 'remote_byte_reservations': shared.reserved,
               'remote_total_byte_limit': shared.limit, 'per_asset_byte_limit': asset_mib * 1024 * 1024,
               'input_rows': sum(p.get('input_rows', 0) for p in reports),
               'cleaner_sha256': PIN, 'production_ready': False,
               'completion_note': 'Executed candidate prefixes are not full-source conversion, gold approval or B2 closure.'}
    if record_routes:
        summary.update(record_routing_input_rows=sum(r['input_rows'] for r in record_routes),
                       record_routing_routed_rows=sum(r['routed_rows'] for r in record_routes),
                       record_routing_unresolved_rows=sum(r['unresolved_rows'] for r in record_routes),
                       converted_input_rows=sum(p.get('input_rows', 0) for p in reports
                                                if p['status'] == 'executed_candidate'))
    save_json(evidence / 'summary.json', summary)
    save_json(evidence / 'source_evidence.json', {
        'inventory_revision': catalog['inventory_revision'], 'production_ready': False,
        'sample_only': True,
        'sources': [{**{key: source[key] for key in
                      ('source_key', 'dataset', 'hub_id', 'revision', 'upstream_evidence',
                       'generator', 'inventory_generator', 'access_verification') if key in source},
                     'packs': [r for r in reports if r['source_key'] == source['source_key']]}
                    for source in catalog['sources']]})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--discovery', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('run')
    p.add_argument('--catalog', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--evidence', type=Path, required=True)
    p.add_argument('--limit', type=int, default=64)
    p.add_argument('--asset-mib', type=int, default=16)
    p.add_argument('--total-mib', type=int, default=256)
    p.add_argument('--pack', action='append', default=[])
    p.add_argument('--reuse-data', type=Path, help='Reuse matching hash-verified local acquisition samples')
    p.add_argument('--privacy-v2', action='store_true', help='Use explicit candidate F1 transfers for preservation packs')
    args = parser.parse_args()
    try:
        result = (prepare(args.discovery, args.out) if args.command == 'prepare' else
                  run(args.catalog, args.out, args.evidence, limit=args.limit,
                      asset_mib=args.asset_mib, total_mib=args.total_mib, packs=args.pack,
                      reuse_data=args.reuse_data, privacy_v2=args.privacy_v2))
    except Exception as exc:
        parser.exit(2, f'B2 batch failed: {type(exc).__name__}; details suppressed\n')
    print(json.dumps(result, indent=2))
    if args.command == 'run' and result['pack_statuses'].get('error'):
        parser.exit(1, 'B2 batch wrote evidence with execution errors; inspect source_coverage.csv\n')


if __name__ == '__main__':
    main()
