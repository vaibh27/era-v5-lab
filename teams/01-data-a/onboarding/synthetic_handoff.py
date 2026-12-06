"""Offline synthetic converter/dispatch handoff; never acquires source documents.

All decisions produced here are synthetic test fixtures, not human approvals.
"""
import argparse
import copy
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import re
import unicodedata

import jsonschema
import onboarding as b2
import cleaning_decisions
import integration_proposal as integration
import production_dispatch_bundle as dispatch
import readiness_gate as gate
from output_safety import protect_raw_directory

ROOT = Path(__file__).resolve().parent
PACK = 'b2-fineweb'


def save(path, data):
    b2.write_json(path, data)


def verify_conversion(folder, expected, provenance):
    import pyarrow as pa
    import pyarrow.parquet as pq
    manifest = b2.read_json(folder / 'manifest.json')
    rows = []
    for part in manifest['shards']:
        path = gate.pinned_file(folder, part)
        b2.require(path.stat().st_size == part['bytes'], 'part size mismatch')
        table = pq.ParquetFile(path).read()
        b2.require(table.column_names == ['doc_id', 'pack_id', 'text', 'lang_label'],
                   'pipeline columns mismatch')
        b2.require(all(pa.types.is_string(f.type) for f in table.schema)
                   and all(c.null_count == 0 for c in table.columns), 'invalid pipeline column type/null')
        b2.require(table.num_rows == part['rows'], 'part rows mismatch')
        rows.extend(table.to_pylist())
    b2.require(len(rows) == manifest['total_docs'] == sum(p['rows'] for p in manifest['shards'])
               == len(expected), 'row accounting mismatch')
    b2.require(len({r['doc_id'] for r in rows}) == len(rows), 'duplicate document IDs')
    b2.require(all(r['pack_id'] == PACK and r['lang_label'] == 'en' for r in rows),
               'pack/language changed')
    b2.require([r['text'] for r in rows] == [unicodedata.normalize('NFC', t) for t in expected],
               'converter text preservation mismatch')
    sidecar = manifest['document_provenance']
    sidecar_rows = [json.loads(line) for line in gate.pinned_file(folder, sidecar).read_text().splitlines()]
    b2.require(sidecar['rows'] == len(sidecar_rows) == len(rows), 'sidecar row mismatch')
    b2.require([r['doc_id'] for r in sidecar_rows] == [r['doc_id'] for r in rows]
               and [r['upstream_row_ordinal'] for r in sidecar_rows] == list(range(len(rows)))
               and [r['metadata'] for r in sidecar_rows] == provenance,
               'sidecar identity or attribution mismatch')
    return rows, manifest


def run(output, implementation_revision):
    output = output.resolve()
    b2.require(output.is_relative_to((Path.cwd() / 'out').resolve()), 'handoff outputs must stay under local out/')
    b2.require(not output.exists() and not output.is_symlink(), 'use a fresh output directory')
    protect_raw_directory(output)
    # Hardcoded synthetic inputs only; no source selection or credential parameters.
    prose = ('A careful scientific argument explains assumptions and results. '
             'The reader can follow calculations and reproduce experiments. ') * 10
    texts = [prose, prose + ' Contact: ' + dispatch.PRIVATE_EMAIL,
             prose + ' cafe\u0301 ﬁ Ａ x² a\u200db\u200cc\n', prose]
    input_path = output / 'synthetic-input.jsonl'
    input_path.write_text(''.join(json.dumps({'text': t}) + '\n' for t in texts))
    source = b2.read_json(ROOT / 'examples/sources.fixture.json')['sources'][0]
    source.update(pack_id=PACK, source_id='local:b2-synthetic-fixture', revision=b2.sha256(input_path))
    provenance = [{'source_id': source['source_id'], 'revision': source['revision'],
                   'upstream_split': 'train', 'asset_path': input_path.name,
                   'asset_sha256': b2.sha256(input_path), 'license': 'CC0-1.0',
                   'url': 'https://example.net/synthetic-handoff', 'fixture_only': True}
                  for _ in texts]
    conversions = []
    for size in (2, 3):
        folder = output / f'converted-{size}'
        b2.convert(source, input_path, b2.sha256(input_path), folder, fmt='jsonl',
                   split='train', limit=len(texts), part_rows=size, pipeline_schema=True,
                   allow_fixture=True, provenance_records=provenance)
        rows, manifest = verify_conversion(folder, texts, provenance)
        conversions.append((rows, manifest))
    b2.require(conversions[0][0] == conversions[1][0], 'IDs/records differ across part sizes')
    proposal = integration.prepare(output / 'proposal', hypothesis_packs=[PACK])
    b2.require(PACK in proposal['selected_packs'], 'fixture candidate no longer in isolated proposal')
    decision = next(r for r in cleaning_decisions.decisions() if r['pack_id'] == PACK)
    save(output / 'dispatch-decisions.json', {'cleaner_sha256': dispatch.PIN, 'packs': [decision]})
    rows, manifest = conversions[0]
    dispatch.prepare(output / 'dispatch-decisions.json', output / 'bundle',
                     candidate_fixtures=lambda pack, language, privacy: copy.deepcopy(rows))
    # The existing bundle writer serializes the converter records without inventing IDs.
    import pyarrow.parquet as pq
    bundle_manifest = b2.read_json(output / 'bundle/manifest.json')
    part = next(p for p in bundle_manifest['shards'] if p['pack_id'] == PACK)
    b2.require(pq.ParquetFile(output / 'bundle/input' / part['path']).read().to_pylist() == rows,
               'converter-to-dispatch handoff changed records')
    result = dispatch.run(output / 'bundle', output / 'dispatch-reports',
        candidate_cleaner=output / 'proposal/candidate_clean.py',
        candidate_sha256=proposal['candidate_sha256'])
    b2.require(result['dispatch_gate'] == result['fixture_verification'] == 'PASS'
               and result['existing_pack_controls'] == 38, 'dispatch/control checks failed')
    evidence = output / 'safe-reports'
    evidence.mkdir()
    registry = evidence / 'registry.json'
    save(registry, {'schema_version': 1, 'sources': [source]})
    file_list = output / 'fixture-files.csv'
    with file_list.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['pack_id', 'hub_id', 'revision', 'path', 'bytes'])
        writer.writerow([PACK, source['source_id'], source['revision'], input_path.name,
                         input_path.stat().st_size])

    class LocalFixtureFS:
        def open(self, path, mode, block_size):
            b2.require(path == f"datasets/{source['source_id']}@{source['revision']}/{input_path.name}",
                       'unexpected synthetic sampler input')
            return input_path.open(mode)

    sample = evidence / 'special-token-sample.json'
    with redirect_stdout(io.StringIO()):
        sample_status = gate.sample_special.main(
            ['--out', str(output / 'sample-cache'), '--packs', PACK, '--file-list', str(file_list),
             '--docs', str(len(texts)), '--evidence', str(sample)],
            fs=LocalFixtureFS(), tokenizer_path=gate.REPO / gate.TOKENIZER)
    b2.require(sample_status == 0, 'synthetic special-token sampler failed')
    request = gate.read(ROOT / 'contracts/execution-request.example.json')
    request.update(run_id='synthetic-handoff-only', implementation_revision=implementation_revision,
                   cleaner_sha256=proposal['candidate_sha256'],
                   tokenizer_sha256=b2.sha256(gate.REPO / gate.TOKENIZER),
                   source_registry={'path': registry.name, 'sha256': b2.sha256(registry)})
    request['sources'] = [{'source_id': source['source_id'], 'pack_id': PACK,
        'revision': source['revision'], 'assets': [{'path': input_path.name, 'sha256': b2.sha256(input_path)}],
        'selection': 'proposed', 'volume': {'unit': 'documents', 'limit': len(texts)}, 'sampling_seed': 974}]
    request['resources'] = dict(batch_rows=2, part_rows=2, workers=1,
                                memory_limit_mib=1024, transfer_limit_bytes=input_path.stat().st_size)
    request['outputs'] = dict(root=str(output.resolve()), conversion_manifest='converted-2/contract-manifest.json',
                              readiness_tracker='assessment.json')
    request['decision_references'] = {k: 'synthetic-only-' + k for k in gate.APPROVALS}
    save(output / 'execution-request.json', request)
    scope = b2.sha256(output / 'execution-request.json')
    contract = dict(manifest, schema_version=1, input_manifest_sha256=scope,
                    implementation_revision=implementation_revision, candidate_only=True,
                    doc_id_scheme='sha256-source-revision-split-pack-asset-row-v1-provisional')
    jsonschema.validate(contract, gate.read(ROOT / 'contracts/conversion-manifest.schema.json'))
    save(output / 'converted-2/contract-manifest.json', contract)
    pack = dict(pack_id=PACK, implementation_revision=implementation_revision,
                gates={k: dict(status='PENDING', evidence=[], blockers=['Not established by synthetic test.'])
                       for k in gate.GATES},
                approvals={k: dict(status='PENDING', decision_reference=None) for k in gate.APPROVALS})
    for name in ('metadata_terms', 'special_tokens', 'conversion'):
        report = dict(result='PASS', gate=name, pack_id=PACK,
                      implementation_revision=implementation_revision,
                      cleaner_sha256=proposal['candidate_sha256'], execution_request_sha256=scope,
                      fixture_only=True, scope='Synthetic interface checks only; no source readiness claim.')
        if name == 'special_tokens':
            report.update(sampled_fields=source['text_mapping']['fields'],
                          count_reference='https://example.net/synthetic-only',
                          sample={'path': sample.name, 'sha256': b2.sha256(sample)})
        if name == 'conversion':
            report.update(rows=len(rows), part_sizes=[2, 3], identical_records=True,
                          provenance_verified=True, manifest_sha256=b2.sha256(output / 'converted-2/contract-manifest.json'))
        save(evidence / (name + '.json'), report)
        pack['gates'][name] = dict(status='PASS', blockers=[], evidence=[
            dict(path=name + '.json', sha256=b2.sha256(evidence / (name + '.json')))])
    assessment = dict(schema_version=1, execution_request_sha256=scope, packs=[pack])
    decisions = dict(schema_version=1, decisions=[])

    def blocked(label, current, expected_reason):
        try:
            gate.validate(output / 'execution-request.json', current, decisions, evidence, 'acquisition')
        except gate.GateError as exc:
            b2.require(expected_reason in str(exc), 'negative case failed for unexpected reason')
            return label
        raise ValueError('negative gate case unexpectedly passed: ' + label)

    negatives = [blocked('pending_approval', assessment, 'approval pending')]
    for name in ('source_selection', 'acquisition'):
        pack['approvals'][name] = dict(status='APPROVED', decision_reference='synthetic-only-' + name)
        decisions['decisions'].append(dict(id='synthetic-only-' + name, kind=name, status='APPROVED',
            pack_ids=[PACK], execution_request_sha256=scope, authority='SYNTHETIC TEST ONLY',
            reference='Synthetic fixture; not an external approval'))
    preflight = gate.validate(output / 'execution-request.json', assessment, decisions, evidence, 'acquisition')
    missing = copy.deepcopy(assessment)
    missing['packs'][0]['gates']['special_tokens']['evidence'] = []
    negatives.append(blocked('missing_evidence', missing, 'missing gate evidence'))
    report_path = evidence / 'metadata_terms.json'
    saved = report_path.read_bytes()
    report_path.write_text('{}')
    negatives.append(blocked('tampered_report', assessment, 'evidence hash mismatch'))
    report_path.write_bytes(saved)
    try:
        gate.validate(output / 'execution-request.json', assessment, decisions, evidence, 'production')
    except gate.GateError as exc:
        b2.require('representative_sampling' in str(exc), 'unexpected production blocker')
        negatives.append('production_not_ready')
    else:
        raise ValueError('synthetic handoff unexpectedly passed production preflight')
    save(output / 'assessment.json', assessment)
    save(output / 'synthetic-decisions.json', decisions)
    summary = dict(fixture_only=True, result='PASS', pack_id=PACK, converted_rows=len(rows),
        identical_records_across_part_sizes=True, provenance_verified=True,
        existing_pack_controls=38, parts_checked=result['parts_checked'],
        dispatch_gate=result['dispatch_gate'], synthetic_acquisition_preflight=preflight['result'],
        negative_cases=negatives, production_ready=False, training_admission='BLOCKED',
        implementation_revision=implementation_revision,
        code_sha256={p.name: b2.sha256(p) for p in (Path(__file__), ROOT / 'onboarding.py',
                      ROOT / 'readiness_gate.py', ROOT / 'production_dispatch_bundle.py')},
        request_sha256=scope, decisions_sha256=b2.sha256(output / 'synthetic-decisions.json'),
        limitations=['No source acquisition, gold/harm or production approval.',
                    'No worker/resume, tokenization, dedup/F2 or final shard-writer validation.',
                    'Implementation revision names supplied commit; code hashes bind working-tree scripts.',
                    'Resource values are test request fields, not enforced limits.'])
    save(evidence / 'handoff-summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--implementation-revision', required=True)
    args = parser.parse_args()
    b2.require(re.fullmatch('[0-9a-f]{40}', args.implementation_revision) is not None,
               'implementation revision must be a full commit SHA')
    print(json.dumps(run(args.out, args.implementation_revision), sort_keys=True))


if __name__ == '__main__':
    main()
