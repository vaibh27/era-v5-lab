"""Offline production-entry-point probes. A reproduced gap is not training admission.

prepare writes local fixtures/configs; run executes clean_job.py in a subprocess.
A candidate-cleaner run is optional and never updates pipeline/clean.json.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import batch_onboarding as batch
import onboarding as b2
from cleaning_trial import PIN, load_cleaner
from source_profiles import Profile, profile_for_decision
from output_safety import protect_raw_directory
from evidence_files import asset_report

ROOT = Path(__file__).resolve().parent
CLEAN = ROOT.parent / 'spec_v1_1/clean.py'
JOB = ROOT.parent / 'pipeline/clean_job.py'

# Synthetic controls are assembled at runtime, as in the existing F1 fixtures.
PRIVATE_EMAIL = '@'.join(('jane.doe', 'gmail.com'))
EXEMPT_EMAIL = '@'.join(('person', 'example.net'))
PUBLIC_EMAIL = '@'.join(('support', 'company.com'))


def fixtures(pack, language, privacy=None):
    prose = ('A careful mathematical argument explains the assumptions and the result. '
             'The reader can follow each calculation and reproduce the experiment. ') * 8
    prefix = '#' if privacy and privacy['lang_label'] == 'python' else '//' if privacy and privacy['reference_pack'].startswith('code-') else ''
    content = prose if not prefix else prefix + ' Documentation for the example computation.\n'
    texts = {'private_email': content + prefix + ' Contact: ' + PRIVATE_EMAIL + '\n',
             'exempt_email': content + prefix + ' Contact: ' + EXEMPT_EMAIL + '\n',
             'public_contact': content + prefix + ' Contact: ' + PUBLIC_EMAIL + '\n',
             'unicode': content + prefix + ' cafe\u0301 ﬁ Ａ x² \\alpha a\u200db\u200cc\n',
             'numeric_expression': 'def sample():\n    x = 555-010-0199\n    return x\n' if prefix == '#' else content + 'x = 555-010-0199\n',
             'blank': '  \t\n'}
    return [dict(doc_id=hashlib.sha256(f'dispatch-v1:{pack}:{name}'.encode()).hexdigest(),
                 pack_id=pack, lang_label=language or 'und', text=text,
                 url='https://example.net/dispatch-fixture', source='synthetic-dispatch-control')
            for name, text in texts.items()]


def actual_id_f1_probe(decision, cleaner):
    """Compare the internal shared F1 path using actual and diagnostic reference IDs.

    Count/hash evidence only. A matching probe is not gold or adoption approval.
    """
    if not decision['metadata_complete']:
        return {'status': 'BLOCKED_METADATA', 'cases': 0, 'differences': 0}
    if decision.get('privacy_experiment'):
        return {'status': 'EXPERIMENT_REQUIRES_REAL_JOB', 'cases': 0, 'differences': 0}
    profile = Profile(decision['proposed_profile'], cleaner, privacy=decision['privacy_reference'])
    rules = [(rid, fn, ref) for rid, fn, ref in profile.rules if rid == 'f1_rule.py']
    if not rules:
        return {'status': 'NOT_APPLICABLE', 'cases': 0, 'differences': 0}
    probes, differences = 0, 0
    for doc in fixtures(decision['pack_id'], decision['language'], decision['privacy_reference']):
        # NFC belongs to the conversion boundary, before the clean job.
        doc['text'] = b2.extract_text(doc, {'fields': ['text'], 'allow_blank': True})
        for _, fn, reference in rules:
            actual = dict(doc)
            if decision['privacy_reference']:
                actual['lang_label'] = decision['privacy_reference']['lang_label']
            try:
                observed = fn(actual)
                expected = fn(dict(actual, pack_id=reference))
            except Exception as exc:
                raise ValueError(f'actual-ID F1 probe failed: {type(exc).__name__}; text suppressed') from None
            probes += 1
            differences += observed != expected
    return {'status': 'MISMATCH' if differences else 'MATCH', 'cases': probes,
            'differences': differences, 'actual_pack_id': decision['pack_id'],
            'reference_pack': rules[0][2]}


def prepare(decision_file, output, *, cached_pilots=None, candidate_fixtures=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    if output.exists():
        raise ValueError('use a fresh dispatch bundle directory')
    if not output.resolve().is_relative_to((Path.cwd() / 'out').resolve()):
        raise ValueError('dispatch fixtures must stay under local out/')
    document = b2.read_json(decision_file)
    if document['cleaner_sha256'] != PIN:
        raise ValueError('decision cleaner pin mismatch')
    decisions = document['packs']
    if len({d['pack_id'] for d in decisions}) != len(decisions):
        raise ValueError('duplicate decision pack ID')
    cleaner = load_cleaner(CLEAN)
    production_table = b2.read_json(ROOT.parent / 'shards/pack_table.json')['packs']
    if set(production_table) & {d['pack_id'] for d in decisions}:
        raise ValueError('candidate collides with existing production pack')
    protect_raw_directory(output)
    shards, expectations = [], []
    def add(pack, docs, kind, decision=None, number=0):
        if kind == 'candidate_synthetic':
            # Exercise converter NFC on fixtures. Blank-allowed routing is tested
            # deliberately: its drop still needs an agreed cleaner implementation.
            docs = [dict(doc, text=b2.extract_text(doc, {'fields': ['text'], 'allow_blank': True}))
                    for doc in docs]
        relative = f'train/{pack}/part-{number:06d}.parquet'
        path = output / 'input' / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(docs), path, compression='zstd')
        shards.append(dict(path=relative, pack_id=pack, split='train', rows=len(docs),
                           bytes=path.stat().st_size, sha256=b2.sha256(path)))
        baseline, proposed = [], []
        profile = (profile_for_decision(decision, cleaner)
                   if decision and decision['metadata_complete'] else None)
        for doc in docs:
            action, text = cleaner.clean(dict(doc))
            if action != 'drop':
                baseline.append(dict(doc, text=text))
            if profile:
                action, text = profile.clean(dict(doc), count=False)
                if action != 'drop':
                    proposed.append(dict(doc, text=text))
        expectations.append({'part': relative, 'pack_id': pack, 'kind': kind,
            'baseline': baseline, 'proposed': proposed if profile else None,
            'baseline_status': 'cleaned' if pack in cleaner._FAMILY else 'unsupported_passthrough',
            'baseline_rule_ids': sorted(rid for rid, scope in cleaner.SCOPE.items() if pack in scope),
            'expected_rule_ids': [rid for rid in decision['proposed_rule_ids']
                                  if rid not in ('B2-NFC-001', 'B2-BLANK-001')] if decision else [],
            'blank_policy': 'candidate blank-drop behavior required; cleaner-owner adoption pending' if decision else None,
            'metadata_complete': decision['metadata_complete'] if decision else True})
    for decision in decisions:
        provider = candidate_fixtures or fixtures
        add(decision['pack_id'], provider(decision['pack_id'], decision['language'], decision['privacy_reference']),
            'candidate_synthetic', decision)
    for pack, metadata in sorted(production_table.items()):
        add(pack, fixtures(pack, metadata['language']), 'existing_pack_control')
    if cached_pilots:
        by_pack = {d['pack_id']: d for d in decisions}
        for name in ('kaggle', 'finemath'):
            evidence = ROOT / f'results/broader-{name}-v1'
            for index in range(3):
                report = asset_report(evidence, index)
                folder = cached_pilots / f'b2-broader-{name}-v1' / f'asset-{index:02d}' / 'converted'
                if b2.sha256(folder / 'manifest.json') != report['converted_manifest_sha256']:
                    raise ValueError('cached pilot converted-manifest hash mismatch')
                docs = batch.verify_parts(folder, b2.read_json(folder / 'manifest.json'))
                pack = docs[0]['pack_id']
                add(pack, docs, 'candidate_cached_pilot', by_pack[pack], index + 1)
    batch.save_json(output / 'manifest.json', {'total_docs': sum(s['rows'] for s in shards), 'shards': shards})
    # Expected text remains local; published evidence contains counts/hashes only.
    batch.save_json(output / 'expected.local.json', {'parts': expectations})
    batch.save_json(output / 'actual_id_f1_probes.json', {
        'cleaner_sha256': PIN, 'packs': [actual_id_f1_probe(d, cleaner) for d in decisions]})
    config = {'clean': str(CLEAN.resolve()), 'clean_sha256': PIN,
        'manifest': str((output / 'manifest.json').resolve()),
        'manifest_sha256': b2.sha256(output / 'manifest.json'), 'expected_parts': {'train': len(shards)},
        'batch_size': 64, 'workers': 1, 'audit_samples': 0, 'text_hash': True,
        'unsupported_policy': 'passthrough_with_explicit_status',
        'input_root': str((output / 'input').resolve()), 'output_root': str((output / 'baseline-job').resolve())}
    batch.save_json(output / 'baseline.config.json', config)
    spec = {'candidate_pack_ids': [d['pack_id'] for d in decisions], 'decision_sha256': b2.sha256(decision_file),
        'production_cleaner_sha256': PIN, 'runner_sha256': b2.sha256(JOB),
        'expected_sha256': b2.sha256(output / 'expected.local.json'),
        'actual_id_f1_probes_sha256': b2.sha256(output / 'actual_id_f1_probes.json'),
        'normalization_boundary': 'converter NFC; no B2-NFC/B2-BLANK production rule IDs required',
        'manifest_sha256': config['manifest_sha256'], 'parts': len(shards),
        'bundle_script_sha256': b2.sha256(Path(__file__)),
        'synthetic_candidate_parts': len(decisions), 'existing_pack_controls': len(production_table),
        'cached_pilot_parts': sum(e['kind'] == 'candidate_cached_pilot' for e in expectations),
        'approval_status': 'PENDING', 'production_ready': False}
    batch.save_json(output / 'bundle.json', spec)
    return spec


def run(bundle, evidence, *, candidate_cleaner=None, candidate_sha256=None):
    import pyarrow.parquet as pq
    if evidence.exists():
        raise ValueError('use a fresh dispatch evidence directory')
    spec = b2.read_json(bundle / 'bundle.json')
    if (b2.sha256(JOB) != spec['runner_sha256']
            or b2.sha256(Path(__file__)) != spec['bundle_script_sha256']
            or b2.sha256(bundle / 'actual_id_f1_probes.json') != spec['actual_id_f1_probes_sha256']
            or b2.sha256(bundle / 'expected.local.json') != spec['expected_sha256']):
        raise ValueError('bundle runner/expectation hash mismatch')
    config = b2.read_json(bundle / 'baseline.config.json')
    if config['manifest_sha256'] != spec['manifest_sha256'] or config['clean_sha256'] != PIN:
        raise ValueError('bundle config identity mismatch')
    candidate = candidate_cleaner is not None
    if candidate:
        if not candidate_sha256 or b2.sha256(candidate_cleaner) != candidate_sha256:
            raise ValueError('candidate cleaner requires matching explicit SHA-256')
        config.update(clean=str(candidate_cleaner.resolve()), clean_sha256=candidate_sha256,
                      output_root=str((bundle / 'candidate-job').resolve()))
    elif candidate_sha256:
        raise ValueError('candidate hash supplied without candidate cleaner')
    config_path = bundle / ('candidate.config.json' if candidate else 'baseline-run.config.json')
    batch.save_json(config_path, config)
    evidence.mkdir(parents=True)
    log = bundle / ('candidate.console.local.txt' if candidate else 'baseline.console.local.txt')
    with log.open('x') as stream:
        result = subprocess.run([sys.executable, '-I', str(JOB), '--config', str(config_path.resolve())],
                                stdout=stream, stderr=stream)
    if result.returncode:
        raise ValueError('production clean job failed; see local console log')
    output = Path(config['output_root'])
    summary = b2.read_json(output / 'job_summary.json')
    actual_parts = {r['part']: r for r in summary['parts']}
    expected = b2.read_json(bundle / 'expected.local.json')['parts']
    if set(actual_parts) != {e['part'] for e in expected}:
        raise ValueError('production part coverage mismatch')
    checks, admission_failures = [], []
    for part in expected:
        report = actual_parts[part['part']]
        file = output / part['part']
        if b2.sha256(file) != report['output_sha256']:
            raise ValueError('production output hash mismatch')
        rows = pq.read_table(file).to_pylist()
        stripped = [{k: v for k, v in row.items() if k not in ('text_hash', 'key_words')} for row in rows]
        expectation = part['proposed'] if candidate and part['kind'] != 'existing_pack_control' else part['baseline']
        matches = expectation is not None and stripped == expectation
        missing_rules = sorted(set(part['expected_rule_ids']) - set(report['rule_counts']))
        text_hashes = all('text_hash' in r and 'key_words' in r for r in rows)
        # Check actual hash values as well as the columns' presence.
        sys.path.insert(0, str(JOB.parent))
        import clean_job
        text_hashes = text_hashes and all((r['text_hash'], r['key_words']) == clean_job.hash_columns(r['text']) for r in rows)
        if part['kind'] == 'existing_pack_control':
            if (not matches or not text_hashes or report['status'] != part['baseline_status']
                    or sorted(report['rule_counts']) != part['baseline_rule_ids']):
                raise ValueError('existing production pack regression')
        elif candidate:
            if not matches or report['status'] != 'cleaned' or missing_rules or not text_hashes:
                admission_failures.append(part['part'])
        else:
            if not matches or report['status'] != 'unsupported_passthrough' or not text_hashes:
                raise ValueError('baseline dispatch differs from pinned decision evidence')
            admission_failures.append(part['part'])
        checks.append({'part': part['part'], 'kind': part['kind'], 'pack_id': part['pack_id'],
            'status': report['status'], 'input_rows': report['input_rows'], 'output_rows': report['output_rows'],
            'actions': report['actions'], 'matches_expected_text_and_metadata': matches,
            'missing_proposed_rule_ids': missing_rules, 'text_hash_values_verified': text_hashes,
            'input_sha256': report['input_sha256'], 'output_sha256': report['output_sha256']})
    status = {'mode': 'candidate cleaner verification' if candidate else 'pinned production baseline',
        'fixture_verification': 'FAIL' if candidate and admission_failures else 'PASS',
        'dispatch_gate': 'FAIL' if admission_failures else 'PASS',
        'candidate_pack_ids': spec['candidate_pack_ids'], 'parts_checked': len(checks),
        'existing_pack_controls': spec['existing_pack_controls'], 'cached_pilot_parts': spec['cached_pilot_parts'],
        'input_rows': summary['input_rows'], 'output_rows': summary['output_rows'],
        'part_statuses': dict(Counter(c['status'] for c in checks)),
        'candidate_part_statuses': dict(Counter(c['status'] for c in checks if c['kind'] != 'existing_pack_control')),
        'existing_control_part_statuses': dict(Counter(c['status'] for c in checks if c['kind'] == 'existing_pack_control')),
        'admission_failure_parts': admission_failures, 'approval_status': 'PENDING',
        'training_admission': 'BLOCKED', 'production_ready': False,
        'decision_sha256': spec['decision_sha256'], 'cleaner_sha256': config['clean_sha256'],
        'runner_sha256': spec['runner_sha256'], 'manifest_sha256': spec['manifest_sha256'],
        'bundle_script_sha256': spec['bundle_script_sha256'],
        'note': 'A fixture PASS demonstrates behavior only. Baseline dispatch failure is expected; approval/gold/source/downstream gates remain independent.'}
    batch.save_json(evidence / 'part_checks.json', {'parts': checks})
    batch.save_json(evidence / 'summary.json', status)
    return status


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('prepare')
    a.add_argument('--decisions', type=Path, required=True)
    a.add_argument('--out', type=Path, required=True)
    a.add_argument('--cached-pilots', type=Path)
    a = sub.add_parser('run')
    a.add_argument('--bundle', type=Path, required=True)
    a.add_argument('--evidence', type=Path, required=True)
    a.add_argument('--candidate-cleaner', type=Path)
    a.add_argument('--candidate-sha256')
    args = p.parse_args()
    if args.command == 'prepare':
        result = prepare(args.decisions, args.out, cached_pilots=args.cached_pilots)
    else:
        result = run(args.bundle, args.evidence, candidate_cleaner=args.candidate_cleaner,
                     candidate_sha256=args.candidate_sha256)
    print(json.dumps(result))
    if args.command == 'run' and args.candidate_cleaner and result['dispatch_gate'] != 'PASS':
        raise SystemExit(1)
