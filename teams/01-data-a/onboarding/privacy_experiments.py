"""Run isolated login/markup controls; publish metadata, never source text or gold claims."""
import argparse
from copy import deepcopy
from collections import Counter
import hashlib
import json
from pathlib import Path

import batch_onboarding as batch
from cleaning_trial import PIN, load_cleaner
import integration_proposal as integration
import onboarding as b2
import production_dispatch_bundle as dispatch
from source_catalog import assets_for
from stratified_sampling import rng_for, spread

ROOT = Path(__file__).resolve().parent
MAIL = '@'.join(('jane.doe', 'gmail.com'))
LOGIN = '@'.join(('ubuntu', 'host.internal.io'))
JUMP = '@'.join(('alice', 'jump.internal.io'))
PASSWORD_URL = 'git+https://user:' + '@'.join(('synthetic-password', 'host.internal.io')) + '/org/repo'
DRIVER_URL = 'create_engine("mysql+pymysql://admin:' + '@'.join(('synthetic-password', 'db.internal.io')) + '/sales")'
PROMPT = '@'.join(('root', 'web01.internal.io')) + ':~#'
DEPLOY = '@'.join(('deploy', 'web01.internal.io'))
PADDING = ('The note explains a calculation and gives a reproducible result. ' * 8) + '\n\n'
# Unfenced code in prose pages (OPC web code): numbers, IPs, ports and dates.
UNFENCED_CODE = (PADDING + 'app.run(host="0.0.0.0", port=5000)\ncurl http://localhost:8080/api/v1/users/42\n'
                 'ip = "192.168.1.10"; mask = "255.255.255.0"\nfor i in range(10): print(i, 2023-10-01)\n\n' + PADDING)
UPSTREAM = (PADDING + 'Reported by <EMAIL> from <IP_ADDRESS> with key <KEY>; cc @alice-dev\n'
            'git clone ' + '@'.join(('git', 'github.com')) + ':org/repo.git\n')


def markup_example(syntax, *, private_email=False):
    line = 'email = "' + MAIL + '"' if private_email else 'x = 555-010-0199'
    examples = {
        'html': '<pre><code>' + line + '</code></pre>',
        'literate-agda': '\\begin{code}\n' + line + '\n\\end{code}',
        'literate-coffeescript': '    ' + line + '\n',
        'literate-haskell': '> ' + line + '\n',
        'markdown': '```python\n' + line + '\n```',
        'restructuredtext': '.. code-block:: python\n\n    ' + line + '\n',
        'rmarkdown': '```{r}\n' + line + '\n```',
        'tex': '\\begin{verbatim}\n' + line + '\n\\end{verbatim}',
    }
    out = examples[syntax]
    if not private_email:
        out += '\n\n\\(555-010-0199\\)\n a\u200db\u200cc ﬁ Ａ x² café\n'
    return PADDING + out + '\n\n' + PADDING


def fixture_rows(pack, language, privacy=None):
    if pack not in integration.EXPERIMENT_PACKS:
        return dispatch.fixtures(pack, language, privacy)
    syntax = integration.EXPERIMENT_PACKS[pack]
    cases = {
        'ssh': 'ssh ' + LOGIN + " 'uptime'",
        'scp': 'scp ' + LOGIN + ':/srv/app.tar .',
        'ssh_jump': 'ssh -J ' + JUMP + ':2222 ' + LOGIN,
        'ssh_proxyjump': 'ssh -o "ProxyJump=' + JUMP + ',' + '@'.join(('bob', '[2001:db8::1]')) + ':22" ' + LOGIN,
        'scp_multiple_sources': 'scp one "two files" three ' + LOGIN + ':/srv/',
        'mixed_jump_contact': 'ssh -oProxyJump=' + JUMP + ' ' + LOGIN + ' "echo Personal email: ' + MAIL + '"',
        'mixed_scp_contact': 'scp one two ' + LOGIN + ':/srv/' + MAIL,
        'database': 'psql ' + LOGIN,
        'url_password': PASSWORD_URL,
        'mixed_contact': 'ssh ' + LOGIN + ' "echo Personal email: ' + MAIL + '"',
        # Notebook/issue forms of the same login false positive.
        'ipython_escape': '!ssh ' + LOGIN + ' uptime',
        'shell_prompt': PROMPT + ' ssh ' + LOGIN,
        'bracket_prompt': '[' + DEPLOY + ' app]$ psql ' + LOGIN,
        'argv_list': 'subprocess.run(["ssh", "' + LOGIN + '", "uptime"])',
        'mixed_argv_contact': 'subprocess.run(["ssh", "' + LOGIN + '", "echo ' + MAIL + '"])',
        'driver_url': DRIVER_URL,
        'upstream_placeholders': UPSTREAM,
        'private_email': PADDING + 'Personal email: ' + MAIL,
        'example_email': PADDING + 'Personal email: ' + '@'.join(('person', 'example.net')),
        'role_email': PADDING + 'Contact: ' + '@'.join(('support', 'company.com')),
        'private_phone_address': PADDING + 'Home phone: 212-555-0199\nHome: 123 Cedar Street\n',
        'blank': ' \t\n',
    }
    if syntax in integration.MARKUP_SYNTAXES:
        cases.update(markup_expression=markup_example(syntax),
                     embedded_email=markup_example(syntax, private_email=True),
                     unfenced_code=UNFENCED_CODE)
    return [{'doc_id': hashlib.sha256(f'login-markup-v1:{pack}:{name}'.encode()).hexdigest(),
        'pack_id': pack, 'lang_label': language, 'text': text, 'fixture_case': name,
        'url': 'https://example.net/privacy-control', 'source': 'synthetic-login-markup-control'}
        for name, text in cases.items()]


def sampling_plan(discovery):
    """Metadata-only plan. Access, footer costs and human gold are not inferred."""
    discovery = Path(discovery)
    document = b2.read_json(discovery)
    catalog = b2.read_json(ROOT / 'results/bigcode-authorized-9fc30b57/source_catalog.json')
    source = next(s for s in catalog['sources'] if s['hub_id'] == 'bigcode/starcoderdata')
    if document.get('id', '').casefold() != source['hub_id'].casefold() or document.get('sha') != source['revision']:
        raise ValueError('sampling discovery does not match pinned source')
    source = deepcopy(source)
    source['packs'] = [p for p in source['packs'] if p['metadata']['language'] in integration.MARKUP_SYNTAXES]
    if len(source['packs']) != 8:
        raise ValueError('expected all eight markup source packs')
    files = [f['rfilename'] for f in document['siblings']]
    plans = []
    for pack in source['packs']:
        paths = [p for p in assets_for(files, pack['subset']) if p.endswith('.parquet')]
        if not paths:
            raise ValueError('markup source has no pinned Parquet assets')
        pack['asset_paths'] = paths
        count = min(3, len(paths))
        chosen = spread(paths, count, rng_for(974, source['hub_id'] + source['revision'] + pack['pack_id']))
        plans.append({'pack_id': pack['pack_id'], 'source_revision': source['revision'],
            'available_assets': len(paths), 'selected_assets': chosen, 'assets': count,
            'groups_per_asset': 2, 'rows_per_group': 4, 'seed': 974,
            'per_asset_mib': 12, 'per_pack_mib': 32,
            'status': 'PLAN_ONLY; existing access and footer/group costs not verified',
            'note': 'Single-file sources require at least two nonempty row groups; no prefix fallback.'})
    return {'schema_version': 1, 'inventory_revision': catalog['inventory_revision'],
            'sources': [source], 'production_ready': False}, {
                'discovery_sha256': b2.sha256(discovery), 'packs': plans,
                'raw_source_reads': 0, 'gold_harm_status': 'NOT_ESTABLISHED'}


def run(output, *, cached_pilots=None, discovery=None):
    output = Path(output)
    if output.exists():
        raise ValueError('use a fresh privacy experiment directory')
    proposal = integration.prepare(output / 'proposal', login_markup_experiments=True)
    decision_file = output / 'proposal/experimental_decisions.json'
    dispatch.prepare(decision_file, output / 'bundle', cached_pilots=cached_pilots,
                     candidate_fixtures=fixture_rows)
    result = dispatch.run(output / 'bundle', output / 'evidence',
        candidate_cleaner=output / 'proposal/candidate_clean.py', candidate_sha256=proposal['candidate_sha256'])
    cleaner = load_cleaner(output / 'proposal/candidate_clean.py', proposal['candidate_sha256'])
    import pyarrow.parquet as pq
    verified, failures, idempotence = Counter(), [], 0
    for pack, syntax in integration.EXPERIMENT_PACKS.items():
        path = output / 'bundle/candidate-job/train' / pack / 'part-000000.parquet'
        rows = pq.ParquetFile(path).read().to_pylist()
        by_case = {r['fixture_case']: r for r in rows}
        inputs = {r['fixture_case']: r for r in fixture_rows(pack, syntax)}
        for case in ('ssh', 'scp', 'ssh_jump', 'ssh_proxyjump', 'scp_multiple_sources',
                     'database', 'example_email', 'role_email', 'markup_expression',
                     'ipython_escape', 'shell_prompt', 'bracket_prompt', 'argv_list',
                     'upstream_placeholders', 'unfenced_code'):
            if case not in inputs: continue
            if by_case[case]['text'] != inputs[case]['text']: failures.append([pack, case, 'preservation'])
            verified[case] += 1
        if by_case['driver_url']['text'] != DRIVER_URL.replace('synthetic-password', '<SECRET>'):
            failures.append([pack, 'driver_url', 'credential_or_structure'])
        verified['driver_url'] += 1
        for case in ('private_email', 'mixed_contact', 'mixed_jump_contact', 'mixed_scp_contact',
                     'mixed_argv_contact', 'embedded_email'):
            if case not in inputs: continue
            text = by_case[case]['text']
            if MAIL in text or '<EMAIL>' not in text: failures.append([pack, case, 'private_email'])
            if case.startswith('mixed_'):
                if text != inputs[case]['text'].replace(MAIL, '<EMAIL>'):
                    failures.append([pack, case, 'login_or_command_preservation'])
            verified[case] += 1
        if by_case['url_password']['text'] != PASSWORD_URL.replace('synthetic-password', '<SECRET>'):
            failures.append([pack, 'url_password', 'credential_or_structure'])
        verified['url_password'] += 1
        if syntax in integration.MARKUP_SYNTAXES:
            text = by_case['private_phone_address']['text']
            if '212-555-0199' in text or '123 Cedar Street' in text or '<PHONE>' not in text or '<ADDRESS>' not in text:
                failures.append([pack, 'private_phone_address', 'prose_privacy'])
            verified['private_phone_address'] += 1
        if 'blank' in by_case: failures.append([pack, 'blank', 'retained'])
        for row in rows:
            action, text = cleaner.clean(row)
            idempotence += action != 'keep' or text != row['text']
    checks = b2.read_json(output / 'evidence/part_checks.json')['parts']
    selected = [r for r in checks if r['pack_id'] in proposal['selected_packs']]
    selected_failures = [r['part'] for r in selected if r['part'] in result['admission_failure_parts']]
    summary = {'candidate_sha256': proposal['candidate_sha256'], 'selected_packs': len(proposal['selected_packs']),
        'experiment_packs': len(integration.EXPERIMENT_PACKS),
        'markup_packs': len(integration.MARKUP_SYNTAXES), 'login_packs': len(integration.LOGIN_SYNTAXES),
        'web_code_packs': len(integration.WEB_CODE_PACKS),
        'notebook_packs': sum(s == 'notebook' for s in integration.NOTEBOOK_ISSUE_PACKS.values()),
        'issue_packs': sum(s == 'issues' for s in integration.NOTEBOOK_ISSUE_PACKS.values()),
        'semantic_cases_checked': dict(verified), 'semantic_failures': failures,
        'diagnostic_second_pass_changes': idempotence, 'selected_parts_checked': len(selected),
        'selected_part_failures': selected_failures, 'total_parts_checked': len(checks),
        'existing_controls': result['existing_control_part_statuses'],
        'whole_inventory_dispatch_gate': result['dispatch_gate'],
        'experimental_verification': 'PASS' if not failures and not idempotence and not selected_failures else 'FAIL',
        'source_sampling': 'NOT_RUN; no converted caches for the eight markup packs',
        'gold_harm_status': 'NOT_ESTABLISHED', 'approval_status': 'PENDING', 'training_admission': 'BLOCKED',
        'coverage_limits': proposal['coverage_limits']}
    if discovery:
        catalog, plan = sampling_plan(discovery)
        batch.save_json(output / 'sampling_catalog.json', catalog)
        batch.save_json(output / 'sampling_plan.json', plan)
        summary['sampling_plan'] = plan
    batch.save_json(output / 'summary.json', summary)
    return summary


def evaluate_samples(samples, evidence, candidate, candidate_sha256):
    """Replay converted bounded samples; return metadata only, never gold claims."""
    import pyarrow.parquet as pq
    cleaner = load_cleaner(Path(candidate), candidate_sha256)
    packs = []
    for syntax in sorted(integration.MARKUP_SYNTAXES):
        pack = 'b2-starcoderdata-other-languages-' + syntax
        summary = b2.read_json(Path(evidence) / pack / 'summary.json')
        paths = sorted((Path(samples) / pack).glob('asset-*/converted/train/**/*.parquet'))
        if not paths:
            raise ValueError('no converted samples for ' + pack)
        counts, changed, second_pass, hashes = Counter(), 0, 0, []
        for path in paths:
            hashes.append(b2.sha256(path))
            for row in pq.ParquetFile(path).read().to_pylist():
                action, text = cleaner.clean(row)
                counts[action] += 1
                changed += text != row['text']
                if action == 'keep':
                    again, replay = cleaner.clean(dict(row, text=text))
                    second_pass += again != 'keep' or replay != text
        if sum(counts.values()) != summary['input_rows']:
            raise ValueError('converted sample count mismatch')
        packs.append(dict(summary, actions=dict(counts), changed_rows=changed,
            diagnostic_second_pass_changes=second_pass, converted_part_sha256s=hashes))
    return {'candidate_sha256': candidate_sha256, 'packs': packs,
        'input_rows': sum(p['input_rows'] for p in packs),
        'remote_bytes_read': sum(p['remote_bytes_read'] for p in packs),
        'diagnostic_second_pass_changes': sum(p['diagnostic_second_pass_changes'] for p in packs),
        'gold_harm_status': 'NOT_ESTABLISHED', 'training_admission': 'BLOCKED',
        'note': 'Bounded seeded strata, with explicit sole-group mode for literate Agda; no uniform whole-source or privacy-completeness claim.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cached-pilots', type=Path)
    parser.add_argument('--discovery', type=Path)
    args = parser.parse_args()
    summary = run(args.out, cached_pilots=args.cached_pilots, discovery=args.discovery)
    print(json.dumps(summary, sort_keys=True))
    if summary['experimental_verification'] != 'PASS':
        raise SystemExit(1)
