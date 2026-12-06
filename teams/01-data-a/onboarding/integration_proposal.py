"""Build a standalone, unadopted cleaner proposal from explicitly scoped B2 routes.

The default selects only applicable unanimous proceed votes with executed pilots.
Extra hypothesis packs are opt-in experiments, never final reviewer decisions.
No production cleaner, scope, pack table or configuration is written.
"""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

import batch_onboarding as batch
import cleaning_decisions
from cleaning_trial import PIN, HISTORICAL_PIN, load_cleaner
import onboarding as b2
from output_safety import protect_raw_directory
from review_import import DEFAULT_LEDGER, subject, load_ledger
from source_profiles import Profile

ROOT = Path(__file__).resolve().parent
CLEAN = ROOT.parent / 'spec_v1_1/clean.py'
R6_CLEAN = ROOT.parent / 'spec_v1_3/clean.py'
R6_PIN = '5136c82d1fdd663fcbe40dea96f7fa641acde2c9b45df4e9107fc5ed22d9a45a'
MARKUP_SYNTAXES = ('html', 'literate-agda', 'literate-coffeescript', 'literate-haskell',
                   'markdown', 'restructuredtext', 'rmarkdown', 'tex')
LOGIN_SYNTAXES = ('awk', 'batchfile', 'cmake', 'dockerfile', 'makefile', 'powershell', 'shell', 'tcsh')
# Agreed change requests beyond starcoderdata other languages. Notebooks and
# issues keep email-only privacy with login preservation (upstream already
# masked their emails/IPs/keys); OPC web pages about code take the prose path.
NOTEBOOK_ISSUE_PACKS = {
    'b2-starcoderdata-jupyter-jupyter-scripts-dedup-filtered-julia': 'notebook',
    'b2-starcoderdata-jupyter-jupyter-scripts-dedup-filtered-python': 'notebook',
    'b2-starcoderdata-jupyter-jupyter-scripts-dedup-filtered-r': 'notebook',
    'b2-starcoderdata-jupyter-jupyter-structured-clean-dedup': 'notebook',
    'b2-starcoder2data-extras-issues-kaggle-kaggle': 'notebook',
    'b2-starcoderdata-github-issues': 'issues',
    'b2-starcoder2data-extras-issues-kaggle-issues': 'issues',
    'b2-issues-kaggle-notebooks-issues': 'issues',
    'b2-the-stack-github-issues': 'issues',
}
WEB_CODE_PACKS = {'b2-opc-fineweb-code-corpus': 'markdown'}  # ponytail: markdown spans cover fenced/inline/indented code
EXPERIMENT_PACKS = {**{'b2-starcoderdata-other-languages-' + syntax: syntax
                       for syntax in MARKUP_SYNTAXES + LOGIN_SYNTAXES},
                    **WEB_CODE_PACKS, **NOTEBOOK_ISSUE_PACKS}

# Appended to a verified copy of the pinned cleaner. All original packs still
# use its original entry point; new routes use actual IDs, never reference IDs.
EXTENSION = '''

# B2 EXPERIMENTAL PROPOSAL ONLY. No source acceptance or cleaner adoption.
_B2_PROPOSAL_ONLY = True
_B2_ROUTES = __ROUTES__
_B2_BASE_CLEAN = clean
_B2_BASE_SHARED_FACTORY = _shared_f1_rule

@cache
def _b2_blank_rule():
    def rule(doc):
__BLANK_REASON__        return ('keep' if doc['text'].strip() else 'drop', doc['text'])
    return rule

@cache
def _shared_f1_rule():
    original = _B2_BASE_SHARED_FACTORY()
    def rule(doc):
        route = _B2_ROUTES.get(doc.get('pack_id'))
        if route is None:
            return original(doc)
        text = doc['text']
        if route['f1_path'] == 'prose':
            out = _f1_prose(text)
            if isinstance(out, tuple):
                return ('drop', text)
            return ('fix' if out != text else 'keep', out)
        if route['f1_path'] == 'email_only':
            out = _f1_emails_only(text)
            return ('fix' if out != text else 'keep', out)
__EXPERIMENTAL_F1__        if route['f1_path'] == 'code_parser':
            return original(dict(doc, lang_label=route['parser_label']))
        return original(doc)
    return rule

__EXPERIMENTAL_RULES___RULE['f1_rule.py'] = _shared_f1_rule
_ID[_shared_f1_rule] = 'f1_rule.py'
_RULE['B2-PROPOSAL-BLANK-001'] = _b2_blank_rule
_ID[_b2_blank_rule] = 'B2-PROPOSAL-BLANK-001'
SCOPE['B2-PROPOSAL-BLANK-001'] = frozenset(_B2_ROUTES)
for _pack, _route in _B2_ROUTES.items():
    for _rid in _route['rule_ids']:
        SCOPE[_rid] = SCOPE[_rid] | frozenset({_pack})
    _FAMILY[_pack] = _route['family']

def clean(doc):
    route = _B2_ROUTES.get(doc.get('pack_id'))
    if route is None:
        return _B2_BASE_CLEAN(doc)
    return _run(doc, _b2_blank_rule, *(_RULE[rid] for rid in route['rule_ids']))
'''

EXPERIMENTAL_F1 = '''        if route['f1_path'] == 'email_login_safe':
            def work():
                out = _b2_safe_emails(_b2_entity_emails(text, _f1_emails_only), _f1_emails_only)
                return ('fix' if out != text else 'keep', out)
            return _b2_guarded(doc, work)
        if route['f1_path'] == 'markup_prose':
            def work_markup():
                action, out = _b2_markup_clean(dict(doc, text=_b2_entity_emails(text, _f1_emails_only)),
                                               _f1_prose, _f1_emails_only, original, route['syntax'])
                return (action, out) if action == 'drop' else ('fix' if out != text else 'keep', out)
            return _b2_guarded(doc, work_markup)
'''
BLANK_REASON = '''        if not doc['text'].strip():
            B2_DROPS.record(doc, 'blank-text')
'''
EXPERIMENTAL_RULES = '''@cache
def _b2_url_credential_rule():
    def rule(doc):
        out = _b2_url_credentials(doc['text'])
        return ('fix' if out != doc['text'] else 'keep', out)
    return rule

_RULE['B2-PROPOSAL-URL-CREDENTIAL-001'] = _b2_url_credential_rule
_ID[_b2_url_credential_rule] = 'B2-PROPOSAL-URL-CREDENTIAL-001'
SCOPE['B2-PROPOSAL-URL-CREDENTIAL-001'] = frozenset()

@cache
def _b2_cli_credential_rule():
    def rule(doc):
        out = _b2_cli_credentials(doc['text'])
        return ('fix' if out != doc['text'] else 'keep', out)
    return rule

_RULE['B2-PROPOSAL-CLI-CREDENTIAL-001'] = _b2_cli_credential_rule
_ID[_b2_cli_credential_rule] = 'B2-PROPOSAL-CLI-CREDENTIAL-001'
SCOPE['B2-PROPOSAL-CLI-CREDENTIAL-001'] = frozenset()
'''


def route_for(row, cleaner):
    if not row['metadata_complete']:
        return None
    if experiment := row.get('privacy_experiment'):
        return {'f1_path': experiment['mode'], 'syntax': experiment['syntax'],
                'parser_label': None, 'family': 'sci' if experiment['mode'] == 'markup_prose' else 'code',
                'rule_ids': ['B2-PROPOSAL-URL-CREDENTIAL-001', 'B2-PROPOSAL-CLI-CREDENTIAL-001', 'f1_rule.py'],
                'blank_policy': 'drop; proposed, not adopted'}
    profile = Profile(row['proposed_profile'], cleaner, privacy=row['privacy_reference'])
    rules = [rid for rid, _, _ in profile.rules]
    if not rules or len(rules) != len(set(rules)):
        raise ValueError('proposal requires nonempty unique production rules')
    privacy = row['privacy_reference']
    if privacy:
        ref = privacy['reference_pack']
        path = ('code_parser' if ref.startswith('code-') else
                'email_only' if ref == 'cadj-commits' else 'prose')
        family = cleaner._FAMILY.get(ref, 'sci' if path == 'prose' else 'code')
    else:
        path = 'prose' if row['proposed_profile'] == 'math-shared-v1' else 'english'
        family = 'math' if path == 'prose' else 'english'
    return {'f1_path': path, 'parser_label': privacy['lang_label'] if privacy else None,
            'family': family, 'rule_ids': rules, 'blank_policy': 'drop; proposed, not adopted'}


def prepare(output, *, reviews=DEFAULT_LEDGER, hypothesis_packs=(), login_markup_experiments=False, r6=False):
    output = Path(output)
    if output.exists():
        raise ValueError('use a fresh integration proposal directory')
    if not output.resolve().is_relative_to((Path.cwd() / 'out').resolve()):
        raise ValueError('experimental cleaner must stay under local out/')
    baseline_path, baseline_pin = (R6_CLEAN, R6_PIN) if r6 else (CLEAN, PIN)
    cleaner = load_cleaner(baseline_path, baseline_pin)
    # Explicit B2 routes invoke _run rather than base clean(), so include the
    # R6 shared cards in their route and extend their scope via EXTENSION.
    shared_ids = [cleaner._ID[rule] for rule in cleaner._SHARED] if r6 else []
    rows = deepcopy(cleaning_decisions.decisions(reviews=reviews))
    review_ledger = load_ledger(reviews)
    historical_reviews = {p['pack_id']: p for p in review_ledger['packs']}
    experiments = set(EXPERIMENT_PACKS) if login_markup_experiments else set()
    hypotheses = set(hypothesis_packs)
    if len(hypotheses) != len(hypothesis_packs) or not hypotheses <= {r['pack_id'] for r in rows}:
        raise ValueError('duplicate or unknown hypothesis pack')
    routes, proposals = {}, []
    for row in rows:
        experimental = row['pack_id'] in experiments
        if experimental:
            # Opt-in experiments may use the original change requests as context.
            # They never inherit their applicability or become consensus selections.
            historical_context = (review_ledger['cleaner_sha256'] == HISTORICAL_PIN
                and subject(row, HISTORICAL_PIN) == historical_reviews[row['pack_id']]['subject_sha256'])
            if (row['review_agreement'] != 'AGREEMENT'
                    or not (row['review_subject_matches'] or historical_context)
                    or any(v['disposition'] != 'CHANGES_NEEDED' for v in row['review_votes'])):
                raise ValueError('profile experiment requires matching agreed change requests')
            syntax = EXPERIMENT_PACKS[row['pack_id']]
            mode = 'markup_prose' if syntax in MARKUP_SYNTAXES else 'email_login_safe'
            row['privacy_experiment'] = {'mode': mode, 'syntax': syntax,
                                        'url_password_policy': 'mask; proposed, not adopted'}
            row['previous_profile'] = row['proposed_profile']
            row['previous_privacy_reference'] = row['privacy_reference']
            row['proposed_profile'] = 'markup-prose-login-v1' if mode == 'markup_prose' else 'email-login-safe-v1'
            row['coverage_limit'] = ('prose F1 outside recognised markup; supported code parsers; '
                'math and unknown code email-only; HTML entities/attributes and gold pending'
                if mode == 'markup_prose' else
                'email-only with bounded login preservation and URL-password masking; phone/address and secret-rule coverage pending')
            reference = 'sci-finepdfs' if mode == 'markup_prose' else 'cadj-commits'
            row['privacy_reference'] = {'reference_pack': reference, 'lang_label': 'en',
                'coverage': row['coverage_limit'], 'transfer_status': 'changed experimental profile; review pending'}
            row['reference_packs'] = [reference]
            row['proposed_rule_ids'] = ['B2-NFC-001', 'B2-BLANK-001', 'B2-PROPOSAL-URL-CREDENTIAL-001',
                                        'B2-PROPOSAL-CLI-CREDENTIAL-001', 'f1_rule.py']
            row['review_subject_matches'] = False
            row['review_status'] = 'REVIEW_SUBJECT_CHANGED'
            row['review_votes'] = [dict(v, applicable=False) for v in row['review_votes']]
            row['admission_blockers'].extend(['review changed experimental profile',
                'representative sampling and segmented privacy harm', 'cleaner-owner login and URL-password policy'])
        route = route_for(row, cleaner)
        if r6 and row['review_subject_matches']:
            # These votes were evaluated against the v1.2 decision baseline.
            row['review_subject_matches'] = False
            row['review_status'] = 'REVIEW_SUBJECT_CHANGED'
            row['review_votes'] = [dict(v, applicable=False) for v in row['review_votes']]
        consensus = (row.get('review_subject_matches') is True
            and row.get('review_agreement') == 'AGREEMENT'
            and len(row.get('review_votes', [])) == len(row['per_pack_reviewers'])
            and all(v['applicable'] and v['disposition'] == 'PROCEED_TO_INTEGRATION_CANDIDATE'
                    for v in row['review_votes'])
            and row['historical_execution_status'] == 'executed_candidate')
        explicit = row['pack_id'] in hypotheses or experimental
        if explicit and route is None:
            raise ValueError('hypothesis cannot override unresolved metadata')
        selected = route is not None and (consensus or explicit)
        if selected:
            if r6:
                route['rule_ids'] = [rid for rid in route['rule_ids'] if rid not in shared_ids] + shared_ids
                row['proposed_rule_ids'] = [rid for rid in row['proposed_rule_ids'] if rid not in shared_ids] + shared_ids
            routes[row['pack_id']] = route
        proposals.append({'pack_id': row['pack_id'], 'selected': selected,
            'selection': 'EXPLICIT_PROFILE_EXPERIMENT' if experimental else
                         'EXPLICIT_HYPOTHESIS' if explicit and not consensus else
                         'UNANIMOUS_PROFILE_PROPOSAL' if selected else 'WITHHELD',
            'review_agreement': row.get('review_agreement'),
            'review_subject_matches': row.get('review_subject_matches'),
            'historical_execution_status': row['historical_execution_status'],
            'route': route, 'review_disposition': 'PENDING',
            'approval_status': 'PENDING', 'training_admission': 'BLOCKED'})
    if not routes:
        raise ValueError('no explicitly scoped proposal routes selected')
    protect_raw_directory(output)
    helpers = (ROOT / 'candidate_privacy.py').read_text(encoding='utf-8') if experiments else ''
    extension = (EXTENSION.replace('__ROUTES__', repr(dict(sorted(routes.items()))))
        .replace('__BLANK_REASON__', BLANK_REASON if experiments else '')
        .replace('__EXPERIMENTAL_F1__', EXPERIMENTAL_F1 if experiments else '')
        .replace('__EXPERIMENTAL_RULES__', EXPERIMENTAL_RULES if experiments else ''))
    code = baseline_path.read_text(encoding='utf-8') + ('\n' + helpers if helpers else '') + extension
    candidate = output / 'candidate_clean.py'
    candidate.write_text(code, encoding='utf-8')
    # Byte/hash verification and real entry-point execution happen again in the
    # dispatch runner. This compile check never writes to the production module.
    compile(code, str(candidate), 'exec')
    proposal = {'schema_version': 1, 'production_base_sha256': baseline_pin,
        'candidate_sha256': b2.sha256(candidate), 'builder_sha256': b2.sha256(Path(__file__)),
        'review_ledger_sha256': b2.sha256(reviews), 'selected_packs': sorted(routes),
        'selected_rows': len(routes), 'withheld_rows': len(rows) - len(routes),
        'f1_paths': dict(Counter(r['f1_path'] for r in routes.values())),
        'packs': proposals, 'approval_status': 'PENDING', 'training_admission': 'BLOCKED',
        'production_ready': False,
        'limitations': ['proposal votes are not gold/harm or adoption approval',
                       ('R6 shared rules do not resolve source-specific profile review' if r6 else
                        'secret-rule coverage and disputed profile changes are not resolved'),
                       'blank drop and internal F1 routing require cleaner-owner review',
                       'converter NFC is assumed; no cleaner NFC rule is added']}
    if experiments:
        proposal['privacy_experiment_rows'] = len(experiments)
        proposal['coverage_limits'] = [
            'Only recognised command targets and connection schemes are protected; uncommon shell syntax needs review.',
            'URL-password masking is a narrow proposal, not the full secret-rule suite.',
            'Math and unsupported embedded code receive email-only privacy; phone/address coverage there is unproven.',
            'HTML entities, attributes, malformed markup, and prose drop policy need source gold/harm.',
            'Pinned prose label coverage is inherited; some address-label variants remain unmasked.',
            'Notebook/issue logins in keyword arguments (host=, username=) or argv lists with nested quotes stay email-only.',
            'The four GitHub-issues packs overlap; choosing one is a dedup decision outside this proposal.',
            'No representative source sampling or profile approval is implied by synthetic controls.']
        # Separate expectations use pinned rule implementations, not this
        # generated cleaner. Original review subjects and ledger stay untouched.
        batch.save_json(output / 'experimental_decisions.json', {
            'cleaner_sha256': baseline_pin, 'candidate_only': True, 'packs': rows})
    batch.save_json(output / 'proposal.json', proposal)
    return proposal


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reviews', type=Path, default=DEFAULT_LEDGER)
    parser.add_argument('--hypothesis-pack', action='append', default=[],
                        help='Explicit experimental route; does not override metadata or approve a profile')
    parser.add_argument('--login-markup-experiments', action='store_true',
                        help='Opt in the agreed shell/build, prose/markup, OPC web-code, notebook and issues profile experiments')
    parser.add_argument('--r6', action='store_true', help='Build an experimental candidate from the pinned v1.3 cleaner')
    args = parser.parse_args()
    result = prepare(args.out, reviews=args.reviews, hypothesis_packs=args.hypothesis_pack,
                     login_markup_experiments=args.login_markup_experiments, r6=args.r6)
    print(json.dumps({k: result[k] for k in ('selected_rows', 'withheld_rows', 'f1_paths',
                                           'candidate_sha256', 'approval_status')}))
