"""Executable candidate profiles, separate from the approved production cleaner."""
from collections import Counter
import unicodedata

from cleaning_trial import FINE, MEGA, flags

PROFILE_NOTES = {
    'preserve-f1-v2': 'NFC + blank guard + shared F1 with explicit reference scope. '
                      'Unsupported code and mixed content use a proposed email-only commits transfer; '
                      'phone/address coverage and gold/harm approval remain pending.',
    'preserve-v1': 'NFC only; drop blank text; preserve code, IR, markup, indentation and joiners. '
                   'Source-specific disease rules and privacy coverage remain under review.',
    'math-shared-v1': 'NFC + blank guard + intersection of both pinned math scopes, including F1. '
                      'Source-specific MegaMath/FineMath rules excluded; transfer approval pending.',
    'nemotron-sft-math-v4-v1': 'Nemotron-SFT-Math-v4 reasoning candidate: shared math rules including F1, '
                              'except DA-C8-002. Structured model reasoning is not web extraction; '
                              'long arithmetic expressions are preserved. Source-specific candidate only.',
    'english-shared-v1': 'NFC + blank guard + intersection of all three pinned English scopes, including F1. '
                         'Transfer approval and source-specific disease review pending.',
}


def profile_for_decision(decision, cleaner):
    if decision.get('privacy_experiment'):
        from candidate_privacy import ExperimentalProfile
        return ExperimentalProfile(decision['privacy_experiment'], cleaner)
    return Profile(decision['proposed_profile'], cleaner, privacy=decision['privacy_reference'])


def privacy_reference(metadata):
    """Choose only scopes present in the pinned cleaner; never guess a parser."""
    lane, language = metadata['lane'], metadata['language'].lower()
    code = {'cpp': ('code-cpp', 'cpp'), 'c++': ('code-cpp', 'cpp'),
            'go': ('code-go', 'go'), 'java': ('code-java', 'java'),
            'javascript': ('code-js-ts', 'javascript'), 'js': ('code-js-ts', 'javascript'),
            'typescript': ('code-js-ts', 'typescript'), 'ts': ('code-js-ts', 'typescript'),
            'python': ('code-python', 'python'), 'rust': ('code-rust', 'rust')}
    if lane in ('code', 'math') and language in code:
        reference, parser = code[language]
        return {'reference_pack': reference, 'lang_label': parser,
                'coverage': 'reference code parser; comments and strings',
                'transfer_status': 'candidate transfer; approval pending'}
    if lane == 'science':
        return {'reference_pack': 'sci-finepdfs', 'lang_label': 'en',
                'coverage': 'reference prose privacy',
                'transfer_status': 'candidate transfer; approval pending'}
    if lane not in ('code', 'code-adjacent', 'math'):
        raise ValueError('preservation F1 requires an explicit supported lane')
    return {'reference_pack': 'cadj-commits', 'lang_label': 'en',
            'coverage': 'email only; no phone/address masking or document drops',
            'transfer_status': 'proposed commits transfer; reference lacks this language/content coverage'}


class Profile:
    def __init__(self, name, cleaner, *, privacy=None):
        if name not in PROFILE_NOTES:
            raise ValueError('unknown cleaning profile')
        self.name, self.cleaner, self.rules = name, cleaner, []
        self.privacy = privacy
        if name == 'preserve-f1-v2':
            if not privacy or privacy['reference_pack'] not in {
                    'code-cpp', 'code-go', 'code-java', 'code-js-ts', 'code-python',
                    'code-rust', 'cadj-commits', 'sci-finepdfs'}:
                raise ValueError('preservation F1 requires an explicit reference pack')
            valid_labels = {
                'code-cpp': {'cpp'}, 'code-go': {'go'}, 'code-java': {'java'},
                'code-js-ts': {'javascript', 'typescript'}, 'code-python': {'python'},
                'code-rust': {'rust'}, 'cadj-commits': {'en'}, 'sci-finepdfs': {'en'}}
            if privacy.get('lang_label') not in valid_labels[privacy['reference_pack']]:
                raise ValueError('privacy reference/parser mismatch')
            rid = cleaner._ID[cleaner._shared_f1_rule]
            if privacy['reference_pack'] not in cleaner.SCOPE[rid]:
                raise ValueError('privacy reference outside pinned F1 scope')
            self.rules.append((rid, cleaner._shared_f1_rule(), privacy['reference_pack']))
        if name in ('math-shared-v1', 'nemotron-sft-math-v4-v1'):
            family, references = 'math', [MEGA, FINE]
        elif name == 'english-shared-v1':
            family, references = 'english', ['en-dclm', 'en-fineweb-edu', 'en-nemotroncc']
        else:
            family, references = None, []
        if family:
            for factory in (*cleaner._PIPELINES[family], cleaner._shared_f1_rule):
                rid = cleaner._ID[factory]
                if name == 'nemotron-sft-math-v4-v1' and rid == 'DA-C8-002':
                    continue
                if all(ref in cleaner.SCOPE[rid] for ref in references):
                    self.rules.append((rid, factory(), references[0]))
        self.rule_ids = ['B2-NFC-001', 'B2-BLANK-001'] + [x[0] for x in self.rules]
        self.counts = {rid: Counter() for rid in self.rule_ids}

    def clean(self, doc, *, count=True):
        """Candidate IDs remain intact; reference IDs exist only inside rule adapters."""
        if self.name == 'nemotron-sft-math-v4-v1' and doc.get('pack_id') != 'b2-nemotron-sft-math-v4':
            raise ValueError('Nemotron reasoning profile requires its exact candidate pack')
        initial = doc['text']
        text = unicodedata.normalize('NFC', initial)
        if count:
            self.counts['B2-NFC-001']['fix' if text != initial else 'keep'] += 1
            self.counts['B2-BLANK-001']['keep' if text.strip() else 'drop'] += 1
        if not text.strip():
            return 'drop', text
        for rid, function, reference in self.rules:
            # Factories have internal pack guards. This explicit adapter is a
            # diagnostic transfer, not a production SCOPE mutation or approval.
            try:
                adapted = dict(doc, text=text, pack_id=reference)
                if self.name == 'preserve-f1-v2':
                    adapted['lang_label'] = self.privacy['lang_label']
                action, output = function(adapted)
            except Exception as exc:
                raise ValueError(f'{rid}: {type(exc).__name__}; source text suppressed') from None
            if action not in ('keep', 'fix', 'drop') or not isinstance(output, str):
                raise ValueError(f'invalid result from {rid}')
            if action == 'keep' and output != text:
                raise ValueError(f'{rid}: keep action changed text')
            if count:
                self.counts[rid][action] += 1
            text = output
            if action == 'drop':
                return 'drop', text
        return ('keep' if text == initial else 'fix'), text

    def run(self, docs):
        retained, actions, alerts, traces = [], Counter(), Counter(), []
        for doc in docs:
            action, text = self.clean(doc)
            actions[action] += 1
            if action == 'drop':
                continue
            hits = [key for key, value in flags(doc['text'], text).items() if value]
            alerts.update(hits)
            second = self.clean(dict(doc, text=text), count=False)
            if second != ('keep', text):
                hits.append('second_pass_changed')
            if hits:
                traces.append({'doc_id': doc['doc_id'], 'alerts': hits})
            retained.append(dict(doc, text=text))
        return retained, {
            'profile': self.name, 'notes': PROFILE_NOTES[self.name],
            'privacy_reference': self.privacy,
            'rule_ids': self.rule_ids,
            'rule_actions': {rid: {a: self.counts[rid][a] for a in ('keep', 'fix', 'drop')}
                             for rid in self.rule_ids},
            'actions': {a: actions[a] for a in ('keep', 'fix', 'drop')},
            'retained_alerts': dict(alerts), 'alert_trace': traces,
            'second_pass_changes': sum('second_pass_changed' in x['alerts'] for x in traces),
            'gold_harm_status': 'NOT_TESTABLE', 'approved': False,
            'execution_mode': 'candidate profile with explicit reference-rule adapters',
            'timing_note': 'Second pass is diagnostic only; output is written from first pass.',
        }
