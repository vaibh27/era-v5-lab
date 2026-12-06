"""B2 diagnostic-only comparison of pinned math cleaner profiles. No cleaned data is written."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import sys
import time
import types
import unicodedata as ud
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MEGA, FINE = 'math-megamath', 'math-finemath'
PACK = 'math-openwebmath'
HISTORICAL_PIN = 'b9e78f73ec5b4a892d978e7bfc1759fa05e9386054a626e5645e6dce49b58d10'
# Approved v1.2 baseline adopted upstream in #1154. Historical artifacts retain their own pins.
PIN = 'd2fc1ee5182a92e124e340a35e6dac136f46a35211a3090a0a558c35be11e6b0'
MANIFEST_PIN = '143a2cb376ccba43ce30ac22b19829c4941715c0a1982b18854684b7121557e1'


class TrialError(ValueError):
    pass


def need(condition, message):
    if not condition:
        raise TrialError(message)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load_cleaner(path, pin=PIN):
    raw = Path(path).read_bytes()
    need(hashlib.sha256(raw).hexdigest() == pin, 'cleaner hash mismatch; use approved revision')
    mod = types.ModuleType('b2_diagnostic_cleaner')
    mod.__file__ = str(path)
    exec(compile(raw, str(path), 'exec'), mod.__dict__)
    return mod


def profiles(cleaner):
    need(all(cleaner._FAMILY.get(p) == 'math' for p in (MEGA, FINE)), 'unexpected math dispatch')
    need(PACK not in cleaner._FAMILY, 'new pack already dispatched: review trial design')
    ordered = list(cleaner._PIPELINES['math']) + [cleaner._shared_f1_rule]
    ids = [cleaner._ID[f] for f in ordered]
    need(len(set(ids)) == len(ids), 'duplicate rule IDs')
    mega = [f for f in ordered if MEGA in cleaner.SCOPE[cleaner._ID[f]]]
    fine = [f for f in ordered if FINE in cleaner.SCOPE[cleaner._ID[f]]]
    shared = [f for f in mega if f in fine]
    need(cleaner._shared_f1_rule in shared, 'shared F1 missing from math scopes')
    return {'shared': (MEGA, shared), 'megamath': (MEGA, mega), 'finemath': (FINE, fine)}


def run_rules(cleaner, doc, reference, rules, counts=None):
    # The reference pack is substituted ONLY in this in-memory diagnostic copy.
    # The actual candidate's pack ID and source files are never rewritten.
    d = dict(doc, pack_id=reference)
    initial = d['text']
    for factory in rules:
        rid = cleaner._ID[factory]
        need(reference in cleaner.SCOPE[rid], 'rule outside reference scope')
        try:
            action, text = factory()(d)
        except Exception as exc:
            raise TrialError(f'rule {rid} failed: {type(exc).__name__}; text suppressed') from None
        need(action in ('keep', 'fix', 'drop') and isinstance(text, str), f'invalid result from {rid}')
        if counts is not None:
            counts[rid][action] += 1
        if action == 'drop':
            return 'drop', initial
        d['text'] = text
    return ('fix' if d['text'] != initial else 'keep'), d['text']


def flags(before, after):
    # Conservative alerts, not semantic harm judgments. A dropped line can also
    # contain a marker; investigate any loss on retained docs manually.
    compat = Counter(c for c in before if ud.decomposition(c).startswith('<'))
    remaining = Counter(c for c in after if c in compat)
    return {'zwj_count_changed': before.count('\u200d') != after.count('\u200d'),
            'zwnj_count_changed': before.count('\u200c') != after.count('\u200c'),
            'compatibility_character_loss': bool(compat - remaining),
            'latex_backslash_count_changed': before.count('\\') != after.count('\\'),
            'non_nfc_output': not ud.is_normalized('NFC', after),
            'blank_retained_output': not after.strip()}


def gold_ids(path):
    if path is None:
        return set()
    with Path(path).open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        need({'doc_id', 'reader_1', 'reader_2'} <= set(reader.fieldnames or []), 'gold needs doc_id,reader_1,reader_2')
        ids = set()
        for row in reader:
            ident = row['doc_id']
            a, b = row['reader_1'].strip(), row['reader_2'].strip()
            need(a and b and a != b and ident and ident not in ids, 'gold needs two distinct reader identifiers and unique IDs')
            ids.add(ident)
    need(ids, 'empty gold is not testable; omit --gold if not available')
    return ids


def synthetic_f1_input():
    # Generate the synthetic fixture in memory; evidence records only its type
    # and character offsets, never the contact value or document text.
    prefix = 'The following equation is an example. Contact: '
    contact = '@'.join(('b2.audit.person', 'example.net'))
    return prefix + contact, {'type': 'EMAIL', 'start': len(prefix), 'end': len(prefix) + len(contact)}


def trial(cleaner, docs, gold=frozenset()):
    variants = profiles(cleaner)
    results = {}
    seen = set()
    # Verify candidate is not already silently mapped; report count only.
    for name, (ref, rules) in variants.items():
        results[name] = {'reference_pack': ref, 'rule_ids': [cleaner._ID[f] for f in rules],
                         'rules': {cleaner._ID[f]: Counter() for f in rules}, 'actions': Counter(),
                         'retained_alerts': Counter(), 'second_pass_changes': 0, 'gold_changed': 0,
                         'gold_per_rule_changed': Counter(), 'reference_equivalence_mismatches': 0,
                         'elapsed_seconds': 0.0}
    differences = Counter()
    candidate_dispatch_changes = 0
    for doc in docs:
        ident = doc['doc_id']
        need(isinstance(ident, str) and ident and ident not in seen, 'missing/duplicate doc_id')
        seen.add(ident)
        text = doc['text']
        need(doc['pack_id'] == PACK and doc['lang_label'] == 'en' and isinstance(text, str)
             and ud.is_normalized('NFC', text), 'wrong candidate pack/language/text or non-NFC input')
        if cleaner.clean(dict(doc)) != ('keep', text):
            candidate_dispatch_changes += 1
        outputs = {}
        for name, (ref, rules) in variants.items():
            r = results[name]
            t0 = time.perf_counter()
            action, out = run_rules(cleaner, doc, ref, rules, r['rules'])
            r['elapsed_seconds'] += time.perf_counter() - t0
            outputs[name] = (action, out)
            r['actions'][action] += 1
            if name != 'shared' and (action, out) != cleaner.clean(dict(doc, pack_id=ref)):
                r['reference_equivalence_mismatches'] += 1
            if action != 'drop':
                r['retained_alerts'].update({key: 1 for key, hit in flags(text, out).items() if hit})
                second = run_rules(cleaner, dict(doc, text=out), ref, rules)
                if second != ('keep', out):
                    r['second_pass_changes'] += 1
            if ident in gold:
                if action != 'keep' or out != text:
                    r['gold_changed'] += 1
                # Independent per-rule harm, not just sequential action counts.
                for f in rules:
                    if run_rules(cleaner, doc, ref, [f]) != ('keep', text):
                        r['gold_per_rule_changed'][cleaner._ID[f]] += 1
        for a, b in [('shared', 'megamath'), ('shared', 'finemath'), ('megamath', 'finemath')]:
            differences[f'{a}_vs_{b}'] += int(outputs[a] != outputs[b])
    need(seen and gold <= seen, 'empty sample or gold IDs missing from sample')
    n = len(seen)
    for r in results.values():
        r['rows_per_second_first_pass'] = n / r['elapsed_seconds'] if r['elapsed_seconds'] else None
        r['rules'] = {rid: {a: counts[a] for a in ('keep', 'fix', 'drop')} for rid, counts in r['rules'].items()}
        r['actions'] = {a: r['actions'][a] for a in ('keep', 'fix', 'drop')}
        r['gold_n'] = len(gold)
        # Existing lab threshold: max(1 doc, 1% of gold); report raw counts too.
        threshold = max(1, len(gold) / 100)
        r['gold_harm_status'] = ('NOT_TESTABLE' if not gold else
            'PASS' if r['gold_changed'] <= threshold else 'FAIL')
        r['gold_rule_status'] = {rid: ('NOT_TESTABLE' if not gold else
            'PASS' if r['gold_per_rule_changed'][rid] <= threshold else 'FAIL') for rid in r['rule_ids']}
        r['gold_per_rule_changed'] = {rid: r['gold_per_rule_changed'][rid] for rid in r['rule_ids']}
    probe = {}
    fake, span = synthetic_f1_input()
    for ref in (MEGA, FINE):
        action, out = run_rules(cleaner, {'doc_id': 'synthetic-f1', 'pack_id': PACK, 'lang_label': 'en', 'text': fake}, ref, [cleaner._shared_f1_rule])
        probe[ref] = {'action': action, 'span': dict(span), 'email_placeholder_present': '<EMAIL>' in out,
                      'synthetic_address_removed_or_dropped': action == 'drop' or fake[span['start']:span['end']] not in out}
    unicode_probe = {}
    synthetic = 'A worked example: x² + y² = z²; \\alpha; ﬁ; Ａ; ①. Joiners: a\u200db\u200cc.'
    for name, (ref, rules) in variants.items():
        action, out = run_rules(cleaner, {'doc_id': 'synthetic-unicode', 'pack_id': PACK, 'lang_label': 'en', 'text': synthetic}, ref, rules)
        unicode_probe[name] = {'action': action, 'retained_alerts': flags(synthetic, out) if action != 'drop' else None}
    return {'synthetic_unicode_probe': unicode_probe, 'synthetic_f1_probe': probe, 'sample_rows': n, 'candidate_pack': PACK, 'candidate_dispatch_changes': candidate_dispatch_changes,
            'profiles': results, 'profile_output_differences': differences,
            'diagnostic_only': True, 'production_ready': False,
            'gold_note': 'Caller attests both named readers marked each listed doc clean; no automatic gold selection.'}


def read_verified(root, pin):
    import pyarrow.parquet as pq
    sys.path.insert(0, str(ROOT.parent / 'pipeline'))
    import clean_manifest
    path = root / 'manifest.json'
    # Fixed pilot shape, independent committed manifest pin, not a self-hash check.
    m = clean_manifest.validate(path, pin, {'train': 4})
    need(m['total_docs'] == 1000, 'expected 1,000 pilot rows')
    for item in m['shards']:
        need(item['pack_id'] == PACK and item['rows'] == 250, 'unexpected pilot part')
        p = root / item['path']
        need(p.resolve().is_relative_to(root.resolve()) and p.is_file() and p.stat().st_size == item['bytes']
             and sha(p) == item['sha256'], 'pilot part missing or hash/size mismatch')
        with pq.ParquetFile(p) as pf:
            need(pf.metadata.num_rows == item['rows'], 'Parquet row mismatch')
            cols = ['doc_id', 'pack_id', 'text', 'lang_label']
            need(set(cols) <= set(pf.schema_arrow.names), 'pilot columns missing')
            for batch in pf.iter_batches(batch_size=128, columns=cols):
                yield from batch.to_pylist()
        need(sha(p) == item['sha256'], 'pilot part changed during audit')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot', type=Path, required=True)
    p.add_argument('--cleaner', type=Path, default=ROOT.parent / 'spec_v1_1/clean.py')
    p.add_argument('--cleaner-sha256', choices=(PIN, HISTORICAL_PIN), default=PIN,
                   help='explicit approved baseline; historical replay requires matching cleaner bytes')
    p.add_argument('--gold', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    try:
        need(not args.out.exists(), 'refusing to overwrite evidence')
        cleaner = load_cleaner(args.cleaner, args.cleaner_sha256)
        report = trial(cleaner, read_verified(args.pilot, MANIFEST_PIN), gold_ids(args.gold))
        report.update(cleaner_sha256=args.cleaner_sha256, manifest_sha256=MANIFEST_PIN,
                      manifest_validation='PASS', part_hash_validation='PASS',
                      gold_sha256=sha(args.gold) if args.gold else None,
                      timing_scope='first diagnostic profile pass only; excludes manifest, second pass and comparisons')
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('x', encoding='utf-8') as f:
            json.dump(report, f, indent=2, sort_keys=True)
            f.write('\n')
        print(json.dumps({name: {'actions': r['actions'], 'idempotence_changes': r['second_pass_changes'],
                                'gold_harm_status': r['gold_harm_status'], 'alerts': r['retained_alerts'],
                                'reference_equivalence_mismatches': r['reference_equivalence_mismatches']}
                          for name, r in report['profiles'].items()}, indent=2))
    except Exception as exc:
        # Some Arrow/cleaner exceptions may contain source text; suppress unexpected messages.
        if isinstance(exc, TrialError):
            p.exit(2, f'B2 trial: {exc}\n')
        p.exit(2, f'B2 trial failed: {type(exc).__name__}; details suppressed\n')


if __name__ == '__main__':
    main()
