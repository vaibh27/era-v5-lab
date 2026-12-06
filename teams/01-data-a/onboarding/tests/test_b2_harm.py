from contextlib import redirect_stderr
import csv
import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('b2_harm', ROOT / 'b2_harm.py')
b2_harm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b2_harm)
import integration_proposal  # noqa: E402  (b2_harm put B2 on sys.path)
import readiness_gate  # noqa: E402

EMAIL_ONLY = 'b2-starcoderdata-other-languages-ada'        # preserve-f1-v2, email-only via cadj-commits
MATH = 'b2-finemath-3plus'
MARKUP = 'b2-starcoderdata-other-languages-markdown'      # markup-prose-login-v1 experiment
ADDRESS = '@'.join(('jane.roe.84', 'b2-probe-mail.net'))  # made up; built at run time
PLAIN = 'The function returns the sum of the two numbers.\nIt has no side effects.\n'
CONTACT = 'Maintained by Jane Roe <' + ADDRESS + '>.\nThe function returns the sum.\n'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class B2HarmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The candidate is the integration proposal's own cleaner, with routes for the two packs under test.
        cls.work = Path(tempfile.mkdtemp())
        cwd = Path.cwd()
        os.chdir(cls.work)
        try:
            proposal = integration_proposal.prepare(cls.work / 'out/proposal', hypothesis_packs=[EMAIL_ONLY, MATH],
                                                    login_markup_experiments=True)
        finally:
            os.chdir(cwd)
        cls.candidate = cls.work / 'out/proposal/candidate_clean.py'
        cls.candidate_sha = proposal['candidate_sha256']
        assert sha256(cls.candidate) == cls.candidate_sha
        # A candidate whose own entry point drops every document; its rules and routes are the real ones.
        cls.dropper = cls.work / 'dropper_clean.py'
        cls.dropper.write_text(cls.candidate.read_text(encoding='utf-8')
                               + "\n\ndef clean(doc):\n    return ('drop', doc['text'])\n", encoding='utf-8')

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def fixture(self, pack, texts, gold_ids):
        import pyarrow as pa
        import pyarrow.parquet as pq
        sample = self.tmp / 'sample' / 'train' / pack
        sample.mkdir(parents=True)
        ids = sorted(texts)
        pq.write_table(pa.table({'doc_id': ids, 'pack_id': [pack] * len(ids), 'text': [texts[i] for i in ids],
                                 'lang_label': ['en'] * len(ids)}), sample / 'part-000000.parquet')
        gold = self.tmp / f'{pack}_gold.csv'
        with gold.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(('doc_id', 'reader_1', 'reader_2'))
            writer.writerows((i, 'reader-a', 'reader-b') for i in gold_ids)
        return sample, gold

    def run_harm(self, pack, sample, gold, tier='T', authors='author-x', reviewers='reviewer-c,reviewer-d',
                 cleaner=None, extra=()):
        out = self.tmp / f'report-{tier}.json'
        out.unlink(missing_ok=True)
        cleaner = cleaner or self.candidate
        people = [*(('--authors', authors) if authors else ()), *(('--reviewers', reviewers) if reviewers else ())]
        code = b2_harm.main(['--tier', tier, '--pack', pack, '--sample', str(sample), '--gold', str(gold),
                             '--implementation-revision', 'rev-test', '--execution-request-sha256', '0' * 64,
                             '--cleaner', str(cleaner), '--cleaner-sha256', sha256(cleaner), *people,
                             '--out', str(out), *extra])
        report = json.loads(out.read_text(encoding='utf-8')) if out.exists() else None
        return code, report, out

    def test_pass_report_has_gate_fields_and_no_text(self):
        sample, gold = self.fixture(EMAIL_ONLY, {'g1': PLAIN, 'g2': CONTACT, 'g3': PLAIN, 'x1': CONTACT},
                                    ['g1', 'g2', 'g3'])
        code, report, out = self.run_harm(EMAIL_ONLY, sample, gold)
        self.assertEqual((code, report['result'], report['tier']), (0, 'PASS', 'T'))
        for key in ('gate', 'pack_id', 'implementation_revision', 'cleaner_sha256', 'execution_request_sha256',
                    'authors', 'reviewers'):
            self.assertIn(key, report)
        self.assertEqual((report['gate'], report['gold']['n'], report['limit_documents']), ('gold_harm', 3, 1))
        self.assertEqual((report['entry_point'], report['cleaner_sha256']), ('clean()', self.candidate_sha))
        self.assertEqual(report['overall']['gold_harm'], 'PENDING')
        self.assertEqual(report['whole_route']['affected_unique'], 1)
        self.assertEqual(report['second_pass']['changed'], 0)
        diagnostics = report['diagnostics']
        self.assertFalse(diagnostics['gating'])
        f1 = next(r for r in diagnostics['rules'] if r['rule'] == 'f1_rule.py')
        self.assertEqual((f1['changed'], f1['dropped']), (1, 0))
        self.assertEqual(diagnostics['differs_from_clean']['documents'], 0)
        raw = out.read_text(encoding='utf-8')
        self.assertNotIn(ADDRESS, raw)
        self.assertNotIn('Jane Roe', raw)

    def test_over_the_limit_fails(self):
        sample, gold = self.fixture(EMAIL_ONLY, {'g1': CONTACT, 'g2': CONTACT, 'g3': PLAIN}, ['g1', 'g2', 'g3'])
        code, report, _ = self.run_harm(EMAIL_ONLY, sample, gold)
        self.assertEqual((code, report['result']), (1, 'FAIL'))

    def test_experiment_route_is_tested_whole(self):
        sample, gold = self.fixture(MARKUP, {'g1': PLAIN, 'g2': PLAIN}, ['g1', 'g2'])
        code, report, _ = self.run_harm(MARKUP, sample, gold)
        self.assertEqual((code, report['route'], report['diagnostics']['rules']), (0, 'markup-prose-login-v1', []))

    def test_empty_gold_is_not_testable(self):
        sample, gold = self.fixture(EMAIL_ONLY, {'g1': PLAIN}, [])
        code, report, _ = self.run_harm(EMAIL_ONLY, sample, gold)
        self.assertEqual((code, report['result']), (2, 'NOT_TESTABLE'))

    def test_t_and_n_need_two_reviewers_who_are_not_authors(self):
        sample, gold = self.fixture(EMAIL_ONLY, {'g1': PLAIN}, ['g1'])
        for tier in ('T', 'N'):
            self.assertEqual(self.run_harm(EMAIL_ONLY, sample, gold, tier=tier, reviewers='reviewer-c')[0], 2)
            self.assertEqual(self.run_harm(EMAIL_ONLY, sample, gold, tier=tier, authors='reviewer-c')[0], 2)
            self.assertEqual(self.run_harm(EMAIL_ONLY, sample, gold, tier=tier, authors='', reviewers='')[0], 2)

    def test_gold_id_missing_from_sample_is_refused(self):
        sample, gold = self.fixture(EMAIL_ONLY, {'g1': PLAIN}, ['g1', 'g9'])
        self.assertEqual(self.run_harm(EMAIL_ONLY, sample, gold)[0], 2)

    def test_tier_r_runs_the_b2_route_on_reference_gold(self):
        # the sample and gold belong to the in-mix reference pack; the B2 pack's clean() runs on them
        sample, gold = self.fixture('cadj-commits', {'g1': PLAIN, 'g2': CONTACT, 'g3': PLAIN}, ['g1', 'g2', 'g3'])
        code, report, _ = self.run_harm(EMAIL_ONLY, sample, gold, tier='R', authors='', reviewers='',
                                        extra=('--reference-pack', 'cadj-commits'))
        self.assertEqual((code, report['result'], report['tier'], report['mode']),
                         (0, 'PASS', 'R', 'regression on cadj-commits gold'))
        [section] = report['references']
        self.assertEqual((section['reference_pack'], section['result']), ('cadj-commits', 'PASS'))
        # the R tier passed; gold/harm as a whole stays pending until the plan's second tier passes at the gate
        self.assertEqual(report['overall']['gold_harm'], 'PENDING')
        self.assertEqual(section['whole_route']['affected_unique'], 1)
        self.assertNotIn('reviewers', report)
        # without --reference-pack, documents of another pack are refused
        self.assertEqual(self.run_harm(EMAIL_ONLY, sample, gold)[0], 2)

    def test_tier_r_covers_every_reference_pack_and_passes_only_if_each_does(self):
        sample, gold = self.fixture('math-megamath', {'g1': PLAIN, 'g2': PLAIN}, ['g1', 'g2'])
        other, other_gold = self.fixture('math-finemath', {'h1': CONTACT, 'h2': CONTACT}, ['h1', 'h2'])
        code, report, _ = self.run_harm(MATH, sample, gold, tier='R', authors='', reviewers='', extra=(
            '--reference-pack', 'math-megamath', '--reference-pack', 'math-finemath',
            '--sample', str(other), '--gold', str(other_gold)))
        self.assertEqual((code, report['result']), (1, 'FAIL'))
        self.assertEqual([(s['reference_pack'], s['result']) for s in report['references']],
                         [('math-megamath', 'PASS'), ('math-finemath', 'FAIL')])
        # one sample and gold per reference pack, and no reference pack twice
        self.assertEqual(self.run_harm(MATH, sample, gold, tier='R', authors='', reviewers='', extra=(
            '--reference-pack', 'math-megamath', '--reference-pack', 'math-finemath'))[0], 2)
        self.assertEqual(self.run_harm(MATH, sample, gold, tier='R', authors='', reviewers='', extra=(
            '--reference-pack', 'math-megamath', '--reference-pack', 'math-megamath',
            '--sample', str(sample), '--gold', str(gold)))[0], 2)

    def test_tier_r_rejects_unrelated_and_missing_references(self):
        for pack, reference, reason in (
                (EMAIL_ONLY, 'code-python', 'unexpected: code-python'),
                (MATH, 'math-megamath', 'missing: math-finemath')):
            with self.subTest(pack=pack, reference=reference):
                sample, gold = self.fixture(reference, {'g1': PLAIN}, ['g1'])
                errors = io.StringIO()
                with redirect_stderr(errors):
                    code, report, out = self.run_harm(
                        pack, sample, gold, tier='R', authors='', reviewers='',
                        extra=('--reference-pack', reference))
                self.assertEqual((code, report), (2, None))
                self.assertFalse(out.exists())
                self.assertIn(reason, errors.getvalue())

    def test_pack_without_route_is_refused(self):
        sample, gold = self.fixture('b2-stack-edu', {'g1': PLAIN}, ['g1'])
        self.assertEqual(self.run_harm('b2-stack-edu', sample, gold)[0], 2)

    # patilvijay23's finding 1 (#98): acceptance runs the supplied cleaner's own clean().
    def test_a_cleaner_whose_clean_drops_everything_fails(self):
        sample, gold = self.fixture(EMAIL_ONLY, {'g1': PLAIN, 'g2': PLAIN, 'g3': PLAIN}, ['g1', 'g2', 'g3'])
        code, report, _ = self.run_harm(EMAIL_ONLY, sample, gold, cleaner=self.dropper)
        self.assertEqual((code, report['result'], report['whole_route']['dropped']), (1, 'FAIL', 3))
        self.assertEqual(report['cleaner_sha256'], sha256(self.dropper))
        # the rebuilt route keeps the documents; it is a diagnostic and does not decide the result
        self.assertEqual(report['diagnostics']['whole_route']['result'], 'PASS')
        self.assertEqual(report['diagnostics']['differs_from_clean']['documents'], 3)

    def test_a_cleaner_without_a_route_for_the_pack_is_refused(self):
        # the pinned cleaner keeps a B2 pack's documents unchanged; testing it would pass without testing anything
        sample, gold = self.fixture(EMAIL_ONLY, {'g1': PLAIN}, ['g1'])
        self.assertEqual(self.run_harm(EMAIL_ONLY, sample, gold, cleaner=integration_proposal.CLEAN)[0], 2)

    # patilvijay23's finding 2 (#98): one report per tier; the gate combines them.
    def test_tier_and_reference_pack_must_agree(self):
        sample, gold = self.fixture('cadj-commits', {'g1': PLAIN}, ['g1'])
        self.assertEqual(self.run_harm(EMAIL_ONLY, sample, gold, tier='R')[0], 2)
        for tier in ('T', 'N'):
            self.assertEqual(self.run_harm(EMAIL_ONLY, sample, gold, tier=tier,
                                           extra=('--reference-pack', 'cadj-commits'))[0], 2)

    def test_the_gate_accepts_r_and_t_together_and_neither_alone(self):
        sample, gold = self.fixture('cadj-commits', {'g1': PLAIN, 'g2': PLAIN}, ['g1', 'g2'])
        _, r_report, _ = self.run_harm(EMAIL_ONLY, sample, gold, tier='R', authors='', reviewers='',
                                       extra=('--reference-pack', 'cadj-commits'))
        own_sample, own_gold = self.fixture(EMAIL_ONLY, {'g1': PLAIN, 'g2': PLAIN}, ['g1', 'g2'])
        _, t_report, _ = self.run_harm(EMAIL_ONLY, own_sample, own_gold, tier='T')
        decision = {'gold_harm_tiers': {EMAIL_ONLY: ['R', 'T']}}
        readiness_gate.require_gold_harm_tiers([r_report, t_report], decision, EMAIL_ONLY)
        for reports in ([r_report], [t_report], [r_report, r_report]):
            with self.assertRaises(readiness_gate.GateError):
                readiness_gate.require_gold_harm_tiers(reports, decision, EMAIL_ONLY)
        untiered = {k: v for k, v in r_report.items() if k != 'tier'}
        with self.assertRaises(readiness_gate.GateError):
            readiness_gate.require_gold_harm_tiers([untiered, t_report], decision, EMAIL_ONLY)


if __name__ == '__main__':
    unittest.main()
