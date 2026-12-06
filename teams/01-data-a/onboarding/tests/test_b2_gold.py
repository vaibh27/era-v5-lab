import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('b2_gold', ROOT / 'b2_gold.py')
b2_gold = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b2_gold)

PACK = 'b2-test-pack'


def write(path, rows, columns=('doc_id', 'read', 'verdict', 'diseases')):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def read(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


class B2GoldTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.labels, self.out = self.tmp / 'labels', self.tmp / 'gold'

    def build(self, **kw):
        return b2_gold.build(self.labels, self.out, **kw)

    def test_build_gold_rules_decide(self):
        write(self.labels / PACK / 'reader-a.csv', [
            ('d1', 'full', 'clean', ''), ('d2', 'full', 'clean', ''), ('d3', 'full', 'clean', ''),
            ('d4', 'full', 'clean', 'B3'), ('d5', 'full', 'clean', 'D3')])
        write(self.labels / PACK / 'reader-b.csv', [
            ('d1', 'full', 'clean', ''), ('d2', 'full', 'fix', 'A1'), ('d3', 'partial', 'clean', ''),
            ('d4', 'full', 'clean', ''), ('d5', 'full', 'clean', '')])
        summary, _ = self.build(target=2)
        gold = read(self.out / f'{PACK}_gold.csv')
        # d1 and d5 (D3 is a label only) are gold; d2 has a fix vote, d3 one partial read, d4 a non-D3 disease
        self.assertEqual([r['doc_id'] for r in gold], ['d1', 'd5'])
        self.assertEqual({(r['reader_1'], r['reader_2']) for r in gold}, {('reader-a', 'reader-b')})
        row = summary[0]
        self.assertEqual((row['gold_docs'], row['status'], row['docs_with_2_full_reads']), (2, 'TARGET_MET', 4))
        self.assertEqual(read(self.out / 'gold_coverage.csv')[0]['pack_id'], PACK)

    def test_one_reader_gives_no_gold(self):
        write(self.labels / PACK / 'reader-a.csv', [('d1', 'full', 'clean', '')])
        summary, _ = self.build()
        self.assertEqual(read(self.out / f'{PACK}_gold.csv'), [])
        self.assertEqual((summary[0]['gold_docs'], summary[0]['status']), (0, 'BELOW_TARGET'))

    def test_local_only_columns_are_optional_and_ignored(self):
        cols = ('doc_id', 'read', 'verdict', 'diseases', 'evidence', 'note')
        write(self.labels / PACK / 'reader-a.csv', [('d1', 'full', 'clean', '', 'local quote', 'local note')], cols)
        write(self.labels / PACK / 'reader-b.csv', [('d1', 'full', 'clean', '')])
        self.build(target=1)
        self.assertEqual([r['doc_id'] for r in read(self.out / f'{PACK}_gold.csv')], ['d1'])

    def test_missing_committed_column_is_refused(self):
        write(self.labels / PACK / 'reader-a.csv', [('d1', 'full', '')], ('doc_id', 'read', 'diseases'))
        with self.assertRaises(ValueError):
            self.build()

    def test_pack_filter(self):
        write(self.labels / PACK / 'reader-a.csv', [('d1', 'full', 'clean', '')])
        write(self.labels / 'b2-other-pack' / 'reader-a.csv', [('d1', 'full', 'clean', '')])
        summary, _ = self.build(packs=['b2-other-pack'])
        self.assertEqual([r['pack_id'] for r in summary], ['b2-other-pack'])


if __name__ == '__main__':
    unittest.main()
