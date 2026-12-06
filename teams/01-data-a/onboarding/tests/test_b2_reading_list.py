import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('b2_reading_list', ROOT / 'b2_reading_list.py')
b2_reading_list = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b2_reading_list)

PACK = 'b2-starcoderdata-other-languages-ada'              # preserve-f1-v2, email-only
ADDRESS = '@'.join(('jane.roe.84', 'b2-probe-mail.net'))  # made up; built at run time
PLAIN = 'The function returns the sum of the two numbers.\n'
CONTACT = 'Maintained by Jane Roe <' + ADDRESS + '>.\n'


class B2ReadingListTests(unittest.TestCase):
    def setUp(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        self.tmp = Path(tempfile.mkdtemp())
        self.texts = {f'c{i:02d}': CONTACT for i in range(5)}
        self.texts.update({f'p{i:02d}': PLAIN + str(i) for i in range(30)})
        ids = sorted(self.texts)
        folder = self.tmp / 'sample'
        folder.mkdir()
        pq.write_table(pa.table({'doc_id': ids, 'pack_id': [PACK] * len(ids), 'text': [self.texts[i] for i in ids],
                                 'lang_label': ['en'] * len(ids)}), folder / 'part-000000.parquet')
        self.sample = folder

    def run_list(self, *extra):
        out = self.tmp / 'list.csv'
        code = b2_reading_list.main(['--pack', PACK, '--sample', str(self.sample), '--out', str(out), *extra])
        with out.open(newline='', encoding='utf-8') as stream:
            rows = list(csv.reader(stream))
        return code, rows, out

    def test_changed_documents_and_controls_are_listed_and_mixed(self):
        code, rows, out = self.run_list('--cap', '50', '--controls', '10', '--seed', '7')
        self.assertEqual((code, rows[0]), (0, ['doc_id']))
        ids = [r[0] for r in rows[1:]]
        self.assertEqual(len(ids), 15)
        self.assertEqual({i for i in ids if i.startswith('c')}, {f'c{i:02d}' for i in range(5)})
        self.assertEqual(sum(1 for i in ids if i.startswith('p')), 10)
        self.assertNotEqual(ids[:5], sorted(i for i in ids if i.startswith('c')))  # not changed-first
        raw = out.read_text(encoding='utf-8')
        self.assertNotIn(ADDRESS, raw)
        self.assertNotIn('Jane Roe', raw)

    def test_cap_and_seed(self):
        _, first, _ = self.run_list('--cap', '2', '--controls', '3', '--seed', '7')
        _, again, _ = self.run_list('--cap', '2', '--controls', '3', '--seed', '7')
        self.assertEqual(first, again)
        ids = [r[0] for r in first[1:]]
        self.assertEqual((sum(1 for i in ids if i.startswith('c')), len(ids)), (2, 5))

    def test_document_of_another_pack_is_refused(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.table({'doc_id': ['x1'], 'pack_id': ['cadj-commits'], 'text': [PLAIN], 'lang_label': ['en']}),
                       self.sample / 'part-000001.parquet')
        out = self.tmp / 'refused.csv'
        self.assertEqual(b2_reading_list.main(['--pack', PACK, '--sample', str(self.sample), '--out', str(out)]), 2)
        self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
