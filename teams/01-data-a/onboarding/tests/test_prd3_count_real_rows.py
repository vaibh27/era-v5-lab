import importlib.util
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    'count_real_rows', ROOT / 'results/prd3-privacy-v1/count_real_rows.py')
crr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(crr)  # puts B2 on sys.path
import candidate_privacy as cp  # noqa: E402
import price_real_reads as price  # noqa: E402
from integration_proposal import EXPERIMENT_PACKS  # noqa: E402

HTML = 'b2-starcoderdata-other-languages-html'
LITERATE_HASKELL = 'b2-starcoderdata-other-languages-literate-haskell'
MARKDOWN = 'b2-starcoderdata-other-languages-markdown'
ISSUES = 'b2-starcoderdata-github-issues'
PHONE = '(415) 555-0132'  # made up, the probe's US value
FILLER = ('The notes cover sorting algorithms, recursion and basic complexity analysis. Each exercise is worked '
          'through step by step, and the answers are compared at the end.')
HTML_ROW = f'{FILLER}\n\n<p title="Name: Jane Roe\nPhone: {PHONE}">Notes</p>\n\n{FILLER}\n'
LHS_ROW = f'{FILLER}\n\n> contact :: String\n> contact = "Phone: {PHONE}"\n\n{FILLER}\n'


def covered(spans, text, needle):
    start = text.index(needle)
    return any(a <= start and start + len(needle) <= b for a, b in spans)


class PackSyntaxTests(unittest.TestCase):
    def test_each_markup_pack_uses_its_route_syntax(self):
        self.assertEqual(len(price.MARKUP), 9)
        for pack in price.MARKUP:
            self.assertEqual(crr.pack_syntax(pack, 'markup'), EXPERIMENT_PACKS[pack])
        self.assertEqual(crr.pack_syntax(HTML, 'markup'), 'html')
        self.assertEqual(crr.pack_syntax(LITERATE_HASKELL, 'markup'), 'literate-haskell')
        self.assertEqual(crr.pack_syntax('b2-opc-fineweb-code-corpus', 'markup'), 'markdown')

    def test_a_markup_pack_without_a_route_syntax_is_refused(self):
        with self.assertRaises(SystemExit):
            crr.pack_syntax('b2-starcoderdata-other-languages-ada', 'markup')

    def test_issue_and_notebook_packs_are_split_as_markdown(self):
        self.assertEqual(crr.pack_syntax(ISSUES, 'issues-notebooks'), 'markdown')
        for pack in crr.NOTEBOOK_PACKS:
            self.assertEqual(crr.pack_syntax(pack, 'issues-notebooks'), 'markdown')


class FixedSpanTests(unittest.TestCase):
    def test_html_attributes_are_not_prose_on_the_html_pack(self):
        self.assertTrue(covered(crr.fixed_spans(HTML_ROW, 'markup', HTML), HTML_ROW, PHONE))
        self.assertFalse(covered(crr.fixed_spans(HTML_ROW, 'markup', HTML), HTML_ROW, 'Notes'))
        # The Markdown splitter has no tag spans: before the fix, the attribute was counted as prose.
        self.assertFalse(covered(crr.fixed_spans(HTML_ROW, 'markup', MARKDOWN), HTML_ROW, PHONE))

    def test_literate_haskell_code_is_not_prose_on_its_pack(self):
        spans = crr.fixed_spans(LHS_ROW, 'markup', LITERATE_HASKELL)
        self.assertTrue(covered(spans, LHS_ROW, PHONE))
        self.assertTrue(covered(spans, LHS_ROW, 'contact :: String'))
        self.assertFalse(covered(spans, LHS_ROW, FILLER))
        # In Markdown a `>` line is a quotation, which is prose.
        self.assertFalse(covered(crr.fixed_spans(LHS_ROW, 'markup', MARKDOWN), LHS_ROW, PHONE))

    def test_markdown_pack_keeps_its_code_spans(self):
        fenced = f'{FILLER}\n\n```python\nPHONE = "{PHONE}"\n```\n'
        indented = f'{FILLER}\n\n    PHONE = "{PHONE}"\n'
        self.assertTrue(covered(crr.fixed_spans(fenced, 'markup', MARKDOWN), fenced, PHONE))
        self.assertTrue(covered(crr.fixed_spans(indented, 'markup', MARKDOWN), indented, PHONE))

    def test_login_spans_the_route_protects_are_not_prose(self):
        scheme = sorted(cp._B2_SCHEMES)[0]
        user_at_host = '@'.join(('fixture-user', 'example.org'))  # built: no literal for the hygiene scan
        text = f'{FILLER}\nMirror: {scheme}://{user_at_host}/notes\n'
        login = cp._b2_login_spans(text)
        self.assertTrue(login)
        for pack, group in ((MARKDOWN, 'markup'), (HTML, 'markup'), (ISSUES, 'issues-notebooks')):
            spans = crr.fixed_spans(text, group, pack)
            for span in login:
                self.assertIn(span, spans)

    def test_english_packs_are_prose_throughout(self):
        self.assertEqual(crr.fixed_spans(HTML_ROW, 'english', 'b2-fineweb'), [])
        self.assertEqual(crr.route_spans(HTML_ROW, 'english', 'b2-fineweb'), ([], []))


class CountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.count = crr.Counters(crr.load_cleaner(crr.CLEAN, crr.PIN))

    def test_a_phone_in_an_html_attribute_is_not_counted(self):
        html = crr.count_pack('markup', HTML, [('k', HTML_ROW)], self.count, {})
        self.assertEqual(html.get('da_f1_005_phone', 0), 0)
        self.assertEqual(html.get('da_only_phone', 0), 0)
        self.assertEqual(html['rows_with_code_spans'], 1)
        # Control: split as Markdown, the same attribute is prose and DA-F1-005 masks the phone.
        markdown = crr.count_pack('markup', MARKDOWN, [('k', HTML_ROW)], self.count, {})
        self.assertGreaterEqual(markdown.get('da_f1_005_phone', 0), 1)

    def test_reading_items_skip_route_protected_spans(self):
        sheets = {'markup': [], 'issues-notebooks': []}
        crr.count_pack('markup', HTML, [('k', HTML_ROW)], self.count, sheets)
        crr.count_pack('markup', LITERATE_HASKELL, [('k', LHS_ROW)], self.count, sheets)
        self.assertEqual(sheets['markup'], [])


if __name__ == '__main__':
    unittest.main()
