"""test_text_to_part_v1.py - CPU tests of text_to_part_v1.py on tiny pieces (no network). Run from this folder: python3 test_text_to_part_v1.py"""
import contextlib, hashlib, io, json, os, shutil, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import text_to_part_v1 as tp  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

TXT = "पहली पंक्ति\n\nदूसरी पंक्ति\n\n   \nतीसरी\r\n\n"


class TextToPart(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()); (self.tmp / "raw").mkdir()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def put(self, name, content, start=1000):
        (self.tmp / "raw" / name).write_bytes(content.encode("utf-8"))
        (self.tmp / "raw" / "piece.json").write_text(json.dumps({"start": start, "end": start + len(content.encode()), "piece_index": 3}))

    def test_txt_one_document_per_non_empty_line_with_stable_positions(self):
        self.put("hi-3__pc000003.txt", TXT)
        c = tp.convert("ind-hi-indiccorp--data__hi-3.txt--pc000003", "ai4bharat/IndicCorpV2", "hi", self.tmp / "raw", self.tmp / "out")
        part = self.tmp / "out" / "train" / "ind-hi-indiccorp" / "part-hi-3__pc000003.parquet"
        self.assertEqual({k: v for k, v in c.items() if k != "dropped_repeated_lines"}, {"schema": "part-claim-v1", "part": "train/ind-hi-indiccorp/part-hi-3__pc000003.parquet", "sha256": hashlib.sha256(part.read_bytes()).hexdigest(), "bytes": part.stat().st_size, "rows": 3})
        t = pq.read_table(part); self.assertEqual(t.column_names, tp.COLUMNS)
        rows = t.to_pylist()
        self.assertEqual([r["text"] for r in rows], ["पहली पंक्ति", "दूसरी पंक्ति", "तीसरी"])        # blank lines dropped, CR removed, text byte for byte
        self.assertEqual(rows[0]["doc_id"], hashlib.sha256("पहली पंक्ति".encode()).hexdigest()[:16])
        self.assertEqual({(r["pack_id"], r["lang_label"], r["source"]) for r in rows}, {("ind-hi-indiccorp", "hi", "ai4bharat/IndicCorpV2 | data/hi-3.txt")})
        raw = (self.tmp / "raw" / "hi-3__pc000003.txt").read_bytes()
        for r in rows:
            m = json.loads(r["meta"])
            self.assertEqual((m["_part"], m["_piece"]), ("data/hi-3.txt", 3))
            self.assertTrue(raw[m["_offset"] - 1000:].startswith(r["text"].encode()))             # _offset is the byte offset in the SOURCE file
            self.assertEqual(raw.split(b"\n")[m["_line"] - 1].rstrip(b"\r"), r["text"].encode())

    def test_repeated_texts_inside_a_piece_keep_the_first_only(self):
        self.put("hi-3__pc000003.txt", "क\n\nख\n\nक\nख\nग\n")
        c = tp.convert("p--data__hi-3.txt--pc000003", "h", "hi", self.tmp / "raw", self.tmp / "out")
        self.assertEqual((c["rows"], c["dropped_repeated_lines"]), (3, 2))
        self.assertEqual([r["text"] for r in pq.read_table(self.tmp / "out" / c["part"]).to_pylist()], ["क", "ख", "ग"])
        self.assertEqual(len({r["doc_id"] for r in pq.read_table(self.tmp / "out" / c["part"]).to_pylist()}), 3)

    def test_jsonl_text_field_and_other_fields_in_meta_and_bad_lines_stop(self):
        self.put("c-1__pc000000.jsonl", json.dumps({"message": "fix bug", "url": "u1", "sha": "abc"}) + "\n" + json.dumps({"message": "add x", "sha": "def"}) + "\n", start=0)
        c = tp.convert("cadj-commits--data__c-1.jsonl--pc000000", "bigcode/commitpackft", "en", self.tmp / "raw", self.tmp / "out", "message")
        rows = pq.read_table(self.tmp / "out" / c["part"]).to_pylist()
        self.assertEqual([(r["text"], r["url"]) for r in rows], [("fix bug", "u1"), ("add x", "")])
        self.assertEqual(json.loads(rows[0]["meta"])["sha"], "abc")
        self.put("c-1__pc000000.jsonl", '{"message": "ok"}\nnot json\n', start=0)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(tp.main(["--part", "cadj-commits--data__c-1.jsonl--pc000000", "--hub-id", "h", "--lang", "en", "--in", str(self.tmp / "raw"), "--out", str(self.tmp / "o2"), "--text-field", "message"]), 1)
        self.assertIn("line 2: not valid JSON", err.getvalue())
        self.assertFalse((self.tmp / "o2" / "claim.json").exists())

    def test_a_bad_part_id_or_extension_is_refused(self):
        for bad in ("ind-hi--data__hi-3.txt", "ind-hi--data__x.parquet--pc000001"):
            with self.assertRaises(ValueError):
                tp.convert(bad, "h", "hi", self.tmp / "raw", self.tmp / "o3")


if __name__ == "__main__":
    unittest.main()
