#!/usr/bin/env python3
"""test_new_langs_v1.py - tests of new_langs_v1.py with the Hub replaced by a stub (no network). Run from this folder:
    python3 test_new_langs_v1.py
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import new_langs_v1 as nl  # noqa: E402


class ByteTok:
    """A stand-in tokenizer: one token per UTF-8 byte."""
    def encode_batch(self, texts, add_special_tokens=False):
        return [SimpleNamespace(ids=list(t.encode("utf-8"))) for t in texts]


class Candidates(unittest.TestCase):
    def test_ids_unique_and_scripts_known(self):
        c = nl.candidates()
        self.assertEqual(len({x["pack_id"] for x in c}), len(c))
        self.assertTrue(all(x["script"] in nl.SCRIPT_WORD for x in c))

    def test_first_priority_sources(self):
        pa = sorted(x["pack_id"] for x in nl.candidates() if x["language"] == "pa")
        self.assertEqual(pa, ["ind-pa-fw2", "ind-pa-indiccorp", "ind-pa-sangraha-s", "ind-pa-sangraha-u",
                              "ind-pa-sangraha-v"])
        self.assertEqual({x["priority"] for x in nl.candidates() if x["language"] in ("pa", "as")}, {1})

    def test_meitei_indiccorp_left_out(self):  # IndicCorpV2's Manipuri is mni_Mtei, outside the tokenizer
        self.assertNotIn("ind-mni-indiccorp", {x["pack_id"] for x in nl.candidates()})


class Counts(unittest.TestCase):
    def test_script_counts_letters_only(self):
        c = nl.script_counts(["नमस्ते abc 123", "ਪੰਜਾਬੀ" + chr(0x200D)])
        self.assertEqual(c["LATIN"], 3)
        self.assertGreater(c["DEVANAGARI"], 0)
        self.assertGreater(c["GURMUKHI"], 0)
        self.assertEqual(sum(c.values()), c["LATIN"] + c["DEVANAGARI"] + c["GURMUKHI"])  # digits, ZWJ not counted

    def test_measure(self):
        self.assertEqual(nl.measure(["ab cd", "é"], ByteTok()), (7, 7, 3))


class Estimate(unittest.TestCase):
    def setUp(self):
        self.real_get = nl.get
        texts = ["ਪੰਜਾਬੀ ਭਾਸ਼ਾ", "ਇੱਕ ਹੋਰ ਵਾਕ abc"]

        def fake_get(url):
            if "/tree/" in url:
                return [{"type": "file", "path": "data/pa.txt", "size": 9000},
                        {"type": "file", "path": "data/as.txt", "size": 5}], ""
            if "/size?" in url:
                return {"size": {"splits": [{"split": "pan_Guru", "num_rows": 1000, "num_bytes_memory": 50000}]}}, ""
            if "/rows?" in url:
                return {"rows": [{"row": {"text": t}} for t in texts]}, ""
            raise AssertionError(url)
        self.real_sleep = nl.time.sleep
        nl.get, nl.time.sleep = fake_get, (lambda s: None)
        nl.split_size.__defaults__[0].clear()  # the per-config cache of /size answers
        self.bytes = sum(len(t.encode()) for t in texts)

    def tearDown(self):
        nl.get, nl.time.sleep = self.real_get, self.real_sleep

    def base(self, path):
        return dict(priority=1, language="pa", script="Guru", pack_id="x", dataset="d", config="c",
                    split="pan_Guru", path=path)

    def test_txt_source_uses_file_size(self):
        r = nl.row_for(self.base("data/pa.txt"), ByteTok(), {"d": "rev"})
        self.assertEqual((r["stored_bytes"], r["files"]), (9000, 1))
        self.assertEqual(r["tokens_est"], 9000)  # one token per byte in the stub
        self.assertEqual(r["sample_docs"], 6)  # 3 windows of 2 rows each
        g = nl.script_counts(["ਪੰਜਾਬੀ ਭਾਸ਼ਾ", "ਇੱਕ ਹੋਰ ਵਾਕ"])["GURMUKHI"]  # letters only: vowel signs are marks
        self.assertEqual(r["own_script_share"], round(3 * g / (3 * g + 9), 4))  # 3 windows, "abc" in each
        self.assertEqual((r["top_script"], r["latin_share"]), ("GURMUKHI", round(9 / (3 * g + 9), 4)))

    def test_viewer_serves_only_the_start(self):  # HTTP 422 past the converted part: windows from the start
        fake = nl.get

        def start_only(url):
            if "/rows?" in url and ("offset=333&" in url or "offset=666&" in url):  # 1/3 and 2/3 of 1,000 rows
                raise nl.urllib.error.HTTPError(url, 422, "Unprocessable", {}, None)
            return fake(url)
        nl.get = start_only
        r = nl.row_for(self.base("data/pan_Guru/train"), ByteTok(), {"d": "rev"})
        self.assertEqual((r["sample_how"], r["sample_docs"]), ("from the start", 6))

    def test_no_rows_served_uses_memory_bytes_and_fineweb2_rate(self):  # Sangraha verified: 422 at every offset
        fake = nl.get

        def no_rows(url):
            if "/rows?" in url:
                raise nl.urllib.error.HTTPError(url, 422, "Scan size limit exceeded", {}, None)
            return fake(url)
        nl.get = no_rows
        fw2 = dict(pack_id="ind-pa-fw2", sample_bytes=400, sample_tokens=100, bytes_per_token=4.0, tokens_per_word=2.5)
        r = nl.row_for(self.base("verified/pan"), ByteTok(), {"d": "rev"}, fallback=fw2)
        self.assertEqual((r["text_bytes_est"], r["tokens_est"]), (50000, 12500))  # 50,000 bytes / 4 bytes per token
        self.assertIn("ind-pa-fw2", r["sample_how"])
        with self.assertRaises(nl.urllib.error.HTTPError):  # with no FineWeb-2 row to lean on, the error stands
            nl.row_for(self.base("verified/pan"), ByteTok(), {"d": "rev"})

    def test_pack_table_rows_load_in_data_a_format(self):
        r = nl.row_for(dict(self.base("data/pa.txt"), dataset=nl.SANG, pack_id="ind-pa-sangraha-v"), ByteTok(),
                       {nl.SANG: "rev"})
        packs = nl.pack_table([r, dict(r, pack_id="ind-xx-fw2", docs=0, files=0)])
        self.assertEqual(list(packs), ["ind-pa-sangraha-v"])  # a source with no files on the Hub gets no row
        row = packs["ind-pa-sangraha-v"]
        self.assertEqual(set(row), {"language", "script", "domain", "lane", "license", "license_source"})
        self.assertEqual((row["language"], row["script"], row["lane"]), ("pa", "Guru", "indic"))
        self.assertIn("@rev", row["license_source"])

    def test_parquet_source_uses_docs_times_bytes(self):
        r = nl.row_for(self.base("data/pan_Guru/train"), ByteTok(), {"d": "rev"})
        self.assertEqual(r["text_bytes_est"], round(1000 * 3 * self.bytes / 6))
        self.assertEqual(r["tokens_est"], r["text_bytes_est"])


class StoredEstimate(unittest.TestCase):
    """TSAI on #1223: a folder the viewer cannot sample still gets a token estimate, from its stored bytes."""
    def rows(self):  # CSV cells are strings, as --fill-missing reads them
        fw2 = dict(dataset=nl.FW2, revision="rev", language="xx", files="1", docs="", note="")
        return [
            dict(fw2, pack_id="ind-a-fw2", script="Deva", stored_bytes="1000", sample_tokens="50", tokens_est="600"),
            dict(fw2, pack_id="ind-b-fw2", script="Deva", stored_bytes="1000", sample_tokens="50", tokens_est="900"),
            dict(fw2, pack_id="ind-c-fw2", script="Beng", stored_bytes="1000", sample_tokens="50", tokens_est="300"),
            dict(fw2, pack_id="ind-d-fw2", script="Deva", stored_bytes="2000", sample_tokens="", tokens_est="",
                 note="error: HTTPError: HTTP Error 501: Not Implemented"),
            dict(fw2, pack_id="ind-e-fw2", script="Telu", stored_bytes="100", sample_tokens="", tokens_est=""),
            dict(fw2, pack_id="ind-f-sangraha-v", dataset=nl.SANG, script="Deva", stored_bytes="100", tokens_est=""),
        ]

    def test_same_script_median_else_all_scripts(self):
        rows = self.rows()
        self.assertEqual(nl.estimate_from_stored(rows), 2)
        d, e, f = rows[3], rows[4], rows[5]
        self.assertEqual(d["tokens_est"], 1500)  # 2,000 stored bytes x 0.75, the median of the two Deva folders
        self.assertIn("2 sampled FineWeb-2 folders, Deva script", d["sample_how"])
        self.assertIn("HTTP 501", d["note"])
        self.assertEqual(e["tokens_est"], 60)  # no Telugu folder sampled: 100 x 0.6, the median of all three
        self.assertIn("all scripts", e["sample_how"])
        self.assertEqual(f["tokens_est"], "")  # only FineWeb-2 folders are estimated this way
        self.assertEqual([r["tokens_est"] for r in rows[:3]], ["600", "900", "300"])  # sampled rows unchanged

    def test_fill_missing_rewrites_csv_and_pack_table_without_network(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp, "in.csv"), Path(tmp, "out.csv")
            with open(src, "w", newline="", encoding="utf-8") as fh:
                w = nl.csv.DictWriter(fh, fieldnames=nl.FIELDS, extrasaction="ignore")
                w.writeheader()
                w.writerows(self.rows())
            nl.main(["--fill-missing", str(src), "--out", str(out)])
            got = {r["pack_id"]: r for r in nl.csv.DictReader(open(out, encoding="utf-8"))}
            self.assertEqual(got["ind-d-fw2"]["tokens_est"], "1500")
            packs = json.load(open(Path(tmp, "out_pack_table.json"), encoding="utf-8"))["packs"]
            self.assertEqual(len(packs), 6)  # every source with files, the unsampled ones included


if __name__ == "__main__":
    unittest.main()
