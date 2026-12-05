#!/usr/bin/env python3
"""test_source_list_v1.py - tests of source_list_v1.py with the Hub replaced by stubs (no network). Run from this folder:
    python3 test_source_list_v1.py
"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import source_list_v1 as sl  # noqa: E402

HERE = Path(__file__).resolve().parent
SRC = dict(lane="indic", pack_id="ind-pa-fw2", status="s", hub_id="HuggingFaceFW/fineweb-2", revision="abc",
           paths="data/pan_Guru/train", licence="L", licence_source="LS")


def info(hub_id):
    return {"sha": "abc", "gated": False, "cardData": {"license": "odc-by"}}


def files(hub_id, revision, path):
    return {"data/pan_Guru/train": [("data/pan_Guru/train/000_00000.parquet", 2_000_000_000, "aa")],
            "data/x.txt": [("data/x.txt", 5, "bb")], "data/y.txt": [("data/y.txt", 7, "cc")]}.get(path, [])


class Build(unittest.TestCase):
    def test_row_and_file_rows(self):
        rows, frows = sl.build([SRC], info, files)
        r = rows[0]
        self.assertEqual((r["files"], r["bytes"], r["size_gb"], r["gated"], r["pin_is_main"]),
                         (1, 2_000_000_000, "2.000", "no", "yes"))
        self.assertEqual(r["card_licence"], "odc-by")
        self.assertEqual(frows, [dict(lane="indic", pack_id="ind-pa-fw2", hub_id="HuggingFaceFW/fineweb-2",
                                      revision="abc", path="data/pan_Guru/train/000_00000.parquet",
                                      bytes=2_000_000_000, sha256="aa",
                                      url="https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/abc/"
                                          "data/pan_Guru/train/000_00000.parquet")])
        self.assertEqual(r["worker"], "shared")

    def test_several_paths_and_moved_main(self):
        s = dict(SRC, paths="data/x.txt;data/y.txt")
        rows, frows = sl.build([s], lambda h: {"sha": "new", "gated": "auto"}, files)
        self.assertEqual((rows[0]["files"], rows[0]["bytes"]), (2, 12))
        self.assertEqual(rows[0]["pin_is_main"], "no (main is new)")
        self.assertEqual(rows[0]["gated"], "yes (auto)")
        self.assertEqual(rows[0]["card_licence"], "none on the card")

    def test_not_on_the_hub(self):
        s = dict(SRC, hub_id="data.hplt-project.org/three/sorted", revision="HPLT 3.0", paths="hin_Deva")
        rows, frows = sl.build([s], info, files)
        self.assertEqual((rows[0]["files"], rows[0]["gated"], frows), (0, "no (not on the Hub)", []))

    def test_source_note_starts_the_note(self):
        gated_info = lambda h: {"sha": "abc", "gated": "manual", "cardData": {"license": "other"}}
        hidden = lambda h, r, p: [("m/part_0.parquet", 10, "")]
        rows, _ = sl.build([dict(SRC, note="metadata only, text needs a fetch")], gated_info, hidden)
        self.assertEqual(rows[0]["note"], "metadata only, text needs a fetch; 1 of 1 files without sha256 (gated: the Hub "
                                          "hides it without a token)")

    def test_no_files_is_noted(self):
        rows, _ = sl.build([dict(SRC, paths="data/nothing")], info, files)
        self.assertEqual(rows[0]["files"], 0)
        self.assertIn("no data files", rows[0]["note"])


class Worker(unittest.TestCase):
    def test_rule(self):
        self.assertEqual(sl.worker("no", ""), "shared")
        self.assertEqual(sl.worker("yes (auto)", ""), "tsai-only")
        self.assertEqual(sl.worker("yes (manual)", ""), "tsai-only")
        self.assertEqual(sl.worker("no", "card: research purposes statement"), "tsai-only")
        self.assertEqual(sl.worker("no (not on the Hub)", ""), "shared")

    def test_gated_source_is_tsai_only_and_hidden_sha_noted(self):
        gated_info = lambda h: {"sha": "abc", "gated": "auto", "cardData": {"license": "other"}}
        hidden = lambda h, r, p: [("go/train-0.parquet", 10, ""), ("go/train-1.parquet", 20, "")]
        rows, frows = sl.build([dict(SRC, lane="code", hub_id="bigcode/starcoderdata", paths="go")], gated_info, hidden)
        self.assertEqual((rows[0]["worker"], rows[0]["files"], rows[0]["bytes"]), ("tsai-only", 2, 30))
        self.assertIn("2 of 2 files without sha256 (gated", rows[0]["note"])
        self.assertEqual([f["sha256"] for f in frows], ["", ""])

    def test_special_terms_make_tsai_only(self):
        rows, _ = sl.build([dict(SRC, special_terms="card: research purposes statement")], info, files)
        self.assertEqual(rows[0]["worker"], "tsai-only")


class NotOnTheHub(unittest.TestCase):
    MAP = (b"https://data.hplt-project.org/three/sorted/hin_Deva/5_1.jsonl.zst\n"
           b"https://data.hplt-project.org/three/sorted/hin_Deva/10_1.jsonl.zst\n")
    SIZES = {"https://data.hplt-project.org/three/sorted/hin_Deva/5_1.jsonl.zst": 700,
             "https://data.hplt-project.org/three/sorted/hin_Deva/10_1.jsonl.zst": 41}

    def hplt(self, revision):
        return dict(SRC, pack_id="ind-hi-hplt", hub_id="data.hplt-project.org/three/sorted", revision=revision,
                    paths="hin_Deva.map")

    def test_map_pin_sizes_and_urls(self):
        import hashlib
        sha = hashlib.sha256(self.MAP).hexdigest()
        seen = []
        fetch = lambda url: seen.append(url) or self.MAP
        rows, frows = sl.build([self.hplt(sha)], info, files, fetch, self.SIZES.__getitem__)
        r = rows[0]
        self.assertEqual(seen, ["https://data.hplt-project.org/three/sorted/hin_Deva.map"])
        self.assertEqual((r["files"], r["bytes"], r["pin_is_main"], r["gated"], r["worker"]),
                         (2, 741, "yes", "no (not on the Hub)", "shared"))
        self.assertEqual([f["path"] for f in frows], ["hin_Deva/10_1.jsonl.zst", "hin_Deva/5_1.jsonl.zst"])
        self.assertEqual(frows[0]["url"], "https://data.hplt-project.org/three/sorted/hin_Deva/10_1.jsonl.zst")
        self.assertEqual({f["sha256"] for f in frows}, {""})

    def test_changed_map_is_reported(self):
        rows, _ = sl.build([self.hplt("0" * 64)], info, files, lambda u: self.MAP, self.SIZES.__getitem__)
        self.assertTrue(rows[0]["pin_is_main"].startswith("no (index is now "))

    def test_gzipped_paths_index_with_select(self):
        """Common Crawl's data-jsonl.paths.gz: object keys under the host's root; `select` splits one index in two."""
        import gzip
        import hashlib
        body = gzip.compress(b"contrib/N/CC/data-jsonl/quality=high/kind=actual/kind2=actual/a.jsonl.zstd\n"
                             b"contrib/N/CC/data-jsonl/quality=high/kind=synthetic/kind2=distill/b.jsonl.zstd\n"
                             b"contrib/N/CC/data-jsonl/quality=low/kind=actual/kind2=actual/c.jsonl.zstd\n")
        sha = hashlib.sha256(body).hexdigest()  # the pin is the index as published (compressed)
        seen = []
        def size(url):
            seen.append(url)
            return 5
        s = dict(SRC, lane="english", pack_id="en-nemotroncc", hub_id="data.commoncrawl.org/contrib/N/CC",
                 revision=sha, paths="data-jsonl.paths.gz", select="/kind=actual/", special_terms="TSAI")
        rows, frows = sl.build([s], info, files, lambda u: body, size)
        self.assertEqual((rows[0]["files"], rows[0]["bytes"], rows[0]["pin_is_main"], rows[0]["worker"]),
                         (2, 10, "yes", "tsai-only"))
        self.assertEqual(sorted(seen), ["https://data.commoncrawl.org/contrib/N/CC/data-jsonl/quality=high/kind=actual/"
                                        "kind2=actual/a.jsonl.zstd",
                                        "https://data.commoncrawl.org/contrib/N/CC/data-jsonl/quality=low/kind=actual/"
                                        "kind2=actual/c.jsonl.zstd"])
        self.assertEqual(frows[0]["path"], "data-jsonl/quality=high/kind=actual/kind2=actual/a.jsonl.zstd")
        self.assertIn("'/kind=actual/'", rows[0]["note"])

    def test_index_source_without_sizes_is_counted_and_pinned_only(self):
        import gzip
        import hashlib
        body = gzip.compress(b"contrib/N/CC/kind=actual/a.zstd\ncontrib/N/CC/kind=actual/b.zstd\n")
        s = dict(SRC, lane="english", pack_id="en-nemotroncc", hub_id="data.commoncrawl.org/contrib/N/CC",
                 revision=hashlib.sha256(body).hexdigest(), paths="data-jsonl.paths.gz", select="",
                 special_terms="TSAI", sizes="refused")
        def no_head(url):
            raise AssertionError("no HEAD request when sizes are not read")
        rows, frows = sl.build([s], info, files, lambda u: body, no_head)
        self.assertEqual((rows[0]["files"], rows[0]["bytes"], rows[0]["pin_is_main"], rows[0]["worker"], frows),
                         (2, "", "yes", "tsai-only", []))
        self.assertIn("sizes not read: refused", rows[0]["note"])


class FileOutputs(unittest.TestCase):
    def row(self, lane, n, url="https://huggingface.co/datasets/d/resolve/r/p"):
        return dict(lane=lane, pack_id="p", hub_id="d", revision="r", path=f"f{n}.parquet", bytes=n, sha256="s",
                    url=url)

    def test_routing(self):
        rows = [self.row("indic", 1), self.row("code-adjacent", 2), self.row("english", 3),
                self.row("indic", 4, url="https://data.hplt-project.org/x.zst"),
                self.row("english", 5, url="https://data.commoncrawl.org/x.zstd")]
        out = sl.file_outputs(rows)  # by lane only: make-queue reads `url`, so HPLT sits with the other indic files
        self.assertEqual({k: len(v) for k, v in out.items()},
                         {"source_list_v1_files.csv": 3, "source_list_v1_files_english.csv": 2})

    def test_big_lane_is_split_under_the_limit_and_keeps_every_row(self):
        rows = [self.row("english", n) for n in range(200)]
        out = sl.file_outputs(rows, max_bytes=2000)
        names = [k for k in out if k.startswith("source_list_v1_files_english_")]
        self.assertGreater(len(names), 1)
        self.assertEqual(sum(len(out[k]) for k in names), 200)
        for k in names:
            self.assertLessEqual(len(sl.csv_text(out[k], sl.FILE_FIELDS).encode("utf-8")), 2000)

    def test_masked_lfs_oid_is_empty(self):
        self.assertEqual(sl.lfs_sha256({"lfs": {"oid": "*" * 64}}), "")
        self.assertEqual(sl.lfs_sha256({"lfs": {"oid": "ab12"}}), "ab12")
        self.assertEqual(sl.lfs_sha256({}), "")


class Reruns(unittest.TestCase):
    def test_card_licence_list_is_joined(self):
        self.assertEqual(sl.card_licence({"cardData": {"license": ["other"]}}), "other")
        self.assertEqual(sl.card_licence({"cardData": {"license": ["mit", "apache-2.0"]}}), "mit; apache-2.0")
        self.assertEqual(sl.card_licence({"cardData": {"license": "odc-by"}}), "odc-by")
        self.assertEqual(sl.card_licence({}), "none on the card")

    def test_stale_parts_are_removed(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "s.csv"
            sl.write_csv(src, [SRC], list(SRC))
            (Path(d) / "source_list_v1_files_english_5.csv").write_text("old")
            sl.main(["--sources", str(src), "--out-dir", d], info, files)
            self.assertFalse((Path(d) / "source_list_v1_files_english_5.csv").exists())
            self.assertTrue((Path(d) / "source_list_v1_files.csv").exists())
            self.assertTrue(src.exists())

    def test_retry_on_503_then_success(self):
        import io
        import urllib.error
        calls = []
        busy = urllib.error.HTTPError("u", 503, "busy", {}, io.BytesIO(b""))
        def flaky():
            calls.append(1)
            if len(calls) == 1:
                raise busy
            return 7
        real = sl.time.sleep
        sl.time.sleep = lambda s: None
        try:
            self.assertEqual(sl.retry(flaky), 7)
        finally:
            sl.time.sleep = real
            busy.close()
        self.assertEqual(len(calls), 2)


class Pieces(unittest.TestCase):
    def test_file_list_sha256_depends_on_set_not_order(self):
        a = [("p1", 1, "x"), ("p2", 2, "y")]
        self.assertEqual(sl.file_list_sha256(a), sl.file_list_sha256(a[::-1]))
        self.assertNotEqual(sl.file_list_sha256(a), sl.file_list_sha256([("p1", 1, "x"), ("p2", 3, "y")]))

    def test_is_data(self):
        self.assertTrue(sl.is_data("data/a/train/000.parquet"))
        self.assertTrue(sl.is_data("data/pa.txt"))
        self.assertFalse(sl.is_data(".gitattributes"))
        self.assertFalse(sl.is_data("README.md"))

    def test_list_files_one_file_and_pages(self):
        pages = {
            "first": ([{"type": "file", "path": "data/pa.txt", "size": 9, "lfs": {"oid": "s1"}},
                       {"type": "file", "path": "data/as.txt", "size": 4, "lfs": {"oid": "s2"}}],
                      '<https://next>; rel="next"'),
            "https://next": ([{"type": "file", "path": "data/README.md", "size": 1},
                              {"type": "directory", "path": "data/sub", "size": 0}], "")}
        real = sl.get
        sl.get = lambda url: pages["https://next" if url == "https://next" else "first"]
        try:
            self.assertEqual(sl.list_files("d", "rev", "data/pa.txt"), [("data/pa.txt", 9, "s1")])
            self.assertEqual(sl.list_files("d", "rev", "data"), [("data/pa.txt", 9, "s1"), ("data/as.txt", 4, "s2")])
        finally:
            sl.get = real


class SourcesFile(unittest.TestCase):
    def test_sources_csv_is_well_formed(self):
        with open(HERE / "source_list_v1_sources.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        ids = [r["pack_id"] for r in rows]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual({r["lane"] for r in rows}, {"indic", "code-adjacent", "code", "english", "math", "science"})
        for r in rows:
            self.assertTrue(all(r[k] for k in ("hub_id", "revision", "paths", "licence", "licence_source")), r)
            if r["hub_id"].count("/") == 1:
                self.assertRegex(r["revision"], r"^[0-9a-f]{40}$")  # a pin is a full commit sha
            else:
                self.assertRegex(r["revision"], r"^[0-9a-f]{64}$")  # sha256 of the source's index file
                self.assertTrue(r["paths"].endswith(sl.INDEX_EXT))
        nvidia = [r for r in rows if r["pack_id"].startswith("en-nemotroncc")]
        self.assertEqual(sorted(r["select"] for r in nvidia), ["/kind=actual/", "/kind=synthetic/"])
        self.assertTrue(all(r["special_terms"] for r in nvidia))  # TSAI review on #1310: tsai-only
        self.assertEqual({bool(r["sizes"]) for r in rows if not r["pack_id"].startswith("en-nemotroncc")}, {False})

    def test_other_lanes_take_team1_pins(self):
        """Every row of the new lanes has the hub_id and revision of Team 1's dataset list (#959)."""
        t1 = HERE.parents[1] / "01-data-a" / "supply" / "dataset_list.csv"
        if not t1.exists():
            self.skipTest("Team 1's dataset_list.csv is not in this checkout")
        with open(t1, encoding="utf-8") as f:
            team1 = {r["pack_id"]: r for r in csv.DictReader(f)}
        with open(HERE / "source_list_v1_sources.csv", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["lane"] in ("code", "english", "math", "science")
                    and not r["status"].startswith("R8")]
        self.assertEqual(len(rows), 13)
        self.assertEqual({r["pack_id"] for r in rows}, {p for p, t in team1.items() if t["part"] not in
                                                         ("Indic", "code-adjacent")})  # every other row of #959
        for r in rows:
            if r["hub_id"].count("/") != 1:
                continue  # Nemotron-CC: #959 has no pin (not on the Hub); pinned by its index here
            self.assertEqual((r["hub_id"], r["revision"]), (team1[r["pack_id"]]["hub_id"],
                                                            team1[r["pack_id"]]["revision"]), r["pack_id"])

    def test_r8_rows(self):
        """T02 R8 (Admin, G2 4 Dec): the 13 Stage 1 sources, one swallow-code-v2 variant, NVIDIA rows tsai-only."""
        with open(HERE / "source_list_v1_sources.csv", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["status"].startswith("R8")]
        self.assertEqual(len(rows), 12)  # finepdfs-edu: no row, sci-finepdfs holds it (the Admin, G2 4 Dec)
        self.assertEqual({r["hub_id"] for r in rows}, {
            "HuggingFaceCode/stack-v3-train", "nvidia/Nemotron-Pretraining-Code-v2", "tokyotech-llm/swallow-code-v2",
            "nvidia/Nemotron-CC-Code-v1", "OpenCoder-LLM/opc-annealing-corpus", "inclusionAI/Ling-Coder-SyntheticQA",
            "nvidia/Nemotron-CC-Math-v1", "tokyotech-llm/swallow-math-v2", "open-web-math/open-web-math",
            "HuggingFaceFW/finephrase", "HuggingFaceTB/smollm-corpus", "allenai/peS2o"})
        for r in rows:
            self.assertEqual(bool(r["special_terms"]), r["hub_id"].startswith("nvidia/"), r["pack_id"])
        swallow = [r for r in rows if r["hub_id"] == "tokyotech-llm/swallow-code-v2"]
        self.assertEqual(swallow[0]["paths"].count(";"), 0)  # ONE variant
        nv_code = [r for r in rows if r["hub_id"] == "nvidia/Nemotron-Pretraining-Code-v2"][0]
        self.assertEqual(nv_code["paths"], "Synthetic-Code")  # Nemotron-Code-Metadata is not queued (#1362)
        self.assertIn("metadata only, text needs a fetch", nv_code["note"])

    def test_main_writes_both_files(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "s.csv"
            sl.write_csv(src, [SRC], list(SRC))
            sl.main(["--sources", str(src), "--out-dir", d], info, files)
            with open(Path(d) / "source_list_v1.csv", encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 1)
            with open(Path(d) / "source_list_v1_files.csv", encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 1)


if __name__ == "__main__":
    unittest.main()
