"""Tests for caps_1t_v1.py (no network; the first class reads the files on main, the others use small stubs)."""
import csv
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import caps_1t_v1 as c1  # noqa: E402


def run_main():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "caps.csv"
        with redirect_stdout(io.StringIO()):
            c1.main(["--out", str(out)])
        return out.read_bytes()


class OnMain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fresh = run_main()
        cls.caps = list(csv.DictReader(io.StringIO(cls.fresh.decode("utf-8"))))
        cls.sources = c1.read_csv(c1.INPUTS["source list"])

    def test_committed_csv_is_a_fresh_run_and_runs_are_identical(self):
        self.assertEqual((HERE / "source_list_v1_caps_1t.csv").read_bytes(), self.fresh)
        self.assertEqual(run_main(), self.fresh)

    def test_one_row_per_source_row_in_the_same_order(self):
        self.assertEqual([r["pack_id"] for r in self.caps], [r["pack_id"] for r in self.sources])
        self.assertEqual(len(self.caps), 83)

    def test_rows_1223_proposes_or_holds_are_not_queued(self):
        for s, c in zip(self.sources, self.caps):
            held = s["status"].startswith(("proposed", "on hold"))
            self.assertEqual(c["queued"], "no" if held else "yes", s["pack_id"])
            if held:
                self.assertEqual(float(c["cap_tokens_b"]), 0.0)
        self.assertEqual(sum(c["queued"] == "yes" for c in self.caps), 50)

    def test_every_lane_demands_its_share_of_1t(self):
        shares = c1.lane_shares(c1.read_csv(c1.INPUTS["lane shares"]), c1.read_csv(c1.INPUTS["Indic split"]))
        rows = [dict(s, worker="shared") for s in self.sources]  # a TSAI-only row's demand is not written: count it
        t1 = (c1.read_csv(c1.INPUTS["Team 1 dataset list"]), c1.read_csv(c1.INPUTS["Team 1 new sources"]))
        full = c1.build(rows, shares, c1.supply(rows, *t1))
        for lane, (pct, _) in shares.items():
            d = sum(float(c["demand_tokens_b"]) for c in full if c["lane"] == lane and c["queued"] == "yes")
            self.assertAlmostEqual(d, pct * 10, delta=0.01, msg=lane)
        total = sum(float(c["demand_tokens_b"]) for c in full if c["queued"] == "yes")
        self.assertAlmostEqual(total, 1000.0, delta=0.05)
        for c, f in zip(self.caps, full):  # a public row has the demand it has in the full split
            if c["worker"] != "tsai-only":
                self.assertEqual(c["demand_tokens_b"], f["demand_tokens_b"], c["pack_id"])

    def test_cap_is_at_most_three_reads_and_a_lane_reads_its_sources_alike(self):
        reads = {}
        for c in self.caps:
            if c["queued"] != "yes" or c["worker"] == "tsai-only":
                continue
            sup, prop, dem = (float(c[k]) for k in ("supply_tokens_b", "proportional_cap_b", "demand_tokens_b"))
            self.assertLessEqual(prop, 3 * sup + 2e-3, c["pack_id"])  # both rounded to 3 decimals
            self.assertAlmostEqual(float(c["shortfall_tokens_b"]), dem - float(c["cap_tokens_b"]), delta=2e-3)
            reads.setdefault(c["lane"], set()).add(c["reads_in_first_1t"])
        for lane, rs in reads.items():
            self.assertEqual(len(rs), 1, lane)

    def test_lane_and_lane_cap_b_are_what_r2b_reads(self):
        caps = {}
        for c in self.caps:
            self.assertTrue(c["lane"] and "/" not in c["lane"] and "\\" not in c["lane"], c["pack_id"])
            caps.setdefault(c["lane"], set()).add(c["lane_cap_b"])
        self.assertTrue(all(len(v) == 1 for v in caps.values()), caps)  # R2b: one cap per lane
        got = {lane: float(v.pop()) for lane, v in caps.items()}
        want = {"code": 350, "synthetic-code": 70, "code-adjacent": 80, "math": 100, "web": 220,
                "synthetic-text": 0, "science": 50, "indic-hi": 12.4, "indic-sa": 6.8, "indic-pa": 0}
        for lane, cap in want.items():
            self.assertAlmostEqual(got[lane], cap, delta=1e-3, msg=lane)

    def test_synthetic_text_is_open_with_a_zero_cap(self):
        rows = [c for c in self.caps if c["lane"] == "synthetic-text"]
        self.assertEqual({c["pack_id"] for c in rows}, {"en-nemotroncc-synth", "en-finephrase", "en-smollm-cosmopedia-v2"})
        self.assertTrue(all(c["lane_cap_b"] == "0.000" for c in rows))
        public = [c for c in rows if c["worker"] != "tsai-only"]
        self.assertEqual(len(public), 2)
        for c in public:
            self.assertTrue(float(c["cap_tokens_b"]) == 0 and "lane open" in c["note"], c["pack_id"])
            self.assertEqual(c["shortfall_tokens_b"], c["demand_tokens_b"])

    def test_tsai_only_rows_have_no_cap_and_other_rows_do(self):
        for c in self.caps:
            if c["queued"] == "yes":
                self.assertEqual(c["cap_tokens_b"] == "", c["worker"] == "tsai-only", c["pack_id"])
        self.assertEqual(sum(c["cap_tokens_b"] == "" for c in self.caps), 12)

    def test_tsai_only_rows_carry_the_pack_code_only(self):  # TSAI on #1433, 4 Dec
        rows = [c for c in self.caps if c["worker"] == "tsai-only"]
        self.assertEqual(len(rows), 12)
        for c in rows:
            self.assertEqual([k for k in c1.COUNT_FIELDS if c[k] != ""], [], c["pack_id"])
            self.assertNotIn("/", c["supply_basis"] + c["note"], c["pack_id"])  # no Hub id

    def test_code_adjacent_is_its_own_lane_and_short_of_80b(self):
        rows = [c for c in self.caps if c["lane"] == "code-adjacent"]
        self.assertEqual(len(rows), 3)
        supply = sum(float(c["supply_tokens_b"]) for c in rows)
        self.assertAlmostEqual(sum(float(c["cap_tokens_b"]) for c in rows), 3 * supply, delta=0.01)
        self.assertAlmostEqual(sum(float(c["shortfall_tokens_b"]) for c in rows), 80 - 3 * supply, delta=0.01)

    def test_lane_shares_are_tsais_eight_lanes(self):
        lanes = {r["lane"]: float(r["share_pct"]) for r in c1.read_csv(c1.INPUTS["lane shares"])}
        self.assertEqual(lanes, {"code": 35, "synthetic-code": 7, "code-adjacent": 8, "math": 10, "web": 22,
                                 "synthetic-text": 5, "science": 5, "indic": 8})


def src(pack, lane="code", gb="10", status="corpus v1", hub="o/d"):
    return dict(lane=lane, pack_id=pack, status=status, worker="shared", size_gb=gb, hub_id=hub)


class Rules(unittest.TestCase):
    def test_supply_rules_in_order(self):
        rows = [src("a"), src("b", hub="x/new"), src("c", lane="english", gb=""), src("d", gb="5"),
                src("e", status="proposed, #1223 group 1")]
        t1 = [dict(pack_id="a", tokens_p1536="6e9", tokens_card="", card_tokenizer=""),
              dict(pack_id="c", tokens_p1536="", tokens_card="2T", card_tokenizer="other")]
        new = [dict(hub_id="x/new", tokens_p1536_B="2", stored_size_GB="4"),
               dict(hub_id="x/new", tokens_p1536_B="1", stored_size_GB="2")]
        s = c1.supply(rows, t1, new)
        self.assertEqual(s["a"][0], 6.0)
        self.assertTrue(s["a"][1].startswith("(a)"))
        self.assertAlmostEqual(s["b"][0], 5.0)  # 3 B / 6 GB x 10 GB
        self.assertTrue(s["b"][1].startswith("(b)"))
        self.assertEqual((s["c"][0], s["c"][2]), (2000.0, None))
        self.assertTrue(s["c"][1].startswith("(c)"))
        self.assertAlmostEqual(s["d"][0], 5 * (6 + 5) / 20)  # code rate over a and b: 11 B / 20 GB
        self.assertTrue(s["d"][1].startswith("(d)"))
        self.assertNotIn("e", s)

    def test_build_caps_at_three_reads_and_reports_the_shortfall(self):
        rows = [src("big"), src("small"), src("ind-xx-fw2", lane="indic"), src("p", status="on hold, #1223")]
        shares = {"code": (99.0, "proportional"), "indic-xx": (1.0, "proportional")}
        sup = {"big": (900.0, "", 1.0), "small": (100.0, "", 0.5), "ind-xx-fw2": (2.0, "", 0.25)}
        out = {r["pack_id"]: r for r in c1.build(rows, shares, sup)}
        self.assertEqual((out["big"]["demand_tokens_b"], out["small"]["demand_tokens_b"]), ("891.000", "99.000"))
        self.assertEqual(out["small"]["stored_gb_to_read"], "198.000")  # 99 B / 0.5 B per GB
        x = out["ind-xx-fw2"]  # demand 10 B on a 2 B source: 5 reads, capped at 3
        self.assertEqual((x["lane"], x["lane_cap_b"]), ("indic-xx", "10.000"))
        self.assertEqual((x["demand_tokens_b"], x["cap_tokens_b"], x["shortfall_tokens_b"]), ("10.000", "6.000", "4.000"))
        self.assertEqual((x["reads_in_first_1t"], x["unique_tokens_to_shard_b"], x["stored_gb_to_read"]),
                         ("3.000", "2.000", "8.000"))
        self.assertIn("over 3 reads", x["note"])
        self.assertEqual((out["p"]["queued"], out["p"]["cap_tokens_b"]), ("no", "0.000"))

    def test_zero_lane_and_tsai_only_row(self):
        rows = [src("syn", lane="english"), src("gated"), src("open")]
        rows[1]["worker"] = "tsai-only"
        c1.SYNTHETIC["syn"] = "synthetic-text"
        try:
            shares = {"synthetic-text": (5.0, "zero, open"), "code": (9.5, "proportional")}
            sup = {"syn": (10.0, "", 1.0), "gated": (30.0, "", 1.0), "open": (70.0, "", 1.0)}
            out = {r["pack_id"]: r for r in c1.build(rows, shares, sup)}
        finally:
            del c1.SYNTHETIC["syn"]
        self.assertEqual((out["syn"]["lane_cap_b"], out["syn"]["cap_tokens_b"], out["syn"]["shortfall_tokens_b"]),
                         ("0.000", "0.000", "50.000"))
        self.assertEqual({out["gated"][k] for k in c1.COUNT_FIELDS}, {""})
        self.assertEqual(out["gated"]["note"], "a TSAI-only restricted source: TSAI sets the cap")
        self.assertEqual(out["open"]["cap_tokens_b"], "66.500")  # 95 B x 70 / 100: the gated row's supply counts
        self.assertEqual(c1.lane_of(src("x", lane="english")), "web")

    def test_shares_must_add_up(self):
        lanes = [dict(lane="indic", share_pct="8"), dict(lane="code", share_pct="91")]
        with self.assertRaises(SystemExit):
            c1.lane_shares(lanes, [dict(lang="hi", share_of_batch_pct="8")])
        lanes[1]["share_pct"] = "92"
        with self.assertRaises(SystemExit):
            c1.lane_shares(lanes, [dict(lang="hi", share_of_batch_pct="7.5")])
        self.assertEqual(c1.lane_shares(lanes, [dict(lang="hi", share_of_batch_pct="8")])["indic-hi"][0], 8.0)

    def test_a_lane_with_a_share_needs_a_queued_source(self):
        with self.assertRaises(SystemExit):
            c1.build([src("a")], {"code": (50.0, "proportional"), "math": (50.0, "proportional")}, {"a": (1.0, "", 1.0)})


if __name__ == "__main__":
    unittest.main()
