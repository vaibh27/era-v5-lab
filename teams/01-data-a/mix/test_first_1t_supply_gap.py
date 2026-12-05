import hashlib
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

import first_1t_supply_gap as gap


class SupplyGapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources, cls.candidates = gap.load_sources(
            gap.TEAMS, gap.DATA / "g2_caps_1406.csv", gap.read_b2_coverage(gap.TEAMS)
        )
        cls.split = gap.read(gap.TEAMS / "02-data-b/mix/indic_share_v2.csv")
        cls.results = {
            (r["lane"], r["language"]): r
            for r in gap.summarize(cls.sources, cls.candidates, cls.split)
        }

    def test_ruling_totals_and_caps(self):
        lanes = [r for (lane, lang), r in self.results.items() if not lang]
        self.assertEqual(len(lanes), 8)
        self.assertEqual(sum(r["demand_b"] for r in lanes), 1000)
        self.assertEqual(sum(r["three_read_upper_b"] + r["three_read_gap_b"] for r in lanes), 1000)
        self.assertEqual(sum(r["one_read_gap_b"] for r in lanes).quantize(Decimal("0.01")), Decimal("490.60"))
        self.assertEqual(sum(r["three_read_gap_b"] for r in lanes).quantize(Decimal("0.01")), Decimal("306.71"))
        for r in lanes:
            self.assertLessEqual(r["one_read_cap_b"], r["three_read_upper_b"])
            self.assertLessEqual(r["three_read_upper_b"], 3 * r["known_supply_b"])
        cadj = self.results["code-adjacent", ""]
        self.assertEqual(cadj["one_read_gap_b"], Decimal("78.6"))
        self.assertEqual(cadj["three_read_gap_b"], Decimal("75.8"))
        self.assertEqual(cadj["disputed_inventory_b"], Decimal("10.962958560"))

    def test_indic_caps_are_language_specific(self):
        indic = self.results["Indic", ""]
        langs = [r for (lane, lang), r in self.results.items() if lang and lane == "Indic"]
        self.assertEqual(indic["demand_b"], 80)
        self.assertEqual(indic["one_read_cap_b"], sum(r["one_read_cap_b"] for r in langs))
        self.assertEqual(indic["three_read_upper_b"], sum(r["three_read_upper_b"] for r in langs))
        self.assertEqual({r["language"] for r in langs if r["three_read_gap_b"]}, {"gu", "ml", "or", "sa"})
        self.assertEqual(indic["three_read_gap_b"].quantize(Decimal("0.01")), Decimal("16.52"))
        self.assertEqual(indic["staged_shared_train_b"], Decimal("0.713181479"))

    def test_unknown_caps_and_restricted_workers(self):
        synthetic = self.results["synthetic code", ""]
        self.assertIsNone(synthetic["current_g2_cap_b"])
        self.assertIsNone(synthetic["reads_needed"])
        self.assertGreater(synthetic["unresolved_planned_rows"], 0)
        self.assertEqual(self.results["synthetic text", ""]["current_g2_cap_b"], 0)
        real = self.results["real code", ""]
        self.assertEqual(real["inventory_shared_b"], Decimal("0.9"))
        self.assertEqual(real["inventory_tsai_only_b"], Decimal("84.302056073"))
        self.assertEqual(real["inventory_shared_three_read_upper_b"], Decimal("2.7"))
        restricted = [r for r in self.sources if r["worker"] == "tsai-only"]
        queued_synthetic = [r for r in restricted if r["lane"] == "synthetic code"]
        self.assertTrue(queued_synthetic)
        self.assertTrue(all(r.get("inventory_b") is None for r in queued_synthetic))
        self.assertTrue(all(r["legacy_g2_supply_b"] is None and r["legacy_g2_cap_b"] is None for r in restricted))
        proposed = [r for r in self.sources if r["status"] == "proposed or held; #1223"]
        self.assertEqual(len(proposed), 29)
        self.assertTrue(all(r["legacy_g2_cap_b"] == 0 and "inventory_b" not in r for r in proposed))
        self.assertEqual(self.results["Indic", ""]["legacy_g2_shared_cap_b"], Decimal("63.484"))

    def test_overlap_and_unapproved_candidates(self):
        index = {r["dataset"]: r for r in self.candidates}
        self.assertEqual(self.results["real web text", ""]["known_supply_b"], Decimal("1542.976223882"))
        self.assertEqual(self.results["science", ""]["known_supply_b"], Decimal("1269.150994905"))
        self.assertIsNone(index["peS2o"]["potential_b"])
        self.assertEqual(index["finemath-3plus"]["potential_b"], Decimal("22.4"))
        self.assertIsNone(index["the-stack-github-issues"]["potential_b"])
        card_only = [r for r in self.candidates if r["card_tokens"] and r["raw_p1536_b"] is None]
        self.assertTrue(card_only)
        self.assertTrue(all(r["potential_b"] is None for r in card_only))
        self.assertIsNone(index["OpenCodeInstruct"]["potential_b"])
        self.assertEqual(index["smollm-corpus cosmopedia-v2"]["standalone_three_read_gap_reduction_b"], 50)
        self.assertEqual(self.results["synthetic text", ""]["known_supply_b"], 0)
        self.assertTrue(all("inventory_b" not in r for r in self.candidates))
        all_rows = self.sources + self.candidates
        self.assertEqual(sum(r.get("b2_coverage_packs", 0) for r in all_rows), 167)
        self.assertEqual(sum(r.get("b2_pilot_packs", 0) for r in all_rows), 156)
        self.assertEqual({r["dataset"] for r in all_rows if r.get("b2_coverage_alignment") ==
                          "B1 revision missing or differs"}, {"dolma"})
        with self.assertRaisesRegex(ValueError, "Duplicate inventory key"):
            gap.index(self.sources + self.sources[:1], gap.by_pack)

    def test_scenario_and_policy_limits(self):
        over_policy = {key for key, r in self.results.items() if r["read_limit_status"] == "over policy and scenario"}
        self.assertEqual(over_policy, {("real code", ""), ("code-adjacent", ""), ("Indic", "gu"),
                                       ("Indic", "or"), ("Indic", "sa")})
        self.assertEqual(self.results["Indic", "ml"]["read_limit_status"], "over scenario only")
        self.assertEqual(self.results["synthetic text", ""]["read_limit_status"], "unquantified")
        self.assertEqual(gap.read_status(4, 1), "over scenario only")
        self.assertEqual(gap.read_status(3, 1), "within both")

    def test_release_files_exclude_restricted_metadata(self):
        identifiers = gap.restricted_identifiers(self.sources)
        counts = {r["card_tokens"].casefold() for r in self.sources
                  if r["worker"] == "tsai-only" and r.get("card_tokens")}
        public_sources = gap.read(gap.DATA / "sources.csv")
        redacted = [r for r in public_sources if r["worker"] == "tsai-only"]
        self.assertEqual(len(redacted), 12)
        for row in redacted:
            self.assertEqual(row["source"], gap.RESTRICTED)
            for key in ("revision", "licence", "licence_source", "config", "card_tokens",
                        "legacy_g2_supply_b", "legacy_g2_cap_b"):
                self.assertFalse(row[key])
        snapshot = gap.read(gap.DATA / "g2_caps_1406.csv")
        self.assertEqual({r["pack_id"] for r in snapshot if not r["cap_tokens_b"]},
                         {r["pack_id"] for r in redacted})
        names = {"pack_id", "component_of"}  # TSAI permits pack codes.
        for path in gap.DATA.glob("*.csv"):
            for row in gap.read(path):
                for key, value in row.items():
                    if key not in names:
                        self.assertFalse(any(item in value.casefold() for item in identifiers | counts), (path, key))
        code_fields = {r["pack_id"].casefold() for r in redacted}
        for path in gap.HERE.glob("*first_1t_supply_gap.*"):
            body = path.read_text().casefold()
            for pack in code_fields:
                body = body.replace(pack, "")
            self.assertFalse(any(item in body for item in identifiers | counts), path)

    def test_pins_and_reproducible_outputs(self):
        for line in (gap.DATA / "inputs.sha256").read_text().splitlines():
            expected, name = line.split(maxsplit=1)
            self.assertEqual(hashlib.sha256((gap.TEAMS.parent / name).read_bytes()).hexdigest(), expected, name)
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run([sys.executable, "-I", str(gap.HERE / "first_1t_supply_gap.py"), "--out", directory],
                           check=True)
            for filename in ("sources.csv", "lanes.csv", "candidates.csv"):
                self.assertEqual((Path(directory) / filename).read_bytes(), (gap.DATA / filename).read_bytes())


if __name__ == "__main__":
    unittest.main()
