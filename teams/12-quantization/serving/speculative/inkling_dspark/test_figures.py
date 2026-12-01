"""CPU checks for figures/make_figures.py: every SVG parses as XML, a rerun gives byte-identical SVGs (needs fonttools and brotli,
else that one test is skipped), the numbers written in the SVGs are the ones in the results JSON, light and dark carry the same
text, and the one animation is a slow loop that stops under prefers-reduced-motion and leaves a complete static frame."""
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
RES = HERE / "results"
NAMES = ("step", "speedup", "position", "neartie")
THEMES = ("light", "dark")


def have_font_tools():
    return all(importlib.util.find_spec(m) for m in ("fontTools", "brotli"))


def texts(path):
    """The visible strings of an SVG (every <text>), in document order."""
    root = ET.parse(path).getroot()
    return ["".join(t.itertext()) for t in root.iter("{http://www.w3.org/2000/svg}text")]


def run_make(out, *extra):
    subprocess.run([sys.executable, "-I", "-B", str(FIG / "make_figures.py"), "--out", str(out), *extra],
                   check=True, capture_output=True, text=True)


class Figures(unittest.TestCase):
    def test_all_svgs_exist_and_parse(self):
        for name in NAMES:
            for theme in THEMES:
                path = FIG / f"{name}-{theme}.svg"
                self.assertTrue(path.exists(), path.name)
                root = ET.parse(path).getroot()
                self.assertTrue(root.tag.endswith("svg"), path.name)
                self.assertIn("viewBox", root.attrib)
                self.assertTrue(any(el.tag.endswith("title") and (el.text or "").strip() for el in root.iter()), f"{path.name}: no title")

    def test_light_and_dark_carry_the_same_text(self):
        for name in NAMES:
            self.assertEqual(texts(FIG / f"{name}-light.svg"), texts(FIG / f"{name}-dark.svg"), name)

    @unittest.skipUnless(have_font_tools(), "needs fonttools and brotli (pip install fonttools==4.68.0 brotli==1.2.1)")
    def test_rerun_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as temp:
            run_make(temp)
            for name in NAMES:
                for theme in THEMES:
                    f = f"{name}-{theme}.svg"
                    self.assertEqual((Path(temp) / f).read_bytes(), (FIG / f).read_bytes(), f)
            self.assertEqual((Path(temp) / "values.json").read_bytes(), (FIG / "values.json").read_bytes())

    @unittest.skipUnless(have_font_tools(), "needs fonttools and brotli")
    def test_static_frame_is_complete_and_has_no_motion(self):
        with tempfile.TemporaryDirectory() as temp:
            run_make(temp, "--static")
            for name in NAMES:
                for theme in THEMES:
                    static = (Path(temp) / f"{name}-{theme}.svg").read_text(encoding="utf-8")
                    self.assertNotIn("@keyframes", static, name)
                    self.assertNotIn("animation", static, name)
                    self.assertEqual(texts(Path(temp) / f"{name}-{theme}.svg"), texts(FIG / f"{name}-{theme}.svg"), name)

    def test_only_the_step_figure_loops_and_it_respects_reduced_motion(self):
        for theme in THEMES:
            step = (FIG / f"step-{theme}.svg").read_text(encoding="utf-8")
            m = re.search(r"\.hl\{animation:hl ([\d.]+)s ease-in-out infinite\}", step)
            self.assertIsNotNone(m, "the highlight loop")
            self.assertTrue(4 <= float(m.group(1)) <= 6, "a loop of about 4 to 6 s")
            self.assertIn("@media (prefers-reduced-motion:no-preference){@keyframes hl", step)
            self.assertIn("@media (prefers-reduced-motion:reduce){.hl{animation:none!important;opacity:0}}", step)
            self.assertIn('class="hl"', step)
            self.assertTrue(all('opacity="0"' in x for x in re.findall(r'<rect class="hl"[^>]*>', step)), "highlights start invisible")
            for name in ("speedup", "position", "neartie"):
                other = (FIG / f"{name}-{theme}.svg").read_text(encoding="utf-8")
                self.assertNotIn("infinite", other, name)
                self.assertNotIn("@keyframes hl", other, name)
                self.assertIn("prefers-reduced-motion:no-preference", other, name)

    def test_numbers_in_the_svgs_are_the_results(self):
        cb = json.loads((RES / "a3_counterbalanced_stats.json").read_text())
        fx = json.loads((RES / "a3_stats.json").read_text())
        d1 = json.loads((RES / "d1_dspark_divergence.json").read_text())
        mode = {m["mode"]: m for m in cb["modes"]}
        fixed = {m["mode"]: m for m in fx["modes"]}
        for theme in THEMES:
            # speedup: for each drafted mode, pooled value with its interval, the fixed-order one, and the three rounds
            t = texts(FIG / f"speedup-{theme}.svg")
            for md in ("dspark:default", "dspark:7"):
                m, f = mode[md], fixed[md]
                want = [f"{m['speedup']:.2f} [{m['speedup_ci95'][0]:.2f}, {m['speedup_ci95'][1]:.2f}]",
                        f"{f['speedup']:.2f} [{f['speedup_ci95'][0]:.2f}, {f['speedup_ci95'][1]:.2f}]"] + [f"{x:.2f}" for x in m["speedup_by_round"]]
                for w in want:
                    self.assertIn(w, t, (theme, md, w))
            moved = max(abs(mode[md]["speedup"] - fixed[md]["speedup"]) for md in ("dspark:default", "dspark:7"))
            self.assertIn(f"Rotating the run order moved the speed-up by at most {moved:.2f}", t)
            # step: tokens per verify step
            t = texts(FIG / f"step-{theme}.svg")
            self.assertIn(f"{mode['dspark:default']['mean_accepted_length_per_verify_step']:.2f}", t)
            self.assertIn(f"{mode['dspark:7']['mean_accepted_length_per_verify_step']:.2f} at 7 drafted", t)
            self.assertIn(f"DSPARK PROPOSES {round(mode['dspark:default']['drafted_per_verify_step'])}", t)
            # position: mean by position and by round, and the ratios
            t = " ".join(texts(FIG / f"position-{theme}.svg"))
            for key in ("position_effect", "round_effect"):
                e = cb[key]
                for x in e["mean_normalised_speed"]:
                    self.assertIn(f"{x:.3f}", t, (theme, key))
                lo, hi = e["ratio_3_over_1_ci95_prompts"]
                self.assertIn(f"{e['ratio_3_over_1']:.3f} [{lo:.3f}, {hi:.3f}]", t, (theme, key))
            # neartie: the gaps at the splits and the quantiles
            t = texts(FIG / f"neartie-{theme}.svg")
            joined = " ".join(t)
            s = d1["summary"]
            for pid in s["alone_1_vs_dspark_3"]["differing"]:
                row = next(x for x in d1["per_prompt"] if x["id"] == pid)["alone_1_vs_dspark_3"]
                self.assertIn(f"{row['a']['gap_nats']:.2g}", t, (theme, pid))
                self.assertIn(f"{row['b']['gap_nats']:.2g}", t, (theme, pid))
                self.assertIn(f"smaller gap at {row['n_positions_with_smaller_gap_a']} of {row['n_positions_pooled']:,} positions (alone), "
                              f"{row['n_positions_with_smaller_gap_b']} (DSpark)", t, (theme, pid))
            G = s["alone_1_all_positions_gap_nats"]
            for name, key in (("min", "min"), ("1st pct", "p01"), ("5th", "p05"), ("10th", "p10"), ("median", "median")):
                self.assertIn(f"{name} {G[key]:.2g}", t, (theme, name))
            self.assertIn(f"gap below 0.1 nats: {100 * G['frac_below_0p1']:.1f}% of positions", joined)
            self.assertIn(f"ALL {G['n']:,} POSITIONS OF THE MODEL ALONE", t)

    def test_no_personal_paths_or_dashes_in_the_svgs(self):
        for path in FIG.glob("*.svg"):
            text = path.read_text(encoding="utf-8")
            for bad in ("/" + "Users" + "/", "~/" + "Workspace", chr(0x2014)):
                self.assertNotIn(bad, text, (path.name, bad))
            self.assertIsNone(re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text), path.name)


class Readme(unittest.TestCase):
    """The README's headline numbers are the ones in the results, and it embeds each figure as a light and dark picture."""

    def setUp(self):
        self.text = (HERE / "README.md").read_text(encoding="utf-8")

    def test_figures_are_embedded_light_and_dark_with_alt_text(self):
        for name in NAMES:
            self.assertIn(f'<source media="(prefers-color-scheme: dark)" srcset="figures/{name}-dark.svg">', self.text, name)
            self.assertRegex(self.text, rf'<img alt="[^"]{{20,}}" src="figures/{name}-light.svg"', name)

    def test_headline_numbers_match_the_results(self):
        cb = json.loads((RES / "a3_counterbalanced_stats.json").read_text())
        fx = {m["mode"]: m for m in json.loads((RES / "a3_stats.json").read_text())["modes"]}
        m = {x["mode"]: x for x in cb["modes"]}
        for md in ("dspark:default", "dspark:7"):
            e = m[md]
            want = [f"{e['speedup']:.2f} [{e['speedup_ci95'][0]:.2f}, {e['speedup_ci95'][1]:.2f}]", ", ".join(f"{x:.2f}" for x in e["speedup_by_round"]),
                    f"{e['agg_gen_tps_pooled']:.2f}", f"{e['speedup_chat']:.2f}", f"{e['speedup_reason']:.2f}", f"{e['wall_clock_ratio_alone_over_mode']:.2f}",
                    f"{e['drafted']:,} / {e['accepted']:,}", f"{100 * e['accept_rate_per_drafted']:.1f}%",
                    f"{e['mean_accepted_length_per_verify_step']:.2f}", ", ".join(str(x) for x in e["same_text_as_alone_by_round"])]
            for w in want:
                self.assertIn(w, self.text, (md, w))
            self.assertIn(f"{fx[md]['speedup']:.2f}", self.text)
        self.assertIn(f"{m['alone']['agg_gen_tps_pooled']:.2f}", self.text)
        pe, re_ = cb["position_effect"], cb["round_effect"]
        self.assertIn(", ".join(f"{x:.3f}" for x in pe["mean_normalised_speed"]), self.text)
        self.assertIn(", ".join(f"{x:.3f}" for x in re_["mean_normalised_speed"]), self.text)
        self.assertIn(f"{pe['ratio_3_over_1']:.3f}", self.text)
        self.assertIn(f"{re_['ratio_3_over_1']:.3f}", self.text)
        first = {l["mode"]: l["agg_gen_tps"] for l in cb["launches"] if l["position"] == 1}
        mean = {md: sum(l["agg_gen_tps"] for l in cb["launches"] if l["mode"] == md) / 3 for md in first}
        self.assertIn(f"{100 * (1 - first['dspark:default'] / mean['dspark:default']):.1f}% (3 drafted)", self.text)
        self.assertIn(f"{100 * (1 - first['dspark:7'] / mean['dspark:7']):.1f}% (7 drafted)", self.text)
        self.assertIn(f"{100 * (1 - pe['mean_normalised_speed'][0]):.1f}%", self.text)
        self.assertIn("{:.2f}, {:.2f}, {:.2f}".format(*m["alone"]["agg_gen_tps_by_position"]), self.text)
        self.assertIn(f"{100 * (m['alone']['agg_gen_tps_pooled'] / fx['alone']['agg_gen_tps'] - 1):.0f}% higher", self.text.replace("about 11%", "about 11%"))

    def test_no_dashes_paths_or_addresses(self):
        for bad in ("/" + "Users" + "/", "~/" + "Workspace", chr(0x2014)):
            self.assertNotIn(bad, self.text, bad)
        self.assertIsNone(re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", self.text))


if __name__ == "__main__":
    unittest.main()
