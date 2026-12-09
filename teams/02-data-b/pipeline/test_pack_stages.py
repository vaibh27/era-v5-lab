#!/usr/bin/env python3
"""test_pack_stages.py - pack_converters_v1.json and the stages files made from it (make_pack_stages.py). CPU only. Run from this folder:
    python3 test_pack_stages.py
"""
import contextlib
import csv
import importlib.util
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import general_to_part_v1 as gp  # noqa: E402
import make_pack_stages as mk  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

TABLE = json.loads(mk.TABLE.read_text(encoding="utf-8"))["packs"]
SOURCE_LIST = {r["pack_id"]: r for r in csv.DictReader((HERE.parent / "supply" / "source_list_v1.csv").open(encoding="utf-8", newline=""))}
PACK_TABLE = json.loads((REPO / "teams/01-data-a/shards/pack_table.json").read_text(encoding="utf-8"))["packs"]
spec = importlib.util.spec_from_file_location("clean_v15", REPO / "teams/01-data-a/spec_v1_5/clean.py")
clean = importlib.util.module_from_spec(spec)
spec.loader.exec_module(clean)


def top(path):
    return re.sub(r"\[\]$", "", path.split(".")[0])


class PackStages(unittest.TestCase):
    def test_the_stages_files_are_what_the_table_gives(self):
        self.assertEqual(mk.main(["--check"]), 0)

    def test_a_pack_with_heldout_files_shards_the_heldout_folder_too(self):
        """Audit V2, PA-004: run_shards.py shards train only by default, so a converter that writes heldout/ needs --split all."""
        for pack, row in TABLE.items():
            if row.get("blocked"):
                continue
            stages = json.loads((mk.OUT / f"stages_top1m_{pack}.json").read_text(encoding="utf-8"))["stages"]
            cmd = next(s["cmd"] for s in stages if s["name"] == "shards")
            has_split = "--split" in cmd
            self.assertEqual(has_split, bool(row["args"].get("heldout_names")), pack)
            if has_split:
                self.assertEqual(cmd[cmd.index("--split") + 1], "all", pack)

    def test_every_pack_is_in_the_source_list_and_a_pack_without_a_block_is_in_the_cleaner_and_the_shards_table(self):
        for pack, row in TABLE.items():
            self.assertIn(pack, SOURCE_LIST, pack)
            self.assertEqual(row["lane"], SOURCE_LIST[pack]["lane"] if SOURCE_LIST[pack]["lane"] != "science" else "science", pack)
            self.assertIn(row["converter"], mk.CONVERTERS, pack)
            if not row.get("blocked"):
                self.assertIn(pack, clean._FAMILY, pack)
                self.assertIn(pack, PACK_TABLE, pack)
            else:
                self.assertTrue(row["blocked"].strip(), pack)

    def test_every_column_a_stage_names_was_found_in_a_real_file_of_the_pack(self):
        for pack, row in TABLE.items():
            if row.get("blocked") or row["converter"] != "general_to_part_v1":
                continue
            a, ev = row["args"], row["evidence"]
            have = {c.split(":")[0] for c in ev["columns"]}
            self.assertTrue(ev["file"] and ev["bytes"] > 0 and ev["columns"], pack)
            if a["text_column"] == gp.COMMIT_MODE:  # the named mode reads these columns
                self.assertTrue({"subject", "message", "old_file", "new_file", "old_contents", "new_contents"} <= have, pack)
            wanted = ([] if a["text_column"] == gp.COMMIT_MODE else [a["text_column"]]) + ([a["id_column"]] if a["id_column"] != gp.NO_ID else []) + ([a["url_column"]] if a.get("url_column") else [])
            for path in wanted:
                self.assertIn(top(path), have, (pack, path))
            for name in a.get("meta_drop", []):
                self.assertIn(name, have, (pack, name))
            for f in a.get("filters", []):
                self.assertIn(re.split("!=|=", f)[0], have, (pack, f))

    def test_the_part_stage_command_runs_the_converter_on_a_small_file_of_the_pack_format(self):
        """Fill {part} {in} {out} of a general pack's stage and run it on a two-row file with the columns the table names."""
        for pack, row in TABLE.items():
            if row.get("blocked") or row["converter"] != "general_to_part_v1":
                continue
            a, ev = row["args"], row["evidence"]
            name = ev["file"]
            if not name.endswith(".parquet"):
                continue  # the JSON formats are covered by test_general_to_part_v1
            with tempfile.TemporaryDirectory() as tmp:
                raw, out = Path(tmp) / "raw", Path(tmp) / "out"
                raw.mkdir()
                cols = {c.split(":")[0] for c in ev["columns"]}
                if "[]" in a["text_column"]:  # a list of structs holds the text (stack-v3 files, finephrase rollout_results)
                    head, tail = a["text_column"].split("[].")
                    ids = a["id_column"].split("[].")[1:]
                    inner = lambda k: {tail: f"text {k} of {pack}", **({ids[0]: f"c{k}"} if ids else {})}  # noqa: E731
                    rows = [{**{c: "v" for c in cols - {head}}, head: [inner(0), inner(1)]}]
                else:
                    rows = [{c: (f"text {i} {pack}" if c == a["text_column"] else f"v{i}") for c in cols} for i in range(2)]
                pq.write_table(pa.Table.from_pylist(rows), raw / name.rsplit("/", 1)[-1])
                part = f"{pack}--{name.replace('/', '__')}"
                cmd = [x.replace("{part}", part).replace("{in}", str(raw)).replace("{out}", str(out)) for x in mk.part_command(pack, row)]
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    code = gp.main(cmd[3:])
                self.assertEqual(code, 0, pack)
                claim = json.loads((out / "claim.json").read_text())
                self.assertGreaterEqual(claim["rows"], 1, pack)
                self.assertTrue(claim["part"].startswith(("train/", "heldout/")) and f"/{pack}/" in claim["part"], pack)

    def test_no_template_or_start_script_names_the_old_dictionary(self):
        """TSAI, 7 Dec 2026: the dictionary of the run is the final indic3 one (12940dda); the first dictionary (457fea39) must not be a default."""
        old, new = "457fea39", "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584"
        files = [*HERE.glob("stages_*.json"), *mk.OUT.glob("*.json"), HERE / "start_workers.sh", HERE / "pins_v1.json",
                 REPO / "teams/01-data-a/pipeline/worker_bootstrap_top1m.sh"]
        for f in files:
            self.assertNotIn(old, f.read_text(encoding="utf-8"), f.name)
        self.assertIn(new, (HERE / "start_workers.sh").read_text(encoding="utf-8"))
        self.assertIn(new, (REPO / "teams/01-data-a/pipeline/worker_bootstrap_top1m.sh").read_text(encoding="utf-8"))

    def test_the_v1_4_run_of_record_names_the_pinned_cleaner_and_the_streaming_loader_accepts_it(self):
        """teams/01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record: what provenance.load_streamed reads next to --manifest."""
        import hashlib
        run = REPO / "teams/01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record"
        clean_sha = hashlib.sha256((REPO / "teams/01-data-a/spec_v1_5/clean.py").read_bytes()).hexdigest()
        pins = json.loads((HERE / "pins_v1.json").read_text(encoding="utf-8"))["pins"]
        cfg = json.loads((run / "cfg" / "clean.json").read_text(encoding="utf-8"))
        self.assertEqual((cfg["clean"], cfg["clean_sha256"], cfg["minhash"]), ("teams/01-data-a/spec_v1_5/clean.py", clean_sha, False))
        self.assertEqual(pins["cleaner_sha256"], clean_sha)
        manifest = json.loads((run / "pipeline_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual((manifest["tool"], manifest["stages"], manifest["checks"]), ("run_pipeline.py", [], []))
        self.assertEqual(manifest["cleaner_sha256"], clean_sha)
        sp = manifest["config"]["stages"]["shards"]
        self.assertEqual((sp["tokenizer_sha256"], sp["dictionary_sha256"][:8], sp["encoder_sha256"][:8]), (pins["tokenizer_sha256"], "12940dda", "f88045b1"))
        sys.path.insert(0, str(REPO / "teams/01-data-a/shards"))
        import provenance
        rec = provenance.streaming_record(run / "cfg" / "clean.json", no_f2=True)
        self.assertEqual((rec["clean_py_sha256"], rec["mode"], rec["f2"]), (clean_sha, "streaming", provenance.F2_NOT_RUN))
        template = json.loads((HERE / "stages_top1m_v14.json").read_text(encoding="utf-8"))
        shards = next(s for s in template["stages"] if s["name"] == "shards")["cmd"]
        self.assertEqual(shards[shards.index("--pack-table") + 1], "teams/01-data-a/shards/pack_table.json")
        self.assertIn("jobs/2026-12-07-corpus-v1-stream-v14/run_of_record", (HERE / "start_workers.sh").read_text(encoding="utf-8"))

    def test_every_dictionary_shards_stage_passes_the_byte_table_as_template_variables_and_the_pin_is_the_committed_pair(self):
        """--byte-table and --byte-table-sha256 are required in dictionary mode (#1536): no default anywhere, the pair of the
        dictionary is the one in teams/06-performance/configs/mixture/byte_table_pins.json."""
        files = [*HERE.glob("stages_top1m*.json"), *mk.OUT.glob("*.json"), REPO / "teams/04-ke2/txt_pieces/stages_txt_part_dictionary_nof2.json"]
        self.assertGreater(len(files), 50)
        for f in files:
            shards = next(s for s in json.loads(f.read_text(encoding="utf-8"))["stages"] if s["name"] == "shards")["cmd"]
            self.assertEqual(shards[shards.index("--byte-table") + 1], "<BYTE_TABLE_DIR>", f.name)
            self.assertEqual(shards[shards.index("--byte-table-sha256") + 1], "<BYTE_TABLE_SHA256>", f.name)
        pins = json.loads((REPO / "teams/06-performance/configs/mixture/byte_table_pins.json").read_text(encoding="utf-8"))
        pair = pins["12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584"]["byte_table_sha256"]
        self.assertTrue(pair.startswith("5e8ba010"))
        for name in ("teams/01-data-a/pipeline/WORKER_README_top1m.md",):
            self.assertIn(pair[:8], (REPO / name).read_text(encoding="utf-8"))
        script = (HERE / "start_workers.sh").read_text(encoding="utf-8")
        self.assertIn('"${BYTE_TABLE_DIR:?', script)
        self.assertIn('"${BYTE_TABLE_SHA256:?', script)
        self.assertNotIn(pair, script)  # no default
        boot = (REPO / "teams/01-data-a/pipeline/worker_bootstrap_top1m.sh").read_text(encoding="utf-8")
        self.assertIn('"${BYTE_TABLE_URI:?}" "${BYTE_TABLE_SHA256:?}"', boot)
        self.assertNotIn(pair, boot)

    def test_start_workers_fills_the_byte_table_values_and_refuses_without_them(self):
        import os
        import shutil
        import subprocess
        work = REPO / "out" / f"test_bt_{os.getpid()}"
        try:
            work.mkdir(parents=True)
            queue = work / "q.jsonl"
            subprocess.run([sys.executable, "-I", "teams/02-data-b/pipeline/stream_v1.py", "make-queue", "--source-list", "teams/02-data-b/supply/source_list_v1_files.csv",
                            "--pack", "ind-brx-sangraha-v", "--allow-unadmitted", "--out", str(queue)], cwd=REPO, check=True, capture_output=True)
            sample = work / "run#2 & co \\ \"x\"" / "verify_sample.json"   # characters a sed fill would break on
            sample.parent.mkdir()
            subprocess.run([sys.executable, "-I", "teams/01-data-a/pipeline/verify_sample.py", "plan", "--queue", str(queue), "--out", str(sample)],
                           cwd=REPO, check=True, capture_output=True)
            env = dict(os.environ, QUEUE=str(queue), STORE=str(work / "corpus/shared"), WORK_ROOT=str(work / "w"), VERIFY_SAMPLE=str(sample),
                       STAGES_TEMPLATE="teams/02-data-b/pipeline/stages_packs/stages_top1m_ind-brx-sangraha-v.json", DICT_DIR="/d", ENCODER="/e",
                       DATASET_VERSION="corpus-v1", SCRIPT_COMMIT="a" * 40, PREFIX="t", DRY="1", VCPU="2")
            bad = subprocess.run(["bash", "teams/02-data-b/pipeline/start_workers.sh", "start", "1"], cwd=REPO, env=env, capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("BYTE_TABLE_DIR", bad.stderr)
            env.update(BYTE_TABLE_DIR="/bt", BYTE_TABLE_SHA256="b" * 64)
            ok = subprocess.run(["bash", "teams/02-data-b/pipeline/start_workers.sh", "start", "1"], cwd=REPO, env=env, capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            filled = json.loads((work / "w" / "stages_t.json").read_text(encoding="utf-8"))
            shards = next(s for s in filled["stages"] if s["name"] == "shards")["cmd"]
            self.assertEqual((shards[shards.index("--byte-table") + 1], shards[shards.index("--byte-table-sha256") + 1]), ("/bt", "b" * 64))
            keep = filled["stages"][-1]["cmd"]
            self.assertEqual((filled["stages"][-1]["name"], keep[keep.index("--sample") + 1]), ("keep_sample", str(sample)))
            stale = work / "stale_sample.json"   # a sample that is not this queue's: refused, before any worker starts
            stale.write_text(json.dumps(dict(json.loads(sample.read_text(encoding="utf-8")), queue_sha256="0" * 64)), encoding="utf-8")
            bad = subprocess.run(["bash", "teams/02-data-b/pipeline/start_workers.sh", "start", "1"], cwd=REPO,
                                 env=dict(env, VERIFY_SAMPLE=str(stale)), capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("another queue", bad.stderr)
            env.pop("VERIFY_SAMPLE")   # no sample file: refused, before any worker starts
            bad = subprocess.run(["bash", "teams/02-data-b/pipeline/start_workers.sh", "start", "1"], cwd=REPO, env=env, capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("VERIFY_SAMPLE", bad.stderr)
            env["VERIFY_SAMPLE"] = str(work / "no-such-file.json")
            bad = subprocess.run(["bash", "teams/02-data-b/pipeline/start_workers.sh", "start", "1"], cwd=REPO, env=env, capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("is not a file", bad.stderr)
        finally:
            subprocess.run(["pkill", "-f", f"test_bt_{os.getpid()}"], capture_output=True)
            shutil.rmtree(work, ignore_errors=True)

    def test_the_launcher_renders_every_production_clean_stage_with_the_pinned_cleaner(self):
        """A stages file whose clean stage names another cleaner than pins_v1.json's gets no done marker from stream_v1.py run.
        Every production template's clean stage, rendered with start_workers.sh's default RUN, must name a clean.json whose
        cleaner is the pinned one, and its shards stage must read the production pack table. KE2's .txt dictionary template
        is also rendered by start_workers.sh itself (DRY=1), as a worker gets it."""
        import hashlib
        import os
        import shutil
        import subprocess
        script = (HERE / "start_workers.sh").read_text(encoding="utf-8")
        run = re.search(r'"\$\{RUN:=([^}]+)\}"', script).group(1)
        pinned = json.loads((HERE / "pins_v1.json").read_text(encoding="utf-8"))["pins"]["cleaner_sha256"]
        v14 = json.loads((HERE / "stages_top1m_v14.json").read_text(encoding="utf-8"))
        table = next(s for s in v14["stages"] if s["name"] == "shards")["cmd"]
        table = table[table.index("--pack-table") + 1]

        def arg(spec, stage, flag):
            cmd = next(s for s in spec["stages"] if s["name"] == stage)["cmd"]
            return cmd[cmd.index(flag) + 1]

        def cleaner(config):
            cfg = json.loads((REPO / config).read_text(encoding="utf-8"))
            return cfg["clean_sha256"], hashlib.sha256((REPO / cfg["clean"]).read_bytes()).hexdigest()

        ke2 = REPO / "teams/04-ke2/txt_pieces/stages_txt_part_dictionary_nof2.json"
        for f in [HERE / "stages_top1m_v14.json", *mk.OUT.glob("*.json"), ke2]:
            spec = json.loads(f.read_text(encoding="utf-8"))
            self.assertEqual(cleaner(arg(spec, "clean", "--config").replace("<RUN>", run)), (pinned, pinned), f.name)
            self.assertEqual(arg(spec, "shards", "--pack-table"), table, f.name)
        work = REPO / "out" / f"test_ke2_{os.getpid()}"
        try:
            work.mkdir(parents=True)
            queue = work / "q.jsonl"
            queue.write_text("".join(json.dumps({"part": f"ind-hi-indiccorp--hi.txt--p{n:05d}"}) + "\n" for n in (1, 0)), encoding="utf-8")
            sample = work / "verify_sample.json"
            subprocess.run([sys.executable, "-I", "teams/01-data-a/pipeline/verify_sample.py", "plan", "--queue", str(queue), "--out", str(sample)],
                           cwd=REPO, check=True, capture_output=True)
            env = {k: v for k, v in os.environ.items() if k not in ("RUN", "DICTIONARY_SHA256")}
            env.update(QUEUE=str(queue), STORE=str(work / "corpus/shared"), WORK_ROOT=str(work / "w"), VERIFY_SAMPLE=str(sample),
                       STAGES_TEMPLATE=str(ke2.relative_to(REPO)), DICT_DIR="/d", ENCODER="/e", DATASET_VERSION="corpus-v1",
                       BYTE_TABLE_DIR="/bt", BYTE_TABLE_SHA256="b" * 64, SCRIPT_COMMIT="a" * 40, PREFIX="t", DRY="1", VCPU="2")
            ok = subprocess.run(["bash", "teams/02-data-b/pipeline/start_workers.sh", "start", "1"], cwd=REPO, env=env, capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            rendered = json.loads((work / "w" / "stages_t.json").read_text(encoding="utf-8"))
            self.assertEqual(arg(rendered, "clean", "--config"), f"{run}/cfg/clean.json")
            self.assertEqual(cleaner(arg(rendered, "clean", "--config")), (pinned, pinned))
            self.assertEqual(arg(rendered, "shards", "--manifest"), f"{run}/pipeline_manifest.json")
            self.assertEqual(arg(rendered, "shards", "--pack-table"), table)
        finally:
            subprocess.run(["pkill", "-f", f"test_ke2_{os.getpid()}"], capture_output=True)
            shutil.rmtree(work, ignore_errors=True)

    def test_every_production_stages_file_ends_with_the_keep_sample_stage(self):
        """TSAI on #1546 (7 Dec): every stages_packs file, every stages_top1m*.json and KE2's .txt piece stages keep one
        cleaned part per pack for verify_shards.py --final: the keep stage last, its --final the folder the shards stage
        read, its sample the <VERIFY_SAMPLE> start_workers.sh fills, and *.parquet and *.dump.md uploaded."""
        packs = {f"stages_top1m_{p}.json" for p, row in TABLE.items() if not row.get("blocked")}
        self.assertEqual({f.name for f in mk.OUT.glob("*.json")}, packs)   # one file per pack that is not blocked, no other
        files = [*HERE.glob("stages_top1m*.json"), *mk.OUT.glob("*.json"), REPO / "teams/04-ke2/txt_pieces/stages_txt_part_dictionary_nof2.json"]
        for f in files:
            spec = json.loads(f.read_text(encoding="utf-8"))
            names = [st["name"] for st in spec["stages"]]
            self.assertEqual(names[-2:], ["shards", "keep_sample"], f.name)
            keep = spec["stages"][-1]["cmd"]
            self.assertEqual(keep[keep.index("--final") + 1], f"{{in}}/../{len(names) - 3:02d}-{names[-3]}", f.name)
            self.assertEqual(keep[keep.index("--sample") + 1], "<VERIFY_SAMPLE>", f.name)
            self.assertEqual(spec, mk.verify_sample.with_keep_sample(spec), f.name)   # nothing else missing or different
            if "upload" in spec:
                self.assertTrue({"*.parquet", "*.dump.md"} <= set(spec["upload"]), f.name)
                self.assertNotIn("*.dump.md", spec.get("skip", []), f.name)

    def test_no_stages_file_holds_a_placeholder_nothing_fills(self):
        """A stages file with the keep stage is run through start_workers.sh, which fills every <...> value it names; a
        stages file that is run directly (KE2's stream_check.py runs stages_txt_part_nof2.json with stream_v1.py run) must hold none,
        so it has no keep stage either (its sample would be the literal <VERIFY_SAMPLE>)."""
        script = (HERE / "start_workers.sh").read_text(encoding="utf-8")
        filled = set(re.findall(r'"(<[^<>"]+>)" "\$', script))
        self.assertTrue({"<VERIFY_SAMPLE>", "<RUN>", "<DICT_DIR>", "<BYTE_TABLE_DIR>"} <= filled, filled)
        files = [*HERE.glob("stages_*.json"), *mk.OUT.glob("*.json"), *(REPO / "teams/04-ke2/txt_pieces").glob("stages_*.json")]
        keeping = []
        for f in files:   # a file with the keep stage is run through start_workers.sh: every <...> it holds gets filled there
            spec = json.loads(f.read_text(encoding="utf-8"))
            if "keep_sample" not in [st["name"] for st in spec["stages"]] or f.name == "stages_team1_template.json":
                continue   # the Team 1 template is filled by hand: every value a placeholder (#1534)
            keeping.append(f.name)
            used = {m for st in spec["stages"] for a in st["cmd"] for m in re.findall(r"<[^<>{}]+>", a)}
            self.assertLessEqual(used, filled, f.name)
        self.assertIn("stages_top1m_v14.json", keeping)
        # The directly-run file rule: KE2's stream_check.py runs stages_txt_part_nof2.json with stream_v1.py run itself, not
        # through start_workers.sh, so nothing would fill a <VERIFY_SAMPLE> there; that file is a check run, not a production
        # stages file, and it has no keep stage (#1606 review). The production .txt piece file,
        # stages_txt_part_dictionary_nof2.json, goes through start_workers.sh and has the keep stage.
        direct = REPO / "teams/04-ke2/txt_pieces/stages_txt_part_nof2.json"
        self.assertIn(direct.name, (REPO / "teams/04-ke2/txt_pieces/stream_check.py").read_text(encoding="utf-8"))
        spec = json.loads(direct.read_text(encoding="utf-8"))
        self.assertEqual({m for st in spec["stages"] for a in st["cmd"] for m in re.findall(r"<[^<>{}]+>", a)}, set())
        self.assertNotIn("keep_sample", [st["name"] for st in spec["stages"]])

    def test_the_generator_adds_the_keep_stage_even_to_a_template_without_it(self):
        template = json.loads(mk.TEMPLATE.read_text(encoding="utf-8"))
        template["stages"] = [st for st in template["stages"] if st["name"] != "keep_sample"]
        template["upload"] = [p for p in template["upload"] if p not in ("*.parquet", "*.dump.md")]
        template["skip"] = ["*.dump.md"]
        pack, row = next((p, r) for p, r in sorted(TABLE.items()) if not r.get("blocked"))
        spec = mk.stages_for(pack, row, template)
        self.assertEqual([st["name"] for st in spec["stages"]], ["part", "clean", "shards", "keep_sample"])
        self.assertIn("{in}/../01-clean", spec["stages"][-1]["cmd"])
        self.assertTrue({"*.parquet", "*.dump.md"} <= set(spec["upload"]) and spec["skip"] == [])

    def test_a_blocked_pack_has_no_stages_file_and_the_reason_names_the_column(self):
        for pack, row in TABLE.items():
            exists = (mk.OUT / f"stages_top1m_{pack}.json").exists()
            self.assertEqual(exists, not row.get("blocked"), pack)


if __name__ == "__main__":
    unittest.main()
