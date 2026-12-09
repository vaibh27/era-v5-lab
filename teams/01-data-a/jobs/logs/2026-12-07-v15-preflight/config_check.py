"""Pre-run check of the clean stage's configuration for cleaner v1.5 (T01 preflight on the v1.5 pin). IDs, hashes and counts only.

    python -I teams/01-data-a/jobs/logs/2026-12-07-v15-preflight/config_check.py

The v1.4 preflight's config_check.py (#1449) moved to the v1.5 pin. Checks, from the repository root:
1. pipeline/clean.json names spec_v1_5/clean.py, and its clean_sha256 is the sha256 of that file. Both equal FROZEN_V15_CLEANER_SHA256
   below, the pin of #1605 (TSAI, 7 Dec 2026; cleaner v1.5 of #1590 with two more packs). A cleaner changed with its pin fails here.
2. G2 agrees: cleaner_sha256 in teams/02-data-b/pipeline/pins_v1.json; and the run of record that pins v1.5
   (jobs/2026-12-07-corpus-v1-stream-v14/run_of_record, updated by #1590 and #1605): its cfg/clean.json (clean, clean_sha256) and
   the cleaner_sha256 of its pipeline_manifest.json.
3. clean.py says CLEANER_VERSION = "1.5"; the earlier cleaners are unchanged: spec_v1_3/clean.py (5136c82d, the corpus-v1 v1.3 run of
   record) and spec_v1_4/clean.py (5589d8f4, the v1.4 preflight of #1449).
4. v1.5 is v1.4 with exactly the changes #1590 and #1605 describe: spec_v1_4/clean.py with CLEANER_VERSION "1.5", the DISABLED_RULES
   block in front of _run, the disabled-rule test in _run, and the two packs of #1605 in the table, is byte for byte spec_v1_5/clean.py;
   DISABLED_RULES is the five rules of #1590. (spec_v1_5 has no builder; this takes the place of the rebuild.)
5. The run configs read pipeline/clean.json: prepare_run.py and pipeline/pipeline.json; the run of record's manifest does too.
6. clean.json has unsupported_policy "refuse" and minhash true. The run of record's cfg/clean.json has every setting of clean.json
   with the same value (it adds the run's own paths), apart from the authorized differences in RECORD_AUTHORIZED: minhash false
   (#1582, TSAI 7 Dec 2026). Any other difference fails.
7. clean_job.load_clean() accepts the pinned file and refuses a wrong pin and the v1.4 pin. The cleaner's table has the 78 packs of the
   shards pack table (shards/pack_table.json), no more and no fewer, including the 38 of approved_inputs.json (the sample packs).
   refuse_unknown_packs() passes them and refuses an unregistered pack; clean() raises UnknownPackError on it.
Exit 0 when every check holds, 1 otherwise.
"""
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
A = REPO / "teams/01-data-a"
sys.path.insert(0, str(A / "pipeline"))
import clean_job  # noqa: E402

# cleaner v1.5 as pinned by #1605 (merge e442be20) in pipeline/clean.json, teams/02-data-b/pipeline/pins_v1.json and the run of record
FROZEN_V15_CLEANER_SHA256 = "2cac16221740604c830c5e68d63c803d243d5b5acd8fec6fe2bf6ff2f9cb4b25"
# cleaner v1.4, the cleaner of the v1.4 preflight (#1449); must not change
FROZEN_V14_CLEANER_SHA256 = "5589d8f43a147443217f4fc0eb866cbafa01f2ca23fe3fd38747c7ec13fd68d9"
# the five rules #1590 switches off (audit of 7 Dec 2026, findings PA-002, PA-003, PA-004, PA-008)
DISABLED = {"DA-A6-001", "DA-B4-001", "DA-D3-005", "DA-D6-001", "DB-C5-007"}
# the two packs #1605 registers
NEW_PACKS = ("math-nemotron-cc-math", "en-finepdfs-edu")
# cleaner v1.3, the pin of the corpus-v1 v1.3 run of record (jobs/2026-12-04-corpus-v1-stream-v13); must not change
FROZEN_V13_CLEANER_SHA256 = "5136c82d1fdd663fcbe40dea96f7fa641acde2c9b45df4e9107fc5ed22d9a45a"
V15 = "teams/01-data-a/spec_v1_5/clean.py"
RECORD = A / "jobs/2026-12-07-corpus-v1-stream-v14/run_of_record"
# settings the run of record may set differently from pipeline/clean.json, each with the value it must have and the PR that authorized it
RECORD_AUTHORIZED = {"minhash": (False, "#1582")}

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


settings = read(A / "pipeline/clean.json")
cleaner = REPO / settings["clean"]
digest = sha(cleaner)
pin = settings["clean_sha256"]
print(f"clean.json: clean = {settings['clean']}, clean_sha256 = {pin}")
print(f"sha256({settings['clean']}) = {digest}")

# 1. the pin
check("clean.json names spec_v1_5/clean.py", settings["clean"] == V15)
check("clean.json pin equals the file's sha256", digest == pin)
check("the pin and the file's sha256 are cleaner v1.5 as pinned by #1605 (FROZEN_V15_CLEANER_SHA256)",
      pin == FROZEN_V15_CLEANER_SHA256 and digest == FROZEN_V15_CLEANER_SHA256, FROZEN_V15_CLEANER_SHA256[:8])

# 2. G2 and the run of record agree
g2 = read(REPO / "teams/02-data-b/pipeline/pins_v1.json")["pins"]["cleaner_sha256"]
check("pins_v1.json cleaner_sha256 equals the pin (G2)", g2 == FROZEN_V15_CLEANER_SHA256, g2[:8])
record_cfg = read(RECORD / "cfg/clean.json")
check("run of record cfg/clean.json names the same file and pin (#1590, #1605)",
      record_cfg["clean"] == V15 and record_cfg["clean_sha256"] == FROZEN_V15_CLEANER_SHA256, record_cfg["clean_sha256"][:8])
manifest = read(RECORD / "pipeline_manifest.json")
check("run of record pipeline_manifest.json cleaner_sha256 equals the pin", manifest["cleaner_sha256"] == FROZEN_V15_CLEANER_SHA256,
      manifest["cleaner_sha256"][:8])

# 3. versions and the earlier cleaners
check('clean.py says CLEANER_VERSION = "1.5"', 'CLEANER_VERSION = "1.5"' in cleaner.read_text(encoding="utf-8"))
check("spec_v1_3/clean.py is unchanged (v1.3 run of record's pin)", sha(A / "spec_v1_3/clean.py") == FROZEN_V13_CLEANER_SHA256,
      FROZEN_V13_CLEANER_SHA256[:8])
check("spec_v1_4/clean.py is unchanged (the v1.4 preflight's cleaner, #1449)", sha(A / "spec_v1_4/clean.py") == FROZEN_V14_CLEANER_SHA256,
      FROZEN_V14_CLEANER_SHA256[:8])

# 4. v1.5 is v1.4 with the changes of #1590 and #1605, and nothing else
v14_text = (A / "spec_v1_4/clean.py").read_text(encoding="utf-8")
v15_text = cleaner.read_text(encoding="utf-8")
start, end = v15_text.find("# Rules switched off by decision"), v15_text.find("def _run(doc, *factories):")
block = v15_text[start:end] if 0 <= start < end else ""
derived = v14_text.replace('CLEANER_VERSION = "1.4"', 'CLEANER_VERSION = "1.5"', 1)
derived = derived.replace("def _run(doc, *factories):", block + "def _run(doc, *factories):", 1)
derived = derived.replace('        if doc.get("pack_id") not in SCOPE[_ID[make]]:',
                          '        if _ID[make] in DISABLED_RULES or doc.get("pack_id") not in SCOPE[_ID[make]]:', 1)
derived = derived.replace("'math-open-web-math': 'math'})", "'math-open-web-math': 'math', " + ", ".join(
    f"'{p}': '{f}'" for p, f in zip(NEW_PACKS, ("math", "english"))) + "})", 1)
check("v1.4 + version, DISABLED_RULES block, _run test and #1605's two packs = spec_v1_5/clean.py, byte for byte",
      bool(block) and hashlib.sha256(derived.encode("utf-8")).hexdigest() == digest, hashlib.sha256(derived.encode("utf-8")).hexdigest()[:8])
# 5. the run configs read pipeline/clean.json
check("prepare_run.py takes the clean settings from pipeline/clean.json",
      '"settings": "teams/01-data-a/pipeline/clean.json"' in (A / "pipeline/prepare_run.py").read_text(encoding="utf-8"))
check("pipeline.json takes the clean settings from pipeline/clean.json",
      read(A / "pipeline/pipeline.json")["stages"]["clean"]["settings"] == "teams/01-data-a/pipeline/clean.json")
check("the run of record's manifest takes the clean settings from pipeline/clean.json",
      manifest["config"]["stages"]["clean"]["settings"] == "teams/01-data-a/pipeline/clean.json")

# 6. settings
check('unsupported_policy is "refuse"', settings.get("unsupported_policy") == "refuse")
check("minhash is true", settings.get("minhash") is True)
# the run of record's config adds the run's own paths (input_root, manifest, output_root, ...); every setting of clean.json must be
# equal, apart from the authorized differences of RECORD_AUTHORIZED
rest = {k: v for k, v in settings.items() if k not in ("clean", "clean_sha256") and not k.startswith("_")}
differ = sorted(k for k in rest if k not in RECORD_AUTHORIZED and record_cfg.get(k) != rest[k])
check("the run of record's cfg/clean.json has clean.json's settings apart from the cleaner and the authorized ones", not differ,
      ", ".join(differ) if differ else ", ".join(sorted(k for k in rest if k not in RECORD_AUTHORIZED)))
for key, (value, source) in RECORD_AUTHORIZED.items():
    check(f"the run of record's {key} is {json.dumps(value)}, as authorized by {source}",
          key in record_cfg and record_cfg[key] is value, f"{key} = {json.dumps(record_cfg.get(key))}")

# 7. the loader and the pack table
clean_job.load_clean(cleaner, pin)
check("load_clean accepts the pinned cleaner", True)
try:
    clean_job.load_clean(cleaner, "0" * 64)
    check("load_clean refuses a wrong pin", False)
except clean_job.JobError:
    check("load_clean refuses a wrong pin", True)
try:
    clean_job.load_clean(cleaner, FROZEN_V14_CLEANER_SHA256)
    check("load_clean refuses the v1.4 pin on the v1.5 file", False)
except clean_job.JobError:
    check("load_clean refuses the v1.4 pin on the v1.5 file", True)

packs = set(clean_job.clean._FAMILY)
shard_packs = set(read(A / "shards/pack_table.json")["packs"])
check("the cleaner's table has the 78 packs of shards/pack_table.json", packs == shard_packs and len(packs) == 78,
      f"cleaner {len(packs)}, pack table {len(shard_packs)}" + (f", differ: {sorted(packs ^ shard_packs)}" if packs != shard_packs else ""))
approved = set(read(A / "jobs/2026-11-19-first-training/approved_inputs.json")["allowed_train_packs"])
check("the table holds the 38 packs of approved_inputs.json (the sample packs)", approved <= packs and len(approved) == 38,
      f"{len(approved & packs)} of {len(approved)}")
clean_job.refuse_unknown_packs([{"pack_id": p, "path": f"train/{p}/part-00000.parquet"} for p in sorted(packs)])
check("refuse_unknown_packs passes the 78 registered packs", True)
check("the two packs of #1605 are registered", all(p in packs for p in NEW_PACKS), ", ".join(NEW_PACKS))
check("DISABLED_RULES of clean.py are the five rules of #1590", set(clean_job.clean.DISABLED_RULES) == DISABLED,
      ", ".join(sorted(clean_job.clean.DISABLED_RULES)))
try:
    clean_job.refuse_unknown_packs([{"pack_id": "not-a-pack", "path": "train/not-a-pack/part-00000.parquet"}])
    check("refuse_unknown_packs refuses an unregistered pack", False)
except clean_job.JobError:
    check("refuse_unknown_packs refuses an unregistered pack", True)
try:
    clean_job.clean.clean({"doc_id": "x", "pack_id": "not-a-pack", "text": "hello"})
    check("clean() raises on an unregistered pack", False)
except clean_job.clean.UnknownPackError:
    check("clean() raises on an unregistered pack", True)

print(f"\n{sum(results)} of {len(results)} checks pass")
sys.exit(0 if all(results) else 1)
