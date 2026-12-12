"""V9-LD-002 test support: the operational records of a handoff made by the REAL queue wrapper (queue, admission and request sidecars, verify sample), so the
restored-record validators (stream_v1.py check-queue and verify_sample.py check) run on genuine files and not on placeholder text."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

PIPE = Path(__file__).resolve().parents[2]
REPO = PIPE.parents[2]
sys.path.insert(0, str(PIPE))
import test_queue_admission_v3 as qt  # noqa: E402

RECORDS = ("queue.jsonl", "queue.jsonl.admission.json", "queue.jsonl.request.json", "verify_sample.json")


def make_records(dest, state="done 100 0\n"):
    """Run second_pack_queue.sh on a tiny local fixture; copy its four records, queue_build.log and a STATE into `dest`. Returns the queue's first part id."""
    fixture = qt.Fixture()
    fixture.N = 1
    fixture.setUp()
    try:
        out = fixture.tmp / "runmeta"
        out.mkdir()
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PACK="ind-hi-fw2", QUEUE=str(out / "queue.jsonl"), VERIFY_SAMPLE=str(out / "verify_sample.json"),
                   SOURCE_LIST=str(fixture.catalog_csv), REGISTRY=str(fixture.reg), LANES=str(fixture.caps), SOURCES=str(fixture.tmp / "source_list_v1.csv"),
                   ALLOCATION_CATALOG=str(fixture.cat), FREE_KB="10000000", HEADROOM_GB="0", MAX_PARTS="1", SPLIT_BYTES="0", PIECE_BYTES="0")
        r = subprocess.run(["bash", str(PIPE / "second_pack_queue.sh")], cwd=REPO, env=env, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stdout + r.stderr
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        for n in RECORDS:
            shutil.copyfile(out / n, dest / n)
        (dest / "queue_build.log").write_text(r.stdout)
        (dest / "STATE").write_text(state)
        import json
        return json.loads((out / "queue.jsonl").read_text().splitlines()[0])["part"]
    finally:
        fixture.doCleanups()
