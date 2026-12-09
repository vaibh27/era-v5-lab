"""Test helper: turn a synced stream store written in the legacy layout (out/<part id>/<file>) into the layout stream_v1.py
writes since #1604 (out/<part id>/<attempt>/<file>, the done marker's output keys rewritten), optionally with a stale attempt
next to the committed one: a copy of the upload with a payload byte flipped and one file only that attempt wrote, which no
done marker lists. Every reader must take the folder from the done marker and never read, count, hash or stamp the stale one."""
import json
import shutil
from pathlib import Path

ATTEMPT, STALE = "0123456789ab-001", "fedcba987654-001"


def to_attempt_layout(store, with_orphans=True):
    store = Path(store)
    for marker in sorted((store / "done").glob("*.json")):
        pid = marker.stem
        up, tmp = store / "out" / pid, store / "out" / f"{pid}.moving"
        up.rename(tmp)
        up.mkdir()
        shutil.move(str(tmp), str(up / ATTEMPT))
        m = json.loads(marker.read_text(encoding="utf-8"))
        m["outputs"] = [dict(o, key=o["key"].replace(f"out/{pid}/", f"out/{pid}/{ATTEMPT}/", 1)) for o in m["outputs"]]
        m["attempt"] = ATTEMPT
        marker.write_text(json.dumps(m), encoding="utf-8")
        if with_orphans:
            shutil.copytree(up / ATTEMPT, up / STALE)
            for b in sorted((up / STALE).rglob("*.bin")):
                b.write_bytes(b.read_bytes()[:-1] + bytes([b.read_bytes()[-1] ^ 1]))   # a stale attempt's different bytes
            (up / STALE / "only_the_stale_attempt.bin").write_bytes(b"orphan")


def orphan_dirs(store):
    return sorted(Path(store).glob(f"out/*/{STALE}"))
