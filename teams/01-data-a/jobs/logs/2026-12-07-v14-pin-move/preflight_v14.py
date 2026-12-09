"""Pin check for cleaner v1.4, before the data run (the checks of #1449's preflight that need no data):
  1. build_clean.py writes spec_v1_4/clean.py again, byte for byte, in two builds (the hash is stable);
  2. pipeline/clean.json and teams/02-data-b/pipeline/pins_v1.json both name that file by its full sha256;
  3. spec_v1_3/clean.py is unchanged (its sha256 is the corpus-v1 run of record's pin);
  4. v1.4 gives v1.3's answer on every document of a few probe texts of packs the C1 card does not change.

  python3 -I -B teams/01-data-a/jobs/logs/2026-12-07-v14-pin-move/preflight_v14.py
"""
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
V13_PIN = "5136c82d1fdd663fcbe40dea96f7fa641acde2c9b45df4e9107fc5ed22d9a45a"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    spec = REPO / "teams/01-data-a/spec_v1_4"
    v14, v13 = spec / "clean.py", REPO / "teams/01-data-a/spec_v1_3/clean.py"
    results, ok = [], True
    with tempfile.TemporaryDirectory() as tmp:
        built = []
        for n in (1, 2):
            out = Path(tmp) / f"clean{n}.py"
            subprocess.run([sys.executable, "-I", "-B", str(spec / "build/build_clean.py"), "--out", str(out)], check=True,
                           stdout=subprocess.DEVNULL)
            built.append(sha(out))
    results.append(("two builds, same hash, equal to spec_v1_4/clean.py", built[0] == built[1] == sha(v14), built[0]))
    cfg = json.loads((REPO / "teams/01-data-a/pipeline/clean.json").read_text(encoding="utf-8"))
    pins = json.loads((REPO / "teams/02-data-b/pipeline/pins_v1.json").read_text(encoding="utf-8"))["pins"]
    results.append(("pipeline/clean.json names spec_v1_4/clean.py and its sha256",
                    (REPO / cfg["clean"]).resolve() == v14.resolve() and cfg["clean_sha256"] == sha(v14), cfg["clean_sha256"]))
    results.append(("pins_v1.json cleaner_sha256 equals it", pins["cleaner_sha256"] == sha(v14), pins["cleaner_sha256"]))
    results.append(("spec_v1_3/clean.py unchanged", sha(v13) == V13_PIN, sha(v13)))
    a, b = load(v13, "v13"), load(v14, "v14")
    probes = [("code-python", "def f():\n    return 1\n" * 40), ("ind-hi-fw2", "यह एक वाक्य है। " * 60), ("sci-finepdfs", "A result. " * 80),
              ("en-dclm", "The school sent a note, and the fee covers books and meals.\n" * 20)]
    same = all(a.clean({"doc_id": "d", "text": t, "url": "", "lang_label": "x", "pack_id": p}) ==
               b.clean({"doc_id": "d", "text": t, "url": "", "lang_label": "x", "pack_id": p})
               for p, t in probes if p in a._FAMILY)
    results.append(("v1.4 = v1.3 on clean probe texts", same, f"{len(probes)} probes"))
    for name, good, detail in results:
        ok &= bool(good)
        print(("PASS " if good else "FAIL ") + name + "  " + str(detail))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
