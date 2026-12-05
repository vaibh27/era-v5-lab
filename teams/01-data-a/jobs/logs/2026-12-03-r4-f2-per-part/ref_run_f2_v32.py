"""The reference for R4's comparison: spec_v1/run_f2.py unchanged, with its pin set to v3.2 in memory, as run_f2_v3.py
does for v3. f2_pool.py runs it as its --script, so the reference is G9's own check (fpset.Fingerprints) through
run_f2.run_file.

  python -I -B teams/01-data-a/pipeline/f2_pool.py --inputs <parts> --out <out> --workers N \
    --script teams/01-data-a/jobs/logs/2026-12-03-r4-f2-per-part/ref_run_f2_v32.py
"""
import sys
sys.dont_write_bytecode = True

import importlib.util
from pathlib import Path

RUN_F2 = Path(__file__).resolve().parents[3] / "spec_v1" / "run_f2.py"
_spec = importlib.util.spec_from_file_location("run_f2_ref_v32", RUN_F2)
_m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m)
_m.SET, _m.SET_SHA256 = "v32", "6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c"
SET, SET_SHA256, G9 = _m.SET, _m.SET_SHA256, _m.G9
fingerprints, run_file, sha256, inputs = _m.fingerprints, _m.run_file, _m.sha256, _m.inputs
