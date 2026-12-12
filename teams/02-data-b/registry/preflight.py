"""Preflight: refuse to start a download when an ACTIVE source is not READY, or when a required local file, pin or artifact is missing.

  python3 preflight.py [--registry CSV] [--role cpu-worker|sft|rl|trainer] [--dict-dir D --encoder E --byte-table-dir B]
The registry, pin and repo-local-import checks are a SOURCE scan only (the output says "scope": "source-scan"). With --role the third-party
packages that role's entry files import at module level must also be importable here (find_spec; V2-PK-004), and the output reports each artifact on its
own line (dictionary, encoder, byte_table: status ok, missing, changed or not_checked) instead of one flag. A role that needs an artifact (cpu-worker:
dictionary, encoder, byte table; sft, rl, trainer: dictionary and byte table) fails when it was not given. Without --role the artifacts are NOT checked
(the output says so). Exit 0 only when: every ACTIVE row of source_registry_v1.csv is READY; no non-training row (HOLD, DEFER, UTILITY, EVAL) is active; every PILOT has ceilings;
the repo-local imports of the pipeline resolve; the pins file matches the cleaner on disk; and, with the artifact flags, the dictionary, encoder and byte table match their hashes.
"""
import argparse
import ast
import csv
import hashlib
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
TEAMS = HERE.parents[1]
REPO = TEAMS.parent
ENTRY_FILES = [
    "02-data-b/pipeline/stream_v1.py", "02-data-b/pipeline/general_to_part_v1.py", "02-data-b/pipeline/hub_to_part_v1.py",
    "01-data-a/pipeline/clean_job.py", "01-data-a/shards/shard_writer.py", "01-data-a/pipeline/finish_data_a.py",
    "06-performance/dataio/mixture/loader.py", "10-post-training/chat-format/render.py", "10-post-training/chat-format/splice_encode.py",
    "10-post-training/sft/convert.py", "10-post-training/rl-loop/train.py",
]
THIRD_PARTY = {"numpy", "pandas", "pyarrow", "scipy", "torch", "tokenizers", "ftfy", "pygments", "yaml", "transformers", "jinja2", "zstandard", "requests", "boto3", "botocore", "tqdm",
               "huggingface_hub", "datasets", "tree_sitter", "tree_sitter_language_pack", "vllm", "peft", "triton", "psutil", "pytest", "fsspec", "orjson", "xxhash", "regex", "sentencepiece", "safetensors"}


# V2-PK-004: one profile per role: the entry files it starts, and the artifacts it needs before it may start paid work
ROLES = {
    "cpu-worker": {"entries": ["02-data-b/pipeline/stream_v1.py", "02-data-b/pipeline/general_to_part_v1.py", "02-data-b/pipeline/hub_to_part_v1.py",
                               "01-data-a/pipeline/clean_job.py", "01-data-a/shards/shard_writer.py", "01-data-a/pipeline/finish_data_a.py",
                               "01-data-a/spec_v1_5/clean.py"],   # V5-PK-003: the active English cleaner imports ftfy inside a function
                   "artifacts": ("dictionary", "encoder", "byte_table")},
    # sft and rl run the native route (the encoder splices every prompt and record): they need the encoder as well (V3-PK-007)
    # V4-PK-008: the role also holds the learner it feeds (sft_job_v1.py and sft_g5.py), so a missing torch fails here, not on the paid machine
    "sft": {"entries": ["10-post-training/chat-format/render.py", "10-post-training/chat-format/splice_encode.py", "10-post-training/sft/convert.py",
                        "10-post-training/capstone/sft_job_v1.py", "10-post-training/capstone/sft_g5.py"],
            "artifacts": ("dictionary", "encoder", "byte_table")},
    "rl": {"entries": ["10-post-training/rl-loop/train.py"], "artifacts": ("dictionary", "encoder", "byte_table")},
    "trainer": {"entries": ["06-performance/dataio/mixture/loader.py", "05-architecture/harness/train_week2.py"],   # V9-PK-003: the loader AND the learner it feeds
                "artifacts": ("dictionary", "byte_table")},
}
BYTE_TABLE_PIN = "5e8ba0108010c3c75944ad357e0763da610daf3d7240885ed3a0f08db58b1edb"


def _local_modules():
    """{stem: [paths]} of every .py under teams/ (a flat script folder is searched like sys.path would)."""
    out = {}
    for p in TEAMS.rglob("*.py"):
        out.setdefault(p.stem, []).append(p)
    return out


def _module_level_imports(path):
    """Third-party and local import names of a file. V5-PK-003: also the imports inside functions (the active English cleaner imports ftfy inside
    a function). An import under a try block that catches ImportError, or under `if TYPE_CHECKING`, is optional and is not counted."""
    names = []
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))

    def optional(n):
        if isinstance(n, ast.Try):
            for h in n.handlers:
                t = h.type
                ts = t.elts if isinstance(t, ast.Tuple) else [t]
                if any(getattr(x, "id", "") in ("ImportError", "ModuleNotFoundError") for x in ts):
                    return True
        if isinstance(n, ast.If) and "TYPE_CHECKING" in ast.dump(n.test):
            return True
        return False

    def walk(node):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Import):
                names.extend(a.name.split(".")[0] for a in child.names)
            elif isinstance(child, ast.ImportFrom) and child.module and child.level == 0:
                names.append(child.module.split(".")[0])
            elif optional(child):
                continue
            else:
                walk(child)

    walk(tree)
    return names


def role_closure(role):
    """(packages, problems): the third-party packages imported at module level by the role's entry files and by every repo-local module they
    import (the closure), and the entry files that are missing. Function-level and optional imports are not counted."""
    local = _local_modules()
    pkgs, out, seen, todo = {}, [], set(), []
    for rel in ROLES[role]["entries"]:
        path = TEAMS / rel
        if not path.exists():
            out.append(f"{rel}: file missing")
        else:
            todo.append(path)
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        for n in _module_level_imports(path):
            if n in THIRD_PARTY:
                pkgs.setdefault(n, []).append(str(path.relative_to(TEAMS)))
            elif n in local:
                same = [q for q in local[n] if q.parent == path.parent]
                if same:
                    todo += same                    # the sibling file, as sys.path finds it first
                elif len(local[n]) == 1:
                    todo += local[n]                # a unique module elsewhere under teams/
                # several files share the name and none is a sibling: not guessed (a wrong guess would report a package of an unrelated file)
    return pkgs, out


# import name -> distribution name in a requirements file
DIST = {"yaml": "pyyaml", "tree_sitter_language_pack": "tree-sitter-language-pack", "tree_sitter": "tree-sitter", "huggingface_hub": "huggingface-hub",
        "pygments": "pygments", "jinja2": "jinja2"}
ENV_DIR = HERE / "env"
# Packages only a route that is OFF in the main run imports (deduplication is off: #1392, #1582). They are not required in the role file.
# V6-PK-003: optional packages by capability. A package is required only when its capability is selected (--capability NAME), by BOTH the requirements gate and
# the import gate. dedup is off in the main run (#1392, #1582); the native RL samplers (policy, g5_batch) do not need vllm.
CAPABILITY_PACKAGES = {"cpu-worker": {"dedup": {"pandas", "scipy", "pygments"}}, "rl": {"vllm": {"vllm"}}}


def capability_problems(role, capabilities=()):
    """V7-PK-003: a capability name must exist and belong to the role it is selected for. A typo or a role mismatch is refused, not ignored."""
    known = {c for tbl in CAPABILITY_PACKAGES.values() for c in tbl}
    out = []
    for cap in capabilities:
        if cap not in known:
            out.append(f"unknown capability {cap!r} (known: {sorted(known)})")
        elif cap not in CAPABILITY_PACKAGES.get(role, {}):
            out.append(f"capability {cap!r} is not available for role {role} (it belongs to {sorted(r for r, t in CAPABILITY_PACKAGES.items() if cap in t)})")
    return out


def qualify(role, capabilities=()):
    """V7-PK-003: EXECUTE a tiny selected route in this interpreter, so the receipt says more than 'the packages are installed'. Returns [(name, ok, detail)].
    cpu-worker: a Parquet write and read and a text fix (and a pandas/scipy step when dedup is selected). sft, rl and trainer: one forward, backward and
    optimizer step of a tiny model. A capability is qualified by really using it (dedup: pandas and scipy; vllm: the import of the engine class)."""
    import tempfile
    out = []

    def attempt(name, fn):
        try:
            out.append((name, True, str(fn())))
        except BaseException as e:  # noqa: BLE001
            out.append((name, False, f"{type(e).__name__}: {e}"[:300]))
    if role == "cpu-worker":
        def parquet():
            import pyarrow as pa
            import pyarrow.parquet as pq
            with tempfile.TemporaryDirectory() as d:
                pq.write_table(pa.table({"text": ["a", "b", "c"]}), f"{d}/t.parquet")
                return pq.read_table(f"{d}/t.parquet").num_rows
        attempt("parquet write and read", parquet)
        attempt("text fix", lambda: __import__("ftfy").fix_text("caf\u00c3\u00a9"))
        if "dedup" in capabilities:
            def dedup():
                import pandas as pd
                import scipy.sparse as sp
                return int(pd.DataFrame({"a": [1, 2, 3]}).a.sum()) + int(sp.eye(3).sum())
            attempt("dedup: pandas and scipy step", dedup)
    else:
        def step():
            import torch
            m = torch.nn.Linear(4, 2)
            o = torch.optim.SGD(m.parameters(), lr=0.1)
            loss = m(torch.ones(3, 4)).pow(2).mean()
            loss.backward()
            o.step()
            return f"loss {float(loss):.4f}"
        attempt("tiny forward, backward, optimizer step", step)

        def checkpoint_round_trip():   # V8-PK-004: the learner's checkpoint and restore, not only one update
            import io
            import torch
            m = torch.nn.Linear(4, 2)
            o = torch.optim.AdamW(m.parameters(), lr=0.1)
            m(torch.ones(3, 4)).pow(2).mean().backward()
            o.step()
            buf = io.BytesIO()
            torch.save({"model": m.state_dict(), "optim": o.state_dict()}, buf)
            buf.seek(0)
            state = torch.load(buf, weights_only=False)
            m2 = torch.nn.Linear(4, 2)
            m2.load_state_dict(state["model"])
            assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), m2.state_dict().values())), "restored weights differ"
            o2 = torch.optim.AdamW(m2.parameters(), lr=0.1)
            o2.load_state_dict(state["optim"])
            return "saved, restored, bit-equal"
        attempt("checkpoint save and restore round trip", checkpoint_round_trip)
        if "vllm" in capabilities:
            attempt("vllm: engine class imports", lambda: __import__("vllm").LLM.__name__)
    return out


ENTRY_IMPORT = r'''
import importlib, importlib.util, sys
from pathlib import Path
f = Path(sys.argv[1]).resolve()
# V9-PK-003: load the file with its REAL package root and module identity, as the deployed launch does. A file inside a package (every parent up to the
# root has an __init__.py) is imported by its dotted name from the first directory that is not a package; any other file is registered in sys.modules
# under its name BEFORE it runs, so a postponed-annotation dataclass (which looks its own module up in sys.modules) loads.
root, parts = f.parent, [f.stem]
while (root / "__init__.py").exists() and root.parent != root:
    parts.insert(0, root.name)
    root = root.parent
sys.path.insert(0, str(f.parent))
if len(parts) > 1:
    sys.path.insert(0, str(root))
    importlib.import_module(".".join(parts))
else:
    spec = importlib.util.spec_from_file_location("_entry_under_test", f)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_entry_under_test"] = mod
    spec.loader.exec_module(mod)   # runs the module as it is deployed: every module-level import and definition; a __main__ guard keeps it from starting work
print("entrypoint loaded:", f.name)
'''


def entrypoint_checks(role, timeout=180):
    """V8-PK-004: EXECUTE every selected entry file of the role in a fresh interpreter (module level, as deployed): a broken entrypoint, a syntax error or a missing
    module fails here, before launch. Returns [(name, ok, detail)]."""
    import subprocess
    out = []
    for rel in ROLES[role]["entries"]:
        f = TEAMS / rel
        if not f.exists():
            out.append((f"entrypoint {rel}", False, "the file does not exist"))
            continue
        try:
            r = subprocess.run([sys.executable, "-I", "-c", ENTRY_IMPORT, str(f)], capture_output=True, text=True, timeout=timeout, cwd=str(f.parent))
            out.append((f"entrypoint {rel}", r.returncode == 0, (r.stdout.strip() or r.stderr.strip())[-300:]))
        except subprocess.TimeoutExpired:
            out.append((f"entrypoint {rel}", False, f"did not finish in {timeout}s"))
    return out


def artifact_checks(role, report):
    """V8-PK-004: every artifact the role needs must be present and equal to its pin; a missing native asset fails the role. Returns [(name, ok, detail)]."""
    out = []
    for k in ROLES[role]["artifacts"]:
        status, problems = report[k]
        out.append((f"artifact {k}", status == "ok", status if status == "ok" else (f"{status}: " + "; ".join(problems[:3]) if problems else status)))
    return out


def optional_packages(role, capabilities=()):
    """The packages of `role` that are NOT required with these capabilities selected."""
    out = set()
    for cap, pk in CAPABILITY_PACKAGES.get(role, {}).items():
        if cap not in capabilities:
            out |= pk
    return out


def requirements_file(role):
    return ENV_DIR / f"requirements-{role}.txt"


def requirement_names(role):
    """Distribution names a role's requirements file lists (None when the file is absent)."""
    f = requirements_file(role)
    if not f.is_file():
        return None
    names = set()
    for ln in f.read_text(encoding="utf-8").splitlines():
        ln = ln.split("#")[0].strip()
        if ln and not ln.startswith("-"):
            for sep in ("==", ">=", "<=", "~=", ">", "<", "["):
                ln = ln.split(sep)[0]
            names.add(ln.strip().lower().replace("_", "-"))
    return names


def role_environment_problems(role, capabilities=()):
    """V4-PK-008: the role must have its own requirements file and it must name every package the role's closure imports. A role with no file is refused."""
    names = requirement_names(role)
    if names is None:
        return [f"role {role}: no env/requirements-{role}.txt: the environment for this role is not defined, so it cannot be reproduced"]
    pkgs, _ = role_closure(role)
    return sorted(f"role {role}: requirements file does not name {DIST.get(n, n).lower().replace('_', '-')} (imported by {pkgs[n][0]})"
                  for n in pkgs if n not in optional_packages(role, capabilities) and DIST.get(n, n).lower().replace("_", "-") not in names)


def role_import_problems(role, capabilities=()):
    """Third-party packages imported at module level by the role's entry files AND by every repo-local module they import (the closure), that this
    interpreter cannot find (V3-PK-007)."""
    import importlib.util
    pkgs, out = role_closure(role)
    skip = optional_packages(role, capabilities)
    for n, files in pkgs.items():
        if n in skip:
            continue
        if importlib.util.find_spec(n) is None:
            out += [f"{f}: needs {n}, which is not installed here (role {role})" for f in sorted(set(files))]
    return sorted(set(out))


def environment_receipt(role, capabilities=()):
    """V6-PK-003: what this interpreter actually is for `role`: Python, platform, the version of every package the role needs that is installed here (and which
    are missing), the capabilities selected, and the sha256 of the role's entry files. Saved with a run so the environment is a record, not a name list."""
    import importlib.metadata as md
    import platform
    pkgs, _ = role_closure(role)
    skip = optional_packages(role, capabilities)
    versions, missing = {}, []
    for n in sorted(pkgs):
        if n in skip:
            continue
        dist = DIST.get(n, n)
        try:
            versions[dist] = md.version(dist)
        except md.PackageNotFoundError:
            missing.append(dist)
    entries = {rel: hashlib.sha256((TEAMS / rel).read_bytes()).hexdigest() for rel in ROLES[role]["entries"] if (TEAMS / rel).exists()}
    return {"schema": "environment-receipt/1", "role": role, "capabilities": sorted(capabilities), "python": sys.version.split()[0],
            "platform": platform.platform(), "machine": platform.machine(), "packages": versions, "missing": missing, "entry_sha256": entries}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def registry_problems(path=None):
    out = []
    with (path or HERE / "source_registry_v1.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            r = {k: (v or "").strip() for k, v in r.items()}
            r["decision"] = r["decision"].upper()
            r["active"] = r["active"].lower()
            if r["decision"] not in ("CORE", "PILOT", "RESERVE", "HOLD", "DEFER", "UTILITY", "EVAL"):
                out.append(f"{r['dataset_id']}: unknown decision {r['decision']!r}")
                continue
            if r["active"] not in ("yes", "no"):
                out.append(f"{r['dataset_id']}: active must be yes or no, got {r['active']!r}")
            if r["active"] == "yes" and r["decision"] not in ("CORE", "PILOT"):
                out.append(f"{r['dataset_id']}: {r['decision']} source is active")
            if r["decision"] in ("HOLD", "DEFER", "UTILITY", "EVAL") and r["active"] == "yes":
                out.append(f"{r['dataset_id']}: {r['decision']} source is active")
            if r["decision"] in ("CORE", "PILOT") and r["status"] not in ("READY", "HELD_NO_ROUTE"):
                out.append(f"{r['dataset_id']}: unknown status {r['status']}")
            if r["active"] == "yes" and "admitted_packs" in r and r["packs"] and not r["admitted_packs"]:
                out.append(f"{r['dataset_id']}: active but no pack passes the admission gate ({r.get('admission_blockers', '')[:160]})")
            if r["active"] == "yes" and r["status"] != "READY":
                out.append(f"{r['dataset_id']} ({r['decision']}): {r['blockers']}")
            if r["decision"] == "PILOT" and not (r["pilot_ceiling_bytes"] and r["pilot_ceiling_tokens"]):
                out.append(f"{r['dataset_id']}: PILOT without ceilings")
    return out


def import_problems():
    """Repo-local imports of the entry files that resolve to no file under teams/ (a flat script folder is searched like sys.path would)."""
    local = {p.stem for p in TEAMS.rglob("*.py")} | {p.name for p in TEAMS.rglob("*") if p.is_dir()}
    out = []
    for rel in ENTRY_FILES:
        path = TEAMS / rel
        if not path.exists():
            out.append(f"{rel}: file missing")
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else [node.module.split(".")[0]] if isinstance(node, ast.ImportFrom) and node.module and node.level == 0 else []
            for n in names:
                if n in local or n in THIRD_PARTY or n in sys.stdlib_module_names:
                    continue
                out.append(f"{rel}: imports {n}, found nowhere under teams/")
    return sorted(set(out))


def pin_problems():
    pins = json.loads((TEAMS / "02-data-b" / "pipeline" / "pins_v1.json").read_text())["pins"]
    got = sha256(TEAMS / "01-data-a" / "spec_v1_5" / "clean.py")
    return [] if pins["cleaner_sha256"] == got else [f"pins_v1.json cleaner_sha256 {pins['cleaner_sha256'][:12]} is not spec_v1_5/clean.py {got[:12]}"]


def _digest(manifest):
    body = {k: v for k, v in manifest.items() if k not in ("dictionary_sha256", "built_with_encoder_sha256")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def dictionary_status(dict_dir, pin):
    """The manifest's digest is recomputed from its body and every payload file it lists is hashed; a manifest alone is not a dictionary."""
    if not dict_dir:
        return "not_checked", []
    root = pathlib.Path(dict_dir)
    m = root / "MANIFEST.json"
    if not m.is_file():
        return "missing", ["no MANIFEST.json"]
    manifest = json.loads(m.read_text())
    problems = []
    if _digest(manifest) != manifest.get("dictionary_sha256"):
        problems.append("MANIFEST.json dictionary_sha256 is not the digest of its body")
    if manifest.get("dictionary_sha256") != pin:
        problems.append(f"dictionary_sha256 {str(manifest.get('dictionary_sha256'))[:12]}, pin {pin[:12]}")
    files = manifest.get("files") or {}
    if not files:
        problems.append("the manifest lists no payload files: bytes cannot be verified")
    for name, meta in sorted(files.items()):
        f = root / name
        if not f.is_file():
            problems.append(f"payload {name} is missing")
        elif sha256(f) != meta.get("sha256"):
            problems.append(f"payload {name}: sha256 differs from the manifest")
    return ("ok" if not problems else "changed"), problems


def encoder_status(encoder, pin):
    if not encoder:
        return "not_checked", []
    f = pathlib.Path(encoder)
    if not f.is_file():
        return "missing", [f"{encoder} is not a file"]
    problems = []
    got = sha256(f)
    if got != pin:
        problems.append(f"encoder sha256 {got[:12]}, pin {pin[:12]}")
    if not os.access(f, os.X_OK):
        problems.append("encoder is not executable")
    magic = f.read_bytes()[:4]
    want = {"darwin": [b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe"], "linux": [b"\x7fELF"]}.get(sys.platform, [])
    if want and magic not in want:
        problems.append(f"encoder is not a {sys.platform} executable (magic {magic.hex()})")
    return ("ok" if not problems else "changed"), problems


def byte_table_status(bt_dir):
    """The listing's own hash, then every table file the listing names, hashed (the checksum list alone is not the table)."""
    if not bt_dir:
        return "not_checked", []
    listing = pathlib.Path(bt_dir) / "byte_table.sha256"
    if not listing.is_file():
        return "missing", ["no byte_table.sha256"]
    problems = []
    if sha256(listing) != BYTE_TABLE_PIN:
        problems.append(f"byte_table.sha256 {sha256(listing)[:12]} is not the pin {BYTE_TABLE_PIN[:8]}")
    named = 0
    for ln in listing.read_text().splitlines():
        parts = ln.split()
        if len(parts) == 2 and len(parts[0]) == 64:
            named += 1
            f = listing.parent / parts[1]
            if not f.is_file():
                problems.append(f"table file {parts[1]} is missing")
            elif sha256(f) != parts[0]:
                problems.append(f"table file {parts[1]}: sha256 differs from the listing")
    if not named:
        problems.append("the listing names no table files")
    return ("ok" if not problems else "changed"), problems


SELECTED_SPECS = {   # the selected route's values per dictionary (the stage command's own): vocab, EOS, special range, forced rows
    "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584": {
        "vocab_size": 1287967, "eos_id": 130822, "special_start": 130725, "special_end": 131072, "forced_rows": 12, "forced_start": 1131072}}


def native_spec(manifest):
    """The selected route's values for the dictionary whose manifest this is, or None when no route is pinned for it."""
    got = SELECTED_SPECS.get(manifest.get("dictionary_sha256"))
    return None if got is None else {**got, "dictionary_sha256": manifest["dictionary_sha256"], "byte_table_sha256": BYTE_TABLE_PIN}


def route_checks(dict_dir, encoder, bt_dir):
    """V9-PK-003: run the tiny selected route (converter, native encoder through the shard writer, strict reader, byte-table decode, learner step
    and resume) with the given assets. Returns {"checks": [(name, ok, detail)], "receipt": the route's report, bound to the identities that ran}.
    Without the assets, or with a dictionary no route is pinned for, every check fails: nothing is skipped."""
    if str(HERE) not in sys.path:   # run with -I, the script's own folder is not on the path
        sys.path.insert(0, str(HERE))
    import native_route
    if not (dict_dir and encoder and bt_dir):
        return {"checks": [("native route", False, "needs --dict-dir, --encoder and --byte-table-dir: the route is not run without them")], "receipt": None}
    manifest_file = pathlib.Path(dict_dir) / "MANIFEST.json"
    spec = native_spec(json.loads(manifest_file.read_text())) if manifest_file.is_file() else None
    if spec is None:
        return {"checks": [("native route", False, "no selected-route spec is pinned for this dictionary (or its MANIFEST.json is missing)")], "receipt": None}
    report = native_route.run_route(dict_dir, encoder, bt_dir, spec)
    return {"checks": [(f"route {n}", ok, d) for n, ok, d in report["steps"]], "receipt": report}


def artifact_report(dict_dir, encoder, bt_dir):
    pins = json.loads((TEAMS / "02-data-b" / "pipeline" / "pins_v1.json").read_text())["pins"]
    return {"dictionary": dictionary_status(dict_dir, pins["dictionary_sha256"]), "encoder": encoder_status(encoder, pins["encoder_sha256"]),
            "byte_table": byte_table_status(bt_dir)}


def artifact_problems(dict_dir, encoder, bt_dir):
    return [f"{k}: {p}" for k, (_, ps) in artifact_report(dict_dir, encoder, bt_dir).items() for p in ps]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", type=pathlib.Path)
    ap.add_argument("--role", choices=sorted(ROLES))
    ap.add_argument("--receipt", help="V6-PK-003: write the environment receipt of the role (versions, platform, entry hashes) to this file")
    ap.add_argument("--capability", action="append", default=[], help="V6-PK-003: an optional capability the role uses (dedup for cpu-worker, vllm for rl); its packages are then required")
    ap.add_argument("--qualify", action="store_true", help="V7-PK-003: also run a tiny selected route in this interpreter; the receipt then records the qualification beside the package discovery")
    ap.add_argument("--native-route", action="store_true", help="V9-PK-003: with --qualify, also run the tiny native route with the given assets (converter, encoder, writer, reader, learner step and resume); the receipt carries its report")
    ap.add_argument("--dict-dir")
    ap.add_argument("--encoder")
    ap.add_argument("--byte-table-dir")
    a = ap.parse_args(argv)
    if a.native_route and not a.qualify:
        print("preflight: --native-route needs --qualify: the route is only run as part of the qualification, and is not silently skipped", file=sys.stderr)
        return 1
    report = artifact_report(a.dict_dir, a.encoder, a.byte_table_dir)
    problems = {"registry": registry_problems(a.registry), "imports": import_problems(), "pins": pin_problems(),
                "artifacts": [f"{k}: {p}" for k, (_, ps) in report.items() for p in ps]}
    if a.role:
        problems["capability"] = capability_problems(a.role, a.capability)
        problems["runtime"] = role_import_problems(a.role, a.capability)
        problems["environment"] = role_environment_problems(a.role, a.capability)
        executed = None
        if a.qualify and not problems["capability"]:
            executed = qualify(a.role, a.capability) + entrypoint_checks(a.role) + artifact_checks(a.role, report)   # V8-PK-004: the selected entrypoints and artifacts, executed
            if a.native_route:
                routed = route_checks(a.dict_dir, a.encoder, a.byte_table_dir)
                executed += routed["checks"]
            problems["qualification"] = [f"{n}: {d}" for n, ok, d in executed if not ok]
        problems["artifacts"] += [f"{k}: required by role {a.role} and not given" for k in ROLES[a.role]["artifacts"] if report[k][0] == "not_checked"]
    held = sum(1 for r in csv.DictReader((a.registry or HERE / "source_registry_v1.csv").open(encoding="utf-8", newline="")) if r["status"] == "HELD_NO_ROUTE")
    ok = not any(problems.values())
    if a.role and a.receipt:   # V8-PK-004: the FINAL receipt is written last, from the whole run: it binds every check, the global status, the arguments, the artifact hashes and the exit code
        rec = environment_receipt(a.role, a.capability)
        rec["discovery"] = "packages found by name and version only"
        rec["qualification"] = ({"executed": [{"check": n, "ok": ok_, "detail": d} for n, ok_, d in executed]} if executed is not None
                                else "not executed (run with --qualify in the deployed image)")
        if a.native_route and executed is not None:
            rec["native_route"] = routed["receipt"]
        hashes = {}
        if a.dict_dir and (pathlib.Path(a.dict_dir) / "MANIFEST.json").is_file():
            hashes["dictionary_manifest_sha256"] = sha256(pathlib.Path(a.dict_dir) / "MANIFEST.json")
        if a.encoder and pathlib.Path(a.encoder).is_file():
            hashes["encoder_sha256"] = sha256(pathlib.Path(a.encoder))
        if a.byte_table_dir and (pathlib.Path(a.byte_table_dir) / "byte_table.sha256").is_file():
            hashes["byte_table_listing_sha256"] = sha256(pathlib.Path(a.byte_table_dir) / "byte_table.sha256")
        rec.update({"schema": "environment-receipt/2", "status": "passed" if ok else "failed", "exit_code": 0 if ok else 1,
                    "args": {"role": a.role, "capabilities": sorted(a.capability), "qualify": bool(a.qualify), "native_route": bool(a.native_route), "registry": str(a.registry) if a.registry else None},
                    "artifact_hashes": hashes, "artifact_status": {k: v[0] for k, v in report.items()}, "problems": {k: v for k, v in problems.items() if v}})
        rec["receipt_sha256"] = hashlib.sha256(json.dumps({k: v for k, v in rec.items() if k != "receipt_sha256"}, sort_keys=True).encode()).hexdigest()
        pathlib.Path(a.receipt).write_text(json.dumps(rec, indent=1, sort_keys=True), encoding="utf-8")
    scope = "source-scan" if not a.role else f"role:{a.role}"
    print(json.dumps({"ok": ok, "scope": scope, "held_no_route": held, "artifacts": {k: v[0] for k, v in report.items()},
                      **{k: v for k, v in problems.items() if k != "artifacts"}, "artifact_problems": problems["artifacts"]}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
