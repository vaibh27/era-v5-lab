"""T10 R1 (G10-4): one command for R1 on a delivered G5 checkpoint at its config (the production run after 5 Dec).

    python teams/10-post-training/eval/r1_production_run.py --run-folder RUN --config PROD.json --work WORK \
        --source-dir qasc=DIR --source-dir api_bank=DIR --source-dir code_contests=DIR --source-dir hendrycks_math=DIR \
        [--device cuda] [--dry-run]

It chains the steps of "R1 on our checkpoint" in `results/r1_benchmark_20261203.md`, each one already tested:
  0. checks, before anything runs: the config's context equals the run's `config.model.block_size`; the release
     tokenizer's sha256 equals the run's `artifacts.tokenizer_sha256`; one KE2 table under `teams/04-ke2/results/tables`
     has the run's `artifacts.table_file_sha256`; the v3 manifest validates;
  1. `capstone/g5_source_resolver.py`: the Team 5 code the run was trained with (all recorded source hashes);
  2. `capstone/make_probe_file.py` and `capstone/make_adapter_config.py --origin g5_delivery`;
  3. `eval/r1_benchmark.py run --backend team5`: Stage B on the tool, general and Indic slots, Stage C on all
     preregistered slots (code scored in the stdio checker's Docker sandbox);
  4. `eval/r1_report.py` on both stages.
`--dry-run` does the checks and prints the commands, and writes nothing. Paths go to stdout and stay out of Git: the
adapter config holds absolute paths, so `--work` must be outside the repository.

Interface: checks(run_folder, config_path) -> dict; plan(args) -> list of (step, argv); main(argv) -> int
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent
REPO = TEAM.parents[1]
TOKENIZER = REPO / "teams" / "03-tokenizer" / "release" / "tokenizer.json"
TABLES = REPO / "teams" / "04-ke2" / "results" / "tables"
MANIFEST = HERE / "effort_manifest_v3_proposed.json"
STAGE_B = "tool_agentic,general,indic"
STAGE_C = "code,math,tool_agentic,general,indic"


class RunError(ValueError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_table(sha: str, root: Path = TABLES) -> Path:
    hits = [p for p in sorted(root.rglob("*.npz")) if sha256_file(p) == sha]
    if not hits:
        raise RunError(f"no KE2 table under {root} has the run's table_file_sha256 {sha[:12]}...")
    return hits[0]


def checks(run_folder: Path, config_path: Path, tokenizer: Path = TOKENIZER, tables: Path = TABLES) -> dict:
    man = json.loads((Path(run_folder) / "manifest.json").read_text(encoding="utf-8"))
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    block = int(man["config"]["model"]["block_size"])
    if int(cfg["context"]) != block:
        raise RunError(f"config {cfg.get('name')!r} has context {cfg['context']}, the run serves block_size {block}")
    want_tok = man["artifacts"]["tokenizer_sha256"]
    if not Path(tokenizer).is_file() or sha256_file(Path(tokenizer)) != want_tok:
        raise RunError(f"{tokenizer} is not the run's tokenizer (sha256 {want_tok[:12]}...)")
    table = find_table(man["artifacts"]["table_file_sha256"], Path(tables))
    if not (Path(run_folder) / "checkpoint.pt").is_file():
        raise RunError(f"{run_folder} has no checkpoint.pt")
    return {"run_id": man.get("run_id"), "block_size": block, "config": cfg.get("name"), "tokenizer": Path(tokenizer),
            "table": table}


def plan(a) -> list[tuple[str, list[str]]]:
    py = sys.executable
    work = Path(a.work)
    c = a._checks
    probe, adapter, g5 = work / "probe.json", work / "adapter.yaml", "<G5_ROOT>"
    src = [x for d in a.source_dir for x in ("--source-dir", d)]
    steps = [
        ("g5_root", [py, str(TEAM / "capstone" / "g5_source_resolver.py"), "--g5-root", str(a.g5_root or REPO),
                     "--manifest", str(Path(a.run_folder) / "manifest.json"), "--work", str(work)]),
        ("probe", [py, str(TEAM / "capstone" / "make_probe_file.py"), "--g5-root", g5, "--run", str(a.run_folder),
                   "--tokenizer", str(c["tokenizer"]), "--byte-table", str(c["table"]), "--out", str(probe),
                   "--device", a.device]),
        ("adapter", [py, str(TEAM / "capstone" / "make_adapter_config.py"), "--g5-root", g5, "--run-folder",
                     str(a.run_folder), "--tokenizer", str(c["tokenizer"]), "--byte-table", str(c["table"]),
                     "--origin", "g5_delivery", "--probe-file", str(probe), "--out", str(adapter)]),
        ("stage_B", [py, str(HERE / "r1_benchmark.py"), "run", "--stage", "B", "--backend", "team5", "--adapter-config",
                     str(adapter), "--device", a.device, "--config", str(a.config), "--categories", STAGE_B,
                     "--out", str(work / "stageB"), *src]),
        ("stage_C", [py, str(HERE / "r1_benchmark.py"), "run", "--stage", "C", "--backend", "team5", "--adapter-config",
                     str(adapter), "--device", a.device, "--config", str(a.config), "--categories", STAGE_C,
                     "--execute-code", "--out", str(work / "stageC"), *src]),
        ("report", [py, str(HERE / "r1_report.py"), str(work / "stageB" / "effort_stageB.jsonl"),
                    str(work / "stageC" / "effort_stageC.jsonl")]),
    ]
    if a.steps:
        keep = set(a.steps.split(","))
        unknown = keep - {n for n, _ in steps}
        if unknown:
            raise SystemExit(f"unknown steps {sorted(unknown)}; steps: {[n for n, _ in steps]}")
        steps = [s for s in steps if s[0] in keep or s[0] == "g5_root"]  # later steps need the resolved root
    return steps


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-folder", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True, help='{"name": ..., "context": N}; N must equal block_size')
    ap.add_argument("--work", type=Path, required=True, help="outside the repository (the adapter config holds paths)")
    ap.add_argument("--source-dir", action="append", default=[], help="name=DIR, as for effort_suite.py")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--g5-root", type=Path, help="a checkout to check against the run's recorded sources (default: this "
                    "repository; when they differ there, the resolver makes a worktree of the matching commit)")
    ap.add_argument("--steps", help="comma list of steps to run: g5_root, probe, adapter, stage_B, stage_C, report")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    if Path(a.work).resolve().is_relative_to(REPO.resolve()):
        raise SystemExit(f"--work {a.work} is inside the repository; the adapter config holds absolute paths")
    try:
        a._checks = checks(a.run_folder, a.config)
    except (RunError, KeyError, FileNotFoundError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    sys.path.insert(0, str(HERE))
    import effort_suite as es  # noqa: PLC0415
    m = es.load_manifest(MANIFEST)
    print(json.dumps({"run_id": a._checks["run_id"], "block_size": a._checks["block_size"],
                      "config": a._checks["config"], "manifest_sha256": m["manifest_sha256"],
                      "table": a._checks["table"].name}))
    steps = plan(a)
    if a.dry_run:
        for name, cmd in steps:
            print(f"[{name}] " + " ".join(cmd))
        return 0
    Path(a.work).mkdir(parents=True, exist_ok=True)
    g5_root = None
    for name, cmd in steps:
        cmd = [g5_root if x == "<G5_ROOT>" else x for x in cmd]
        if name == "probe" and Path(cmd[cmd.index("--out") + 1]).is_file():
            continue  # a stopped run restarts without rebuilding the probe
        print(f"== {name}", flush=True)
        if name == "g5_root":
            g5_root = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1]
            print(g5_root, flush=True)
            continue
        subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
