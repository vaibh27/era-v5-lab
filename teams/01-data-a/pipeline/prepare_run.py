"""Materialize the first-training pipeline config from a frozen input inventory (corpus-v1 and later runs).

This is the job's jobs/2026-11-19-first-training/prepare_run.py, which already ran and stays as it was, plus the shard stage's
tokenizer values (R1): stages.shards gets tokenizer_sha256, vocab_size, eos_id and special_start, pinned below to the frozen p1536,
and the tokenizer file must agree with them (sha256, vocabulary size, <|endoftext|> at the EOS id, EOS and reserved ids in range)
before anything is written. Reads approved_inputs.json and h3.json from the job folder.

Run after the job's build_inventory.py. All generated files stay under out/; the raw parts,
tokenizer, model and approved pack table are read only.

Besides run.json (the whole run in one go) it writes the two configs of the staged-data sizing gate
(2026-11-19-first-training.md, "Staged-data sizing gate"), both derived from run.json:
  run_clean.json       the clean stage only: run_id <run_id>-clean, "to": "clean", no inventory (a run with an
                       inventory must end at reconcile)
  run_production.json  run.json with stages.clean adopting that run's cleaned folder, so nothing is cleaned again;
                       the runner checks that the adopted clean job read the inventory's input manifest
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
JOB = HERE.parent / "jobs" / "2026-11-19-first-training"      # approved_inputs.json and h3.json stay there, unchanged
TOKENIZER_SHA256 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
# The shard stage's tokenizer values (stages.shards), the frozen p1536's: the shard writer and checker hold none of their own.
VOCAB_SIZE = 131072
EOS_ID = 130822
EOS_TOKEN = "<|endoftext|>"
SPECIAL_START = 130725       # the first reserved id; every id from here up is a special id
DATASET_VERSION = "corpus-v1"
# stages.h3.remove (TSAI, 27 Nov): H3 removes on hi-en; sa-en and sa-hi stay report-only until E5d sets the Sanskrit
# thresholds, and Odia stays report-only (a pair that is not named here is report-only).
H3_REMOVE = {"hi-en": True}
MODEL_REVISION = "836121a0533e5664b21c7aacc5d22951f2b8b25b"
MODEL_FILES = {
    "model.safetensors": (1883734344, "77d8e1f2dbab6eb5d3c261ce9d3dbf1e3c69e02938c95f934f94f42c22dfa31f"),
    "2_Dense/model.safetensors": (2362528, "f866c945fa2147ce4940c8ead0b4b20af4217e0f4664bd35f41c2a0967c4fe77"),
    "config.json": (804, "b6bd83d561db8d2ccb7f44dafcd945e39bea16dc2819072ffb10adb45608b029"),
}
# The cleaner's F1 finds comments and strings in code with these tree-sitter grammars (_F1_TREE in
# teams/01-data-a/spec_v1_1/build/f1_rule.py). tree-sitter-language-pack 1.22.1 does not ship them: it downloads each
# one on first use, which the job cannot do without network, so the setup step downloads them.
F1_PARSERS = ("cpp", "go", "java", "javascript", "python", "rust", "typescript")
GATE_CONFIGS = ("run_clean.json", "run_production.json")   # the staged-data sizing gate, derived from run.json


def gate_configs(cfg):
    """(run_clean, run_production) from run.json's config: a clean-only run without the inventory, and the full
    run adopting that run's cleaned folder."""
    clean = copy.deepcopy(cfg)
    clean["run_id"] = f"{cfg['run_id']}-clean"
    clean["to"] = "clean"
    clean.pop("inventory", None)
    production = copy.deepcopy(cfg)
    production["stages"]["clean"] = {"mode": "adopt", "output": f"{cfg['out']}/{clean['run_id']}/clean"}
    return clean, production


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def relative_or_absolute(path):
    path = path.resolve()
    try:
        return path.relative_to(REPO).as_posix()
    except ValueError:
        return path.as_posix()


def check_tokenizer(tokenizer):
    """Refuse a tokenizer file that does not carry the values written into stages.shards: its vocabulary size, EOS_TOKEN at
    EOS_ID, and EOS_ID and SPECIAL_START inside the vocabulary. (The sha256 is checked before this.)"""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer))
    vocab = tok.get_vocab_size(with_added_tokens=True)
    if vocab != VOCAB_SIZE:
        raise ValueError(f"tokenizer vocabulary is {vocab}, not the {VOCAB_SIZE} written into stages.shards")
    if tok.id_to_token(EOS_ID) != EOS_TOKEN:
        raise ValueError(f"tokenizer id {EOS_ID} is {tok.id_to_token(EOS_ID)!r}, not {EOS_TOKEN!r}")
    if not 0 <= SPECIAL_START <= EOS_ID < VOCAB_SIZE:
        raise ValueError(f"special_start {SPECIAL_START}, eos_id {EOS_ID} and vocab_size {VOCAB_SIZE} are not in order")


def check_f1_parsers():
    """Refuse to start unless every grammar F1 may need is already in tree-sitter-language-pack's cache: without one,
    F1 raises on the first code document with an email or phone in a comment, and the clean stage stops."""
    try:
        import tree_sitter_language_pack as tslp
    except ImportError:
        raise ValueError("tree-sitter-language-pack is not installed (see requirements_pipeline.txt)") from None
    missing = sorted(set(F1_PARSERS) - set(tslp.downloaded_languages()))
    if missing:
        raise ValueError(f"tree-sitter grammars for F1 are not downloaded: {', '.join(missing)}; run the setup step")


def prepare(bundle, raw, tokenizer, pack_table, run_id, model_path=None, f2_workers=1, text_hash=False, shard_workers=None,
            require_url_source=False):
    """text_hash: write "text_hash": true into stages.clean (the clean job adds text_hash and key_words to every cleaned part;
    corpus-v2 asks for it, corpus-v1 did not). shard_workers: write "workers": N into stages.shards (packs written at once);
    left out when None. N is to be measured on the job machine first (shards/time_writers.py). require_url_source: write
    "required_columns": ["url", "source"] into stages.clean, so the clean job stops when a staged part lacks either (corpus-v2:
    staging keeps url and source in the parts, TSAI 29 Nov; corpus-v1's parts had neither)."""
    if type(f2_workers) is not int or f2_workers < 1:
        raise ValueError("f2_workers must be a positive integer")
    if type(text_hash) is not bool:
        raise ValueError("text_hash must be true or false")
    if shard_workers is not None and (type(shard_workers) is not int or shard_workers < 1):
        raise ValueError("shard_workers must be a positive integer")
    if type(require_url_source) is not bool:
        raise ValueError("require_url_source must be true or false")
    bundle, raw, tokenizer = (Path(p).resolve() for p in (bundle, raw, tokenizer))
    make_table = pack_table is None
    pack_table = bundle / "pack_metadata.json" if make_table else Path(pack_table).resolve()
    if not bundle.is_relative_to(REPO / "out"):
        raise ValueError("bundle must be inside the repository's out/ folder")
    if not raw.is_dir():
        raise ValueError(f"raw input folder does not exist: {raw}")
    if not run_id or "/" in run_id or "\\" in run_id or run_id in (".", ".."):
        raise ValueError("run_id must be one safe folder name")
    output = bundle / "run.json"
    for existing in (output, *(bundle / name for name in GATE_CONFIGS)):
        if existing.exists():
            raise ValueError(f"run config already exists: {existing}; use a new bundle or run_id")
    manifest_path, inventory_path = bundle / "input_manifest.json", bundle / "expected_inventory.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    if inventory.get("input_manifest_sha256") != sha256(manifest_path):
        raise ValueError("input inventory does not pin this manifest")
    scope = json.loads((JOB / "approved_inputs.json").read_text(encoding="utf-8"))
    if manifest.get("approved_inputs_sha256") != sha256(JOB / "approved_inputs.json"):
        raise ValueError("input manifest was built from another approved_inputs.json; rebuild the inventory")
    if manifest.get("split_policy") != scope["split_policy"]:
        raise ValueError("input manifest has another split policy; rebuild the inventory")
    packs = [p["pack_id"] for p in scope["packs"]]
    selection = manifest.get("pack_selection")
    if selection is not None:
        selected = selection.get("selected_packs") if isinstance(selection, dict) else None
        if (not isinstance(selected, list) or len(selected) != 33
                or not all(isinstance(p, str) for p in selected)
                or len(set(selected)) != 33 or selected != [p for p in packs if p in selected]
                or selection.get("deferred_packs") != [p for p in packs if p not in selected]
                or not selection.get("approval")):
            raise ValueError("invalid 33-pack selection in input manifest")
        scope["packs"] = [p for p in scope["packs"] if p["pack_id"] in selected]
        packs = selected
    if inventory.get("packs") != packs:
        raise ValueError("inventory does not list every approved pack in order")
    parts = manifest.get("shards") or []
    if {p["path"] for p in parts} != {p["part"] for p in inventory["parts"]}:
        raise ValueError("manifest and inventory list different parts")
    for part in inventory["parts"]:
        expected = scope["splits"].get(part.get("split"), {}).get("expected")
        if expected is None or part.get("expected") != expected:
            raise ValueError("inventory must expect written/empty/all_left_out for both splits; rebuild the inventory")
    if ({p["pack_id"] for p in manifest["packs"]} != set(packs)
            or {(p["pack_id"], p["split"]) for p in parts}
            != {(pack, split) for pack in packs for split in ("train", "heldout")}):
        raise ValueError("manifest must contain both splits for exactly the selected packs")
    counts = {split: sum(p["split"] == split for p in parts) for split in ("train", "heldout")}
    if not all(counts.values()):
        raise ValueError("both train and heldout must have parts")
    if not tokenizer.is_file() or sha256(tokenizer) != TOKENIZER_SHA256:
        raise ValueError("tokenizer is missing or is not frozen p1536")
    check_tokenizer(tokenizer)
    fields = ("language", "script", "domain", "lane", "license", "license_source")
    if make_table and pack_table.exists():
        raise ValueError(f"pack table already exists: {pack_table}; use a new bundle")
    table = ({p["pack_id"]: {k: p[k] for k in fields} for p in scope["packs"]} if make_table
             else json.loads(pack_table.read_text(encoding="utf-8"))["packs"])
    if set(table) != set(packs):
        raise ValueError("pack table must list exactly the approved packs")
    for p in scope["packs"]:
        row = table[p["pack_id"]]
        if any(not isinstance(row.get(k), str) or not row[k].strip()
               for k in fields):
            raise ValueError(f"pack table has incomplete metadata for {p['pack_id']}")
        if (row["license"], row["license_source"]) != (p["license"], p["license_source"]):
            raise ValueError(f"pack table licence differs from approved inputs for {p['pack_id']}")
    if model_path is None:
        h3 = json.loads((JOB / "h3.json").read_text(encoding="utf-8"))
        model_path = REPO / h3["model_path"]
    if not Path(model_path).resolve().is_dir():
        raise ValueError(f"offline H3 model folder is missing: {model_path}")
    for name, (size, expected) in MODEL_FILES.items():
        file = Path(model_path) / name
        if not file.is_file() or file.stat().st_size != size or sha256(file) != expected:
            raise ValueError(f"offline H3 model differs from LaBSE revision {MODEL_REVISION}: {name}")
    cfg = {
        "run_id": run_id, "out": "out/pipeline", "inventory": relative_or_absolute(inventory_path),
        "intermediates": "keep",
        "stages": {
            "clean": {"mode": "run", "settings": "teams/01-data-a/pipeline/clean.json",
                      "input": relative_or_absolute(raw), "manifest": relative_or_absolute(manifest_path),
                      "manifest_sha256": inventory["input_manifest_sha256"], "expected_parts": counts},
            "overlap": {"mode": "run", "script": "teams/01-data-a/dedup/minhash_overlap.py",
                        "settings": "teams/01-data-a/dedup/minhash_overlap_partial.json" if selection is not None
                        else "teams/01-data-a/dedup/minhash_overlap.json"},
            "h3": {"mode": "run", "settings": "teams/01-data-a/jobs/2026-11-19-first-training/h3.json",
                   "remove": H3_REMOVE},
            "dedup": {"mode": "run", "settings": "teams/01-data-a/dedup/dedup.json"},
            "f2": {"pool": True, "workers": f2_workers},
            "ledger": {"raw": relative_or_absolute(raw)},
            "shards": {"tokenizer": relative_or_absolute(tokenizer), "tokenizer_sha256": TOKENIZER_SHA256,
                       "vocab_size": VOCAB_SIZE, "eos_id": EOS_ID, "special_start": SPECIAL_START,
                       "dataset_version": DATASET_VERSION,
                       "split": "all", "validation_fraction": scope["split_policy"]["validation_fraction"],
                       "validation_seed": scope["split_policy"]["validation_seed"],
                       "pack_table": relative_or_absolute(pack_table)},
            "reconcile": {},
        },
    }
    if text_hash:
        cfg["stages"]["clean"]["text_hash"] = True
    if require_url_source:
        cfg["stages"]["clean"]["required_columns"] = ["url", "source"]
    if shard_workers is not None:
        cfg["stages"]["shards"]["workers"] = shard_workers
    if make_table:
        pack_table.write_text(json.dumps({"packs": table}, indent=2) + "\n", encoding="utf-8", newline="\n")
    output.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, gate in zip(GATE_CONFIGS, gate_configs(cfg)):
        (bundle / name).write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8", newline="\n")
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--input-root", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--pack-table", type=Path,
                    help="Optional explicit table; by default materialize the approved input metadata in the bundle.")
    ap.add_argument("--f2-workers", type=int, default=1,
                    help="F2 processes; default 1. Set explicitly for the host's available CPU and RAM.")
    ap.add_argument("--text-hash", action="store_true",
                    help="corpus-v2: add text_hash and key_words to every cleaned part (stages.clean.text_hash); default off, as in corpus-v1.")
    ap.add_argument("--require-url-source", action="store_true",
                    help="corpus-v2: stop the clean job when a staged part lacks url or source (stages.clean.required_columns); "
                         "default off, as in corpus-v1, whose parts had neither.")
    ap.add_argument("--shard-workers", type=int,
                    help="packs written at once by the shard stage (stages.shards.workers); default: not written (1). Measure first on "
                         "the job machine: python -I teams/01-data-a/shards/time_writers.py --help")
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    try:
        check_f1_parsers()
        print(prepare(args.bundle, args.input_root, args.tokenizer, args.pack_table, args.run_id,
                      f2_workers=args.f2_workers, text_hash=args.text_hash, shard_workers=args.shard_workers, require_url_source=args.require_url_source))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        ap.exit(1, f"prepare_run: {exc}\n")


if __name__ == "__main__":
    main()
