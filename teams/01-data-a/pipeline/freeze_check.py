r"""D3, freeze before tokenizing: check that every input of the full tokenizing run is fixed, and that every team pins the
same value, before the shard stage starts. Writes one report whose freeze_sha256 names the frozen set.

    python -I teams/01-data-a/pipeline/freeze_check.py --run-config <job>/run.json --out out/freeze/freeze_report.json
    python -I teams/01-data-a/pipeline/freeze_check.py --run-config <job>/run.json --manifests <run>/shards --out ...

Mix weights are outside this freeze: shards do not depend on them. The loader applies them at read time from the
manifests, and the loader config that holds them gets its own pinned sha256 before training starts (TSAI, #1029).

The checked files are the job's own: the tokenizer and the pack table are the ones the run config's shard stage names
(prepare_run.py writes both paths into run.json). --tokenizer and --pack-table may be given too, and must then be the
same files (same sha256), so the gate cannot pass on other inputs than the job's.

What must be fixed (TSAI's Lab 5 design task 3), and what this checks for each. A change to any of them after tokenizing
means tokenizing again (the tokens, or the manifests that describe them, would be wrong):

  1. tokenizer hash   the file's sha256 equals every pin: the run config's shard stage (tokenizer_sha256),
                      prepare_run.py (TOKENIZER_SHA256), G3's release/SHA256SUMS, KE2's config (FROZEN_TOKENIZER_SHA256) and KE2's byte-table manifest.
  2. dictionary       the unit list inside that file: 131,072 ids, 0..N-1 with no gap; the 356 added tokens are exactly
                      G3's special_slots.json (id and string); eos is <|endoftext|> 130822 in tokenizer.json,
                      the run config's shard stage (eos_id and vocab_size, which the shard scripts are given as
                      arguments), special_slots.json and generation_config.json; KE2's byte tables have one row per
                      id (vocab_size, special_ids). unit_list_sha256 names the list itself (one line per id:
                      id, tab, the token as JSON), so a rebuilt tokenizer.json with the same units has the same value.
  3. pack table rows  every pack in scope has language, script, domain and lane, each a non-empty string, the lane one
                      of pack_table.LANES, and each equal to approved_inputs.json. They go into every shard manifest.
  4. licence rows     every pack has license and license_source equal to approved_inputs.json and licence_usable true.
                      The distinct licence sources are reported. The repository's pack table (shards/pack_table.json)
                      must pin the same licence-table commit as approved_inputs.json (TSAI, 30 Nov: corpus-v1 keeps
                      licence_table.md@ecb9a27d; from corpus-v2 on both pin the same, latest commit), so a run given
                      the repository default cannot write another commit into its manifests; other differences of
                      the repository default are a note, since only the job's table is used.
  5. mix              lane weights and repeats are NOT frozen here: the loader applies them at read time from the shard
                      manifests, so they can change without tokenizing again. What a mix reads must be frozen: each
                      pack's lane (item 3), the split mapping (shard_writer.SHARD_SPLIT: heldout -> validation), and the
                      validation slice (approved_inputs split_policy: validation_fraction, validation_seed). The run
                      config's shard stage must use the production policy: split "all" (train and validation shards
                      from one job), validation_fraction and validation_seed written out and equal to split_policy, a
                      real tokenizer (no any_tokenizer) and a named dataset_version.

Proof on a sample (--manifests DIR, a shard folder): DIR's shards_summary.json (run_shards.py) is the inventory. Its
settings must be the frozen run's (dataset_version, tokenizer_sha256, split, validation_fraction, validation_seed), and
every part must have finished (status written, empty or all_left_out: a failed, skipped or truncated part fails),
every pack of the frozen pack table must have a written or empty part (a pack whose parts are all empty passes, with a
warning in the report and on the console: no documents of it reached the shards), and the manifests in DIR must be exactly the
shards it lists as written: a listed shard without a manifest, a manifest it does not list, and a manifest file that
does not parse, is not shard-v1 or names another shard_id all fail. Every
manifest is checked against the frozen values: tokenizer_sha256, eos_token_id, the pack's language, script, domain and
capability_lane, license and license_source, split (train or validation), and dataset_version equal to the run's. Run
it on the manifests of a sample shard run made with the same inputs: if they pass, the full run's manifests will carry
the same values, and nothing tokenized on the sample has to be redone. It works the same on the full run's shards.

Scope: the packs of approved_inputs.json (or --packs, a JSON list such as staged_packs_33.json). No document is read;
needs only the standard library and tokenizers (no torch). Exit 0 when every item passes, 1 otherwise; the report lists
every check either way. freeze_sha256 is the sha256 of the frozen values (canonical JSON, no paths or times): two runs
over the same inputs give the same freeze_sha256, and any change to a frozen input changes it.
"""
import sys
sys.dont_write_bytecode = True

import argparse, hashlib, json, re  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "teams" / "01-data-a" / "shards"))
import pack_table  # noqa: E402  (LANES; no heavy imports)

PATHS = {
    "shard_writer": "teams/01-data-a/shards/shard_writer.py",
    "prepare_run": "teams/01-data-a/pipeline/prepare_run.py",
    "approved": "teams/01-data-a/jobs/2026-11-19-first-training/approved_inputs.json",
    "repo_pack_table": "teams/01-data-a/shards/pack_table.json",
    "g3_sums": "teams/03-tokenizer/release/SHA256SUMS",
    "g3_slots": "teams/03-tokenizer/release/special_slots.json",
    "g3_generation": "teams/03-tokenizer/release/generation_config.json",
    "ke2_config": "teams/04-ke2/src/ke2/config.py",
    "ke2_tables": "teams/04-ke2/results/tables/p1536-s0/manifest.json",
}
FIELDS = ("language", "script", "domain", "lane")
LICENCE = ("license", "license_source")
EOS = "<|endoftext|>"
PRODUCTION_SPLIT = "all"   # TSAI's production policy (#952, #973): train and validation shards from one job
NOT_MANIFESTS = ("shards_summary.json", "cleaning_pipeline.json")   # other JSON files of a shard folder
FINISHED = ("written", "empty", "all_left_out")   # part statuses of a finished shard run; any other is a failure


def text_sha256(path):
    """sha256 of a text file in its LF form, as the repository holds it (a Windows checkout gives the same)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def constant(path, name):
    """A module-level NAME = <literal> read from the source, without importing it (shard_writer imports torch)."""
    m = re.search(rf"^{name}\s*=\s*(.+?)\s*(?:#.*)?$", Path(path).read_text(encoding="utf-8"), re.M)
    return None if m is None else m.group(1)


def string_constant(path, name):
    v = constant(path, name)
    return None if v is None else v.strip("\"'")


class Report:
    def __init__(self):
        self.items = {}
        self.warnings = []   # shown in the report and printed; they do not fail the gate

    def check(self, item, name, ok, detail=None):
        self.items.setdefault(item, {"checks": [], "frozen": {}})["checks"].append(
            {"check": name, "ok": bool(ok), **({"detail": detail} if detail is not None else {})})

    def freeze(self, item, key, value):
        self.items.setdefault(item, {"checks": [], "frozen": {}})["frozen"][key] = value

    def ok(self, item=None):
        items = [item] if item else self.items
        return all(c["ok"] for i in items for c in self.items[i]["checks"])


def unit_list(tok):
    """[(id, token)] for every id, from the tokenizer itself (vocab with added tokens)."""
    vocab = tok.get_vocab(with_added_tokens=True)
    return sorted((i, t) for t, i in vocab.items())


def unit_list_sha256(units):
    h = hashlib.sha256()
    for i, t in units:
        h.update(f"{i}\t{json.dumps(t, ensure_ascii=False)}\n".encode("utf-8"))
    return h.hexdigest()


def tokenizer_items(r, tokenizer, root, shard_stage):
    from tokenizers import Tokenizer
    p = lambda k: root / PATHS[k]  # noqa: E731
    sha = file_sha256(tokenizer)
    pins = {"run config stages.shards.tokenizer_sha256": shard_stage.get("tokenizer_sha256"),
            "prepare_run.py TOKENIZER_SHA256": string_constant(p("prepare_run"), "TOKENIZER_SHA256")}
    for line in p("g3_sums").read_text(encoding="utf-8").splitlines():
        if line.strip().endswith("release/tokenizer.json"):
            pins["G3 release/SHA256SUMS"] = line.split()[0]
    pins["G3 special_slots.json tokenizer_sha256"] = json.loads(p("g3_slots").read_text(encoding="utf-8")).get("tokenizer_sha256")
    pins["KE2 config FROZEN_TOKENIZER_SHA256"] = string_constant(p("ke2_config"), "FROZEN_TOKENIZER_SHA256")
    ke2 = json.loads(p("ke2_tables").read_text(encoding="utf-8"))
    pins["KE2 byte tables manifest"] = ke2["tokenizer"]["sha256"]
    for name, t in sorted(ke2["tables"].items()):
        pins[f"KE2 {name}"] = t.get("tokenizer_sha256")
    for where, pin in pins.items():
        r.check("1_tokenizer_hash", f"{where} = the file's sha256", pin == sha, None if pin == sha else {"pin": pin})
    r.freeze("1_tokenizer_hash", "tokenizer_sha256", sha)

    tok = Tokenizer.from_file(str(tokenizer))
    units = unit_list(tok)
    n = len(units)
    slots = json.loads(p("g3_slots").read_text(encoding="utf-8"))
    vocab_pin = shard_stage.get("vocab_size")
    r.check("2_dictionary", "ids are 0..N-1 with no gap", [i for i, _ in units] == list(range(n)))
    for where, pin in (("run config stages.shards.vocab_size", vocab_pin), ("G3 special_slots.json vocab_size", slots["vocab_size"]),
                       ("KE2 byte tables vocab_size", ke2["tokenizer"]["vocab_size"])):
        r.check("2_dictionary", f"{where} = {n} units", pin == n, None if pin == n else {"pin": pin})
    added = {a.content: tok.token_to_id(a.content) for a in tok.get_added_tokens_decoder().values()}
    g3 = {s["token"]: s["id"] for s in slots["tokens"]}
    r.check("2_dictionary", "added tokens = G3 special_slots.json (id and string)", added == g3,
            None if added == g3 else {"only_in_tokenizer": sorted(set(added) - set(g3))[:5],
                                      "only_in_g3": sorted(set(g3) - set(added))[:5]})
    for where, pin in (("G3 special_count", slots["special_count"]), ("KE2 special_ids", ke2["tokenizer"]["special_ids"])):
        r.check("2_dictionary", f"{where} = {len(added)} added tokens", pin == len(added), None if pin == len(added) else {"pin": pin})
    eos = tok.token_to_id(EOS)
    eos_writer = shard_stage.get("eos_id")
    generation = json.loads(p("g3_generation").read_text(encoding="utf-8"))["eos_token_id"]
    for where, ok in (("run config stages.shards.eos_id", eos_writer == eos), ("G3 special_slots.json roles.eos", slots["roles"]["eos"] == eos),
                      ("G3 generation_config.json eos_token_id", eos in (generation if isinstance(generation, list) else [generation]))):
        r.check("2_dictionary", f"{where} = {EOS} {eos}", ok)
    merges = json.loads(Path(tokenizer).read_text(encoding="utf-8"))["model"].get("merges", [])
    r.freeze("2_dictionary", "units", n)
    r.freeze("2_dictionary", "added_tokens", len(added))
    r.freeze("2_dictionary", "merges", len(merges))
    r.freeze("2_dictionary", "eos_token_id", eos)
    r.freeze("2_dictionary", "unit_list_sha256", unit_list_sha256(units))
    r.freeze("2_dictionary", "ke2_byte_tables", {k: v["sha256"] for k, v in sorted(ke2["tables"].items())})


def licence_commits(source):
    """The commits a licence source cites ('…/licence_table.md@<commit> (Stage 0)' -> {'<commit>'})."""
    return set(re.findall(r"@([0-9a-f]{7,40})\b", source or ""))


def table_items(r, table_path, approved_path, scope, root):
    approved = json.loads(Path(approved_path).read_text(encoding="utf-8"))
    ap = {x["pack_id"]: x for x in approved["packs"]}
    table = json.loads(Path(table_path).read_text(encoding="utf-8"))["packs"]
    rows, licences = {}, {}
    for pid in scope:
        a, row = ap.get(pid), table.get(pid)
        if a is None or row is None:
            r.check("3_pack_table_rows", f"{pid}: in approved_inputs.json and in the pack table", False,
                    {"approved": a is not None, "pack_table": row is not None})
            continue
        bad = [f for f in FIELDS if not isinstance(row.get(f), str) or not row[f].strip()]
        diff = [f for f in FIELDS if f not in bad and row[f] != a.get(f)]
        lane_ok = row.get("lane") in pack_table.LANES
        r.check("3_pack_table_rows", f"{pid}: fields set, lane valid, equal to approved_inputs.json",
                not bad and not diff and lane_ok,
                None if not bad and not diff and lane_ok else {"empty": bad, "differ": diff, "lane": row.get("lane")})
        rows[pid] = {f: row.get(f) for f in FIELDS}
        lbad = [f for f in LICENCE if not isinstance(row.get(f), str) or not row[f].strip()]
        ldiff = [f for f in LICENCE if f not in lbad and row[f] != a.get(f)]
        usable = a.get("licence_usable") is True
        r.check("4_licence_rows", f"{pid}: licence set, equal to approved_inputs.json, licence_usable",
                not lbad and not ldiff and usable,
                None if not lbad and not ldiff and usable else {"empty": lbad, "differ": ldiff, "licence_usable": a.get("licence_usable")})
        licences[pid] = {f: row.get(f) for f in LICENCE}
    r.freeze("3_pack_table_rows", "packs", rows)
    r.freeze("4_licence_rows", "packs", licences)
    sources = sorted({v["license_source"] for v in licences.values() if v.get("license_source")})
    r.freeze("4_licence_rows", "licence_sources", sources)
    default = root / PATHS["repo_pack_table"]
    note = None
    if default.is_file():
        d = json.loads(default.read_text(encoding="utf-8"))["packs"]
        want = sorted({c for pid in scope if pid in ap for c in licence_commits(ap[pid].get("license_source"))})
        got = sorted({c for pid in scope if pid in d for c in licence_commits(d[pid].get("license_source"))})
        r.check("4_licence_rows", "shards/pack_table.json pins the same licence-table commit as approved_inputs.json",
                got == want, None if got == want else {"pack_table": got, "approved_inputs": want})
    if default.is_file() and default.resolve() != Path(table_path).resolve():
        d = json.loads(default.read_text(encoding="utf-8"))["packs"]
        differ = sorted(pid for pid in scope if pid in d and any(d[pid].get(f) != table.get(pid, {}).get(f) for f in FIELDS + LICENCE))
        if differ:
            fields = sorted({f for pid in differ for f in FIELDS + LICENCE if d[pid].get(f) != table[pid].get(f)})
            note = {"repository default": PATHS["repo_pack_table"], "packs_that_differ": len(differ), "fields": fields,
                    "meaning": "not used by this job (its own table is); only a run given the repository default would differ"}
    return approved, note


def mix_items(r, approved, run_config, root):
    sp = approved.get("split_policy", {})
    split_map = constant(root / PATHS["shard_writer"], "SHARD_SPLIT")
    want_split = {"train": "train", "heldout": sp.get("heldout_output_split")}
    try:
        got_split = json.loads(split_map.replace("'", '"')) if split_map else None
    except ValueError:
        got_split = None
    r.check("5_mix", "shard_writer.py SHARD_SPLIT = approved split_policy (heldout -> validation)", got_split == want_split,
            None if got_split == want_split else {"shard_writer": split_map, "approved": want_split})
    lanes = sorted({x["lane"] for x in approved["packs"]})
    r.check("5_mix", "every approved lane is one of pack_table.LANES", set(lanes) <= set(pack_table.LANES), {"lanes": lanes})
    frozen = {"split_map": want_split, "validation_fraction": sp.get("validation_fraction"),
              "validation_seed": sp.get("validation_seed"), "lanes": lanes,
              "weights": "not frozen: applied at read time from the manifests (pack_id, capability_lane, split, token_count)"}
    if run_config:
        cfg = json.loads(Path(run_config).read_text(encoding="utf-8"))
        sh = (cfg.get("stages") or {}).get("shards")
        if sh is None:
            r.check("5_mix", "the run config has a shard stage", False)
        else:
            r.check("5_mix", "shard stage uses the real tokenizer (no any_tokenizer)", not sh.get("any_tokenizer"))
            r.check("5_mix", "shard stage names a dataset_version", bool(sh.get("dataset_version")) and sh.get("dataset_version") != "test",
                    {"dataset_version": sh.get("dataset_version")})
            r.check("5_mix", f"shard stage split = {PRODUCTION_SPLIT!r} (train and validation from one job)",
                    sh.get("split") == PRODUCTION_SPLIT, {"run": sh.get("split")})
            for key in ("validation_fraction", "validation_seed"):          # written out, never defaulted
                got = sh.get(key)
                r.check("5_mix", f"shard stage {key} = approved split_policy", key in sh and got == sp.get(key),
                        {"run": got if key in sh else "missing", "approved": sp.get(key)})
            frozen["run"] = {k: sh.get(k) for k in ("dataset_version", "tokens", "split", "validation_fraction", "validation_seed")}
    for k, v in frozen.items():
        r.freeze("5_mix", k, v)


def manifest_items(r, folder, frozen):
    """The shard folder holds exactly the manifests its shards_summary.json lists, and each carries the frozen values."""
    folder = Path(folder)
    item = "proof_manifests"
    tok = frozen["1_tokenizer_hash"]["tokenizer_sha256"]
    eos = frozen["2_dictionary"]["eos_token_id"]
    rows, lic = frozen["3_pack_table_rows"]["packs"], frozen["4_licence_rows"]["packs"]
    run = frozen["5_mix"].get("run") or {}
    summary_path = folder / "shards_summary.json"
    expected = None
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        expected = {sh["shard_id"] for part in summary["parts"].values() if part.get("status") == "written"
                    for sh in part.get("shards", [])}
        parts = summary["parts"]
        unfinished = sorted((k, v.get("status")) for k, v in parts.items() if v.get("status") not in FINISHED)
        r.check(item, f"every part of the summary is {', '.join(FINISHED)}", not unfinished,
                {"parts": [{"part": k, "status": st} for k, st in unfinished[:20]], "count": len(unfinished)}
                if unfinished else None)
        covered = {v.get("pack_id") for v in parts.values() if v.get("status") in ("written", "empty")}
        absent = sorted(set(rows) - covered)
        by_pack = {}
        for v in parts.values():
            by_pack.setdefault(v.get("pack_id"), []).append(v.get("status"))
        only_empty = sorted(pid for pid, st in by_pack.items() if pid in rows and st and all(x == "empty" for x in st))
        if only_empty:
            r.warnings.append({"warning": "packs whose parts are all empty: no documents reached their shards",
                               "packs": only_empty, "count": len(only_empty)})
        r.check(item, "every pack of the frozen pack table has a written or empty part", not absent,
                {"packs": absent[:20], "count": len(absent)} if absent else None)
        settings = summary.get("settings", {})
        want = {"dataset_version": run.get("dataset_version"), "tokenizer_sha256": tok, "split": run.get("split"),
                "validation_fraction": run.get("validation_fraction"), "validation_seed": run.get("validation_seed")}
        differ = {k: {"summary": settings.get(k), "frozen": v} for k, v in want.items() if settings.get(k) != v}
        r.check(item, "shards_summary.json settings = the frozen run", not differ, differ or None)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        r.check(item, "shards_summary.json is there and readable (the shard inventory)", False,
                {"error": type(e).__name__})
    found, malformed = {}, []
    for path in sorted(folder.glob("*.json")):
        if path.name in NOT_MANIFESTS or path.name.endswith(".quality_report.json"):
            continue
        try:
            m = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            malformed.append({"file": path.name, "problem": "does not parse"})
            continue
        if not isinstance(m, dict) or m.get("schema_version") != "shard-v1":
            malformed.append({"file": path.name, "problem": "not a shard-v1 manifest"})
            continue
        if m.get("shard_id") != path.stem:
            malformed.append({"file": path.name, "problem": f"names shard_id {m.get('shard_id')!r}"})
            continue
        found[path.stem] = m
    r.check(item, "every manifest file parses, is shard-v1 and names its own shard_id", not malformed, malformed or None)
    if expected is not None:
        missing, unexpected = sorted(expected - set(found)), sorted(set(found) - expected)
        r.check(item, "every shard the summary lists as written has its manifest", not missing,
                {"missing": missing[:20], "count": len(missing)} if missing else None)
        r.check(item, "no manifest the summary does not list", not unexpected,
                {"unexpected": unexpected[:20], "count": len(unexpected)} if unexpected else None)
    for shard_id, m in sorted(found.items()):
        pid = m.get("pack_id")
        want = {"tokenizer_sha256": tok, "eos_token_id": eos, "dataset_version": run.get("dataset_version")}
        if pid in rows:
            want.update(language=rows[pid]["language"], script=rows[pid]["script"], domain=rows[pid]["domain"],
                        capability_lane=rows[pid]["lane"], license=lic[pid]["license"],
                        license_source=lic[pid]["license_source"])
        differ = {k: {"manifest": m.get(k), "frozen": v} for k, v in want.items() if m.get(k) != v}
        if pid not in rows:
            differ["pack_id"] = {"manifest": pid, "frozen": "not in scope"}
        if m.get("split") not in ("train", "validation"):
            differ["split"] = {"manifest": m.get("split")}
        if not m.get("dataset_version") or m.get("dataset_version") == "test":
            differ.setdefault("dataset_version", {"manifest": m.get("dataset_version")})
        r.check(item, f"{shard_id} carries the frozen values", not differ, differ or None)
    r.check(item, "at least one shard manifest found", len(found) > 0, {"folder": folder.name, "manifests": len(found)})
    return len(found)


def bound_input(r, item, what, named, given, root):
    """The run config's file for `what` (resolved from the repository root); a --flag copy must be the same file."""
    path = None if not named else (Path(named) if Path(named).is_absolute() else root / named)
    r.check(item, f"the run config's shard stage names its {what}", bool(named) and path.is_file(),
            {"named": named, "exists": bool(path and path.is_file())} if not (named and path.is_file()) else None)
    if not (named and path.is_file()):
        return None
    if given is not None:
        same = file_sha256(given) == file_sha256(path)
        r.check(item, f"--{what.replace(' ', '-')} is the run config's {what} (same sha256)", same,
                None if same else {"given": Path(given).name, "run_config": named})
    return path


def _finish(r, a, tokenizer, table, scope, note, manifests):
    """A report for a run config that names no usable tokenizer: nothing else can be checked."""
    out = a.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {"check": "D3 freeze before tokenizing", "passed": False, "freeze_sha256": None,
              "items": {k: {"passed": r.ok(k), **v} for k, v in sorted(r.items.items())},
              "inputs": {"run_config_sha256": text_sha256(a.run_config)}}
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return "ERROR: the run config's shard stage names no tokenizer file that exists; nothing else was checked"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tokenizer", type=Path, help="optional: must be the run config's tokenizer (same sha256)")
    ap.add_argument("--pack-table", type=Path, help="optional: must be the run config's pack table (same sha256)")
    ap.add_argument("--approved", type=Path, default=REPO / PATHS["approved"])
    ap.add_argument("--packs", type=Path, help="JSON list of pack_ids in scope (default: every pack of approved_inputs.json)")
    ap.add_argument("--run-config", type=Path, required=True, help="the job's run.json: its shard stage names the tokenizer and pack table")
    ap.add_argument("--manifests", type=Path, help="a folder of shard manifests to check against the frozen values")
    ap.add_argument("--root", type=Path, default=REPO, help=argparse.SUPPRESS)
    ap.add_argument("--out", type=Path, required=True, help="report path inside the repository's out/")
    a = ap.parse_args(argv)
    out = a.out.resolve()
    if (a.root / "out").resolve() not in out.parents:
        raise SystemExit("ERROR: --out must be inside the repository's out/ folder")
    approved = json.loads(a.approved.read_text(encoding="utf-8"))
    scope = json.loads(a.packs.read_text(encoding="utf-8")) if a.packs else [x["pack_id"] for x in approved["packs"]]

    r = Report()
    shard_stage = (json.loads(a.run_config.read_text(encoding="utf-8")).get("stages") or {}).get("shards") or {}
    tokenizer = bound_input(r, "1_tokenizer_hash", "tokenizer", shard_stage.get("tokenizer"), a.tokenizer, a.root)
    table = bound_input(r, "3_pack_table_rows", "pack table", shard_stage.get("pack_table"), a.pack_table, a.root)
    if tokenizer is None:
        raise SystemExit(_finish(r, a, None, None, scope, None, None))
    if table is None:
        table = a.root / PATHS["repo_pack_table"]   # checked anyway, so the report shows what the default would give
    tokenizer_items(r, tokenizer, a.root, shard_stage)
    approved, note = table_items(r, table, a.approved, scope, a.root)
    mix_items(r, approved, a.run_config, a.root)

    frozen = {k: v["frozen"] for k, v in sorted(r.items.items())}
    manifests = manifest_items(r, a.manifests, frozen) if a.manifests else None
    freeze_sha = hashlib.sha256(json.dumps(frozen, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
    report = {
        "check": "D3 freeze before tokenizing", "passed": r.ok(), "freeze_sha256": freeze_sha,
        "items": {k: {"passed": r.ok(k), **v} for k, v in sorted(r.items.items())},
        "notes": {**({"repository_pack_table": note} if note else {}), **({"warnings": r.warnings} if r.warnings else {})},
        "inputs": {"tokenizer": Path(tokenizer).name, "pack_table": Path(table).name,
                   "pack_table_sha256": text_sha256(table), "approved_inputs_sha256": text_sha256(a.approved),
                   "scope_packs": len(scope),
                   "run_config_sha256": text_sha256(a.run_config),
                   **({"manifests_checked": manifests} if a.manifests else {}),
                   "pins": {k: text_sha256(a.root / v) for k, v in sorted(PATHS.items()) if (a.root / v).is_file()}},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    for item, v in report["items"].items():
        failed = [c["check"] for c in v["checks"] if not c["ok"]]
        line = f"{'PASS' if not failed else 'FAIL'}  {item}: {len(v['checks']) - len(failed)}/{len(v['checks'])} checks"
        print(line + (f"; failed: {failed[:3]}" if failed else ""))
    for w in r.warnings:
        print(f"warning: {w['warning']}: {', '.join(w['packs'])}")
    if note:
        print(f"note: the repository's pack table differs from this one in {note['fields']} for {note['packs_that_differ']} packs (not used by this job)")
    print(f"freeze_sha256 {freeze_sha} -> {a.out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
