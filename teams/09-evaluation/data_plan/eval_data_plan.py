"""Team 9 evaluation data plan: check it, measure its sizes, print its tables.

    python teams/09-evaluation/data_plan/eval_data_plan.py check
    python teams/09-evaluation/data_plan/eval_data_plan.py measure --hub --cache <eval cache> --tokenizer <tokenizer.json> \
        --minibench-code <harness_lab folder> --out teams/09-evaluation/data_plan/measured_v1.json
    python teams/09-evaluation/data_plan/eval_data_plan.py table

check (offline, no download) compares eval_data_plan_v1.json with what the repo already pins: the fingerprint registry
(decontam/benchmarks.toml: repo, revision, licence, file sha256), minibench_v1.yaml (revisions, held-out sha256, item
counts per profile), the eval-mini spec and eval_lab_v1.yaml (revisions and item counts of the post-training lane), and
the repo files' sha256. It also checks the shard layout: four lanes, one manifest each, unique pack ids in Team 1's
form, and no source in two lanes unless it is a declared copy. Exit code 0 only when every check passes.

measure writes the sizes: Hub file bytes at the pinned revision (--hub), GitHub files from the eval cache (sha256
checked), repo files, the corpus-v1 validation counts from Team 9's committed val_bpb result, and p1536 token counts
where the text is local. table prints the per-lane Markdown tables of the README from the plan and measured_v1.json.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent
REPO = TEAM.parent.parent
PLAN = HERE / "eval_data_plan_v1.json"
MEASURED = HERE / "measured_v1.json"
LANES = ("pretrain_checks", "mini_benchmarks", "post_training", "rl_prompts")
LANE_PREFIX = {"pretrain_checks": "pc", "mini_benchmarks": "mb", "post_training": "pt", "rl_prompts": "rl"}
PACK_ID = re.compile(r"^[a-z0-9][a-z0-9-]*$")
SHA40 = re.compile(r"^[0-9a-f]{40}$")
KINDS = {"hf", "github", "repo_file", "generated", "shards", "copy", "derived"}
LANE_FIELDS = ("lane", "prefix", "split", "access", "consumers", "document", "pack_rule", "sources")


def load_plan(path=PLAN):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_registry(repo=REPO):
    return tomllib.loads((repo / "teams" / "09-evaluation" / "decontam" / "benchmarks.toml").read_text(encoding="utf-8"))


def sources(plan):
    for lane in plan["lanes"]:
        for src in lane["sources"]:
            yield lane["lane"], src


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pack_id(lane, key):
    """Team 1's form: one pack per source and lane; the lane prefix keeps pack ids unique across the four sets."""
    prefix = LANE_PREFIX[lane]
    return f"{prefix}-{key.removeprefix(prefix + '_')}".replace("_", "-")


def layout(plan):
    """Per lane: the release prefix, its one manifest and the pack ids written into it (copies included)."""
    out = {}
    for lane in plan["lanes"]:
        name = lane["lane"]
        packs, referenced = [], []
        for src in lane["sources"]:
            if src["kind"] == "shards":
                referenced.append(src["key"])
            else:
                packs.append(pack_id(name, src["key"]))
        out[name] = {"prefix": lane["prefix"], "manifest": lane["prefix"] + plan["release_manifest"],
                     "packs": packs, "referenced_shard_sets": referenced,
                     "shard_names": [f"{p}-{lane['split']}-000000" for p in packs]}
    return out


def licence_head(text):
    """The licence itself, without the notes after it: "CC-BY-4.0 (gated)" -> "CC-BY-4.0"."""
    return text.split(" (")[0].split(",")[0].strip()


def registry_licence_ok(plan_licence, registry_licence):
    return licence_head(plan_licence) == licence_head(registry_licence)


def minibench_expected(cfg):
    """Item counts per plan source key, from minibench_v1.yaml profiles (only the keys this yaml defines)."""
    out = {}
    for profile in ("full", "quick"):
        c = cfg["profiles"][profile]
        exp = {"arc": 2 * c["arc"], "hellaswag": c["hellaswag"], "mmlu": 57 * c["mmlu_per_subject"],
               "milu": 4 * c["milu_per_language"], "humaneval": c["code_per_set"], "mbpp": c["code_per_set"],
               "arithmetic": len(cfg["arithmetic"]["kinds"]) * c["arithmetic_per_kind"]}
        if "latex_per_kind" in c:
            exp["latex"] = len(cfg["latex"]["kinds"]) * c["latex_per_kind"]
        if "science_per_category" in c:
            exp["mmlu_pro_science"] = len(cfg["science"]["categories"]) * c["science_per_category"]
        if "indic_gen_per_language" in c:
            n = len(cfg["indic_generation"]["languages"]) * c["indic_gen_per_language"]
            exp["indicgenbench_xquad"] = exp["indicgenbench_crosssum"] = n
        for key, value in exp.items():
            out.setdefault(key, {})[profile] = value
    return out


def check(plan, repo=REPO, minibench_yaml=None):
    import yaml

    errors, notes = [], []
    team = repo / "teams" / "09-evaluation"
    registry = load_registry(repo)
    for lane in plan["lanes"]:
        missing = [f for f in LANE_FIELDS if not lane.get(f)]
        if missing:
            return [f"lane {lane.get('lane')!r} has no {', '.join(missing)}"], notes
    names = [lane["lane"] for lane in plan["lanes"]]
    if tuple(names) != LANES:
        errors.append(f"lanes are {names}, expected {list(LANES)}")
    prefixes = [lane["prefix"] for lane in plan["lanes"]]
    if len(set(prefixes)) != len(prefixes) or not all(p.endswith("/<release>/") for p in prefixes):
        errors.append("each lane needs its own prefix ending in /<release>/")
    keys = [src["key"] for _, src in sources(plan)]
    for key in sorted({k for k in keys if keys.count(k) > 1}):
        errors.append(f"source {key} is in more than one lane")
    lane_keys = {lane["lane"]: {s["key"] for s in lane["sources"]} for lane in plan["lanes"]}

    for lane, src in sources(plan):
        where = f"{lane}/{src['key']}"
        if src.get("kind") not in KINDS:
            errors.append(f"{where}: kind {src.get('kind')!r} not in {sorted(KINDS)}")
            continue
        for field in ("licence", "use", "status"):
            if not src.get(field):
                errors.append(f"{where}: no {field}")
        if src["kind"] in ("hf", "github"):
            if not SHA40.match(src.get("revision", "")):
                errors.append(f"{where}: revision is not a 40-hex commit")
        if src["kind"] == "generated" and not (src.get("generator") and "seed" in src.get("revision", "")):
            errors.append(f"{where}: a generated source needs its generator and seed")
        if src["kind"] == "copy" and src.get("copy_of") not in names:
            errors.append(f"{where}: copy_of {src.get('copy_of')!r} is not a lane")
        if src["kind"] == "derived" and not (
                src.get("derived_from") in lane_keys[lane] and re.fullmatch(r"[0-9a-f]{64}", src.get("text_sha256", ""))):
            errors.append(f"{where}: a derived source needs a derived_from source in its lane and a text_sha256")
        if src["kind"] == "repo_file":
            for f in src["files"]:
                p = repo / f["path"]
                if not p.is_file():
                    errors.append(f"{where}: {f['path']} not in the repo")
                elif "sha256" in f and sha256_file(p) != f["sha256"]:
                    errors.append(f"{where}: {f['path']} sha256 differs from the plan")
        reg_key = src.get("registry")
        if reg_key:
            reg = registry.get(reg_key)
            if reg is None:
                errors.append(f"{where}: registry entry {reg_key} not found")
                continue
            if not registry_licence_ok(src["licence"], reg.get("licence", "")):
                errors.append(f"{where}: licence {src['licence']!r} differs from the registry's {reg.get('licence')!r}")
            if "repo" in reg and src.get("repo") and reg["repo"] != src["repo"]:
                errors.append(f"{where}: repo differs from the registry")
            if "revision" in reg and src.get("revision") and reg["revision"] != src["revision"]:
                errors.append(f"{where}: revision {src['revision'][:8]} differs from the registry's {reg['revision'][:8]}")
            if src["kind"] == "github":
                reg_files = {f["path"]: f for f in reg.get("files", [])}
                for path in src["paths"]:
                    f = reg_files.get(path)
                    if f is None:
                        errors.append(f"{where}: {path} not in registry {reg_key}")
                    elif src["revision"] not in f.get("url", ""):
                        errors.append(f"{where}: registry url of {path} is not at revision {src['revision'][:8]}")
            if src["kind"] == "repo_file":
                reg_files = {f["path"]: f["sha256"] for f in reg.get("files", [])}
                for f in src["files"]:
                    if f["path"] in reg_files and reg_files[f["path"]] != f.get("sha256"):
                        errors.append(f"{where}: {f['path']} sha256 differs from the registry")

    # minibench_v1.yaml: pins, held-out file, item counts.
    yaml_path = Path(minibench_yaml) if minibench_yaml else team / "harness_lab" / "minibench_v1.yaml"
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    mb = {src["key"]: src for lane, src in sources(plan) if lane == "mini_benchmarks"}
    by_repo = {}
    for src in mb.values():
        if src.get("repo"):
            by_repo.setdefault(src["repo"], set()).add(src["revision"])
    for name, pin in cfg["datasets"].items():
        if pin["repo"] not in by_repo:
            errors.append(f"minibench_v1.yaml dataset {name} ({pin['repo']}) is not in the mini_benchmarks lane")
        elif by_repo[pin["repo"]] != {pin["revision"]}:
            errors.append(f"mini_benchmarks: {pin['repo']} revision differs from minibench_v1.yaml")
    held = {src["key"]: src for lane, src in sources(plan) if lane == "pretrain_checks"}.get("heldout_v1")
    if held and held["files"][0]["sha256"] != cfg["heldout"]["text_sha256"]:
        errors.append("heldout_v1 sha256 differs from minibench_v1.yaml heldout.text_sha256")
    if held and held["files"][1]["sha256"] != cfg["heldout"]["sources_sha256"]:
        errors.append("heldout_v1 sources sha256 differs from minibench_v1.yaml heldout.sources_sha256")
    expected = minibench_expected(cfg)
    for key, src in mb.items():
        if key in expected:
            if src["items"] != expected[key]:
                errors.append(f"mini_benchmarks/{key}: items {src['items']} but minibench_v1.yaml gives {expected[key]}")
        else:
            notes.append(f"mini_benchmarks/{key}: not in {yaml_path.name} (revision {cfg['revision']}); {src['status']}")

    # Post-training lane: eval-mini spec and eval_lab_v1.yaml.
    spec = json.loads((team / "harness_code_indic" / "eval_mini_v0_spec.json").read_text(encoding="utf-8"))["tasks"]
    lab = yaml.safe_load((team / "harness_lab" / "eval_lab_v1.yaml").read_text(encoding="utf-8"))
    lab_tasks = {t["task"]: t for g in lab["groups"] for t in g["tasks"]}
    pt = {src["key"]: src for lane, src in sources(plan) if lane == "post_training"}
    want = {
        "pt_mmlu": 57 * lab_tasks["mmlu"]["limit"],
        "pt_arc_challenge": lab_tasks["arc_challenge"]["limit"],
        "pt_hellaswag": lab_tasks["hellaswag"]["limit"],
        "pt_milu": sum(len(spec[f"milu_{x}"]["doc_ids"]) for x in ("Hindi", "Telugu", "Tamil", "Bengali")),
        "pt_mmlu_pro": len(spec["leaderboard_mmlu_pro"]["doc_ids"]),
        "pt_belebele": sum(len(spec[t]["doc_ids"]) for t in ("belebele_hin_Deva", "belebele_tel_Telu", "belebele_tam_Taml")),
    }
    for key, n in want.items():
        if key not in pt:
            errors.append(f"post_training/{key} missing")
        elif pt[key]["items"]["full"] != n:
            errors.append(f"post_training/{key}: items {pt[key]['items']['full']} but the spec and eval_lab_v1.yaml give {n}")
    spec_rev = {}
    for t in spec.values():
        spec_rev.setdefault(t["dataset"], set()).add(t["dataset_revision"])
    for key, src in pt.items():
        if src.get("repo") in spec_rev and spec_rev[src["repo"]] != {src["revision"]}:
            errors.append(f"post_training/{key}: revision differs from eval_mini_v0_spec.json")
    lab_names = {t for t in lab_tasks}
    used = {"mmlu", "arc_challenge", "hellaswag", "leaderboard_mmlu_pro"} | {t for t in lab_names if t.startswith(("milu_", "belebele_"))}
    if lab_names != used:
        errors.append(f"eval_lab_v1.yaml has tasks the plan does not list: {sorted(lab_names - used)}")

    # Shard layout.
    lay = layout(plan)
    all_packs = [p for v in lay.values() for p in v["packs"]]
    for p in all_packs:
        if not PACK_ID.match(p):
            errors.append(f"pack id {p} is not in Team 1's form")
    if len(set(all_packs)) != len(all_packs):
        errors.append("a pack id is in two lanes")
    if len({v["manifest"] for v in lay.values()}) != len(LANES):
        errors.append("each lane needs its own manifest")
    return errors, notes


def measure(plan, args):
    out = {"plan": plan["plan"], "tokenizer_sha256": plan["tokenizer_sha256"], "sources": {}}
    tok = None
    if args.tokenizer:
        if sha256_file(args.tokenizer) != plan["tokenizer_sha256"]:
            sys.exit("tokenizer is not the frozen p1536")
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(args.tokenizer))

    def ntok(texts):
        return sum(len(e.ids) for e in tok.encode_batch_fast(list(texts), add_special_tokens=False)) if tok else None

    hub = {}  # (repo, revision) -> (files with sizes, card licence tag, gated): one Hub call per pinned repo
    if args.hub:
        from huggingface_hub import HfApi
        api = HfApi()

        def hub_files(repo, revision):
            if (repo, revision) not in hub:
                tree = [f for f in api.list_repo_tree(repo, revision=revision, repo_type="dataset", recursive=True)
                        if hasattr(f, "size")]
                info = api.dataset_info(repo, revision=revision)
                card = info.card_data.to_dict() if info.card_data else {}
                hub[repo, revision] = tree, card.get("license"), bool(info.gated)
            return hub[repo, revision]
    registry = load_registry()
    caches = [Path(c) for c in args.cache or []]
    for lane, src in sources(plan):
        key, rec = src["key"], {"lane": lane}
        if src["kind"] == "hf" and args.hub:
            tree, tag, gated = hub_files(src["repo"], src["revision"])
            hits = [f for f in tree if any(fnmatch.fnmatch(f.path, p) for p in src["patterns"])
                    and not any(fnmatch.fnmatch(f.path, p) for p in src.get("exclude", []))]
            rec.update(files=len(hits), source_bytes=sum(f.size for f in hits), hub_licence_tag=tag, gated=gated)
        elif src["kind"] == "github":
            total, checked = 0, 0
            shas = {f["path"]: f["sha256"] for f in registry[src["registry"]]["files"]}
            for path in src["paths"]:
                for c in caches:
                    p = c / ("github--" + src["repo"].replace("/", "--")) / src["revision"] / path
                    if p.is_file():
                        if sha256_file(p) != shas[path]:
                            sys.exit(f"{p.name}: sha256 differs from the registry")
                        total += p.stat().st_size
                        checked += 1
                        break
            if checked == len(src["paths"]):
                rec.update(files=checked, source_bytes=total, sha256_checked=True)
        elif src["kind"] == "repo_file":
            files = [REPO / f["path"] for f in src["files"]]
            rec.update(files=len(files), source_bytes=sum(p.stat().st_size for p in files),
                       sha256={f["path"]: sha256_file(p) for f, p in zip(src["files"], files)})
            if key == "heldout_v1":
                rec["slices"] = heldout_slices(files[0], files[1], ntok)
                rec["docs"] = sum(s["docs"] for s in rec["slices"].values())
                if tok:
                    rec["tokens_with_eos"] = sum(s["tokens"] for s in rec["slices"].values()) + rec["docs"]
            else:
                rows = [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines() if line.strip()]
                rec["docs"] = len(rows)
                content = [m["content"] for r in rows for m in r["messages"]]
                if tok:
                    rec["content_tokens"] = ntok(content)
        elif src["kind"] == "shards":
            res = json.loads((REPO / src["evidence"]).read_text(encoding="utf-8"))["result"]
            a = res["all"]
            rec.update(shards=sum(len(p["shards"]) for p in res["packs"]), packs=a["packs"], docs=a["docs"],
                       utf8_bytes=a["utf8_bytes"], tokens_with_eos=a["scored_tokens"] + a["docs"],
                       lanes={k: {"docs": v["docs"], "utf8_bytes": v["utf8_bytes"]} for k, v in res["lanes"].items()})
        elif src["kind"] == "derived" and args.minibench_code and tok:
            rec.update(heldout_quick(args.minibench_code, src, ntok))
        out["sources"][key] = rec
    if args.minibench_code and tok:
        out["mini_benchmarks_rows"] = minibench_rows(args.minibench_code, caches, ntok)
    unmeasured = [k for k, r in out["sources"].items() if len(r) == 1 and src_kind(plan, k) not in ("generated", "copy")]
    for k in unmeasured:
        print(f"not measured: {k} (needs --hub, --cache, --tokenizer or --minibench-code)", file=sys.stderr)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return out


def src_kind(plan, key):
    return next(s["kind"] for _, s in sources(plan) if s["key"] == key)


def heldout_quick(code, src, ntok):
    """The quick profile's held-out input, made by the scorer's own heldout_inputs() and checked against the plan's
    text_sha256, so the pack holds exactly the bytes minibench_lab.py scores."""
    import yaml

    code = Path(code)
    sys.path.insert(0, str(code))
    import minibench_lab as ml  # the scorer itself (imports torch)

    cfg = yaml.safe_load((code / "minibench_v1.yaml").read_text(encoding="utf-8"))["heldout"]
    text, _, counts = ml.heldout_inputs(cfg, "quick", REPO / "teams" / "05-architecture" / "heldout_v1" / "data")
    if hashlib.sha256(text).hexdigest() != src["text_sha256"]:
        sys.exit("heldout_v1 quick input differs from the plan's text_sha256")
    docs = [json.loads(line)["text"] for line in text.decode("utf-8").splitlines()]
    return {"docs": len(docs), "utf8_bytes": sum(len(d.encode("utf-8")) for d in docs),
            "tokens_with_eos": ntok(docs) + len(docs), "text_sha256_checked": True, "slices": len(counts)}


def heldout_slices(text_path, sources_path, ntok):
    slices = {}
    for left, right in zip(text_path.read_text(encoding="utf-8").splitlines(),
                           sources_path.read_text(encoding="utf-8").splitlines(), strict=True):
        doc, s = json.loads(left), json.loads(right)
        e = slices.setdefault(s["slice"], {"docs": 0, "utf8_bytes": 0, "texts": [], "pins": set()})
        e["docs"] += 1
        e["utf8_bytes"] += len(doc["text"].encode("utf-8"))
        e["texts"].append(doc["text"])
        e["pins"].add((s["dataset"], s.get("revision") or "", s["licence"]))
    for e in slices.values():
        texts = e.pop("texts")
        e["tokens"] = ntok(texts)
        e["sources"] = [{"dataset": d, "revision": r, "licence": lic} for d, r, lic in sorted(e.pop("pins"))]
    return dict(sorted(slices.items()))


def minibench_rows(code, caches, ntok):
    """Rendered rows per task with the suite's own loader: one row per option (one for gold tasks).
    Tokens: prompt and continuation encoded on their own with p1536, as the code and gold-text tasks are scored;
    choice tasks are scored through the lm-eval-style split, so their stored count can differ by a token per row."""
    import yaml

    code = Path(code)
    sys.path.insert(0, str(code))
    import minibench_items as mi

    cfg = yaml.safe_load((code / "minibench_v1.yaml").read_text(encoding="utf-8"))
    tasks = mi.load_items(cfg, "full", caches, code.parent / "harness_code_indic" / "eval_mini_v0_spec.json")
    out = {"suite_revision": cfg["revision"], "items_sha256": mi.item_identity(tasks), "tasks": {}}
    for name, items in sorted(tasks.items()):
        pairs = [(it.prompt, c) for it in items for c in it.choices]
        out["tasks"][name] = {"items": len(items), "rows": len(pairs),
                              "tokens_with_eos": ntok(p for p, _ in pairs) + ntok(c for _, c in pairs) + len(pairs)}
    return out


def fmt_bytes(n):
    if n is None:
        return "-"
    return f"{n / 1e6:,.2f} MB" if n >= 1e5 else f"{n / 1e3:,.1f} KB"


def task_source(task):
    """Plan source key of a rendered mini-benchmark task."""
    for prefix, key in (("arc_", "arc"), ("hellaswag", "hellaswag"), ("mmlu_cloze", "mmlu"), ("milu_", "milu"),
                        ("humaneval", "humaneval"), ("mbpp", "mbpp"), ("arith_", "arithmetic"), ("latex_", "latex"),
                        ("science_mmlu_pro_", "mmlu_pro_science"),
                        ("igb_xquad_", "indicgenbench_xquad"), ("igb_crosssum_", "indicgenbench_crosssum")):
        if task.startswith(prefix):
            return key
    raise KeyError(task)


def shard_size(src, r, mb_rows):
    """Documents and p1536 tokens (one EOS each) the source puts in its shard set, where measured."""
    if src["kind"] in ("shards", "repo_file", "derived") and r.get("tokens_with_eos"):
        return f"{r['docs']:,} docs, {r['tokens_with_eos']:,} tokens"
    if src["kind"] == "repo_file" and r.get("content_tokens"):
        return f"{r['docs']} prompts, {r['content_tokens']:,} content tokens + template"
    if src["key"] in mb_rows:
        rows, tokens = mb_rows[src["key"]]
        return f"{rows:,} rows, {tokens:,} tokens"
    if src["kind"] == "copy":
        return f"copy: the {src.get('profile')} rows of {src['copy_of']} and their held-out pack (default profile)"
    return "at build"


def table(plan, measured):
    m = measured["sources"]
    mb_rows = {}
    for task, t in measured.get("mini_benchmarks_rows", {}).get("tasks", {}).items():
        rows, tokens = mb_rows.get(task_source(task), (0, 0))
        mb_rows[task_source(task)] = (rows + t["rows"], tokens + t["tokens_with_eos"])
    lines = []
    for lane in plan["lanes"]:
        lines += [f"### {lane['lane']}", "",
                  "| Source | Revision | Licence | Source size | Items used | Shard docs / tokens (full) | Status |",
                  "|---|---|---|---:|---|---|---|"]
        for src in lane["sources"]:
            r = m.get(src["key"], {})
            name = src.get("name") or src.get("repo") or src["key"]
            rev = src["revision"][:8] if SHA40.match(src.get("revision", "")) else src.get("revision", "-")
            if src["kind"] == "repo_file":
                rev = "sha256 " + next(iter(r.get("sha256", {}).values()), "")[:8]
            size = fmt_bytes(r.get("source_bytes") or r.get("utf8_bytes"))
            if r.get("files"):
                size += f" ({r['files']} file{'s' if r['files'] > 1 else ''})"
            if r.get("shards"):
                size += f" ({r['shards']} shards)"
            used = ", ".join(f"{k} {v:,}" for k, v in src.get("items", {}).items()) or "-"
            lines.append(f"| `{name}` | {rev} | {src['licence']} | {size} | {used} | {shard_size(src, r, mb_rows)} | "
                         f"{src['status']} |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--plan", default=PLAN)
    c.add_argument("--minibench-yaml", help="default: harness_lab/minibench_v1.yaml of this checkout")
    m = sub.add_parser("measure")
    m.add_argument("--plan", default=PLAN)
    m.add_argument("--hub", action="store_true", help="read file sizes and the card licence tag from the Hub")
    m.add_argument("--cache", action="append", help="eval cache root(s) holding github--<owner>--<repo>/<rev>/ files")
    m.add_argument("--tokenizer", type=Path, help="p1536 tokenizer.json (sha256 checked)")
    m.add_argument("--minibench-code", help="harness_lab folder whose minibench_items.py renders the suite")
    m.add_argument("--out", default=MEASURED)
    t = sub.add_parser("table")
    t.add_argument("--plan", default=PLAN)
    t.add_argument("--measured", default=MEASURED)
    args = ap.parse_args(argv)
    plan = load_plan(args.plan)
    if args.cmd == "check":
        errors, notes = check(plan, minibench_yaml=args.minibench_yaml)
        lay = layout(plan)
        for lane, v in lay.items():
            print(f"{lane}: manifest {v['manifest']}; {len(v['packs'])} packs ({', '.join(v['packs'])})"
                  + (f"; referenced shard sets: {', '.join(v['referenced_shard_sets'])}" if v["referenced_shard_sets"] else ""))
        for n in notes:
            print("note:", n)
        for e in errors:
            print("FAIL:", e)
        print(f"{sum(1 for _ in sources(plan))} sources in {len(plan['lanes'])} lanes: "
              + ("all checks pass" if not errors else f"{len(errors)} failures"))
        return 1 if errors else 0
    if args.cmd == "measure":
        measure(plan, args)
        print(f"wrote {args.out}")
        return 0
    print(table(plan, json.loads(Path(args.measured).read_text(encoding="utf-8"))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
