"""Reconcile pinned G1/G2 inventory and report first-1T supply offline."""

import argparse
import csv
import hashlib
import io
import re
import subprocess
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAMS = HERE.parents[1]
DATA = HERE / "first_1t_supply_gap"
BILLION = Decimal(10**9)
ZERO = Decimal(0)
SCENARIO_READS = 3
MAX_REPEATS = 3
MAX_EPOCHS = 4
POLICY_READS = min(1 + MAX_REPEATS, MAX_EPOCHS)
RESTRICTED = "a TSAI-only restricted source"
B2_COMMIT = "ec2e7b1d51f831f8aed52fad15b6847981b20c85"
B2_COVERAGE = "teams/01-data-a/onboarding/results/current/pack_coverage.csv"
B2_COVERAGE_SHA256 = "d9eb3b1ff994bec0241fe266135f7f891e02c808458afe1f04bcb047cdb3b0ca"
DEMAND = {
    "real code": 350, "synthetic code": 70, "code-adjacent": 80,
    "real web text": 220, "synthetic text": 50, "math": 100,
    "science": 50, "Indic": 80,
}
PARTS = {
    "code": "real code", "English real": "real web text",
    "English synthetic": "synthetic text",
}
# Read separately from the legacy G2 cap weights.
RULING_SUPPLY = {"code-adjacent": Decimal("1.4"), "synthetic text": ZERO}
R8 = {
    "code-stack-v3": ("real code", "no matching p1536 estimate; Stack overlap unresolved"),
    "code-nemotron-code-v2": ("synthetic code", "queued TSAI-only per #1362; v1 is a different revision/product"),
    "code-swallow-code-v2": ("", "auto-format path alone does not resolve real/synthetic origin or usable count"),
    "code-nemotron-cc-code": ("real code", "provisional classification; Stack overlap and usable count unverified"),
    "code-opc-annealing": ("", "mixed lane; split only the two pinned B1 components"),
    "code-ling-coder-sqa": ("synthetic code", "no matching p1536 estimate"),
    "math-nemotron-cc-math": ("math", "B1 estimate covers only part of the listed config; overlap unresolved"),
    "math-swallow-math-v2": ("math", "no matching p1536 estimate"),
    "math-open-web-math": ("math", "overlaps MegaMath and infiwebmath; no net count"),
    "en-finephrase": ("synthetic text", "listed under synthetic English in R8; mixed topics and usable count unresolved"),
    "en-smollm-cosmopedia-v2": ("synthetic text", "p1536 estimate exists; TSAI ruling leaves lane open"),
    "sci-pes2o": ("science", "exact v2 match; overlap with other paper corpora unmeasured"),
}
CANDIDATE_NOTES = {
    "OpenCodeReasoning-2": "source/stage decision and representative sampling; Team 10 overlap",
    "xlam-function-calling-60k": "personal gated access and source/stage terms; Team 10 overlap",
    "PG-19": "reader and card-based extrapolation",
    "cosmopedia": "possible overlap with cosmopedia-v2; source decision needed",
    "smollm-corpus cosmopedia-v2": "already on R8; confirm eligibility for the ruling's open lane",
}
OPC = "code-opc-annealing"


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def index(rows, key):
    result = {}
    for row in rows:
        value = key(row)
        if value in result:
            raise ValueError(f"Duplicate inventory key: {value}")
        result[value] = row
    return result


def number(value):
    return Decimal(value) if value else None


def total(values):
    return sum((v for v in values if v is not None), ZERO)


def lane(part):
    return PARTS.get(part, part)


def by_pack(row):
    return row["pack_id"]


def new_identity(row):
    return tuple(row[k] for k in ("part", "dataset", "hub_id", "subset"))


def reconcile(g1, g2):
    if g1["hub_id"] == g2["hub_id"] and g1["revision"] == g2["revision"]:
        path = g1["hub_paths"]
        if g2["paths"] == path:
            return "exact pin and config"
        if path + "/train" == g2["paths"]:
            return "G2 explicitly selects train; G1 estimate is config-wide"
    if g2["pack_id"] == "ind-hi-hplt" and (g1["files"], g1["stored_bytes"]) == (g2["files"], g2["bytes"]):
        return "same HPLT release, files and bytes; G1 lacks G2 map hash"
    if g2["pack_id"] in {"en-nemotroncc", "en-nemotroncc-synth"}:
        return "B1 paper/card only; G2 pins Common Crawl index and kind filter"
    return "pin/scope mismatch"


def read_b2_coverage(root, path=None):
    if path is None:
        result = subprocess.run(
            ["git", "show", f"{B2_COMMIT}:{B2_COVERAGE}"],
            cwd=root.parent, capture_output=True,
        )
        if result.returncode:
            raise SystemExit("B2 coverage is unavailable locally. Pass an authorized offline copy with --b2-coverage.")
        content = result.stdout
    else:
        content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != B2_COVERAGE_SHA256:
        raise ValueError("B2 coverage hash differs from the reviewed ledger")
    return list(csv.DictReader(io.StringIO(content.decode("utf-8"))))


def load_sources(root, caps_path, coverage_rows):
    supply = root / "01-data-a/supply"
    base = index(read(supply / "dataset_list.csv"), by_pack)
    staged = index(read(supply / "corpus_v1_tokens.csv"), by_pack)
    new = index(read(supply / "new_sources_preliminary.csv"), new_identity)
    ranked = index(read(supply / "b2_candidates.csv"), new_identity)
    g2 = index(read(root / "02-data-b/supply/source_list_v1.csv"), by_pack)
    caps = index(read(caps_path), by_pack)
    if caps.keys() != g2.keys() or base.keys() - g2.keys() or staged.keys() - base.keys():
        raise ValueError("Inventory coverage changed; reconcile pack IDs before reporting")
    index(g2.values(), lambda r: tuple(r[k] for k in ("hub_id", "revision", "paths", "select")))
    if ranked.keys() - new.keys():
        raise ValueError("B2 ranking has rows absent from the preliminary inventory")
    preliminary = index(new.values(), lambda r: (r["dataset"], r["hub_id"]))
    coverage = defaultdict(list)
    for row in index(coverage_rows, by_pack).values():
        key = row["dataset"], row["hub_id"]
        if key not in preliminary or row["accepted"] != "False" or row["production_ready"] != "False":
            raise ValueError(f"B2 coverage or approval changed: {row['pack_id']}")
        configs = preliminary[key]["subset"].split(";")
        if row["subset"] not in configs and not any(
            config and row["subset"].startswith(config + "/") for config in configs
        ):
            raise ValueError(f"B2 config outside the preliminary scope: {row['pack_id']}")
        coverage[key].append(row)

    sources = []
    r8_by_repo = {g2[pack]["hub_id"]: g2[pack] for pack in R8}
    for pack, r in g2.items():
        old = caps[pack]
        if any(old[k] != r[k] for k in ("lane", "status", "worker")):
            raise ValueError(f"Legacy cap inventory changed: {pack}")
        if r["worker"] == "tsai-only" and any(old[k] for k in ("cap_tokens_b", "supply_tokens_b", "supply_basis")):
            raise ValueError(f"Restricted legacy cap metadata must be blank: {pack}")
        lang = pack.split("-")[1] if r["lane"] == "indic" else ""
        entry = dict(
            pack_id=pack, lane="Indic" if lang else r["lane"], language=lang,
            source=r["hub_id"], revision=r["revision"], config=r["paths"], select=r["select"],
            worker=r["worker"], access=r["gated"], licence=r["licence"],
            licence_source=r["licence_source"], registry_status=r["status"],
            legacy_g2_cap_b=number(old["cap_tokens_b"]),
            legacy_g2_supply_b=number(old["supply_tokens_b"]), legacy_g2_basis=old["supply_basis"],
        )
        if pack in base:
            b1 = base[pack]
            match = reconcile(b1, r)
            estimate = number(b1["tokens_p1536"])
            label = lane(b1["part"])
            status = "inventory"
            if pack == "en-dclm":
                status = "overlap alternative; staging blocked"
            elif label == "code-adjacent":
                status = "scope disputed by ruling"
            elif b1["blocked"]:
                status = "staging blocked"
            elif match == "pin/scope mismatch":
                status = "unmatched"
            entry.update(lane=label, status=status, alignment=match,
                         raw_p1536_b=estimate / BILLION if estimate is not None else None,
                         staged_train_b=Decimal(staged[pack]["train_tokens"]) / BILLION if pack in staged else None,
                         card_tokens=b1["tokens_card"], estimate_basis=b1["text_source"],
                         notes=b1["notes"], overlap=b1["overlaps_with"])
            # Include the historical FineMath estimate in the inventory scenario only.
            if status == "inventory" or pack == "math-finemath":
                entry["inventory_b"] = entry["raw_p1536_b"]
        elif pack in R8:
            label, notes = R8[pack]
            entry.update(lane=label, status="R8 inventory unresolved", notes=notes)
        else:
            if not lang or not r["status"].startswith(("proposed", "on hold")):
                raise ValueError(f"Unclassified inventory row: {pack}")
            entry.update(status="proposed or held; #1223")
        sources.append(entry)

    candidates = []
    source_index = index(sources, by_pack)
    for position, (key, row) in enumerate(new.items(), start=1):
        pack = r8_by_repo.get(row["hub_id"])
        estimate = number(row["tokens_p1536_B"])
        label = lane(row["part"])
        if label == "Indic":
            lang = row["dataset"].rsplit(" ", 1)[-1]
            if not re.fullmatch(r"[a-z]{2}", lang):
                raise ValueError(f"Cannot determine candidate language: {row['dataset']}")
        else:
            lang = ""
        rank = ranked.get(key, {})
        status = "unapproved B2" if row["in_b2_pin"] == "yes" or rank else "preliminary"
        if row["pretraining_use"] != "eligible":
            status = row["pretraining_use"]
        overlap = row["overlaps_with"]
        alignment = ""
        if pack:
            pack_id = pack["pack_id"]
            covered = set(row["subset"].split(";")) <= set(pack["paths"].split(";"))
            if covered and pack["revision"] == row["revision"]:
                alignment = "exact config" if row["subset"] == pack["paths"] else "component of G2 config"
                status = "R8 scope; approval/eligibility tracked in G2 and TSAI rulings"
                parent = source_index[pack_id]
                if pack_id == "sci-pes2o":
                    parent.update(inventory_b=estimate, raw_p1536_b=estimate, status="inventory",
                                  alignment=alignment, estimate_basis="B1 preliminary, v2 only")
                elif pack_id == OPC and label == "real code":
                    status = "R8 real-code component"
                if pack_id != OPC and alignment == "exact config":
                    parent.update(raw_p1536_b=estimate, alignment=alignment,
                                  estimate_basis="B1 preliminary; see R8 status")
            else:
                alignment = "same repository; different pin or scope"

        # This is a one-candidate scenario. Never sum these increments across rows.
        potential = None
        if estimate is not None and row["pretraining_use"] == "eligible":
            if row["adds_new_supply"] in {"yes", "partly"}:
                potential = number(rank.get("net_new_tokens_B", "")) if rank else estimate
            if pack and (alignment == "exact config" or alignment == "component of G2 config"):
                open_scope = pack["pack_id"] == "en-smollm-cosmopedia-v2" or (
                    pack["pack_id"] == OPC and label == "synthetic code"
                )
                potential = estimate if open_scope else None
        entry = dict(
            pack_id=pack["pack_id"] if pack else "", lane=label, language=lang,
            candidate_code=f"B1-{position:03d}",
            source=row["hub_id"], revision=row["revision"], config=row["subset"],
            worker=pack["worker"] if pack else "", access=row["access"], dataset=row["dataset"],
            status=status, licence=row["licence"], licence_source=row["licence_source"],
            raw_p1536_b=estimate, card_tokens=row["tokens_card"],
            estimate_basis="B1 preliminary p1536 extrapolation" if estimate is not None else "",
            alignment=alignment, overlap=overlap, b2_rank=rank.get("rank"), in_b2_pin=row["in_b2_pin"],
            potential_b=potential, potential_basis=(
                "B1 ranking estimate" if rank and row["adds_new_supply"] != "partly"
                else "gross upper bound; overlap unresolved"
            ) if potential is not None else "",
            pretraining_flag=row["pretraining_use"], generator=row["generator"],
            notes="; ".join(filter(None, (CANDIDATE_NOTES.get(row["dataset"]), row["g10_rule_check"], row["notes"]))),
        )
        packs = coverage[row["dataset"], row["hub_id"]]
        if packs:
            matched = sum(p["source_revision"] == row["revision"] for p in packs)
            entry.update(b2_coverage_packs=len(packs),
                         b2_exact_revision_packs=matched,
                         b2_pilot_packs=sum(p["status"] == "executed_candidate" for p in packs),
                         b2_coverage_alignment="pinned source" if matched == len(packs)
                         else "B1 revision missing or differs")
        if status == "R8 real-code component":
            entry.update(pack_id=f"{OPC}:algorithmic_corpus", component_of=OPC, inventory_b=estimate)
            sources.append(entry)
        else:
            candidates.append(entry)
    return sources, candidates


def metrics(demand, supply):
    cap1 = min(demand, supply)
    cap3 = min(demand, SCENARIO_READS * supply)
    return dict(one_read_cap_b=cap1, three_read_upper_b=cap3,
                one_read_gap_b=demand - cap1, three_read_gap_b=demand - cap3,
                reads_needed=demand / supply if supply else None)


def read_status(demand, supply):
    if not supply:
        return "unquantified"
    if demand > POLICY_READS * supply:
        return "over policy and scenario"
    if demand > SCENARIO_READS * supply:
        return "over scenario only"
    return "within both"


def summarize(sources, candidates, split):
    lang_demand = {r["lang"]: 10 * Decimal(r["share_of_batch_pct"]) for r in split}
    if len(lang_demand) != len(split) or sum(lang_demand.values()) != DEMAND["Indic"] or sum(DEMAND.values()) != 1000:
        raise ValueError("Demand must sum to 80B Indic and 1T overall")
    groups = defaultdict(list)
    for row in sources + candidates:
        groups[row["lane"], row["language"] if row["lane"] == "Indic" else ""].append(row)

    def summarize_group(label, lang, demand):
        rows = groups[label, lang]
        inventory = total(r.get("inventory_b") for r in rows)
        restricted = total(r.get("inventory_b") for r in rows if r["worker"] == "tsai-only")
        staged_shared = total(r.get("staged_train_b") for r in rows if r["worker"] == "shared")
        staged_restricted = total(r.get("staged_train_b") for r in rows if r["worker"] == "tsai-only")
        known = RULING_SUPPLY.get(label, inventory)
        prior = [r["legacy_g2_cap_b"] for r in rows if r.get("legacy_g2_cap_b") is not None]
        legacy = sum(prior) if prior else None
        disputed = total(r.get("raw_p1536_b") for r in rows if r["status"] == "scope disputed by ruling")
        shared_metrics = metrics(demand, inventory - restricted)
        return dict(lane=label, language=lang, demand_b=demand, known_supply_b=known,
                    inventory_shared_b=inventory - restricted, inventory_tsai_only_b=restricted,
                    inventory_shared_one_read_cap_b=shared_metrics["one_read_cap_b"] if not disputed else None,
                    inventory_shared_three_read_upper_b=shared_metrics["three_read_upper_b"] if not disputed else None,
                    staged_shared_train_b=staged_shared, staged_tsai_only_train_b=staged_restricted,
                    staged_shared_one_read_cap_b=min(demand, staged_shared),
                    staged_shared_three_read_upper_b=min(demand, SCENARIO_READS * staged_shared),
                    disputed_inventory_b=disputed,
                    disputed_inventory_three_read_gap_b=metrics(demand, disputed)["three_read_gap_b"] if disputed else None,
                    unresolved_planned_rows=sum(r["status"] in {"R8 inventory unresolved", "unmatched"}
                                                or r["pack_id"] == OPC for r in rows),
                    legacy_g2_shared_cap_b=legacy, current_g2_cap_b=ZERO if label == "synthetic text" else None,
                    read_limit_status=read_status(demand, known),
                    **metrics(demand, known))

    indic = [summarize_group("Indic", lang, value) for lang, value in lang_demand.items()]
    lanes = [summarize_group(label, "", value) for label, value in DEMAND.items() if label != "Indic"]
    combined = {key: total(r[key] for r in indic) for key in indic[0] if key not in {
        "lane", "language", "reads_needed", "current_g2_cap_b", "disputed_inventory_three_read_gap_b",
        "read_limit_status",
    }}
    lanes.append(dict(lane="Indic", language="", read_limit_status="see language rows", **combined))
    groups = {(r["lane"], r["language"]): r for r in lanes + indic}
    for row in candidates:
        base = groups.get((row["lane"], row["language"]))
        if base and row["potential_b"] is not None:
            hypothetical = metrics(base["demand_b"], base["known_supply_b"] + row["potential_b"])
            for reads in ("one", "three"):
                gap = f"{reads}_read_gap_b"
                row[f"standalone_{reads}_read_gap_reduction_b"] = base[gap] - hypothetical[gap]
    return lanes + indic


def restricted_identifiers(sources):
    """Build a release filter from internal registry references."""
    restricted = [r for r in sources if r["worker"] == "tsai-only"]
    identifiers = {r["source"].casefold() for r in restricted}
    identifiers.update(r["revision"].casefold() for r in restricted if r["revision"])
    for r in restricted:
        owner, _, slug = r["source"].rpartition("/")
        identifiers.add(slug.casefold().split("-")[0])
        if owner and "/" not in owner:
            siblings = [s for s in restricted if s["source"].startswith(owner + "/")]
            if len({s["source"] for s in siblings}) > 1:
                identifiers.add(owner.casefold())
    return identifiers


def release_rows(rows, identifiers):
    safe_fields = (
        "pack_id", "candidate_code", "lane", "language", "worker", "status",
        "b2_coverage_packs", "b2_pilot_packs",
    )
    for row in rows:
        identity = f"{row.get('source', '')} {row.get('dataset', '')}".casefold()
        if row["worker"] == "tsai-only" or any(value in identity for value in identifiers):
            public = {key: row[key] for key in safe_fields if key in row}
            yield dict(public, source=RESTRICTED)
        else:
            yield {key: "" if isinstance(value, str) and any(
                name in value.casefold() for name in identifiers
            ) else value for key, value in row.items()}


def write(path, rows):
    cols = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v.quantize(Decimal("0.000000001")), "f").rstrip("0").rstrip(".")
                             if isinstance(v, Decimal) else v for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA)
    parser.add_argument("--b2-coverage", type=Path, help="authorized local copy of the original coverage ledger")
    args = parser.parse_args()
    sources, candidates = load_sources(TEAMS, DATA / "g2_caps_1406.csv", read_b2_coverage(TEAMS, args.b2_coverage))
    lanes = summarize(sources, candidates, read(TEAMS / "02-data-b/mix/indic_share_v2.csv"))
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "lanes.csv", lanes)
    identifiers = restricted_identifiers(sources)
    write(args.out / "sources.csv", list(release_rows(sources, identifiers)))
    write(args.out / "candidates.csv", list(release_rows(candidates, identifiers)))


if __name__ == "__main__":
    main()
