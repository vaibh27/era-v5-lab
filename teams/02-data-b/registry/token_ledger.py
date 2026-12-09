#!/usr/bin/env python3
"""Measured token ledger (PK-008, V2-PK-007): what a store has COMMITTED, against the 10T ledger.

    python3 token_ledger.py --store <store root> --ledger TEN_T_LEDGER.md [--registry source_registry_v1.csv]
                            [--consumed-csv pack,tokens] [--exposure-log exposure.jsonl] [--json-out ledger.json]

Inventory is read from the same objects the loader reads: the done receipts <store>/done/<part>.json and the shard manifests
they list in `outputs` (each checked for size and sha256, and the receipt's tokens must equal the manifests'). A manifest no
receipt lists is never counted. A shard id committed twice for one split is refused. Splits stay apart: the headline total is
the TRAIN supply; validation is reported under `splits`. `doc_count` is a physical record count (`total_records`);
`unique_documents` stays empty until deduplicated ids support it. The stage of a pack comes from the stage ids (D1, D2, D3,
SFT, RL, DPO) named in the registry's recommended_stage; several ids give a combined key such as D1+D2, with no ceiling.
Supply is not consumption. With --consumed-csv (one `pack,tokens` row per pack; a repeated pack is refused) the repeat exposure
of a source is tokens consumed / train tokens published. With --exposure-log (exposure_ledger.py) the report also gives what
learner updates processed, committed, padded, and the TST and auxiliary-head counts, against the hard cap.
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from exposure_ledger import ExposureLedger  # noqa: E402


def stage_ceilings(ledger_md):
    """{'D1': 8.3e12, ...} from the ledger's table rows `| D1 | 8.30 |`; the total row is under 'Total'."""
    out = {}
    for line in Path(ledger_md).read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*([^|]+?)\s*\|\s*([0-9.]+)\s*\|", line)
        if m:
            name = m.group(1)
            key = name if name == "Total" else name.split()[0]
            out[key] = round(float(m.group(2)) * 1e12)
    return out


STAGE_IDS = {"D1": "D1", "D2": "D2", "D3": "D3", "SFT": "Post-training", "RL": "Post-training", "DPO": "Post-training"}


class LedgerError(ValueError):
    pass


def stage_ids(text):
    """Stage ids named in a registry recommended_stage text: the whole words D1, D2, D3, SFT, RL, DPO, mapped to the ledger's
    stage keys, in order, once each. Free text is never split on "/"."""
    out = []
    for m in re.findall(r"\b(D1|D2|D3|SFT|RL|DPO)\b", text or ""):
        if STAGE_IDS[m] not in out:
            out.append(STAGE_IDS[m])
    return out


def pack_stages(registry_csv):
    """{pack: ledger stage key, 'D1+D2' when the registry names several, or None when it names none}."""
    out = {}
    if not registry_csv:
        return out
    with open(registry_csv, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            st = stage_ids(r.get("recommended_stage"))
            for p in (x.strip() for x in (r.get("packs") or "").split(";")):
                if p:
                    out[p] = "+".join(st) if st else None
    return out


def read_manifests(store):
    """The shard manifests a store has COMMITTED: those listed in the outputs of a done receipt (<store>/done/<part>.json),
    each output present with the listed size (a manifest also with its sha256), and the receipt's counts.tokens equal to its
    manifests' token_count. A manifest file that no receipt lists (a loser attempt, a stray copy) is never counted. A shard id
    that two receipts both commit for one split is refused. Returns [manifest dict with 'part']."""
    store = Path(store)
    seen, out = {}, []
    receipts = sorted((store / "done").glob("*.json")) if (store / "done").is_dir() else []
    for rp in receipts:
        try:
            rec = json.loads(rp.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise LedgerError(f"{rp}: unreadable done receipt ({e})")
        mans = []
        for o in rec.get("outputs") or []:
            f = store / o["key"]
            if not f.is_file() or f.stat().st_size != o.get("bytes"):
                raise LedgerError(f"{rp.name}: output {o.get('key')} is missing or has another size than the receipt lists")
            if o["key"].endswith(".json"):
                raw = f.read_bytes()
                if o.get("sha256") and hashlib.sha256(raw).hexdigest() != o["sha256"]:
                    raise LedgerError(f"{rp.name}: output {o['key']} does not have the receipt's sha256")
                try:
                    m = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(m, dict) and "token_count" in m and "pack_id" in m:
                    mans.append(m)
        want = (rec.get("counts") or {}).get("tokens")
        if want is not None and sum(int(m["token_count"]) for m in mans) != int(want):
            raise LedgerError(f"{rp.name}: the receipt says {want} tokens, its manifests hold {sum(int(m['token_count']) for m in mans)}")
        for m in mans:
            sid = m.get("shard_id")
            if not sid:
                raise LedgerError(f"{rp.name}: a manifest of pack {m['pack_id']} has no shard_id")
            key = (m.get("split") or "train", sid)
            if key in seen:
                raise LedgerError(f"shard id {sid} (split {key[0]}) is committed by two receipts: {seen[key]} and {rp.name}")
            seen[key] = rp.name
            out.append(dict(m, part=rp.stem, split=key[0]))
    return out


def catalog_sha256(store):
    """The committed catalog digest of a synced store, from the same function the training loader uses (01-data-a/pipeline/store_layout.py:
    sha256 of every done marker's output keys, bytes and sha256), so a ledger number and a loader run name the same set of objects
    (V2-LD-004). None when the folder has no done markers."""
    import importlib.util
    path = HERE.parent.parent / "01-data-a" / "pipeline" / "store_layout.py"
    spec = importlib.util.spec_from_file_location("_axiom_store_layout", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.committed_catalog_sha256(store) if mod.is_store(store) else None


def build(store, ledger_md, registry_csv=None, consumed=None, exposure=None):
    """The ledger of what the store holds. Splits stay apart: `total_tokens` is the TRAIN supply; validation and other splits
    are in `splits`. Supply is not consumption: `fraction_of_10T_supply` says how much of the cap the published train
    inventory would fill; what a learner processed comes from `exposure` (an ExposureLedger) and `consumed`."""
    ceil = stage_ceilings(ledger_md)
    total_cap = ceil.get("Total", 10e12)
    stages = pack_stages(registry_csv)
    packs = defaultdict(lambda: {"tokens": 0, "docs": 0, "shards": 0, "language": set()})
    langs, splits = defaultdict(int), defaultdict(lambda: {"tokens": 0, "records": 0, "shards": 0})
    for m in read_manifests(store):
        t, d = int(m["token_count"]), int(m.get("doc_count") or 0)
        sp = splits[m["split"]]
        sp["tokens"] += t
        sp["records"] += d
        sp["shards"] += 1
        if m["split"] != "train":
            continue
        v = packs[m["pack_id"]]
        v["tokens"] += t
        v["docs"] += d
        v["shards"] += 1
        v["language"].add(m.get("language") or "unknown")
        langs[m.get("language") or "unknown"] += t
    by_stage = defaultdict(int)
    rows = []
    for p in sorted(packs):
        v, st = packs[p], stages.get(p)
        by_stage[st or "stage unknown"] += v["tokens"]
        row = {"pack": p, "language": ",".join(sorted(v["language"])), "tokens": v["tokens"], "records": v["docs"],
               "shards": v["shards"], "stage": st or "stage unknown",
               "stage_ceiling": ceil.get(st) if st else None}
        if consumed is not None and p in consumed:
            row["consumed_tokens"] = consumed[p]
            row["repeat_exposure"] = consumed[p] / v["tokens"] if v["tokens"] else None
        rows.append(row)
    total = sum(v["tokens"] for v in packs.values())
    led = {"packs": rows, "languages": dict(sorted(langs.items())), "total_tokens": total, "splits": {k: dict(v) for k, v in sorted(splits.items())},
           "total_records": sum(v["docs"] for v in packs.values()), "unique_documents": None,
           "stages": {s: {"tokens": t, "ceiling": ceil.get(s), "fraction_of_ceiling": (t / ceil[s]) if ceil.get(s) else None}
                      for s, t in sorted(by_stage.items())},
           "ceiling_total": total_cap, "fraction_of_10T_supply": total / total_cap if total_cap else None,
           "padding_tokens_counted": 0, "catalog_sha256": catalog_sha256(store)}
    if exposure is not None:
        led["exposure"] = exposure.totals()
        led["fraction_of_10T_processed"] = led["exposure"]["processed"] / total_cap if total_cap else None
    return led


def read_consumed(path):
    """{pack: tokens} from a `pack,tokens` CSV, one row per pack: a pack that comes twice is refused (rows are not summed)."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if rows and rows[0] and rows[0][0].strip().lower() == "pack":
        rows = rows[1:]
    out = {}
    for r in rows:
        if len(r) >= 2 and r[0].strip():
            if r[0].strip() in out:
                raise LedgerError(f"{path}: pack {r[0].strip()} has two rows; give one pre-aggregated row per pack")
            out[r[0].strip()] = int(r[1])
    return out


def render(led):
    f = lambda x: "-" if x is None else f"{x:,.0f}"
    pct = lambda x: "-" if x is None else f"{100 * x:.4f}%"
    out = ["| pack | language | tokens | records | stage | stage ceiling | repeat exposure |", "|---|---|---:|---:|---|---:|---:|"]
    for r in led["packs"]:
        rep = r.get("repeat_exposure")
        out.append(f"| {r['pack']} | {r['language']} | {r['tokens']:,} | {r['records']:,} | {r['stage']} | {f(r['stage_ceiling'])} | "
                   f"{'-' if rep is None else f'{rep:.2f}'} |")
    out += ["", "| language | tokens |", "|---|---:|", *(f"| {k} | {v:,} |" for k, v in led["languages"].items()), "",
            "| stage | tokens | ceiling | fraction of ceiling |", "|---|---:|---:|---:|",
            *(f"| {s} | {v['tokens']:,} | {f(v['ceiling'])} | {pct(v['fraction_of_ceiling'])} |" for s, v in led["stages"].items()), "",
            f"Train tokens published (supply, not consumption): {led['total_tokens']:,}. Physical records: {led['total_records']:,}. "
            f"Supply as a fraction of the 10T cap: {pct(led['fraction_of_10T_supply'])}. Padding tokens counted: 0."]
    if "exposure" in led:
        x = led["exposure"]
        out.append(f"Processed learner exposure: {x['processed']:,} of {x['cap']:,} ({pct(led['fraction_of_10T_processed'])}); committed "
                   f"{x['committed']:,}; padding {x['padding']:,}; supervised targets {x['supervised_targets']:,}; TST members "
                   f"{x['tst_members']:,}; auxiliary targets {x['aux_targets']:,}.")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True, help="the store root: it holds done/<part>.json receipts and the objects they list")
    ap.add_argument("--exposure-log", help="the exposure ledger (JSONL) of learner updates (exposure_ledger.py)")
    ap.add_argument("--ledger", default=str(HERE / "TEN_T_LEDGER.md"))
    ap.add_argument("--registry", default=str(HERE / "source_registry_v1.csv"), help="gives each pack's stage")
    ap.add_argument("--consumed-csv", help="pack,tokens consumed: gives the repeat exposure per source")
    ap.add_argument("--json-out", help="the ledger as JSON (default: <store>/token_ledger.json)")
    a = ap.parse_args(argv)
    if not Path(a.store).is_dir():
        print(f"token_ledger: {a.store} is not a folder", file=sys.stderr)
        return 2
    try:
        led = build(a.store, a.ledger, a.registry if Path(a.registry).exists() else None,
                    read_consumed(a.consumed_csv) if a.consumed_csv else None,
                    ExposureLedger(a.exposure_log, stage_ceilings(a.ledger).get("Total", 10e12)) if a.exposure_log else None)
    except LedgerError as e:
        print(f"token_ledger: refused: {e}", file=sys.stderr)
        return 2
    print(render(led))
    out = Path(a.json_out) if a.json_out else Path(a.store) / "token_ledger.json"
    out.write_text(json.dumps(led, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
