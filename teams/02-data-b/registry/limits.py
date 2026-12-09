"""Pilot ceilings at queue time (PK-009).

registry_limits(registry_csv, pack_ids) gives, for each pack, the byte ceiling of the PILOT dataset that owns it
(the registry `packs` column maps pack to dataset) and None for a CORE pack. A pack whose dataset is not READY
(HELD_NO_ROUTE, INACTIVE, NOT_FOR_TRAINING), a pack that is not in the registry, and a dataset that is neither
PILOT nor CORE are refused with PackRefused. A ceiling belongs to the dataset: the packs of one dataset share it.
"""
import csv


class PackRefused(ValueError):
    pass


def _rows(registry_csv):
    with open(registry_csv, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _owners(registry_csv):
    """{pack: registry row} for every pack named in a `packs` cell (separated by ;)."""
    out = {}
    for r in _rows(registry_csv):
        for p in (x.strip() for x in (r.get("packs") or "").split(";")):
            if p:
                out[p] = r
    return out


def registry_limits(registry_csv, pack_ids):
    """{pack: byte ceiling (int) for a PILOT dataset, None for CORE}; raises PackRefused for a pack that may not be queued."""
    owners = _owners(registry_csv)
    out = {}
    for p in pack_ids:
        r = owners.get(p)
        if r is None:
            raise PackRefused(f"pack {p} is not in the registry {registry_csv}")
        if (r.get("active") or "").strip().lower() != "yes":
            raise PackRefused(f"pack {p} is refused: dataset {r['dataset_id']} has active={r.get('active')!r}")
        if r["status"] != "READY":
            raise PackRefused(f"pack {p} is refused: dataset {r['dataset_id']} has registry status {r['status']}, not READY"
                              + (f" ({r['blockers']})" if r.get("blockers") else ""))
        if r["decision"] == "CORE":
            out[p] = None
        elif r["decision"] == "PILOT":
            c = (r.get("pilot_ceiling_bytes") or "").strip()
            if not c.isdigit():
                raise PackRefused(f"pack {p} is refused: PILOT dataset {r['dataset_id']} has no byte ceiling")
            out[p] = int(c)
        else:
            raise PackRefused(f"pack {p} is refused: dataset {r['dataset_id']} has decision {r['decision']}, not PILOT or CORE")
    return out


def dataset_of(registry_csv, pack_ids):
    """{pack: dataset_id}."""
    owners = _owners(registry_csv)
    return {p: owners[p]["dataset_id"] for p in pack_ids}


def cut_rows(rows, registry_csv, pilot_ledger=None):
    """Cut file-list rows (dicts with pack_id and bytes, in list order). A PILOT dataset's files are reserved in the durable
    pilot ledger (pilot_ledger.py, V2-PK-006) in list order until its byte ceiling: the ledger is shared by every queue
    build, a file already reserved costs nothing again, and a PILOT pack with no `pilot_ledger` is refused. A PILOT dataset
    whose first file does not fit gives no data, which is refused (PackRefused) instead of an empty queue. CORE is not cut.
    Returns (kept rows, report {pack: {"files", "bytes", "ceiling"}})."""
    import pilot_ledger as pl
    packs = list(dict.fromkeys(r["pack_id"] for r in rows))
    ceil = registry_limits(registry_csv, packs)
    ds = dataset_of(registry_csv, packs)
    keep = set()
    for d in dict.fromkeys(ds[p] for p in packs if ceil[p] is not None):
        mine = [r for r in rows if ds[r["pack_id"]] == d]
        if pilot_ledger is None:
            raise PackRefused(f"dataset {d} is a PILOT: give a durable pilot ledger (--pilot-ledger) so its ceiling is shared by every queue build")
        got = pl.reserve(pilot_ledger, d, ceil[mine[0]["pack_id"]], mine)
        if mine and not got:
            raise PackRefused(f"pilot {d}: its first file ({mine[0]['path']}, {int(mine[0]['bytes']):,} bytes) does not fit the byte "
                              f"ceiling {ceil[mine[0]['pack_id']]:,} or the ceiling is used up: no pilot data (split the file into "
                              "pieces with a source list of pieces, or raise the ceiling in the registry as an explicit decision)")
        keep.update(id(r) for r in got)
    kept = [r for r in rows if ceil[r["pack_id"]] is None or id(r) in keep]
    report = {p: {"files": 0, "bytes": 0, "ceiling": ceil[p]} for p in packs}
    for r in kept:
        report[r["pack_id"]]["files"] += 1
        report[r["pack_id"]]["bytes"] += int(r["bytes"])
    return kept, report
