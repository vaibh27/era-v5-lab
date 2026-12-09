"""Source admission (V2-PK-005): one per-pack manifest, made at queue time and checked again by every worker.

A pack is admitted only when ALL of these hold; anything else is refused (there is no default-allow):
  registry   the dataset row is active=yes, status READY (route registered), decision CORE or PILOT, with a licence note
             (the terms receipt already accepted for the source is reused, never asked for again);
  lanes      the pack has a row in the caps file (source_list_v1_caps_1t.csv) with queued=yes and cap_tokens_b > 0;
  files      every file row has a 40-hex revision, a 64-hex sha256 and a url; a concrete registry revision_pin must be
             the file's revision (the placeholder REQUIRED_BEFORE_INGESTION is satisfied by the file list's own pin);
  stage      the registry names a stage;
  held       the pack is not on Data A's held-packs list (teams/01-data-a/harmtest/held_packs_v1.csv: a pack whose gold harm
             test is over the limit, until a second reader has checked it and TSAI has decided). A missing list is refused.
Zero rows, a zero cap, active=no, HELD, reserve, evaluation-only, held and unknown packs are refused.

The manifest lists, per admitted pack, the dataset, ceilings and the file-list digest; `digest` is the sha256 of the
canonical JSON of the whole manifest. make-queue writes it next to the queue and puts the digest in every queue entry.

V3-PK-002: the manifest is SEALED after the queue is compiled (seal): it carries, per queue part, the sha256 of the part's
canonical record (url, size, sha256, split, worker class, row groups or piece, claim file, first_shard, max_shards, lane),
and the allocation (splitter policy and the canonical shard-numbering catalog). A worker (check_queue) refuses an entry
that is not in the manifest, whose record differs in any byte, or whose pack is not admitted. A subset of a sealed queue
(select_subset) gets its own sealed manifest naming the parent digest; a part outside the parent is refused.
"""
import csv
import hashlib
import json
import pathlib
import re

SCHEMA = "admission-v2"
PLACEHOLDER = "REQUIRED_BEFORE_INGESTION"
HEX40, HEX64 = re.compile(r"[0-9a-f]{40}"), re.compile(r"[0-9a-f]{64}")
HELD_PACKS = pathlib.Path(__file__).resolve().parents[2] / "01-data-a" / "harmtest" / "held_packs_v1.csv"


class AdmissionRefused(ValueError):
    pass


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def digest_of(obj):
    return hashlib.sha256(_canon(obj).encode("utf-8")).hexdigest()


def manifest_digest(m):
    """The digest covers every field of the manifest except `digest` itself."""
    return digest_of({k: v for k, v in m.items() if k != "digest"})


def record_of(entry):
    """sha256 of one queue entry as the worker would run it: every field except the `admission` label."""
    return digest_of({k: v for k, v in entry.items() if k != "admission"})


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _lanes(caps_csv):
    return {r["pack_id"]: r for r in _csv(caps_csv) if r.get("pack_id")}


def held_packs(path=None):
    """{pack_id: reason} from Data A's held-packs list. A missing list, or one without pack_id and reason columns, is refused."""
    p = pathlib.Path(path or HELD_PACKS)
    if not p.is_file():
        raise AdmissionRefused(f"admission refused: the held-packs list {p.name} is missing")
    rows = _csv(p)
    if rows and not {"pack_id", "reason"} <= set(rows[0]):
        raise AdmissionRefused(f"admission refused: the held-packs list {p.name} has no pack_id and reason columns")
    return {r["pack_id"].strip(): (r.get("reason") or "").strip() or "no reason given" for r in rows if (r.get("pack_id") or "").strip()}


def _owners(registry_csv):
    out = {}
    for r in _csv(registry_csv):
        for p in (x.strip() for x in (r.get("packs") or "").split(";")):
            if p:
                out[p] = r
    return out


def build(registry_csv, caps_csv, rows, ceilings=None, pilot_ledger_id=None):
    """The admission manifest for the file-list `rows` (dicts with pack_id, revision, sha256, url, path, bytes).
    `ceilings` {pack: byte ceiling or None} comes from the pilot cut. `pilot_ledger_id` (pilot_ledger.ledger_id of the shared
    ledger) is written into the manifest and required when any pack is PILOT (V3-PK-004). Raises AdmissionRefused naming every problem."""
    owners, lanes, held = _owners(registry_csv), _lanes(caps_csv), held_packs()
    by_pack = {}
    for r in rows:
        by_pack.setdefault(r["pack_id"], []).append(r)
    problems, packs = [], {}
    for p, files in sorted(by_pack.items()):
        reg, lane = owners.get(p), lanes.get(p)
        why = []
        if reg is None:
            why.append("not in the registry")
        else:
            if (reg.get("active") or "").strip().lower() != "yes":
                why.append(f"dataset {reg['dataset_id']} is active={reg.get('active')!r}")
            if reg.get("status") != "READY":
                why.append(f"registry status {reg.get('status')}")
            if reg.get("decision") not in ("CORE", "PILOT"):
                why.append(f"decision {reg.get('decision')} is not CORE or PILOT")
            if not (reg.get("licence_note") or "").strip():
                why.append("no licence note (terms receipt)")
            if not (reg.get("recommended_stage") or "").strip():
                why.append("no stage")
        if p in held:
            why.append(f"held by Data A: {held[p]}")
        if lane is None:
            why.append("no row in the caps file")
        else:
            if (lane.get("queued") or "").strip().lower() != "yes":
                why.append(f"caps file says queued={lane.get('queued')!r}")
            try:
                cap = float((lane.get("cap_tokens_b") or "").strip())
            except ValueError:
                cap = None
            if cap is None or not cap > 0:
                why.append(f"cap_tokens_b is {lane.get('cap_tokens_b')!r} (a nonzero cap is required)")
        pin = (reg or {}).get("revision_pin", "").strip()
        for f in files:
            if not HEX40.fullmatch(f.get("revision") or ""):
                why.append(f"file {f.get('path')}: revision is not 40 hex")
                break
            if not HEX64.fullmatch(f.get("sha256") or ""):
                why.append(f"file {f.get('path')}: sha256 is not 64 hex")
                break
            if not (f.get("url") or "").strip():
                why.append(f"file {f.get('path')}: no url")
                break
            if pin and pin != PLACEHOLDER and pin != f["revision"]:
                why.append(f"file {f.get('path')}: revision {f['revision'][:12]} is not the registry pin {pin[:12]}")
                break
        if why:
            problems.append(f"pack {p}: " + "; ".join(why))
            continue
        pilot_cap = None   # V4-PK-001: an explicit ingestion bound in the caps file (native tokens), separate from the training allocation cap_tokens_b
        if (lane.get("pilot_cap_tokens") or "").strip():
            try:
                pilot_cap = int((lane.get("pilot_cap_tokens") or "").strip().replace("_", ""))
            except ValueError:
                pilot_cap = -1
            if pilot_cap <= 0:
                problems.append(f"pack {p}: pilot_cap_tokens is {lane.get('pilot_cap_tokens')!r} (a positive whole number of tokens, or empty)")
                continue
        reg_ceiling = int(reg["pilot_ceiling_tokens"]) if reg["decision"] == "PILOT" and (reg.get("pilot_ceiling_tokens") or "").isdigit() else None
        eff = [c for c in (reg_ceiling, pilot_cap) if c is not None]
        packs[p] = {"dataset_id": reg["dataset_id"], "decision": reg["decision"], "stage": reg["recommended_stage"],
                    "cap_tokens_b": float(lane["cap_tokens_b"]), "lane": lane.get("lane", ""),
                    "ceiling_bytes": (ceilings or {}).get(p),
                    "ceiling_tokens": min(eff) if eff else None,   # the smaller of the registry pilot ceiling and the caps file's pilot_cap_tokens (CORE too)
                    **({"pilot_cap_tokens": pilot_cap} if pilot_cap is not None else {}),
                    "files": len(files), "file_list_sha256": hashlib.sha256(_canon(sorted((f["path"], f["sha256"], f["revision"]) for f in files)).encode()).hexdigest()}
    if problems:
        raise AdmissionRefused("admission refused: " + " | ".join(problems))
    if not packs:
        raise AdmissionRefused("admission refused: no pack in the queue request (an empty plan downloads nothing)")
    pilot = any(v["decision"] == "PILOT" or v.get("ceiling_tokens") is not None for v in packs.values())   # V4-PK-001: an explicit pilot cap needs the ledger too
    if pilot and not pilot_ledger_id:
        raise AdmissionRefused("admission refused: a PILOT pack needs the shared pilot ledger (--pilot-ledger): the manifest binds the ledger's id")
    m = {"schema": SCHEMA, "packs": packs, "parts": {}, "allocation": None, "inputs": {}, "parent": None,
         "pilot_ledger_id": pilot_ledger_id if pilot else None}
    m["digest"] = manifest_digest(m)
    return m


def seal(manifest, queue, allocation, inputs=None):
    """The manifest of the compiled `queue` (list of entries, before their `admission` label is set): one record hash per part,
    the allocation identity, the input hashes. Returns a new manifest; set entry['admission'] = its digest."""
    names = [p["part"] for p in queue]
    if len(set(names)) != len(names) or not names:
        raise AdmissionRefused("seal: the queue is empty or lists a part twice")
    m = dict(manifest, parts={p["part"]: record_of(p) for p in queue}, allocation=allocation,
             inputs=dict(manifest.get("inputs") or {}, **(inputs or {})))
    m["digest"] = manifest_digest(m)
    return m


def select_subset(manifest, queue):
    """The sealed manifest of a SUBSET of a sealed queue (a bounded queue chosen after make-queue). Every entry must be a
    part of `manifest` with an unchanged record; the new manifest names the parent digest."""
    check_queue(queue, manifest, lambda part: part.split("--", 1)[0])
    m = dict(manifest, parts={p["part"]: record_of(p) for p in queue}, parent=manifest["digest"])
    m["digest"] = manifest_digest(m)
    return m


def load(path):
    m = json.loads(open(path, encoding="utf-8").read())
    if not isinstance(m, dict) or m.get("schema") != SCHEMA or manifest_digest(m) != m.get("digest"):
        raise AdmissionRefused(f"{path} is not an admission manifest with a matching digest")
    if not m.get("parts"):
        raise AdmissionRefused(f"{path} is not sealed: it lists no queue part (make the queue again with make-queue)")
    return m


def check_queue(queue, manifest, pack_of):
    """Every queue entry carries manifest['digest'] and names an admitted pack; `pack_of(part_id)` gives the pack."""
    for p in queue:
        if p.get("admission") != manifest["digest"]:
            raise AdmissionRefused(f"part {p.get('part')}: admission digest {str(p.get('admission'))[:12]!r} is not the manifest's "
                                   f"{manifest['digest'][:12]}; make the queue again with make-queue (a queue with no digest is refused)")
        pack = pack_of(p["part"])
        if pack not in manifest["packs"]:
            raise AdmissionRefused(f"part {p['part']}: pack {pack} is not admitted by the manifest")
        want = (manifest.get("parts") or {}).get(p["part"])
        if want is None:
            raise AdmissionRefused(f"part {p['part']}: the manifest has no admitted record of this part (a part that make-queue did not compile is never run)")
        if record_of(p) != want:
            raise AdmissionRefused(f"part {p['part']}: its url, size, hash, split, worker class, row groups or shard range differ from the admitted "
                                   "record; make the queue again with make-queue")
