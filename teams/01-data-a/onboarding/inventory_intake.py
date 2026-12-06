"""Hash-pinned #959 stage eligibility and priority intake; never source acceptance."""
from functools import cache
import csv
import io
import re
from pathlib import Path
from urllib.parse import urlsplit

from reconcile_inventory import blob_sha

ROOT = Path(__file__).resolve().parent
REVISION = '7c1428475a29831ab3e275f8a624579d316e00ea'
INVENTORY_BLOB = '77afba04fe29e1207a357c18830ffd08ccc86ca6'
RANKING_BLOB = 'b37f6813567546cfde3b8307024ebf8552007b16'
INVENTORY_FILE = ROOT / 'inventory/new_sources_7c142847.csv'
RANKING_FILE = ROOT / 'inventory/b2_candidates_7c142847.csv'
BASE_URL = f'https://github.com/theschoolofai/era-v5-lab/blob/{REVISION}/teams/01-data-a/supply/'
# Current B1 corrections; the #959 snapshots above remain immutable replay inputs.
CURRENT_REVISION = 'c8cfa1784f18826ec1f45bed8f68a2f06a787266'
CURRENT_INVENTORY_BLOB = 'cc839f9ed1828adb89e9f1171812add3a0b30e0f'
CURRENT_INVENTORY_FILE = ROOT / 'inventory/new_sources_c8cfa178.csv'
F2_STATUS = 'ADOPTION_PENDING; #909/#1017/#1136 merged; Data A remains pinned to v2'


def identity(row):
    return row['hub_id'], row['subset'], row['dataset']


def pinned_rows(raw, expected_blob):
    normalized = raw.replace(b'\r\n', b'\n')
    if blob_sha(normalized.replace(b'\n', b'\r\n')) != expected_blob:
        raise ValueError('intake differs from pinned #959 blob')
    reader = csv.DictReader(io.StringIO(normalized.decode('utf-8')))
    rows = list(reader)
    if not rows or any(None in r or any(v is None for v in r.values()) for r in rows):
        raise ValueError('empty or malformed intake rows')
    keys = [identity(r) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('duplicate intake identity')
    return rows


def inventory(raw=None):
    rows = pinned_rows(INVENTORY_FILE.read_bytes() if raw is None else raw, INVENTORY_BLOB)
    if (len(rows) != 81 or any(r['in_38_or_new'] != 'new' for r in rows)
            or sum(r['part'] == 'Indic' for r in rows) != 32
            or sum(r['pretraining_use'].startswith('held') for r in rows) != 7):
        raise ValueError('unexpected inventory ownership/stage counts')
    if any(not r['pretraining_use'].startswith(('eligible', 'held')) for r in rows):
        raise ValueError('unresolved inventory stage label')
    return rows


def ranking(raw=None, *, rows=None):
    ranked = pinned_rows(RANKING_FILE.read_bytes() if raw is None else raw, RANKING_BLOB)
    sources = {identity(r): r for r in (inventory() if rows is None else rows)}
    if len(ranked) != 21 or [r['rank'] for r in ranked] != [str(i) for i in range(1, 18)] + ['after access'] * 4:
        raise ValueError('unexpected B2 ranking count/order')
    for row in ranked:
        source = sources.get(identity(row))
        if source is None or source['part'] == 'Indic' or not source['pretraining_use'].startswith('eligible'):
            raise ValueError('ranked row is missing, Indic or held')
        if any(row[k] != source[k] for k in ('pretraining_use', 'part', 'in_b2_pin', 'adds_new_supply', 'access', 'lab_rule_1')):
            raise ValueError('ranking and inventory disagree')
    if sum(r['in_b2_pin'] == 'no' for r in ranked) != 5:
        raise ValueError('unexpected number of new B2 ranked sources')
    return ranked


@cache
def current_rows():
    return pinned_rows(CURRENT_INVENTORY_FILE.read_bytes(), CURRENT_INVENTORY_BLOB)


def normalize_hub(value):
    """Canonicalise supported Hub repository spellings without accepting other hosts."""
    if not isinstance(value, str):
        return None
    value = value.strip().rstrip('/')
    if '://' in value:
        url = urlsplit(value)
        if url.scheme != 'https' or url.netloc.casefold() != 'huggingface.co' or url.query or url.fragment:
            return None
        value = url.path.lstrip('/')
    if value.startswith('datasets/'):
        value = value[len('datasets/'):]
    return value.casefold() if re.fullmatch(r'[\w.-]+/[\w.-]+', value, flags=re.ASCII) else None


def pretraining_blocker(source, pack=None, *, allow_fixture=False):
    """Reject explicit non-pretraining labels and known held repositories before reads.

    Legacy catalogs for the original 35 remain replayable. New intake eligibility
    is a routing label, not permission to train or evidence of acceptance.
    """
    rows = current_rows()
    eligible_labels = {r['pretraining_use'] for r in rows if r['pretraining_use'].startswith('eligible')}
    for obj in (source, pack or {}):
        label = obj.get('pretraining_use')
        if label is not None and (not isinstance(label, str) or label not in eligible_labels):
            return 'source held from pretraining by explicit stage eligibility'
    # A null hub must not hide source_id; conflicting identities must not bypass a hold.
    values = [source[k] for k in ('hub_id', 'source_id') if source.get(k) is not None]
    if (allow_fixture and source.get('status') == 'fixture'
            and values == ['local:b2-synthetic-fixture']):
        return None
    if source.get('status') == 'fixture' and values == ['local:b2-synthetic-fixture']:
        return 'source is not accepted; local fixture requires --allow-fixture'
    hubs = [normalize_hub(v) for v in values]
    if not hubs or any(h is None for h in hubs):
        return 'source identity is missing or not a supported Hub repository'
    candidates = [r for r in rows if normalize_hub(r['hub_id']) in hubs]
    if candidates and all(not r['pretraining_use'].startswith('eligible') for r in candidates):
        return 'source held from pretraining by pinned #959 eligibility'
    matching = [r for r in candidates if r['dataset'] == source.get('dataset')]
    if any(not r['pretraining_use'].startswith('eligible') for r in matching):
        return 'source held from pretraining by pinned #959 eligibility'
    if len(set(hubs)) != 1:
        return 'conflicting hub_id/source_id identities'
    if not candidates:
        from reconcile_inventory import CURRENT_FILE, current_inventory
        historical = {normalize_hub(r['hub_id']) for r in current_inventory(CURRENT_FILE.read_bytes())}
        if hubs[0] not in historical:
            return 'source is not eligible in the pinned intake or historical inventory'
    return None
