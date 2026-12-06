"""Map the pinned preliminary #959 inventory to B2 review gates, without approving sources."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

REV = 'e31e5d60e032ac18ba879d1354f37b27837c9c51'
BLOB = '5442f4bf7d602c8c4a0988c82d70d29ce614b954'
SOURCE = f'https://github.com/TEJASKUMAR-REDDY-J/era-v5-lab/blob/{REV}/teams/01-data-a/supply/new_sources_preliminary.csv'
PILOT_HUB = 'open-web-math/open-web-math'
PILOT_REV = '2467608a559a4cf3e23b69c8d4e99fb94eb44e09'
CURRENT_REV = '43854e40a974206bf458c011f8e01bde809f4e00'
CURRENT_BLOB = 'a26d36d7cc98a1522255c1357e72076632825ee1'
CURRENT_FILE = Path(__file__).parent / 'inventory/new_sources_43854e40.csv'


def blob_sha(raw):
    return hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()


def current_inventory(raw):
    # The checked-in snapshot uses LF; GitHub's source blob uses CRLF.
    normalized = raw.replace(b'\r\n', b'\n')
    if blob_sha(normalized.replace(b'\n', b'\r\n')) != CURRENT_BLOB:
        raise ValueError('inventory does not match current pinned #959 blob')
    reader = csv.DictReader(io.StringIO(normalized.decode('utf-8'), newline=''))
    required = {'in_38_or_new', 'part', 'dataset', 'hub_id', 'subset', 'revision',
                'licence', 'licence_source', 'access', 'adds_new_supply', 'overlaps_with',
                'generator', 'licence_rule_check'}
    if not required <= set(reader.fieldnames or []):
        raise ValueError('current inventory missing required fields')
    rows, seen = [], set()
    for row in reader:
        if None in row or any(row[k] is None for k in required) or row['in_38_or_new'] != 'new':
            raise ValueError('malformed or non-new inventory row')
        key = (row['hub_id'], row['subset'], row['dataset'])
        if key in seen or not row['hub_id'] or not row['dataset']:
            raise ValueError('duplicate or missing source identity')
        seen.add(key)
        row['inventory_revision'] = CURRENT_REV
        row['inventory_git_blob'] = CURRENT_BLOB
        row['inventory_record_url'] = SOURCE.replace(REV, CURRENT_REV)
        row['b2_status'] = 'candidate_pending'
        row['policy_note'] = ('Inventory licence_rule_check is inherited, not an acceptance gate: '
                              'TSAI allows NC, ND and unstated licences; retain actual terms/source. '
                              'Generator/model restrictions require separate review.')
        rows.append(row)
    if len(rows) != 35:
        raise ValueError('unexpected current inventory row count')
    return rows


def reconcile(raw, expected_blob=BLOB, expected_rows=35):
    if blob_sha(raw) != expected_blob:
        raise ValueError('inventory does not match pinned #959 git blob')
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline=''))
    required = {'part','dataset','hub_id','hub_paths','revision','in_38','licence','licence_source','access','overlaps_with','generator','counted','count_reason','text_source','notes','blocked'}
    if not required <= set(reader.fieldnames or []):
        raise ValueError('inventory missing required fields')
    rows, keys = [], set()
    for r in reader:
        if None in r or any(r[k] is None for k in required) or r['in_38'] != 'new':
            raise ValueError('malformed or non-new inventory row')
        key = (r['hub_id'], r['hub_paths'], r['dataset'])
        if key in keys or not r['hub_id'] or not r['dataset']:
            raise ValueError('duplicate or missing source identity')
        keys.add(key)
        gates = ['source acceptance', 'pinned licence/attribution and schema', 'cleaner/harm and dedup/F2/shards']
        if not r['revision']:
            gates.append('resolve immutable revision')
        if 'gated' in r['access'] or r['blocked']:
            gates.append('access/blocker review')
        if r['overlaps_with'] or r['counted'] == 'no':
            gates.append('incremental supply / overlap review')
        if r['generator'] or 'synthetic' in r['part'].lower():
            gates.append('generator and terms review')
        if 'no parquet' in r['text_source'] or 'ids only' in r['notes'] or 'URL lists only' in r['notes']:
            gates.append('asset format / retrieval adapter')
        status = 'candidate_pending'
        if r['hub_id'] == PILOT_HUB:
            status = 'pilot_converted_revision_reconciliation_pending' if r['revision'] != PILOT_REV else 'pilot_converted_review_pending'
            gates.append('reconcile inventory revision with actual pilot; do not relabel evidence')
        rows.append({'part':r['part'], 'dataset':r['dataset'], 'hub_id':r['hub_id'], 'hub_paths':r['hub_paths'],
                     'inventory_revision':r['revision'], 'inventory_license':r['licence'],
                     'inventory_license_source':r['licence_source'], 'inventory_record_url':SOURCE,
                     'upstream_card_to_verify':f"https://huggingface.co/datasets/{r['hub_id']}/blob/{r['revision'] or 'main'}/README.md",
                     'access':r['access'], 'overlaps_with':r['overlaps_with'], 'generator':r['generator'],
                     'inventory_counted':r['counted'], 'inventory_count_reason':r['count_reason'],
                     'coordination':'G2 + G1' if r['part']=='code-adjacent' else 'G1',
                     'b2_status':status, 'actual_pilot_revision':PILOT_REV if r['hub_id']==PILOT_HUB else '',
                     'gates':'; '.join(gates)})
    if len(rows) != expected_rows:
        raise ValueError('unexpected inventory row count')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path)
    p.add_argument('--snapshot', choices=['legacy', 'current'], default='current')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.snapshot == 'legacy' and args.input is None:
        p.error('--snapshot legacy requires --input')
    rows = (current_inventory if args.snapshot == 'current' else reconcile)(
        (args.input or CURRENT_FILE).read_bytes())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
    print(json.dumps({'inventory_revision':CURRENT_REV if args.snapshot == 'current' else REV,
                      'git_blob':CURRENT_BLOB if args.snapshot == 'current' else BLOB,
                      'rows':len(rows),'accepted':0,
                      'pilot_rows':sum(x['b2_status'].startswith('pilot_') for x in rows)}))

if __name__ == '__main__':
    main()
