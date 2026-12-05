"""DA-F1-007 alone, as merged and with the fix suggested on #1342, on the raw text of every gold document. Validation, not pipeline code.

    python3 -I -B card_alone_gold.py --packs DIR [--repo REPO]

harm_fix.py's reports list which gold documents a rule changes, not the text it writes. This compares the text: for every gold
document of the sample packs (teams/01-data-a/gold and teams/02-data-b/gold), the card's (action, text) with v1.3's pattern
and with the fix. Counts only.
"""
import argparse
import csv
import sys
from pathlib import Path

import pyarrow.parquet as pq

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[6])  # <repo>/teams/01-data-a/jobs/logs/<folder>/scripts/
parser.add_argument('--packs', type=Path, required=True)
args = parser.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parent))
import f1_007_candidate as cand  # noqa: E402

card_v13, card_fix = cand.load('v13')._shared_f1_007(), cand.load('B')._SHARED[1]()
gold = set()
for folder in ('teams/01-data-a/gold', 'teams/02-data-b/gold'):
    for path in sorted((args.repo / folder).glob('*_gold.csv')):
        with path.open(newline='', encoding='utf-8-sig') as stream:
            gold.update(row['doc_id'] for row in csv.DictReader(stream))
found = changed_v13 = changed_fix = differ = 0
for part in sorted(args.packs.glob('*.parquet')):
    for row in pq.read_table(part).to_pylist():
        if row['doc_id'] not in gold:
            continue
        doc = dict(row, pack_id=part.stem)
        a, b = card_v13(dict(doc)), card_fix(dict(doc))
        found += 1
        changed_v13 += a[0] == 'fix'
        changed_fix += b[0] == 'fix'
        differ += a != b
print(f'gold documents in the sample packs: {found}')
print(f'changed by DA-F1-007 alone, v1.3: {changed_v13}')
print(f'changed by DA-F1-007 alone, with the fix: {changed_fix}')
print(f'documents where the fix gives a different action or text: {differ}')
