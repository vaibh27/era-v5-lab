"""TSAI's ask on #1342: how many documents ind-gu-fw2 and ind-sa-fw2 drop because of e-mail, with cleaner v1.3.

    python3 -I -B indic_email_drops.py --clean CLEAN_V13 --sha256 SHA --input-root ROOT --out result.json

For every document of the packs' full-sample parts: v1.3's action on the raw text, and, for each dropped document that holds
an address, v1.3's action on the same text with every address written as <EMAIL> beforehand. A document is dropped
"because of e-mail" when it is dropped as it is and kept once its addresses are masked. Counts and doc_ids only.
"""
import argparse, hashlib, importlib.util, json, re, sys
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq

ADDR = re.compile(r'[^\s@<>()\[\]{}"\'`,;]+@[^\s@<>()\[\]{}"\'`,;]+\.[^\s@<>()\[\]{}"\'`,;]+')
PACKS = ('ind-gu-fw2', 'ind-sa-fw2')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--clean', type=Path, required=True)
    ap.add_argument('--sha256', required=True)
    ap.add_argument('--input-root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if hashlib.sha256(args.clean.read_bytes()).hexdigest() != args.sha256:
        sys.exit('clean.py is not its pin')
    spec = importlib.util.spec_from_file_location('clean_v13', args.clean)
    clean = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clean)
    report = dict(cleaner_sha256=args.sha256, packs={})
    for pack in PACKS:
        item = Counter()
        because, still = [], []
        for part in sorted(args.input_root.glob(f'*/{pack}/*.parquet')):
            for row in pq.read_table(part).to_pylist():
                item['documents'] += 1
                action, _ = clean.clean(row)
                if action != 'drop':
                    continue
                item['dropped'] += 1
                if not ADDR.search(row['text']):
                    continue
                item['dropped_with_address'] += 1
                masked_action, _ = clean.clean(dict(row, text=ADDR.sub('<EMAIL>', row['text'])))
                (still if masked_action == 'drop' else because).append(row['doc_id'])
        item['dropped_because_of_email'] = len(because)
        item['dropped_with_address_and_without'] = len(still)
        report['packs'][pack] = dict(item, because_of_email_doc_ids=because, still_dropped_doc_ids=still)
        print(pack, dict(item), flush=True)
    args.out.write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
