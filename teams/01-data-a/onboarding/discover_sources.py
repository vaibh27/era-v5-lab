"""Cache public cards and file lists at immutable revisions, without accepting gated terms."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

from reconcile_inventory import CURRENT_FILE, current_inventory


def fetch(url):
    with urlopen(url, timeout=30) as response:
        raw = response.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024:
        raise ValueError('metadata response exceeds byte limit')
    return raw


def discover(output):
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    pairs = sorted({(r['hub_id'], r['revision']) for r in current_inventory(CURRENT_FILE.read_bytes())})
    for hub, inventory_revision in pairs:
        revision = inventory_revision
        try:
            if not revision:
                # Resolution is recorded separately; never alter the B1 snapshot.
                resolved = json.loads(fetch(f'https://huggingface.co/api/datasets/{hub}'))
                revision = resolved['sha']
            prefix = output / (hub.replace('/', '--') + '--' + revision[:8])
            meta_path, card_path = prefix.with_suffix('.json'), prefix.with_suffix('.md')
            if not meta_path.exists():
                raw = fetch(f'https://huggingface.co/api/datasets/{hub}/revision/{revision}')
                if json.loads(raw).get('sha') != revision:
                    raise ValueError('Hub revision mismatch')
                with meta_path.open('xb') as stream:
                    stream.write(raw)
            if not card_path.exists():
                raw = fetch(f'https://huggingface.co/datasets/{hub}/resolve/{revision}/README.md')
                with card_path.open('xb') as stream:
                    stream.write(raw)
            reports.append({'hub_id': hub, 'inventory_revision': inventory_revision,
                            'resolved_revision': revision, 'status': 'inspected',
                            'metadata_sha256': hashlib.sha256(meta_path.read_bytes()).hexdigest(),
                            'card_sha256': hashlib.sha256(card_path.read_bytes()).hexdigest()})
        except HTTPError as exc:
            reports.append({'hub_id': hub, 'inventory_revision': inventory_revision,
                            'resolved_revision': revision, 'status': f'HTTP {exc.code}'})
        except Exception as exc:
            reports.append({'hub_id': hub, 'inventory_revision': inventory_revision,
                            'resolved_revision': revision, 'status': type(exc).__name__})
        print(json.dumps({k: v for k, v in reports[-1].items() if not k.endswith('sha256')}), flush=True)
    # Cache contents are immutable. A new invocation gets a new resolution log.
    path = output / 'inspection.json'
    with path.open('x', encoding='utf-8') as stream:
        json.dump(reports, stream, indent=2, sort_keys=True)
        stream.write('\n')
    return reports


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    discover(p.parse_args().out)
