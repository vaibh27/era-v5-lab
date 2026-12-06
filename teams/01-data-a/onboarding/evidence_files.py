"""Read consolidated evidence, with support for older local pilot outputs."""
import json
from pathlib import Path


def pack_reports(directory):
    directory = Path(directory)
    collection = directory / 'pack_reports.json'
    if collection.is_file():
        rows = json.loads(collection.read_text(encoding='utf-8'))['packs']
    else:
        rows = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(directory.glob('b2-*.json'))]
    if not isinstance(rows, list) or len({r['pack_id'] for r in rows}) != len(rows):
        raise ValueError('invalid or duplicate pack evidence')
    return rows


def asset_report(directory, index):
    directory = Path(directory)
    if type(index) is not int or index < 0:
        raise ValueError('invalid evidence asset index')
    collection = directory / 'asset_reports.json'
    if collection.is_file():
        return json.loads(collection.read_text(encoding='utf-8'))['assets'][index]
    return json.loads((directory / f'asset-{index:02d}.json').read_text(encoding='utf-8'))
