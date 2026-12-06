"""Deterministic AlgebraicStack routing from pinned upstream training-asset names."""
from collections import defaultdict
from copy import deepcopy
from pathlib import PurePosixPath
import json
import re

from adapters import AdapterError
from source_profiles import PROFILE_NOTES

POLICY = 'algebraic-stack-path-v1'
TRAIN = 'algebraic-stack/train/'
LANGUAGES = ('agda', 'c', 'cpp', 'fortran', 'gap', 'haskell', 'idris',
             'julia', 'maple', 'python', 'r', 'tex')


def algebraic_language(path):
    """Return a source language or an explicit unresolved reason; never inspect syntax."""
    parts = PurePosixPath(path).parts
    if not path.startswith(TRAIN) or len(parts) != 3 or '..' in parts or '\\' in path:
        raise ValueError('AlgebraicStack routing requires an exact training-asset path')
    name = parts[-1]
    match = re.fullmatch(r'(' + '|'.join(LANGUAGES) + r')\d{4}\.jsonl\.zst', name)
    if match:
        return match.group(1), None
    match = re.fullmatch(r'github-(MATLAB|coq|isabelle|lean)-train-\d{4}\.jsonl\.zst', name)
    if match:
        return match.group(1).lower(), None
    if name in ('isa_proofsteps.jsonl.zst', 'lean_proofsteps.jsonl.zst'):
        return ('isabelle' if name.startswith('isa_') else 'lean'), None
    if re.fullmatch(r'jupyter-notebook\d{4}\.jsonl\.zst', name):
        return None, 'notebook kernel/language unresolved; do not assume Python'
    return None, 'unrecognized AlgebraicStack training-asset name; explicit routing review required'


def algebraic_packs(base, files):
    """Account for every train asset and retain held-out assets as exclusions."""
    train = sorted(p for p in files if p.startswith(TRAIN))
    if len(train) != len(set(train)):
        raise ValueError('duplicate AlgebraicStack training asset')
    excluded = sorted(p for p in files if p.startswith(('algebraic-stack/test/',
                                                       'algebraic-stack/validation/')))
    routing = {'policy': POLICY, 'basis': 'pinned file names and dataset-card language table',
               'train_asset_count': len(train), 'routed_asset_count': 0,
               'unresolved_asset_count': 0, 'heldout_assets_excluded': excluded,
               'heldout_asset_counts': {split: sum(p.startswith('algebraic-stack/' + split + '/')
                                                   for p in excluded) for split in ('test', 'validation')},
               'assignments': []}
    if not train:
        return [base], dict(routing, status='training file list unavailable')
    groups = defaultdict(list)
    for path in train:
        language, reason = algebraic_language(path)
        pack_id = base['pack_id'] + '-' + (language or 'unresolved')
        assignment = {'asset_path': path, 'language': language, 'pack_id': pack_id}
        if reason:
            assignment['reason'] = reason
        groups[language or 'unresolved'].append(assignment)
        routing['assignments'].append(assignment)
        routing['routed_asset_count' if language else 'unresolved_asset_count'] += 1
    packs = []
    for group, assignments in sorted(groups.items()):
        pack = deepcopy(base)
        language = assignments[0]['language']
        pack['pack_id'] = assignments[0]['pack_id']
        pack['metadata']['language'] = language
        pack['profile'] = 'preserve-v1'
        # Preserve even blank source rows in candidate staging, so the profile's
        # blank guard can drop them with counts and original ordinals intact.
        pack['text_mapping'] = dict(pack['text_mapping'], allow_blank=True)
        pack['cleaning_notes'] = PROFILE_NOTES['preserve-v1']
        pack['asset_paths'] = [a['asset_path'] for a in assignments]
        pack['asset_path'] = next((p for p in pack['asset_paths'] if p.endswith('_proofsteps.jsonl.zst')),
                                  pack['asset_paths'][0])
        pack['routing'] = {'policy': POLICY, 'language': language,
                           'asset_count': len(assignments),
                           'basis': routing['basis'],
                           'pilot_selection': 'proofsteps when available, otherwise lexicographic first asset',
                           'note': 'Language labels describe source assets; no document syntax classifier.'}
        pack['blockers'] = [b for b in base['blockers'] if b not in (
            'formal/code languages require per-language routing',
            'no supported train asset found for exact subset')]
        if not language:
            pack['blockers'].extend(sorted({a['reason'] for a in assignments}))
        packs.append(pack)
    assert routing['routed_asset_count'] + routing['unresolved_asset_count'] == len(train)
    return packs, routing


def validate_algebraic_records(pack, rows):
    """Refuse conflicting labels before any candidate conversion or output write."""
    route = pack.get('routing', {})
    if route.get('policy') != POLICY:
        raise AdapterError('unsupported AlgebraicStack routing policy')
    try:
        expected, _ = algebraic_language(pack['asset_path'])
    except ValueError:
        raise AdapterError('unsafe or held-out AlgebraicStack asset; training path required') from None
    if (not expected or expected != route.get('language') or expected != pack['metadata']['language']
            or pack['asset_path'] not in pack['asset_paths']):
        raise AdapterError('AlgebraicStack asset/pack language mismatch or unresolved route')
    if pack['profile'] != 'preserve-v1':
        raise AdapterError('AlgebraicStack requires the code-preservation profile')
    aliases = {language: language for language in (*LANGUAGES, 'matlab', 'coq', 'isabelle', 'lean')}
    aliases.update({'c++': 'cpp', 'tex/latex': 'tex', 'latex': 'tex'})
    checked, path_only = 0, 0
    for row in rows:
        meta = row.get('meta', {})
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except (ValueError, TypeError):
                raise AdapterError('invalid AlgebraicStack metadata JSON; text suppressed') from None
        if not isinstance(meta, dict):
            raise AdapterError('AlgebraicStack metadata must be an object')
        claims = [meta[key] for key in ('lang', 'language', 'programming_language') if key in meta]
        if not claims:
            path_only += 1
        else:
            if any(not isinstance(c, str) or aliases.get(c.strip().casefold()) != expected for c in claims):
                raise AdapterError('AlgebraicStack record language conflicts with asset route; text suppressed')
            checked += 1
    return {'policy': POLICY, 'asset_path': pack['asset_path'], 'language': expected,
            'input_rows': len(rows), 'routed_rows': len(rows), 'unresolved_rows': 0,
            'metadata_label_checked_rows': checked, 'path_only_rows': path_only,
            'conflicting_rows': 0, 'status': 'PASS'}
