"""Build candidate configurations from the pinned B1 inventory and inspected Hub metadata."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from reconcile_inventory import CURRENT_FILE, CURRENT_REV, current_inventory
from source_profiles import PROFILE_NOTES
from language_routing import algebraic_packs
from record_routing import HUB as OPC_HUB, POLICY as OPC_POLICY, opc_templates
from inventory_intake import BASE_URL, identity, inventory


def heldout_asset(path):
    return any(re.match(r'^(?:test|validation|heldout|dev|val|valid|eval)(?:$|[^a-z])',
                        part.casefold()) for part in path.split('/'))


def slug(value):
    return re.sub('[^a-z0-9]+', '-', value.lower()).strip('-')


def source_key(row):
    raw = json.dumps([row['hub_id'], row['subset'], row['dataset']], separators=(',', ':'))
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def load_discovery(directory, hub, revision):
    paths = sorted(Path(directory).glob(hub.replace('/', '--') + '--*.json'))
    for path in paths:
        data = json.loads(path.read_text())
        if revision and data.get('sha') != revision:
            continue
        if data.get('id', '').lower() != hub.lower():
            continue
        card = path.with_suffix('.md')
        return data, {'metadata_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                      'card_sha256': hashlib.sha256(card.read_bytes()).hexdigest() if card.exists() else None}
    return {}, {}


def assets_for(files, subset):
    prefix = '' if subset in ('', '.') else subset.rstrip('/') + '/'
    return sorted(f for f in files if f.startswith(prefix)
                  and not heldout_asset(f)
                  and f.endswith(('.parquet', '.jsonl', '.json.gz', '.jsonl.gz', '.jsonl.zst', '.jsonl.zstd')))


def build_catalog(discovery):
    sources = []
    latest = {identity(row): row for row in inventory()}
    for row in current_inventory(CURRENT_FILE.read_bytes()):
        terms = latest.get(identity(row), row)
        hub, revision = row['hub_id'], row['revision']
        meta, provenance = load_discovery(discovery, hub, revision)
        if not revision and meta:
            revision = meta['sha']
        files = [f['rfilename'] for f in meta.get('siblings', [])]
        subsets = row['subset'].split(';') if row['subset'] else ['']
        if hub == 'HuggingFaceTB/cosmopedia':
            subsets = sorted({f.split('/')[1] for f in files if f.startswith('data/') and f.endswith('.parquet')}) or ['data']
            subsets = ['data/' + s for s in subsets]
        if hub == 'HuggingFaceTB/issues-kaggle-notebooks':
            # B1's `issues` is the card config name; stored path is `issues/`.
            subsets = [s.replace(' (issues)', '') for s in subsets]
        lane = {'English real': 'english', 'English synthetic': 'english',
                'synthetic code': 'code'}.get(row['part'], row['part'])
        if hub == 'OpenCoder-LLM/opc-fineweb-code-corpus':
            lane = 'code-adjacent'
        profile = ('math-shared-v1' if lane == 'math' else
                   'english-shared-v1' if lane == 'english' else 'preserve-v1')
        fields = ['content'] if hub in ('bigcode/starcoder2data-extras', 'bigcode/starcoderdata') else ['text']
        mapping = {'adapter': 'text', 'fields': fields}
        if hub == 'bigcode/commitpack':
            mapping = {'adapter': 'commit', 'fields': ['message', 'old_contents', 'new_contents']}
        # Field schemas absent from the cards are verified on an actual sample;
        # a missing field blocks conversion rather than falling back to another.
        source = {'source_key': source_key(row), 'dataset': row['dataset'], 'hub_id': hub,
                  'inventory_subset': row['subset'], 'revision': revision,
                  'revision_origin': 'B1 inventory' if row['revision'] else 'Hub metadata resolution',
                  'inventory_revision': CURRENT_REV, 'inventory_record_url': row['inventory_record_url'],
                  'access': row['access'], 'hub_gated': meta.get('gated'),
                  'inventory_licence': row['licence'], 'inventory_licence_source': row['licence_source'],
                  'inherited_licence_rule_check': row['licence_rule_check'], 'policy_note': row['policy_note'],
                  'generator': terms['generator'], 'historical_generator': row['generator'],
                  'current_licence_claim': terms['licence'], 'adds_new_supply': row['adds_new_supply'],
                  'overlaps_with': row['overlaps_with'], 'upstream_evidence': provenance,
                  'coordination': 'G2 + G1' if lane == 'code-adjacent' else 'G1',
                  'accepted': False, 'packs': []}
        for subset in subsets:
            blockers = []
            if not revision:
                blockers.append('immutable revision unresolved')
            if not meta or not provenance.get('card_sha256'):
                blockers.append('pinned card/file-list inspection missing')
            if meta.get('gated') or 'gated' in row['access']:
                blockers.append('gated data access; no terms accepted by this tool')
            language = 'en' if lane in ('english', 'math', 'science') else 'code'
            translated_qa = hub == 'nvidia/Nemotron-CC-v2' and 'translated' in subset.casefold()
            if translated_qa:
                language = None
                blockers.append('translated QA spans 15 languages; per-language routing unresolved')
            if lane == 'code' and hub == 'bigcode/starcoderdata':
                language = subset
            elif lane == 'code' and hub == 'bigcode/starcoder2data-extras':
                language = 'ir'
            elif lane == 'code':
                language = None
                blockers.append('mixed programming languages require per-language routing')
            if hub == 'EleutherAI/proof-pile-2' and subset == 'algebraic-stack':
                language = None
                blockers.append('formal/code languages require per-language routing')
            if hub in ('bigcode/the-stack-v2-dedup', 'HuggingFaceTB/stack-edu', 'allenai/dolma'):
                blockers.append('external content retrieval required; Hub index is not document text')
            if hub == 'bigcode/starcoderdata' and subset in ('git-commits-cleaned', 'github-issues-filtered-structured', 'jupyter-structured-clean-dedup'):
                blockers.append('structured source adapter needs schema inspection')
            candidates = assets_for(files, subset)
            if not candidates:
                blockers.append('no supported train asset found for exact subset')
            # Use actual inherited terms, not a blanket commercial-use filter.
            license_value = terms['licence']
            if any(t in license_value.lower() for t in ('not readable', 'unknown until', 'card gated')):
                license_value = None
                blockers.append('actual licence terms require verification')
            license_source = f'https://huggingface.co/datasets/{hub}/blob/{revision}/README.md' if revision else None
            if terms['licence'] != row['licence']:
                license_source = BASE_URL + 'new_sources_preliminary.csv; ' + terms['licence_source']
            pack_id = ('b2-' + slug(row['dataset']) + ('-' + slug(subset) if len(subsets) > 1 else ''))
            if len(pack_id) > 80:
                pack_id = pack_id[:63].rstrip('-') + '-' + hashlib.sha256(pack_id.encode()).hexdigest()[:12]
            source['packs'].append({
                'pack_id': pack_id, 'subset': subset, 'upstream_split': 'train',
                'metadata': {'language': language, 'script': None if translated_qa else 'Latn',
                             'domain': 'sci' if lane == 'science' else lane, 'lane': lane,
                             'license': license_value,
                             'license_source': license_source},
                'metadata_status': 'proposed; classification and terms not approved',
                'text_mapping': dict(mapping), 'profile': profile,
                'cleaning_notes': PROFILE_NOTES[profile],
                'asset_path': candidates[0] if candidates else None,
                'asset_paths': candidates,
                'blockers': blockers,
            })
        if hub == 'EleutherAI/proof-pile-2' and row['subset'] == 'algebraic-stack':
            source['packs'], source['routing'] = algebraic_packs(source['packs'][0], files)
        if hub == OPC_HUB:
            source['packs'] = opc_templates(source['packs'], files)
            source['routing'] = {'policy': OPC_POLICY, 'kind': 'record-label templates',
                                 'template_pack_ids': [p['pack_id'] for p in source['packs']],
                                 'status': 'language groups instantiated from bounded records at execution'}
        sources.append(source)
    ids = [p['pack_id'] for s in sources for p in s['packs']]
    if len(ids) != len(set(ids)):
        raise ValueError('candidate pack ID collision')
    return {'schema_version': 1, 'inventory_revision': CURRENT_REV,
            'scope': 'all 35 B1 non-Indic source rows; Indic additions require the G2 inventory',
            'production_ready': False, 'sources': sources}
