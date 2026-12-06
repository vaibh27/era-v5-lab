"""Route OPC and notebook scripts from explicit labels, without classifying syntax."""
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import PurePosixPath

from adapters import AdapterError
from source_profiles import PROFILE_NOTES

POLICY = 'opc-record-language-v1'
NOTEBOOK_POLICY = 'starcoder-notebook-script-language-v1'
RECORD_POLICIES = (POLICY, NOTEBOOK_POLICY)
NOTEBOOK_SUBSET = 'jupyter-scripts-dedup-filtered'
HUB = 'OpenCoder-LLM/opc-annealing-corpus'
SUBSETS = ('algorithmic_corpus', 'synthetic_code_snippet', 'synthetic_qa')
ALIASES = {name: name for name in ('python', 'java', 'cpp', 'c', 'csharp', 'javascript',
                                  'typescript', 'php', 'shell', 'kotlin', 'groovy', 'go',
                                  'rust', 'ruby', 'swift', 'scala', 'r', 'lua', 'perl',
                                  'haskell', 'julia', 'matlab', 'sql', 'dart')}
ALIASES.update({'py': 'python', 'c++': 'cpp', 'c#': 'csharp', 'c-sharp': 'csharp',
                'js': 'javascript', 'ts': 'typescript', 'bash': 'shell', 'sh': 'shell',
                'golang': 'go', 'rb': 'ruby'})
NATURAL = {'en': 'Latn', 'zh': 'Hani', 'ko': 'Hang', 'ja': 'Jpan', 'ru': 'Cyrl',
           'hi': 'Deva', 'fr': 'Latn', 'de': 'Latn', 'es': 'Latn', 'pt': 'Latn', 'it': 'Latn'}
EXTENSIONS = {'py': {'python'}, 'java': {'java'}, 'cpp': {'cpp'}, 'cc': {'cpp'},
              'cxx': {'cpp'}, 'hpp': {'cpp'}, 'h': {'c', 'cpp'}, 'c': {'c'}, 'cs': {'csharp'},
              'js': {'javascript'}, 'jsx': {'javascript'}, 'ts': {'typescript'},
              'tsx': {'typescript'}, 'php': {'php'}, 'sh': {'shell'}, 'bash': {'shell'},
              'kt': {'kotlin'}, 'kts': {'kotlin'}, 'groovy': {'groovy'}, 'go': {'go'},
              'rs': {'rust'}, 'rb': {'ruby'}, 'swift': {'swift'}, 'scala': {'scala'},
              'r': {'r'}, 'lua': {'lua'}, 'pl': {'perl'}, 'hs': {'haskell'}, 'jl': {'julia'},
              'm': {'matlab'}, 'sql': {'sql'}, 'dart': {'dart'}}


def normalize_language(value):
    return ALIASES.get(value.strip().casefold()) if isinstance(value, str) else None


def opc_templates(packs, files):
    templates = []
    for base in packs:
        pack = deepcopy(base)
        if pack['subset'] not in SUBSETS:
            raise ValueError('unsupported OPC subset')
        pack['profile'] = 'preserve-v1'
        pack['text_mapping'] = {'adapter': 'text', 'fields': ['text'], 'allow_blank': True}
        pack['cleaning_notes'] = PROFILE_NOTES['preserve-v1']
        pack['asset_paths'] = sorted(p for p in files if p.startswith(pack['subset'] + '/') and p.endswith('.jsonl'))
        pack['metadata_status'] = 'template; per-record language/script populated during routing'
        pack['routing'] = {'policy': POLICY, 'kind': 'template',
                           'programming_language_field': 'program_lang' if pack['subset'] == 'synthetic_qa' else 'lang',
                           'natural_language_field': 'lang' if pack['subset'] == 'synthetic_qa' else None,
                           'note': 'Explicit labels only; mixed, missing and conflicting labels remain unresolved.'}
        pack['blockers'] = [b for b in pack['blockers'] if b != 'mixed programming languages require per-language routing']
        templates.append(pack)
    return templates


def validate_template(source, pack):
    route = pack.get('routing', {})
    if route.get('policy') == NOTEBOOK_POLICY:
        import re
        if (source['hub_id'] != 'bigcode/starcoderdata' or route.get('kind') != 'template'
                or pack['subset'] != NOTEBOOK_SUBSET or pack['upstream_split'] != 'train'
                or pack['profile'] != 'preserve-v1'
                or not re.fullmatch(NOTEBOOK_SUBSET + r'/train-\d+-of-\d+\.parquet', pack.get('asset_path', ''))
                or pack['asset_path'] not in pack.get('asset_paths', [])
                or pack['text_mapping'] != {'adapter': 'text', 'fields': ['content']}):
            raise AdapterError('notebook routing requires its exact declared training asset and content mapping')
        return
    if source['hub_id'] != HUB or route.get('policy') != POLICY or route.get('kind') != 'template':
        raise AdapterError('unsupported OPC routing template')
    path = pack.get('asset_path')
    if (pack['subset'] not in SUBSETS or not isinstance(path, str)
            or len(PurePosixPath(path).parts) != 2 or '..' in PurePosixPath(path).parts or '\\' in path
            or not path.startswith(pack['subset'] + '/') or not path.endswith('.jsonl')
            or path not in pack.get('asset_paths', []) or pack['upstream_split'] != 'train'):
        raise AdapterError('OPC routing requires an exact declared training asset')
    if pack['profile'] != 'preserve-v1':
        raise AdapterError('OPC routing requires the code-preservation profile')


def record_language(row, subset):
    notebook = subset == NOTEBOOK_SUBSET
    if not isinstance(row, dict) or not isinstance(row.get('content' if notebook else 'text'), str):
        return None, 'missing_or_nonstring_text'
    field = 'program_lang' if subset == 'synthetic_qa' else 'lang'
    language = normalize_language(row.get(field))
    if language is None:
        return None, 'missing_mixed_or_unknown_programming_language'
    # In Q&A `lang` describes prose; do not compare it with `program_lang`.
    claims = ('programming_language',) if subset == 'synthetic_qa' else ('program_lang', 'programming_language')
    if any(normalize_language(row[k]) != language for k in claims if k in row):
        return None, 'conflicting_programming_language_labels'
    natural, script = None, 'Latn'
    if subset == 'synthetic_qa':
        natural = row.get('lang')
        natural = natural.strip().casefold() if isinstance(natural, str) else None
        if natural not in NATURAL:
            return None, 'missing_mixed_or_unknown_natural_language'
        script = NATURAL[natural]
    if 'file_ext' in row:
        extension = row['file_ext']
        extension = extension.strip().lower().lstrip('.') if isinstance(extension, str) else None
        if language not in EXTENSIONS.get(extension, set()):
            return None, 'unknown_or_conflicting_file_extension'
    if notebook and 'ext' in row:
        extension = row['ext']
        extension = extension.strip().lower().lstrip('.') if isinstance(extension, str) else None
        if language not in EXTENSIONS.get(extension, set()):
            return None, 'unknown_or_conflicting_file_extension'
    return {'language': language, 'natural_language': natural, 'script': script}, None


def partition_records(template, rows):
    groups, unresolved = defaultdict(list), []
    for ordinal, row in enumerate(rows):
        route, reason = record_language(row, template['subset'])
        if route is None:
            unresolved.append({'upstream_row_ordinal': ordinal, 'reason': reason})
        else:
            groups[(route['language'], route['natural_language'] or '', route['script'])].append((ordinal, row))
    packs = []
    for (language, natural, script), records in sorted(groups.items()):
        pack = deepcopy(template)
        pack['pack_id'] += '-' + language + ('-' + natural if natural else '')
        pack['metadata'].update(language=language, script=script)
        pack['metadata_status'] = 'proposed; explicit record labels, script classification and terms not approved'
        pack['routing'] = dict(template['routing'], kind='group', language=language,
                               natural_language=natural or None, script=script,
                               template_pack_id=template['pack_id'],
                               script_basis='Q&A prose-language label; code may also contain Latin' if natural
                                            else 'existing code-pack Latin-script convention')
        packs.append((pack, records))
    ordinals = [i for _, records in packs for i, _ in records] + [r['upstream_row_ordinal'] for r in unresolved]
    if sorted(ordinals) != list(range(len(rows))):
        raise AdapterError('OPC row routing failed conservation check')
    return packs, {'policy': template['routing']['policy'], 'template_pack_id': template['pack_id'],
                   'subset': template['subset'], 'input_rows': len(rows),
                   'routed_rows': len(rows) - len(unresolved), 'unresolved_rows': len(unresolved),
                   'unresolved_reasons': dict(Counter(r['reason'] for r in unresolved)),
                   'unresolved_ordinals': unresolved, 'observed_pack_count': len(packs),
                   'row_conservation': 'PASS',
                   'note': 'Observed label groups from this bounded prefix; not an exhaustive language inventory.'}


def validate_group(pack, rows):
    route = pack['routing']
    if route.get('policy') not in RECORD_POLICIES or route.get('kind') != 'group' or pack['profile'] != 'preserve-v1':
        raise AdapterError('unsupported OPC routed group')
    if ((route['policy'] == NOTEBOOK_POLICY) != (pack['subset'] == NOTEBOOK_SUBSET)):
        raise AdapterError('record routing policy/subset mismatch')
    if pack['metadata']['language'] != route['language'] or pack['metadata']['script'] != route['script']:
        raise AdapterError('OPC group metadata does not match its route')
    for row in rows:
        actual, reason = record_language(row, pack['subset'])
        if reason or any(actual[k] != route[k] for k in ('language', 'natural_language', 'script')):
            raise AdapterError('OPC record conflicts with routed group; source text suppressed')
    return {'policy': route['policy'], 'language': route['language'], 'natural_language': route['natural_language'],
            'input_rows': len(rows), 'routed_rows': len(rows), 'conflicting_rows': 0, 'status': 'PASS'}
