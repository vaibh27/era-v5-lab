"""B2 prd4: resumable, memory-bounded candidate conversion at production scale.

  plan     metadata only: list a pinned Hub revision's (or a local folder's) assets with size, SHA-256 and rows
  acquire  download an execution request's pinned assets into a local staging root, verified, resumable per asset
  run      convert staged assets into pipeline Parquet parts, per-part provenance sidecars and a contract manifest
  verify   re-check a finished output: hashes, schema, row accounting, provenance and document IDs

Reused, not copied: onboarding.py (registry validation, NFC text extraction, document IDs, hashing, JSON writing),
adapters.py (Hub range reads, transfer budgets, record renderers, Hub login), inventory_intake.pretraining_blocker,
output_safety (production pack-table guard, raw-output ignore boundary), and the pipeline's arrowtools (footer-bounded
batch sizes) and runlock (one writer per output folder).

A run reads Vijay's draft execution request (contracts/execution-request.schema.json) and an onboarding registry
(the sources.json format). Null request values mean pending and are refused, never read as unlimited. Fixture
sources need --allow-fixture; candidate sources need --allow-candidate-test and stay within a bounded test volume;
accepted sources need an approved request, which the draft v1 schema cannot express, so production runs stay blocked.

Output layout (the data tree is what the pipeline's clean stage and build_inventory.py read; nothing else in it is
Parquet):

  <root>/train/<pack>/part-<asset:5><seq:7>.parquet   doc_id, pack_id, text, lang_label (strings, non-null),
                                                       url, source (strings, null when upstream has none)
  <root>/provenance/index.json                         every planned part with its row range, data, sidecar and
                                                       quarantine hashes, and the report hash; the manifest's
                                                       document_provenance
  <root>/provenance/train/<pack>/part-….jsonl          one attribution record per document, in part row order
  <root>/quarantine/train/<pack>/part-….jsonl          rejected input rows: position, ordinal and reason, never text
  <root>/conversion_report.json                        accounting, settings, resources and timings
  <root>/conversion_manifest.json                      written last: the commit point of the run
  <root>/_checkpoint/                                  run state, plan and one record per committed part

Converted text is NFC only and uncleaned. Nothing here grants source acceptance, cleaner adoption or admission.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import functools
import gzip
import hashlib
import importlib.util
import io
import json
import multiprocessing
import os
import re
import sys
import time
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import Request, urlopen

import adapters
import onboarding as b2
import readiness_gate
from inventory_intake import pretraining_blocker
from output_safety import check_output, protect_raw_directory

try:
    import resource
except ImportError:  # Windows: the memory guard is reported as unavailable
    resource = None

ROOT = Path(__file__).resolve().parent
PIPELINE = ROOT.parent / 'pipeline'
CONTRACTS = ROOT / 'contracts'
REQUEST_SCHEMA = CONTRACTS / 'execution-request.schema.json'
MANIFEST_SCHEMA = CONTRACTS / 'conversion-manifest.schema.json'
# The production lang_label convention: the labels the approved corpus-v1 packs carry in their staged parts
# (code, en, and Indic language codes). Programming-language and other fine-grained selectors stay out of the parts.
LANG_LABELS = ROOT.parent / 'jobs/2026-11-19-first-training/approved_inputs.json'

SCHEMA_VERSION = 1
SPLIT = 'train'  # the draft contract admits candidate train outputs only; heldout needs an approved split policy
COLUMNS = ('doc_id', 'pack_id', 'text', 'lang_label')  # required, non-null
# Corpus-v2 staging keeps url and source in the parts (TSAI, 29 Nov; clean_job required_columns, #1242):
# the upstream string or null, never placeholder text.
OUTPUT_COLUMNS = COLUMNS + ('url', 'source')
DOC_ID_SCHEME = 'sha256-source-revision-split-pack-upstream-path-row-v2-provisional'
CANDIDATE_TEST_MAX_DOCS = 100_000
DEFAULT_ROW_GROUP_ROWS = 50_000
DEFAULT_ROW_GROUP_BYTES = 64 * 1024 * 1024
DEFAULT_MAX_LINE_BYTES = 4 * 1024 * 1024  # adapters.jsonl_rows' bound
MAX_PARTS_PER_UNIT = 16
MIB = 1024 * 1024
ASSET_DIGITS, SEQ_DIGITS = 5, 7
# Resource values that cannot change output bytes; a resume may change them.
RESUMABLE_RESOURCES = ('batch_rows', 'workers', 'memory_limit_mib', 'transfer_limit_bytes')
# The attribution columns batch_onboarding.execute_pack keeps in its ID-keyed sidecar.
ATTRIBUTION_FIELDS = frozenset({
    'metadata', 'url', 'username', 'user_url', 'source', 'license', 'licenses', 'repo_name', 'path', 'repo',
    'id', 'blob_id', 'hexsha', 'max_stars_repo_path', 'max_stars_repo_name', 'max_stars_repo_licenses'})
CHECKPOINT = '_checkpoint'
MANIFEST = 'conversion_manifest.json'
REPORT = 'conversion_report.json'
PROVENANCE_INDEX = 'provenance/index.json'
CODE_FILES = ('production_conversion.py', 'onboarding.py', 'adapters.py', 'inventory_intake.py', 'output_safety.py')


class ConversionError(b2.OnboardingError):
    pass


def require(ok, message):
    if not ok:
        raise ConversionError(message)


@functools.cache
def pipeline_module(name):
    """A pipeline helper (arrowtools, runlock) loaded from its file; never copied into onboarding/."""
    spec = importlib.util.spec_from_file_location(f'b2_prd4_pipeline_{name}', PIPELINE / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def canonical_sha256(value):
    return hashlib.sha256(b2.canonical(value)).hexdigest()


def safe_relative(path, what):
    require(isinstance(path, str) and path and '\\' not in path and not path.startswith('/'),
            f'{what}: unsafe path')
    parts = PurePosixPath(path).parts
    require(parts and '..' not in parts and '.' not in parts and all(parts), f'{what}: unsafe path')
    return path


def asset_format(path):
    name = path.lower()
    if name.endswith('.parquet'):
        return 'parquet'
    if name.endswith(('.jsonl', '.gz', '.gzip', '.zst', '.zstd')):
        return 'jsonl'
    raise ConversionError(f'unsupported asset format: {path}')


def atomic_json(path, value):
    path = Path(path)
    check_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def peak_rss_bytes(children=False):
    if resource is None:
        return None
    usage = resource.getrusage(resource.RUSAGE_CHILDREN if children else resource.RUSAGE_SELF).ru_maxrss
    return usage if sys.platform == 'darwin' else usage * 1024


def code_hashes():
    return {name: b2.sha256(ROOT / name) for name in CODE_FILES}


def file_identity(path):
    stat = Path(path).stat()
    return {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'inode': stat.st_ino}


# ---------------------------------------------------------------- request, registry and mode


def load_request(path):
    """Vijay's execution request, schema-checked, with every value this run needs resolved."""
    import jsonschema
    raw = Path(path).read_bytes()
    try:
        request = json.loads(raw)
        jsonschema.validate(request, b2.read_json(REQUEST_SCHEMA))
    except json.JSONDecodeError:
        raise ConversionError('execution request is not JSON') from None
    except jsonschema.ValidationError as exc:
        raise ConversionError(f'execution request does not match its schema: {exc.message}') from None
    pending = sorted(k for k, v in request['resources'].items() if v is None)
    require(not pending, 'execution request resources pending (null is pending, never unlimited): ' + ', '.join(pending))
    require(request['outputs']['root'], 'execution request outputs.root is pending')
    require(request['outputs']['conversion_manifest'] in (None, MANIFEST),
            f'outputs.conversion_manifest must be null or {MANIFEST}')
    packs = set()
    for source in request['sources']:
        pack = source['pack_id']
        require(pack not in packs, f'{pack}: listed twice in the execution request')
        packs.add(pack)
        require(source['revision'], f'{pack}: revision pending')
        require(source['selection'] == 'proposed', f"{pack}: selection is {source['selection']}; only proposed sources convert")
        require(source['volume']['unit'] == 'documents', f'{pack}: only document volumes are supported')
        require(source['volume']['limit'], f'{pack}: volume limit pending')
        paths = set()
        for asset in source['assets']:
            safe_relative(asset['path'], f'{pack} asset')
            require(asset['sha256'], f"{pack}: asset {asset['path']} unresolved (no SHA-256 pin)")
            require(asset['path'] not in paths, f"{pack}: asset {asset['path']} listed twice")
            paths.add(asset['path'])
            asset_format(asset['path'])
    return request, hashlib.sha256(raw).hexdigest()


@functools.cache
def production_lang_labels():
    """{production pack_id: lang_label} from the approved corpus-v1 inputs."""
    return {p['pack_id']: p['lang_label'] for p in b2.read_json(LANG_LABELS)['packs']}


def resolve_lang_label(entry):
    """(lang_label, where it came from) for a registry entry, in the production convention.

    An explicit top-level `lang_label` must be one of the production labels; otherwise the production label of the
    entry's cleaning reference pack is used. metadata.language (python, ada, ...) is never written as lang_label."""
    table = production_lang_labels()
    explicit = entry.get('lang_label')
    if explicit is not None:
        require(explicit in set(table.values()),
                f"{entry['pack_id']}: lang_label {explicit!r} is not a production label ({', '.join(sorted(set(table.values())))})")
        return explicit, 'registry'
    reference = entry['cleaning']['reference_pack']
    require(reference in table, f"{entry['pack_id']}: no lang_label, and reference pack {reference!r} is not an "
                                'approved production pack; add a production lang_label to the registry entry')
    return table[reference], f'reference_pack:{reference}'


def load_registry(path):
    raw = Path(path).read_bytes()
    try:
        registry = json.loads(raw)
    except json.JSONDecodeError:
        raise ConversionError('registry is not JSON') from None
    return b2.validate_registry(registry), hashlib.sha256(raw).hexdigest()


def check_sources(request, registry, *, allow_fixture=False, allow_candidate_test=False):
    """The run's mode, after the stage, identity and approval guards; nothing is read before this passes."""
    for source in request['sources']:
        require(source['pack_id'] in registry, f"{source['pack_id']}: not in the registry")
    statuses = {registry[s['pack_id']]['status'] for s in request['sources']}
    require(len(statuses) == 1, 'one run converts sources of a single registry status')
    status = statuses.pop()
    if status == 'fixture':
        require(allow_fixture, 'fixture sources require --allow-fixture')
        require(not allow_candidate_test, 'fixture and candidate test modes are mutually exclusive')
        mode = 'fixture'
    elif status == 'candidate':
        require(allow_candidate_test, 'candidate sources require --allow-candidate-test (bounded test conversion only)')
        require(not allow_fixture, 'fixture and candidate test modes are mutually exclusive')
        total = sum(s['volume']['limit'] for s in request['sources'])
        require(total <= CANDIDATE_TEST_MAX_DOCS,
                f'candidate test volume {total} exceeds {CANDIDATE_TEST_MAX_DOCS}; full-source runs need an approved request')
        mode = 'candidate_test'
    else:
        refs = request['decision_references']
        require(request['status'] != 'DRAFT_UNAPPROVED' and all(refs.values()),
                'production conversion requires an approved execution request with every decision reference; '
                'the v1 request schema is draft-only, so production runs remain blocked')
        mode = 'production'
    for source in request['sources']:
        entry = registry[source['pack_id']]
        require(entry['source_id'] == source['source_id'] and entry['revision'] == source['revision'],
                f"{source['pack_id']}: request source/revision differ from the registry")
        require(entry['upstream_split'] == SPLIT, f"{source['pack_id']}: only upstream train is supported")
        reason = pretraining_blocker(entry, allow_fixture=mode == 'fixture')
        require(reason is None, f"{source['pack_id']}: {reason}")
        resolve_lang_label(entry)
    return mode


def output_root(request):
    root = Path(request['outputs']['root']).expanduser()
    require(root.is_absolute(), 'outputs.root must be an absolute path')
    resolved = root.resolve()
    require(not resolved.is_relative_to((ROOT / 'results').resolve()),
            'raw document outputs must not be written into published results')
    check_output(resolved / MANIFEST)
    return root


def asset_file(assets_root, pack, path):
    root = Path(assets_root).resolve()
    target = (root / pack / path)
    require(target.resolve().is_relative_to(root), f'{pack}: asset path escapes the assets root')
    return target


# ---------------------------------------------------------------- reading


class Bad:
    """An input row that cannot become a document: a reason code and a text-free detail."""
    __slots__ = ('reason', 'detail')

    def __init__(self, reason, detail):
        self.reason, self.detail = reason, detail


def open_jsonl(path):
    """The same decompression choices as adapters.remote_rows, on a local file."""
    name = str(path).lower()
    if name.endswith(('.gz', '.gzip')):
        return gzip.open(path, 'rb')
    if name.endswith(('.zst', '.zstd')):
        import pyarrow as pa
        return io.BufferedReader(pa.input_stream(str(path), compression='zstd'))
    return open(path, 'rb')


def jsonl_records(path, max_line_bytes=DEFAULT_MAX_LINE_BYTES):
    """Every line of a JSONL asset, in order: a dict, or Bad for an invalid, oversized or non-object line.

    Unlike adapters.jsonl_rows a bad line does not end the asset: it is accounted for and the next line is read."""
    with open_jsonl(path) as stream:
        while True:
            line = stream.readline(max_line_bytes + 1)
            if not line:
                return
            if len(line) > max_line_bytes and not line.endswith(b'\n'):
                while True:
                    rest = stream.readline(MIB)
                    if not rest or rest.endswith(b'\n'):
                        break
                yield Bad('line_too_long', f'JSONL line exceeds {max_line_bytes} bytes')
                continue
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                yield Bad('invalid_json', 'invalid JSONL record; text suppressed')
                continue
            yield row if isinstance(row, dict) else Bad('not_an_object', 'JSONL record is not an object')


def inspect_asset(path, fmt, fields, max_line_bytes=DEFAULT_MAX_LINE_BYTES):
    """Rows, row groups and the columns to read: Parquet from its footer, JSONL by one streaming pass."""
    if fmt == 'parquet':
        import pyarrow.parquet as pq
        with pq.ParquetFile(path) as pf:
            names = pf.schema_arrow.names
            require(set(fields) <= set(names), f'{Path(path).name}: asset lacks mapped columns')
            groups = [pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)]
        return {'rows': sum(groups), 'row_groups': groups,
                'columns': sorted(set(fields) | (ATTRIBUTION_FIELDS & set(names)))}
    return {'rows': sum(1 for _ in jsonl_records(path, max_line_bytes)), 'row_groups': None, 'columns': None}


def parquet_rows(path, columns, groups, start, end, batch_rows, read_buffer_bytes, memory_check):
    """(ordinal, row) for rows start..end-1, reading only the row groups that hold them, in bounded batches."""
    import pyarrow.parquet as pq
    offsets = [0]
    for count in groups:
        offsets.append(offsets[-1] + count)
    first = max(g for g in range(len(groups)) if offsets[g] <= start)
    last = min(g for g in range(len(groups)) if offsets[g + 1] >= end)
    arrowtools = pipeline_module('arrowtools')
    with pq.ParquetFile(path, buffer_size=read_buffer_bytes, pre_buffer=read_buffer_bytes == 0) as pf:
        target = memory_check.batch_target_bytes
        size = arrowtools.batch_rows(pf, target, batch_rows, columns) if target else batch_rows
        position = offsets[first]
        for batch in pf.iter_batches(batch_size=size, row_groups=list(range(first, last + 1)),
                                     columns=columns, use_threads=False):
            low, high = max(start, position) - position, min(end, position + batch.num_rows) - position
            if high > low:
                for offset, row in enumerate(batch.slice(low, high - low).to_pylist()):
                    yield position + low + offset, row
            position += batch.num_rows
            memory_check()
            if position >= end:
                return


def jsonl_range(path, start, end, max_line_bytes, memory_check):
    for ordinal, row in enumerate(jsonl_records(path, max_line_bytes)):
        if ordinal >= end:
            return
        if ordinal >= start:
            yield ordinal, row
        if ordinal % 1024 == 0:
            memory_check()


class MemoryCheck:
    """Called between batches: stop a worker whose run has ended (a killed parent leaves pool workers orphaned, and
    they must not keep writing beside a resumed run), and fail closed when this process's peak RSS passes its share
    of the run's memory limit."""

    def __init__(self, limit_bytes, parent_pid=None):
        self.limit, self.parent_pid = limit_bytes, parent_pid
        self.batch_target_bytes = max(MIB, limit_bytes // 8) if limit_bytes else None

    def alive(self):
        if self.parent_pid is not None and self.parent_pid != os.getpid() and os.getppid() != self.parent_pid:
            raise ConversionError('the run that started this worker has ended; the worker stops without committing')

    def __call__(self):
        self.alive()
        rss = peak_rss_bytes()
        if self.limit and rss is not None and rss > self.limit:
            raise ConversionError(f'peak RSS {rss // MIB} MiB exceeds the per-process memory budget '
                                  f'{self.limit // MIB} MiB; lower batch_rows or workers, or raise memory_limit_mib, '
                                  'then resume')


# ---------------------------------------------------------------- documents


def to_document(row, mapping):
    """(NFC text, None) or (None, Bad). The text adapter is onboarding.extract_text; others adapters.render_record."""
    if isinstance(row, Bad):
        return None, row
    adapter = mapping.get('adapter', 'text')
    allow_blank = mapping.get('allow_blank', False)
    if adapter == 'text':
        for name in mapping['fields']:
            value = row.get(name)
            if not isinstance(value, str):
                return None, Bad('missing_or_non_string_field', f'mapped field {name} missing or not a string')
            if not allow_blank and not value.strip():
                return None, Bad('blank_text', f'mapped field {name} is blank')
        return b2.extract_text(row, mapping), None
    try:
        rendered = adapters.render_record(row, mapping)
    except adapters.AdapterError as exc:
        return None, Bad('adapter_rejected', str(exc))
    if not allow_blank and not rendered.strip():
        return None, Bad('blank_text', 'rendered text is blank')
    return b2.extract_text({'text': rendered}, {'fields': ['text'], 'allow_blank': allow_blank}), None


def attribution(row):
    kept = {k: v for k, v in row.items() if k in ATTRIBUTION_FIELDS}
    return json.loads(json.dumps(kept, ensure_ascii=False, sort_keys=True, default=str))


def part_stem(asset_index, seq):
    return f'part-{asset_index:0{ASSET_DIGITS}d}{seq:0{SEQ_DIGITS}d}'


def part_paths(out, pack, stem):
    return {'data': out / SPLIT / pack / f'{stem}.parquet',
            'sidecar': out / 'provenance' / SPLIT / pack / f'{stem}.jsonl',
            'quarantine': out / 'quarantine' / SPLIT / pack / f'{stem}.jsonl',
            'record': out / CHECKPOINT / 'parts' / pack / f'{stem}.json'}


class PartWriter:
    """One part: Parquet rows in fixed row groups (by rows and text bytes, so batch size never changes the bytes),
    the attribution sidecar and the quarantine list, all staged beside their final names."""

    def __init__(self, out, pack, stem, row_group_rows, row_group_bytes):
        import pyarrow as pa
        import pyarrow.parquet as pq
        self.pa, self.pq = pa, pq
        self.schema = pa.schema([(c, pa.string()) for c in OUTPUT_COLUMNS])
        self.paths = part_paths(out, pack, stem)
        # The process ID keeps two writers of one part (a resumed run and a dying orphan) off each other's files.
        self.staged = {k: p.with_name(f'.{p.name}.{os.getpid()}.tmp') for k, p in self.paths.items() if k != 'record'}
        for path in self.staged.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = None
        self.sidecar = self.staged['sidecar'].open('w', encoding='utf-8')
        self.quarantine = self.staged['quarantine'].open('w', encoding='utf-8')
        self.row_group_rows, self.row_group_bytes = row_group_rows, row_group_bytes
        self.buffer, self.buffer_bytes = {c: [] for c in OUTPUT_COLUMNS}, 0
        self.rows, self.text_bytes, self.reasons = 0, 0, {}
        self.ordinals = []  # first and last upstream ordinal of the part, kept or quarantined

    def note(self, ordinal):
        if not self.ordinals:
            self.ordinals = [ordinal, ordinal]
        self.ordinals[1] = ordinal

    def add(self, record, provenance):
        for column in OUTPUT_COLUMNS:
            self.buffer[column].append(record[column])
        size = len(record['text'].encode('utf-8'))
        self.buffer_bytes += size
        self.text_bytes += size
        self.rows += 1
        self.note(provenance['upstream_row_ordinal'])
        self.sidecar.write(json.dumps(provenance, ensure_ascii=False, sort_keys=True) + '\n')
        if len(self.buffer['doc_id']) >= self.row_group_rows or self.buffer_bytes >= self.row_group_bytes:
            self.flush()

    def reject(self, position, ordinal, bad):
        self.reasons[bad.reason] = self.reasons.get(bad.reason, 0) + 1
        if ordinal is not None:
            self.note(ordinal)
        self.quarantine.write(json.dumps({'row_position': position, 'upstream_row_ordinal': ordinal,
                                          'reason': bad.reason, 'detail': bad.detail}, sort_keys=True) + '\n')

    def flush(self):
        if not self.buffer['doc_id']:
            return
        if self.writer is None:
            self.writer = self.pq.ParquetWriter(self.staged['data'], self.schema, compression='zstd')
        table = self.pa.Table.from_pydict(self.buffer, schema=self.schema)
        self.writer.write_table(table, row_group_size=table.num_rows)
        self.buffer, self.buffer_bytes = {c: [] for c in OUTPUT_COLUMNS}, 0

    def close(self):
        self.flush()
        if self.writer is not None:
            self.writer.close()
        self.sidecar.close()
        self.quarantine.close()

    def discard(self):
        try:
            self.close()
        finally:
            for path in self.staged.values():
                path.unlink(missing_ok=True)


def file_entry(out, path, rows):
    return {'path': path.relative_to(out).as_posix(), 'rows': rows,
            'bytes': path.stat().st_size, 'sha256': b2.sha256(path)}


def commit_part(out, writer, record):
    """Move the staged files into place, then write the part's checkpoint record: the part is committed only once
    its record exists and its files verify."""
    writer.close()
    files = {}
    quarantined = sum(writer.reasons.values())
    for kind, rows in (('sidecar', writer.rows), ('quarantine', quarantined), ('data', writer.rows)):
        staged, final = writer.staged[kind], writer.paths[kind]
        if rows:
            os.replace(staged, final)
            files[kind] = file_entry(out, final, rows)
        else:
            staged.unlink(missing_ok=True)
            final.unlink(missing_ok=True)
            files[kind] = None
    record = dict(record, rows=writer.rows, quarantined=quarantined, reasons=dict(sorted(writer.reasons.items())),
                  text_utf8_bytes=writer.text_bytes, upstream_ordinals=writer.ordinals or None, files=files)
    atomic_json(writer.paths['record'], record)
    return record


def text_column(row, name):
    """An attribution column carried into the part: the upstream string, or null. Never placeholder text, which
    dedup would rank as a known value (pipeline/README.md, dedup/tests/test_missing_url.py)."""
    value = row.get(name)
    return value if isinstance(value, str) else None


def routed_ordinal(row, field, previous, position, asset):
    """The original upstream ordinal a routed (staged-sample) input carries, checked as onboarding.convert checks it.
    A missing, negative or non-increasing ordinal is a staging defect: the run stops rather than invent an ID."""
    value = row.get(field) if not isinstance(row, Bad) else None
    require(type(value) is int and value >= 0 and (previous is None or value > previous),
            f'{asset}: row {position} has no valid upstream ordinal in {field} '
            '(ordinals must be non-negative integers, unique and increasing)')
    return value


def process_unit(task):
    """Convert one unit (a contiguous row range of one asset, one or more parts). Runs in a worker or inline."""
    out = Path(task['out'])
    memory_check = MemoryCheck(task['memory_limit_bytes'], task['parent_pid'])
    path = Path(task['asset_file'])
    require(file_identity(path) == task['identity'], f"{task['asset_path']}: asset changed since planning")
    parts = task['parts']
    pending = [p for p in parts if p['pending']]
    start, end = pending[0]['start'], pending[-1]['end']
    if task['format'] == 'parquet':
        rows = parquet_rows(path, task['columns'], task['row_groups'], start, end, task['batch_rows'],
                            task['read_buffer_bytes'], memory_check)
    else:
        rows = jsonl_range(path, start, end, task['max_line_bytes'], memory_check)
    id_source = dict(task['id_source'])
    ordinal_field = task['row_ordinal_field']
    mapping, pack, lang = task['mapping'], task['pack_id'], task['lang_label']
    index, writer, seen, committed, text_bytes = 0, None, 0, 0, 0
    expected, previous = start, None

    def open_part(part):
        return PartWriter(out, pack, part['stem'], task['row_group_rows'], task['row_group_bytes']) \
            if part['pending'] else None

    def finish(part, active):
        nonlocal committed, text_bytes
        if active is None:
            return
        record = {'pack_id': pack, 'part': f"{SPLIT}/{pack}/{part['stem']}.parquet", 'stem': part['stem'],
                  'asset_index': task['asset_index'], 'asset_path': task['asset_path'],
                  'asset_sha256': task['asset_sha256'], 'upstream_asset_path': id_source['upstream_asset_path'],
                  'row_ordinal_field': ordinal_field, 'sequence': part['seq'], 'lang_label': lang,
                  'lang_label_source': task['lang_label_source'], 'language': task['language'],
                  'start': part['start'], 'end': part['end'], 'fingerprint': task['fingerprint']}
        memory_check.alive()
        record = commit_part(out, active, record)
        committed += 1
        text_bytes += record['text_utf8_bytes']

    while parts[index]['end'] <= start:
        index += 1
    writer = open_part(parts[index])
    try:
        for position, row in rows:
            require(position == expected, f"{task['asset_path']}: rows out of order")
            expected += 1
            while position >= parts[index]['end']:
                finish(parts[index], writer)
                index += 1
                writer = open_part(parts[index])
            seen += 1
            if writer is None:
                if ordinal_field:  # a committed part between pending ones: keep the ordinal sequence checked
                    previous = routed_ordinal(row, ordinal_field, previous, position, task['asset_path'])
                continue
            if ordinal_field:
                if isinstance(row, Bad):
                    writer.reject(position, None, row)
                    continue
                ordinal = previous = routed_ordinal(row, ordinal_field, previous, position, task['asset_path'])
            else:
                ordinal = position
            text, bad = to_document(row, mapping)
            if bad is not None:
                writer.reject(position, ordinal, bad)
                continue
            doc_id = b2.doc_id(id_source, task['asset_sha256'], ordinal)
            writer.add({'doc_id': doc_id, 'pack_id': pack, 'text': text, 'lang_label': lang,
                        'url': text_column(row, 'url'), 'source': text_column(row, 'source')},
                       {'doc_id': doc_id, 'pack_id': pack, 'upstream_row_ordinal': ordinal,
                        'metadata': attribution(row)})
        require(seen == end - start, f"{task['asset_path']}: {seen} rows read, the plan expects {end - start}")
        finish(parts[index], writer)
        writer = None
    except BaseException:
        if writer is not None:
            writer.discard()
        raise
    require(file_identity(path) == task['identity'], f"{task['asset_path']}: asset changed during conversion")
    return {'rows_read': seen, 'parts_committed': committed, 'text_utf8_bytes': text_bytes,
            'peak_rss_bytes': peak_rss_bytes()}


# ---------------------------------------------------------------- planning and state


def plan_parts(rows, row_groups, part_rows):
    """Parts of at most part_rows rows, and the units that convert them. Independent of batch size and workers.

    Parquet: a unit ends where a part boundary meets a row-group boundary (or the asset's last needed row), after at
    most MAX_PARTS_PER_UNIT parts, so units run in parallel and each reads only its own row groups.
    JSONL (no row groups): the whole asset is one unit, read once in order; a compressed stream cannot seek, so
    splitting it would decode the prefix again for every unit."""
    parts = [{'seq': i, 'start': s, 'end': min(s + part_rows, rows)} for i, s in enumerate(range(0, rows, part_rows))]
    if row_groups is None:
        return parts, [[p['seq'] for p in parts]] if parts else []
    boundaries, total = set(), 0
    for count in row_groups:
        total += count
        boundaries.add(total)
    units, current = [], []
    for part in parts:
        current.append(part['seq'])
        if part['end'] in boundaries or part['end'] == rows or len(current) >= MAX_PARTS_PER_UNIT:
            units.append(current)
            current = []
    return parts, units


def routing(entry):
    """(upstream asset path, ordinal field) of a routed registry entry, or (None, None).

    validate_registry already requires both together, on candidates only."""
    mapping = entry['text_mapping']
    return entry.get('upstream_asset_path'), mapping.get('row_ordinal_field')


def build_plan(request, registry, assets_root, previous, max_line_bytes):
    """What this run converts, from the pinned assets; an asset is hashed unless the stored plan already holds its
    verified hash for the same file identity."""
    known = {}
    if previous:
        for source in previous['sources']:
            for asset in source['assets']:
                known[(source['pack_id'], asset['path'])] = asset
    part_rows = request['resources']['part_rows']
    sources = []
    for source in request['sources']:
        pack, entry = source['pack_id'], registry[source['pack_id']]
        mapping = entry['text_mapping']
        upstream_path, ordinal_field = routing(entry)
        require(not ordinal_field or len(source['assets']) == 1,
                f'{pack}: a routed registry entry names one upstream asset; list exactly one staged asset')
        fields = list(mapping['fields']) + ([ordinal_field] if ordinal_field else [])
        remaining = source['volume']['limit']
        assets = []
        for index, pin in enumerate(source['assets']):
            path = asset_file(assets_root, pack, pin['path'])
            require(path.is_file() and not path.is_symlink(), f"{pack}: asset {pin['path']} is not staged")
            identity = file_identity(path)
            stored = known.get((pack, pin['path']))
            if stored and stored['identity'] == identity and stored['sha256'] == pin['sha256']:
                details = {k: stored[k] for k in ('rows_total', 'row_groups', 'columns')}
            else:
                require(b2.sha256(path) == pin['sha256'], f"{pack}: asset {pin['path']} SHA-256 differs from its pin")
                fmt = asset_format(pin['path'])
                info = inspect_asset(path, fmt, fields, max_line_bytes)
                columns = None if info['columns'] is None else sorted(set(info['columns']) | set(fields))
                details = {'rows_total': info['rows'], 'row_groups': info['row_groups'], 'columns': columns}
            used = min(details['rows_total'], remaining)
            remaining -= used
            parts, units = plan_parts(used, details['row_groups'], part_rows)
            for part in parts:
                part['stem'] = part_stem(index, part['seq'])
            assets.append(dict(details, index=index, path=pin['path'], sha256=pin['sha256'],
                               format=asset_format(pin['path']), file=str(path), identity=identity,
                               upstream_asset_path=upstream_path or pin['path'], row_ordinal_field=ordinal_field,
                               rows_used=used, parts=parts, units=units))
        sources.append({'pack_id': pack, 'source_id': source['source_id'], 'revision': source['revision'],
                        'volume_limit': source['volume']['limit'], 'shortfall': remaining, 'assets': assets})
    return {'schema_version': SCHEMA_VERSION, 'sources': sources}


def comparable_plan(plan):
    """The plan without file-system identity, which a copied or re-staged asset may change."""
    return [{**s, 'assets': [{k: v for k, v in a.items() if k not in ('file', 'identity')} for a in s['assets']]}
            for s in plan['sources']]


def fingerprint_of(request, registry, mode, implementation_revision, settings):
    request = json.loads(json.dumps(request))
    for key in RESUMABLE_RESOURCES:
        request['resources'].pop(key)
    import pyarrow as pa
    return {'schema_version': SCHEMA_VERSION, 'mode': mode, 'request': request,
            'registry': {s['pack_id']: registry[s['pack_id']] for s in request['sources']},
            'implementation_revision': implementation_revision, 'code_sha256': code_hashes(),
            'pyarrow': pa.__version__, 'compression': 'zstd', 'doc_id_scheme': DOC_ID_SCHEME,
            'columns': list(OUTPUT_COLUMNS), 'lang_label_table_sha256': b2.sha256(LANG_LABELS),
            'row_group_rows': settings['row_group_rows'], 'row_group_bytes': settings['row_group_bytes'],
            'max_line_bytes': settings['max_line_bytes']}


def open_output(out, fingerprint, resume):
    """'fresh', 'resume' or 'complete'. Nothing is deleted here."""
    state_path = out / CHECKPOINT / 'state.json'
    if (out / CHECKPOINT / 'complete.json').is_file():
        require(b2.read_json(state_path)['fingerprint'] == fingerprint,
                'output holds a finished run of another configuration; use a new outputs.root')
        return 'complete'
    if state_path.is_file():
        require(resume, 'output holds an interrupted run: pass --resume to continue it, or use a new outputs.root')
        require(b2.read_json(state_path)['fingerprint'] == fingerprint,
                'cannot resume: the run was started with another request, registry, code or writer setting')
        return 'resume'
    if out.exists():
        require(out.is_dir() and not out.is_symlink(), 'outputs.root is not a directory')
        require({p.name for p in out.iterdir()} <= {'.gitignore'}, 'outputs.root is not empty; use a new folder')
    return 'fresh'


def part_files_ok(out, record):
    for entry in record['files'].values():
        if entry is None:
            continue
        path = out / entry['path']
        if not path.is_file() or path.stat().st_size != entry['bytes'] or b2.sha256(path) != entry['sha256']:
            return False
    return True


def committed_parts(out, plan, fingerprint_sha):
    """{(pack, stem): record} of parts whose record and files verify. Files of any other planned part are removed;
    stale staging files are removed."""
    for folder in (SPLIT, 'provenance', 'quarantine', CHECKPOINT):
        base = out / folder
        if base.is_dir():
            for stale in base.rglob('.*.tmp'):
                stale.unlink()
    good = {}
    for source in plan['sources']:
        for asset in source['assets']:
            for part in asset['parts']:
                paths = part_paths(out, source['pack_id'], part['stem'])
                record = b2.read_json(paths['record']) if paths['record'].is_file() else None
                if (record and record.get('fingerprint') == fingerprint_sha and record['start'] == part['start']
                        and record['end'] == part['end'] and part_files_ok(out, record)):
                    good[(source['pack_id'], part['stem'])] = record
                    continue
                for path in paths.values():
                    path.unlink(missing_ok=True)
    return good


def unit_tasks(out, plan, registry, good, settings, fingerprint_sha):
    tasks = []
    for source in plan['sources']:
        entry = registry[source['pack_id']]
        id_source = {'source_id': entry['source_id'], 'revision': entry['revision'],
                     'upstream_split': entry['upstream_split'], 'pack_id': entry['pack_id']}
        for asset in source['assets']:
            by_seq = {p['seq']: p for p in asset['parts']}
            for unit in asset['units']:
                parts = [dict(by_seq[s], pending=(source['pack_id'], by_seq[s]['stem']) not in good) for s in unit]
                if not any(p['pending'] for p in parts):
                    continue
                tasks.append({'out': str(out), 'asset_file': asset['file'], 'identity': asset['identity'],
                              'format': asset['format'], 'columns': asset['columns'],
                              'row_groups': asset['row_groups'], 'asset_index': asset['index'],
                              'asset_path': asset['path'], 'asset_sha256': asset['sha256'],
                              'id_source': dict(id_source, upstream_asset_path=asset['upstream_asset_path']),
                              'row_ordinal_field': asset['row_ordinal_field'],
                              'pack_id': source['pack_id'], 'lang_label': resolve_lang_label(entry)[0],
                              'lang_label_source': resolve_lang_label(entry)[1],
                              'language': entry['metadata']['language'],
                              'mapping': entry['text_mapping'], 'parts': parts, 'fingerprint': fingerprint_sha,
                              **settings})
    return tasks


def execute(tasks, workers):
    """Run the units inline (one worker) or in a spawned process pool; the first failure stops the run, and every
    part committed before it stays committed for a resume."""
    results = []
    if workers == 1 or len(tasks) <= 1:
        for task in tasks:
            results.append(process_unit(task))
        return results
    context = multiprocessing.get_context('spawn')
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=context) as pool:
        futures = [pool.submit(process_unit, task) for task in tasks]
        try:
            for future in concurrent.futures.as_completed(futures):
                results.append(future.result())
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return results


# ---------------------------------------------------------------- finishing


def account(out, plan, registry, max_quarantine_fraction):
    """Every planned part's committed record, checked: files present, rows closed per asset, upstream ordinals
    increasing across the parts of an asset, and the quarantine fraction within its limit."""
    records, packs = [], []
    for source in plan['sources']:
        pack_summary = {'pack_id': source['pack_id'], 'source_id': source['source_id'], 'revision': source['revision'],
                        'volume_limit': source['volume_limit'], 'volume_shortfall': source['shortfall'], 'assets': []}
        for asset in source['assets']:
            asset_rows = {'path': asset['path'], 'sha256': asset['sha256'], 'format': asset['format'],
                          'upstream_asset_path': asset['upstream_asset_path'],
                          'row_ordinal_field': asset['row_ordinal_field'],
                          'lang_label': resolve_lang_label(registry[source['pack_id']])[0],
                          'language': registry[source['pack_id']]['metadata']['language'],
                          'rows_total': asset['rows_total'], 'rows_used': asset['rows_used'], 'documents': 0,
                          'quarantined': 0, 'reasons': {}, 'parts': 0}
            last = None
            for part in asset['parts']:
                record = b2.read_json(part_paths(out, source['pack_id'], part['stem'])['record'])
                for entry in record['files'].values():
                    require(entry is None or ((out / entry['path']).is_file()
                                              and (out / entry['path']).stat().st_size == entry['bytes']),
                            f"{record['part']}: committed file missing or resized; resume to redo it")
                if record['upstream_ordinals']:
                    first, final = record['upstream_ordinals']
                    require(last is None or first > last,
                            f"{asset['path']}: upstream ordinals do not increase across parts")
                    last = final
                records.append(dict(record, source_id=source['source_id'], revision=source['revision']))
                asset_rows['documents'] += record['rows']
                asset_rows['quarantined'] += record['quarantined']
                asset_rows['parts'] += 1 if record['rows'] else 0
                for reason, count in record['reasons'].items():
                    asset_rows['reasons'][reason] = asset_rows['reasons'].get(reason, 0) + count
            require(asset_rows['documents'] + asset_rows['quarantined'] == asset['rows_used'],
                    f"{asset['path']}: row accounting does not close")
            pack_summary['assets'].append(asset_rows)
        pack_summary['documents'] = sum(a['documents'] for a in pack_summary['assets'])
        pack_summary['quarantined'] = sum(a['quarantined'] for a in pack_summary['assets'])
        packs.append(pack_summary)
    total_input = sum(r['end'] - r['start'] for r in records)
    total_docs = sum(r['rows'] for r in records)
    quarantined = sum(r['quarantined'] for r in records)
    require(total_docs > 0, 'no documents converted')
    require(total_docs + quarantined == total_input, 'run row accounting does not close')
    fraction = quarantined / total_input
    require(fraction <= max_quarantine_fraction,
            f'{quarantined} of {total_input} input rows quarantined ({fraction:.4%}); the limit is '
            f'{max_quarantine_fraction:.4%}. Inspect quarantine/, then resume with a reviewed limit')
    written = [r for r in records if r['rows']]
    expected = {(out / r['files']['data']['path']).resolve() for r in written}
    present = {p.resolve() for p in (out / SPLIT).rglob('*.parquet')} if (out / SPLIT).is_dir() else set()
    require(present == expected, 'the data tree holds Parquet files outside the plan')
    summary = {'packs': packs, 'input_rows': total_input, 'documents': total_docs, 'quarantined': quarantined,
               'quarantine_fraction': fraction, 'max_quarantine_fraction': max_quarantine_fraction,
               'parts': len(written), 'empty_parts': len(records) - len(written),
               'text_utf8_bytes': sum(r['text_utf8_bytes'] for r in records),
               'output_parquet_bytes': sum(r['files']['data']['bytes'] for r in written)}
    return records, summary


def publish(out, records, summary, report, request_sha, implementation_revision):
    """Report, then the provenance index that binds every planned part and the report, then the manifest that binds
    the index: manifest -> index -> parts, sidecars, quarantine lists and report."""
    import jsonschema
    b2.write_json(out / REPORT, report)
    index = {'schema_version': SCHEMA_VERSION, 'doc_id_scheme': DOC_ID_SCHEME, 'columns': list(OUTPUT_COLUMNS),
             'rows': summary['documents'], 'input_rows': summary['input_rows'], 'quarantined': summary['quarantined'],
             'report': {'path': REPORT, 'sha256': b2.sha256(out / REPORT)},
             'note': 'Every planned part, including wholly quarantined ones. Sidecars hold one attribution record per '
                     'document in part row order; quarantine lists hold row positions and reasons, never text. '
                     'Local data, not for Git.',
             'parts': [{'part': r['part'], 'pack_id': r['pack_id'], 'source_id': r['source_id'],
                        'revision': r['revision'], 'upstream_split': SPLIT, 'asset_path': r['asset_path'],
                        'asset_sha256': r['asset_sha256'], 'upstream_asset_path': r['upstream_asset_path'],
                        'row_ordinal_field': r['row_ordinal_field'], 'row_positions': [r['start'], r['end']],
                        'lang_label': r['lang_label'], 'lang_label_source': r['lang_label_source'],
                        'language': r['language'],
                        'rows': r['rows'], 'quarantined': r['quarantined'], 'data': r['files']['data'],
                        'sidecar': r['files']['sidecar'], 'quarantine': r['files']['quarantine']} for r in records]}
    atomic_json(out / PROVENANCE_INDEX, index)
    written = [r for r in records if r['rows']]
    manifest = {'schema_version': SCHEMA_VERSION, 'candidate_only': True, 'doc_id_scheme': DOC_ID_SCHEME,
                'implementation_revision': implementation_revision, 'input_manifest_sha256': request_sha,
                'shards': [{'path': r['files']['data']['path'], 'split': SPLIT, 'pack_id': r['pack_id'],
                            'rows': r['rows'], 'bytes': r['files']['data']['bytes'],
                            'sha256': r['files']['data']['sha256']} for r in written],
                'total_docs': summary['documents'],
                'document_provenance': {'path': PROVENANCE_INDEX, 'rows': summary['documents'],
                                        'sha256': b2.sha256(out / PROVENANCE_INDEX)}}
    jsonschema.validate(manifest, b2.read_json(MANIFEST_SCHEMA))
    atomic_json(out / MANIFEST, manifest)
    return manifest


def run(request_path, registry_path, assets_root, implementation_revision, *, allow_fixture=False,
        allow_candidate_test=False, resume=False, row_group_rows=DEFAULT_ROW_GROUP_ROWS,
        row_group_bytes=DEFAULT_ROW_GROUP_BYTES, read_buffer_bytes=0, max_quarantine_fraction=0.0,
        max_line_bytes=DEFAULT_MAX_LINE_BYTES):
    started = time.perf_counter()
    require(isinstance(implementation_revision, str) and re.fullmatch(r'[0-9a-f]{40}', implementation_revision),
            'implementation revision must be a 40-hex commit')
    require(type(row_group_rows) is int and row_group_rows > 0 and type(row_group_bytes) is int
            and row_group_bytes > 0 and type(read_buffer_bytes) is int and read_buffer_bytes >= 0,
            'row-group and read-buffer settings must be positive integers')
    require(0 <= max_quarantine_fraction <= 1, 'quarantine fraction must be within 0..1')
    request, request_sha = load_request(request_path)
    registry, registry_sha = load_registry(registry_path)
    if request.get('source_registry') is not None:
        require(request['source_registry']['sha256'] == registry_sha,
                'conversion registry differs from readiness request')
    mode = check_sources(request, registry, allow_fixture=allow_fixture, allow_candidate_test=allow_candidate_test)
    out = output_root(request)
    assets_root = Path(assets_root).resolve()
    require(not out.resolve().is_relative_to(assets_root) and not assets_root.is_relative_to(out.resolve()),
            'outputs.root and the assets root must not overlap')
    settings = {'row_group_rows': row_group_rows, 'row_group_bytes': row_group_bytes, 'max_line_bytes': max_line_bytes}
    fingerprint = fingerprint_of(request, registry, mode, implementation_revision, settings)
    fingerprint_sha = canonical_sha256(fingerprint)
    resources = request['resources']
    with pipeline_module('runlock').exclusive(out):
        status = open_output(out, fingerprint, resume)
        if status == 'complete':
            # A finished output is accepted only after the same checks as verify: every part, sidecar, quarantine
            # list and the report, against the hashes the manifest chain binds.
            try:
                verified = verify(out)
            except ConversionError as exc:
                require(resume, f'the finished output no longer verifies ({exc}); rerun with --resume to redo the '
                                'damaged parts, or use a new outputs.root')
                (out / CHECKPOINT / 'complete.json').unlink()
                (out / MANIFEST).unlink(missing_ok=True)
                status = 'resume'
            else:
                return {'status': 'already_complete', 'output': str(out),
                        'manifest_sha256': verified['manifest_sha256'], 'total_docs': verified['documents']}
        protect_raw_directory(out)
        state_path = out / CHECKPOINT / 'state.json'
        state = b2.read_json(state_path) if status == 'resume' else {'fingerprint': fingerprint, 'attempts': []}
        state['attempts'].append({'request_sha256': request_sha, 'resources': resources, 'resume': status == 'resume',
                                  'started_unix': int(time.time())})
        atomic_json(state_path, state)
        plan_path = out / CHECKPOINT / 'plan.json'
        previous = b2.read_json(plan_path) if plan_path.is_file() else None
        plan = build_plan(request, registry, assets_root, previous, max_line_bytes)
        if previous is not None:
            require(comparable_plan(previous) == comparable_plan(plan), 'cannot resume: the plan changed')
        atomic_json(plan_path, plan)
        good = committed_parts(out, plan, fingerprint_sha)
        workers = resources['workers']
        memory = resources['memory_limit_mib'] * MIB
        task_settings = {'batch_rows': resources['batch_rows'], 'read_buffer_bytes': read_buffer_bytes,
                         'row_group_rows': row_group_rows, 'row_group_bytes': row_group_bytes,
                         'max_line_bytes': max_line_bytes,
                         'memory_limit_bytes': memory if workers == 1 else memory // workers,
                         'parent_pid': os.getpid()}
        tasks = unit_tasks(out, plan, registry, good, task_settings, fingerprint_sha)
        converting = time.perf_counter()
        results = execute(tasks, workers)
        elapsed = max(time.perf_counter() - converting, 1e-9)
        records, summary = account(out, plan, registry, max_quarantine_fraction)
        rows_this_attempt = sum(r['rows_read'] for r in results)
        text_this_attempt = sum(r['text_utf8_bytes'] for r in results)
        worker_peaks = [r['peak_rss_bytes'] for r in results if r['peak_rss_bytes'] is not None]
        import pyarrow as pa
        report = {
            'schema_version': SCHEMA_VERSION, 'workstream': 'prd4', 'run_id': request['run_id'], 'mode': mode,
            'candidate_only': True, 'production_ready': False, 'cleaned': False, 'unicode_normalization': 'NFC',
            'execution_request_sha256': request_sha, 'registry_sha256': registry_sha,
            'implementation_revision': implementation_revision, 'code_sha256': fingerprint['code_sha256'],
            'fingerprint_sha256': fingerprint_sha, 'doc_id_scheme': DOC_ID_SCHEME, 'columns': list(OUTPUT_COLUMNS),
            'writer': {'pyarrow': pa.__version__, 'compression': 'zstd', 'row_group_rows': row_group_rows,
                       'row_group_bytes': row_group_bytes},
            'resources': resources, 'read_buffer_bytes': read_buffer_bytes,
            'memory_guard': 'peak RSS per process' if resource is not None else 'unavailable on this platform',
            'attempts': len(state['attempts']), 'resumed': status == 'resume',
            'parts_reused': len(good), 'units_run': len(tasks), **summary,
            'performance': {
                'scope': 'this invocation: conversion only (excludes planning hashes and finalization)',
                'rows_read': rows_this_attempt, 'elapsed_seconds': elapsed,
                'rows_per_second': rows_this_attempt / elapsed,
                'text_mib_per_second': text_this_attempt / elapsed / MIB,
                'wall_seconds_total': time.perf_counter() - started,
                'peak_rss_main_bytes': peak_rss_bytes(), 'peak_rss_worker_bytes': max(worker_peaks, default=None),
                'peak_rss_children_bytes': peak_rss_bytes(children=True)}}
        manifest = publish(out, records, summary, report, request_sha, implementation_revision)
        atomic_json(out / CHECKPOINT / 'complete.json', {'manifest_sha256': b2.sha256(out / MANIFEST),
                                                         'fingerprint_sha256': fingerprint_sha})
    return {'status': 'complete', 'output': str(out), 'manifest_sha256': b2.sha256(out / MANIFEST),
            'total_docs': manifest['total_docs'], 'parts': summary['parts'], 'quarantined': summary['quarantined'],
            'resumed': status == 'resume', 'parts_reused': len(good)}


# ---------------------------------------------------------------- verification


def checked_file(out, entry, what):
    """A file entry of the provenance index, present with its recorded size and SHA-256."""
    path = out / safe_relative(entry['path'], what)
    require(path.is_file() and path.stat().st_size == entry['bytes'] and b2.sha256(path) == entry['sha256'],
            f"{entry['path']}: {what} missing, or its size or SHA-256 mismatch")
    return path


def verify(out):
    """Re-check a finished output from its files alone; ConversionError names the first failure.

    Checks the manifest chain (manifest -> provenance index -> report, parts, sidecars, quarantine lists), the
    Parquet schema and values, doc_id derivation, and that every planned input row is either a document or a
    quarantined row exactly once."""
    try:
        return _verify(Path(out))
    except ConversionError:
        raise
    except Exception as exc:  # a deleted or malformed file: name it, never document text
        raise ConversionError(f'verification failed: {type(exc).__name__}: {exc}') from None


def _verify(out):
    import jsonschema
    import pyarrow as pa
    import pyarrow.parquet as pq
    manifest = b2.read_json(out / MANIFEST)
    jsonschema.validate(manifest, b2.read_json(MANIFEST_SCHEMA))
    index_ref = manifest['document_provenance']
    require(b2.sha256(out / index_ref['path']) == index_ref['sha256'], 'provenance index hash mismatch')
    index = b2.read_json(out / index_ref['path'])
    report_path = out / index['report']['path']
    require(report_path.is_file() and b2.sha256(report_path) == index['report']['sha256'],
            'conversion report missing or changed')
    report = b2.read_json(report_path)
    data_parts = [p for p in index['parts'] if p['data']]
    require([(p['data']['path'], p['rows'], p['data']['bytes'], p['data']['sha256']) for p in data_parts]
            == [(s['path'], s['rows'], s['bytes'], s['sha256']) for s in manifest['shards']],
            'provenance index and manifest list different parts')
    present = {p.relative_to(out).as_posix() for p in (out / SPLIT).rglob('*.parquet')} if (out / SPLIT).is_dir() else set()
    require(present == {s['path'] for s in manifest['shards']}, 'the data tree holds Parquet files outside the manifest')
    columns = list(OUTPUT_COLUMNS)
    total = quarantined_total = input_total = 0
    last_ordinal, last_position = {}, {}
    for entry in index['parts']:
        start, end = entry['row_positions']
        key = (entry['pack_id'], entry['asset_path'])
        require(0 <= start < end and start >= last_position.get(key, 0),
                f"{entry['part']}: planned row ranges overlap or are out of order")
        last_position[key] = end
        input_total += end - start
        require(entry['rows'] + entry['quarantined'] == end - start,
                f"{entry['part']}: documents plus quarantined rows do not cover its planned rows")
        routed = entry['row_ordinal_field'] is not None
        quarantine_positions, quarantine_ordinals = [], []
        if entry['quarantined']:
            require(entry['quarantine'] is not None and entry['quarantine']['rows'] == entry['quarantined'],
                    f"{entry['part']}: quarantine evidence missing")
            path = checked_file(out, entry['quarantine'], 'quarantine list')
            with path.open(encoding='utf-8') as stream:
                for line in stream:
                    record = json.loads(line)
                    require(set(record) == {'row_position', 'upstream_row_ordinal', 'reason', 'detail'},
                            f"{entry['part']}: unexpected quarantine record fields")
                    quarantine_positions.append(record['row_position'])
                    if record['upstream_row_ordinal'] is not None:
                        quarantine_ordinals.append(record['upstream_row_ordinal'])
            require(len(quarantine_positions) == entry['quarantined']
                    and quarantine_positions == sorted(set(quarantine_positions))
                    and all(start <= p < end for p in quarantine_positions),
                    f"{entry['part']}: quarantined row positions are not unique rows of the part")
        else:
            require(entry['quarantine'] is None, f"{entry['part']}: quarantine entry without quarantined rows")
        kept_ordinals = []
        if entry['rows']:
            shard = entry['data']
            path = PurePosixPath(safe_relative(shard['path'], 'manifest part'))
            require(len(path.parts) == 3 and path.parts[0] == SPLIT and path.parts[1] == entry['pack_id']
                    and shard['path'] == entry['part'], f"{shard['path']}: layout must be <split>/<pack>/<file>")
            file = checked_file(out, shard, 'part')
            doc_ids = []
            with pq.ParquetFile(file) as pf:
                require(pf.schema_arrow.names == columns and all(pa.types.is_string(f.type) for f in pf.schema_arrow),
                        f"{shard['path']}: schema mismatch")
                require(pf.metadata.num_rows == entry['rows'], f"{shard['path']}: row count mismatch")
                for batch in pf.iter_batches(columns=list(COLUMNS)):
                    require(all(batch.column(i).null_count == 0 for i in range(batch.num_columns)),
                            f"{shard['path']}: null values in a required column")
                    require(set(batch.column(1).to_pylist()) == {entry['pack_id']}, f"{shard['path']}: pack_id column")
                    require(set(batch.column(3).to_pylist()) == {entry['lang_label']}
                            and entry['lang_label'] in set(production_lang_labels().values()),
                            f"{shard['path']}: lang_label is not the part's production label")
                    doc_ids.extend(batch.column(0).to_pylist())
            require(len(set(doc_ids)) == len(doc_ids), f"{shard['path']}: duplicate doc_id")
            sidecar = entry['sidecar']
            require(sidecar is not None and sidecar['rows'] == entry['rows'], f"{shard['path']}: sidecar hash or rows mismatch")
            try:
                sidecar_path = checked_file(out, sidecar, 'sidecar')
            except ConversionError:
                raise ConversionError(f"{shard['path']}: sidecar hash or rows mismatch") from None
            id_source = {'source_id': entry['source_id'], 'revision': entry['revision'],
                         'upstream_split': entry['upstream_split'], 'pack_id': entry['pack_id'],
                         'upstream_asset_path': entry['upstream_asset_path']}
            with sidecar_path.open(encoding='utf-8') as stream:
                for doc_id, line in zip(doc_ids, stream, strict=True):
                    record = json.loads(line)
                    ordinal = record['upstream_row_ordinal']
                    require(record['doc_id'] == doc_id and type(ordinal) is int and ordinal >= 0,
                            f"{shard['path']}: sidecar order or ordinal mismatch")
                    require(b2.doc_id(id_source, entry['asset_sha256'], ordinal) == doc_id,
                            f"{shard['path']}: doc_id does not derive from its provenance")
                    kept_ordinals.append(ordinal)
        else:
            require(entry['data'] is None and entry['sidecar'] is None,
                    f"{entry['part']}: files listed for a part without documents")
        require(kept_ordinals == sorted(set(kept_ordinals)), f"{entry['part']}: sidecar ordinals not increasing")
        if routed:
            ordinals = sorted(kept_ordinals + quarantine_ordinals)
            require(len(set(ordinals)) == len(ordinals), f"{entry['part']}: an upstream ordinal appears twice")
        else:
            ordinals = sorted(kept_ordinals + quarantine_positions)
            require(ordinals == list(range(start, end)),
                    f"{entry['part']}: kept and quarantined rows do not cover its planned rows exactly once")
        if ordinals:
            require(ordinals[0] > last_ordinal.get(key, -1), f"{entry['part']}: upstream ordinals overlap across parts")
            last_ordinal[key] = ordinals[-1]
        total += entry['rows']
        quarantined_total += entry['quarantined']
    require(total == manifest['total_docs'] == index['rows'] == index_ref['rows'] == report['documents'],
            'total_docs mismatch')
    require(quarantined_total == index['quarantined'] == report['quarantined']
            and input_total == index['input_rows'] == report['input_rows'], 'row accounting mismatch with the report')
    return {'status': 'PASS', 'parts': len(manifest['shards']), 'documents': total,
            'quarantined': quarantined_total, 'manifest_sha256': b2.sha256(out / MANIFEST)}


# ---------------------------------------------------------------- planning assets (metadata only)


def hub_fetch(url, token=None, limit=4 * MIB):
    headers = {'Accept': 'application/json'}
    if token:
        headers['Authorization'] = f'Bearer {token}'
    with urlopen(Request(url, headers=headers), timeout=30) as response:
        raw = response.read(limit + 1)
        require(len(raw) <= limit, 'Hub metadata response exceeds its byte limit')
        return raw, response.headers.get('Link', '')


def plan_assets(*, hub_id=None, revision=None, prefix='', suffixes=('.parquet',), local=None,
                authenticated=False, fetch=hub_fetch):
    """The assets of one source at a pinned revision, ready for an execution request's sources[].assets.

    Remote: the Hub tree listing (metadata only; no document bytes). An LFS file's oid is the SHA-256 of its
    content; a file outside LFS has no SHA-256 there and stays unresolved until acquired and hashed.
    Local: every matching file under a folder, hashed, with Parquet footer rows."""
    suffixes = tuple(suffixes)
    if local is not None:
        root = Path(local).resolve()
        require(root.is_dir(), 'local asset folder missing')
        assets = []
        for path in sorted(p for p in root.rglob('*') if p.is_file() and p.name.endswith(suffixes)):
            relative = path.relative_to(root).as_posix()
            detail = {'path': relative, 'sha256': b2.sha256(path), 'size': path.stat().st_size,
                      'sha256_source': 'local file'}
            if relative.endswith('.parquet'):
                import pyarrow.parquet as pq
                with pq.ParquetFile(path) as pf:
                    detail.update(rows=pf.metadata.num_rows, row_groups=pf.metadata.num_row_groups)
            assets.append(detail)
        return {'assets': [{'path': a['path'], 'sha256': a['sha256']} for a in assets], 'asset_details': assets,
                'unresolved': [], 'total_bytes': sum(a['size'] for a in assets)}
    require(isinstance(hub_id, str) and re.fullmatch(r'[\w.-]+/[\w.-]+', hub_id), 'invalid Hub dataset id')
    require(isinstance(revision, str) and re.fullmatch(r'[0-9a-f]{40}', revision), 'immutable 40-hex revision required')
    if prefix:
        safe_relative(prefix.rstrip('/'), 'prefix')
    reason = pretraining_blocker({'source_id': hub_id})
    require(reason is None, f'{hub_id}: {reason}')
    token = adapters.hub_token() if authenticated else None
    url = (f'https://huggingface.co/api/datasets/{hub_id}/tree/{revision}/{quote(prefix.rstrip("/"), safe="/")}'
           '?recursive=true')
    details, unresolved, pages = [], [], 0
    while url:
        pages += 1
        require(pages <= 1000, 'Hub tree listing exceeds 1000 pages')
        raw, link = fetch(url, token)
        for entry in json.loads(raw):
            path = entry.get('path', '')
            if entry.get('type') != 'file' or not path.endswith(suffixes):
                continue
            safe_relative(path, 'Hub asset')
            lfs = entry.get('lfs') or {}
            sha = lfs.get('oid') if isinstance(lfs.get('oid'), str) and re.fullmatch(r'[0-9a-f]{64}', lfs['oid']) else None
            details.append({'path': path, 'sha256': sha, 'size': entry.get('size'),
                            'sha256_source': 'hub lfs oid' if sha else None})
            if sha is None:
                unresolved.append(path)
        match = re.search(r'<([^>]+)>;\s*rel="next"', link or '')
        url = match.group(1) if match else None
        if url:
            require(url.startswith('https://huggingface.co/api/datasets/'), 'unexpected Hub pagination link')
    details.sort(key=lambda d: d['path'])
    return {'source_id': hub_id, 'revision': revision,
            'assets': [{'path': d['path'], 'sha256': d['sha256']} for d in details],
            'asset_details': details, 'unresolved': sorted(unresolved),
            'total_bytes': sum(d['size'] or 0 for d in details)}


# ---------------------------------------------------------------- acquisition


def acquire(request_path, registry_path, assets_root, *, assessment=None, decisions=None,
            decisions_sha256=None, evidence_root=None, allow_candidate_test=False, chunk_bytes=8 * MIB):
    """Download each pinned asset with bounded range reads, verify its SHA-256 and move it into place.

    Resumable per asset: an asset already staged with its pinned hash is kept; any other existing file is refused.
    The request's transfer_limit_bytes bounds the whole call."""
    import jsonschema

    request, request_sha = load_request(request_path)
    registry, registry_sha = load_registry(registry_path)
    mode = check_sources(request, registry, allow_candidate_test=allow_candidate_test)
    require(mode != 'fixture', 'fixture sources are local; nothing to acquire')
    require(all((assessment, decisions, decisions_sha256, evidence_root)),
            'bulk acquisition requires current readiness assessment, decision pin and evidence')
    require(registry_sha == (request.get('source_registry') or {}).get('sha256'),
            'acquisition registry differs from readiness request')
    try:
        preflight = readiness_gate.validate_files(request_path, assessment, decisions, decisions_sha256,
                                                  evidence_root, 'acquisition')
    except readiness_gate.GateError as exc:
        raise ConversionError(f'acquisition preflight blocked: {exc}') from None
    except (OSError, ValueError, TypeError, KeyError, jsonschema.ValidationError) as exc:
        raise ConversionError(f'acquisition preflight input unavailable or malformed ({type(exc).__name__})') from None
    require(preflight['execution_request_sha256'] == request_sha, 'acquisition request changed during preflight')
    assets_root = Path(assets_root).resolve()
    protect_raw_directory(assets_root)
    budget = adapters.TransferBudget(request['resources']['transfer_limit_bytes'])
    results = []
    for source in request['sources']:
        entry = registry[source['pack_id']]
        token = adapters.hub_token() if entry.get('authenticated_read') else None
        for pin in source['assets']:
            target = asset_file(assets_root, source['pack_id'], pin['path'])
            if target.exists():
                require(target.is_file() and b2.sha256(target) == pin['sha256'],
                        f"{pin['path']}: a different file is already staged; remove it to acquire again")
                results.append({'path': pin['path'], 'status': 'already_staged', 'bytes_read': 0})
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name('.' + target.name + '.part')
            digest = hashlib.sha256()
            try:
                url = adapters.hub_url(source['source_id'], source['revision'], pin['path'])
                with adapters.RangeFile(url, budget.limit - budget.reserved, budget, token=token) as raw, \
                        temporary.open('wb') as sink:
                    raw.seek(0)
                    while raw.position < raw.size:
                        chunk = raw.read(min(chunk_bytes, raw.size - raw.position))
                        require(chunk, 'remote read ended early')
                        digest.update(chunk)
                        sink.write(chunk)
                    transferred = raw.transferred
                require(digest.hexdigest() == pin['sha256'], f"{pin['path']}: downloaded SHA-256 differs from its pin")
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
            results.append({'path': pin['path'], 'status': 'acquired', 'bytes_read': transferred})
    report = {'execution_request_sha256': request_sha, 'mode': mode, 'assets': results,
              'remote_bytes_reserved': budget.reserved, 'transfer_limit_bytes': budget.limit,
              'note': 'Raw upstream assets: local only, never for Git.'}
    b2.write_json(assets_root / f'acquisition-{request_sha[:12]}-{int(time.time())}.json', report)
    return report


# ---------------------------------------------------------------- command line


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('plan', help='list assets with size and SHA-256 (metadata only)')
    p.add_argument('--hub-id')
    p.add_argument('--revision')
    p.add_argument('--prefix', default='')
    p.add_argument('--suffix', action='append', default=None)
    p.add_argument('--local', type=Path)
    p.add_argument('--authenticated', action='store_true')
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('acquire', help='download pinned assets into a local staging root')
    p.add_argument('--request', type=Path, required=True)
    p.add_argument('--registry', type=Path, required=True)
    p.add_argument('--assets-root', type=Path, required=True)
    p.add_argument('--allow-candidate-test', action='store_true')
    p.add_argument('--assessment', type=Path, required=True)
    p.add_argument('--decisions', type=Path, required=True)
    p.add_argument('--decisions-sha256', required=True)
    p.add_argument('--evidence-root', type=Path, required=True)
    p = sub.add_parser('run', help='convert staged assets into pipeline Parquet')
    p.add_argument('--request', type=Path, required=True)
    p.add_argument('--registry', type=Path, required=True)
    p.add_argument('--assets-root', type=Path, required=True)
    p.add_argument('--implementation-revision', required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--allow-fixture', action='store_true')
    mode.add_argument('--allow-candidate-test', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--row-group-rows', type=int, default=DEFAULT_ROW_GROUP_ROWS)
    p.add_argument('--row-group-mib', type=int, default=DEFAULT_ROW_GROUP_BYTES // MIB)
    p.add_argument('--read-buffer-mib', type=int, default=0,
                   help='0: pre-buffer each row group (pyarrow default); N: stream column chunks through N MiB')
    p.add_argument('--max-quarantine-fraction', type=float, default=0.0)
    p = sub.add_parser('verify', help='re-check a finished output')
    p.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'plan':
            require(not args.out.exists(), 'plan output exists; use a new file')
            result = plan_assets(hub_id=args.hub_id, revision=args.revision, prefix=args.prefix,
                                 suffixes=tuple(args.suffix or ['.parquet']), local=args.local,
                                 authenticated=args.authenticated)
            b2.write_json(args.out, result)
            result = {'assets': len(result['assets']), 'unresolved': len(result['unresolved']),
                      'total_bytes': result['total_bytes'], 'output': str(args.out)}
        elif args.command == 'acquire':
            result = acquire(args.request, args.registry, args.assets_root,
                             assessment=args.assessment, decisions=args.decisions,
                             decisions_sha256=args.decisions_sha256, evidence_root=args.evidence_root,
                             allow_candidate_test=args.allow_candidate_test)
        elif args.command == 'run':
            result = run(args.request, args.registry, args.assets_root, args.implementation_revision,
                         allow_fixture=args.allow_fixture, allow_candidate_test=args.allow_candidate_test,
                         resume=args.resume, row_group_rows=args.row_group_rows,
                         row_group_bytes=args.row_group_mib * MIB, read_buffer_bytes=args.read_buffer_mib * MIB,
                         max_quarantine_fraction=args.max_quarantine_fraction)
        else:
            result = verify(args.out)
        print(json.dumps(result, indent=2, sort_keys=True))
    except (b2.OnboardingError, adapters.AdapterError, OSError, ValueError) as exc:
        parser.exit(2, f'B2 prd4: {exc}\n')
    except Exception as exc:  # runlock.Busy, worker failures: name the type, never document text
        parser.exit(2, f'B2 prd4: {type(exc).__name__}: {exc}\n')


if __name__ == '__main__':
    main()
