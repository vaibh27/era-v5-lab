"""The pipeline's clean stage: run a manifest's raw parts through a pinned clean.py, with sequential per-rule counts.

    python -I teams/01-data-a/pipeline/clean_job.py --config <run>/cfg/clean.json [--only <part> ...] [--resume]
    python -I teams/01-data-a/pipeline/clean_job.py --config <run>/cfg/clean.json --claim <claim.json> --input-root <in> --out <dir>

The config is the clean settings file (pipeline/clean.json: "clean", the path of the cleaner, and its pin "clean_sha256",
"batch_size", "unsupported_policy") with what run_pipeline.py fills in (input_root, output_root, manifest, manifest_sha256,
expected_parts, sample). The cleaner is read once: its sha256 must be the pin, and the file that was hashed is the file that
runs. The input set is the manifest, checked by clean_manifest.validate (the check --plan runs too): any number of parts,
as long as they match expected_parts.

Streaming (--claim). A streaming worker cleans ONE part that need not be in the run's manifest: the run of record's
cfg/clean.json pins a sample manifest, and a production part is not in it. --claim names a JSON file, {"schema":
"part-claim-v1", "part": "<train|heldout>/<pack>/<file>.parquet", "sha256", "bytes", "rows"}, and the claimed part is the
input set in place of the manifest: the manifest is not read, and the part is checked against the claim (its bytes and sha256
before anything is written, its row count when it is read, its sha256 again after). The config is the same file in both
modes, so the job summary's config_sha256 is the same for every part. The raw part may sit at <in>/<part> or alone in <in>
(the stream's download folder). The summary records "scope": "streaming (claim)" and the claim; --claim and --only do not go
together. A claim may also carry "piece_sha256" (lowercase hex): the sha256 of a byte-range piece's own bytes as downloaded,
which the .txt converter writes (teams/04-ke2/txt_pieces/txt_to_part.py). It is kept in the recorded claim, so it reaches the
part manifest and stream_v1's done marker (TSAI on #1511). It is optional, but a claim that has the key must give 64 lowercase
hex: null, a number or a list is refused.

Workers. "workers" in the config (pipeline/clean.json, default 1) is how many parts are cleaned at once, each part by one
process; the biggest parts go first. The reports are put back in manifest order, so the output does not depend on the number
of workers or on which part finishes first. The first failure cancels the parts that have not started; the ones running
finish, so they are kept for a resume. "workers" is not part of what a resume checks: a job may continue with another number.

Text hash. "text_hash": true in the config (default false) adds two columns to every cleaned part, computed from the cleaned
text right after clean.py returns it: text_hash, the hex sha256 of the document's H1 key (dedup/h1_sha256.py h1_key:
normalize.match_key, then NFKC, casefold, whitespace runs to one space; the key the overlap stages hash), and key_words, the
number of words in that key (0: the key is empty). Two documents are exact copies (rule H1) exactly when their text_hash
values are equal, so the dedup stage can find them from these columns without reading text. clean.py and normalize.py are
unchanged. With the setting off the parts are as before; it is part of what a resume checks.

MinHash signatures (R2). "minhash": true, or {"hashes": 128, "seed": 20261122, "k": 5} (the defaults), writes one
signature file set per cleaned part under <output>/minhash/<part without .parquet> (dedup/part_signature.py), from the
cleaned text of every kept document in the same pass, after the part is published and before its report. Its record goes
into the part's report under "minhash", and a resume re-checks it. dedup/global_dedup.py reads only these files to write one
drop list of exact and near duplicates, so no cleaned text is read again and no shard is rewritten. Off (the default), the
job writes what it always wrote. It is part of what a resume checks.

Columns that come through. A cleaned part has the columns of its input part, in the same order, with the same values: only
text changes (and text_hash and key_words are added when on). So a url or source column in the input is in the output, row for
row, nulls and empty strings as they were. "required_columns" in the config (a list of column names, default none) makes that
a rule: corpus-v2 sets ["url", "source"] (TSAI, 29 Nov: staging keeps url and source in the parts), and the job then stops,
before it writes anything, when a part it is going to clean lacks one of them, naming the parts and the columns. Without the
key a part may lack them, as corpus-v1's did (dedup rule 2 then treats the url as unknown). The job checks that the columns
are there, not their values: a document with no url has a null url in the staged part (an empty string ranks the same; not a blank one, which ranks as known), never the
placeholder text "not in source data", which dedup's rank_key counts as a known url (dedup/tests/test_missing_url.py); that text
is written by the attribution table builder into its own rows. doc_id, text, pack_id and
lang_label are always required. The setting is part of what a resume checks when it is given.

Drop reasons. A cleaner may expose an optional DROP_REASONS object (a `counts` dict of reason -> documents, a `quarantined`
count, and `reset()`). The job resets it when a part starts and copies what it counted into that part's report as
"drop_reasons" and "quarantined", and the job summary adds the parts up. The reasons are names, never text. The part is
the boundary: a cleaner's own failure limits (the candidate cleaner stops a part when 20 documents and 5% of it are
quarantined) count the documents of one part, however the parts are spread over workers. A ledger with `entries` (dicts with
doc_id, reason, chars, quarantined) also puts the first 20 quarantined documents into the part's report as
"quarantine_samples". Everything is in the report, which is written to disk by the job, so it does not depend on worker
memory or on any environment variable. A cleaner without
DROP_REASONS (the pinned spec v1.1 clean.py) gets reports exactly as before. When a cleaner error stops the part, its
failure.json holds the reasons counted so far.

Offline. Writes exclusively beneath ./out/. Train and heldout stay separate. No source text is printed or added to
reports. The original clean.clean() and _run() execute; factories are wrapped only for counting. F2 is not part of this
job. A pack the cleaner has no rules for is copied through with the status unsupported_passthrough, under the policy
"passthrough_with_explicit_status". Under "refuse" (pipeline/clean.json, from cleaner v1.3) the job stops before it writes anything
when a part's pack is not in the cleaner's table (clean._FAMILY), and names the packs.

Resume. A part is finished when its report exists: the part is written first, the report last. An interrupted or failed
job leaves job_state.json (what it was started with) and the parts it finished. Run it again with "resume": true in the
config (or --resume): parts whose part and report still verify are kept, a part that was being written is redone, and
job_summary.json is built from all the reports. It stops, changing nothing, when the job was started with another
clean.py, job script, manifest or part selection, or when a finished part does not verify; it names each such part and the
two files to delete before the next run. A finished job (job_summary.json) is never resumed or overwritten.
"""
import sys
sys.dont_write_bytecode = True

import argparse
import bisect
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
from functools import cache
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
try:
    import resource  # Unix only: peak memory for the job log
except ImportError:  # Windows: the run works, peak memory is not recorded
    resource = None
import time
import types
import zlib
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import pyarrow as pa
import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))  # python -I does not put the script's folder on sys.path
import arrowtools as at  # noqa: E402  V7-PA-001: the shared decoded-byte read policy (iter_sized)
import clean_manifest

POLICIES = ('passthrough_with_explicit_status', 'refuse')  # what to do with a pack the cleaner does not know
REQUIRED = ('clean', 'clean_sha256', 'manifest', 'manifest_sha256', 'expected_parts', 'batch_size', 'unsupported_policy', 'audit_samples')
CLAIM_SCHEMA = 'part-claim-v1'  # --claim: one streamed part, checked in place of the manifest
CLAIM_SCOPE = 'streaming (claim)'
CLAIM_EXTRA = ('hub_id', 'revision', 'settings', 'source_rows', 'filtered_rows', 'repeated_rows', 'too_long_rows')  # optional claim keys kept as they are
HASH_FIELDS = (pa.field('text_hash', pa.string()), pa.field('key_words', pa.int32()))  # added with "text_hash": true
clean = None  # the cleaner module, set by load_clean()


class JobError(Exception):
    pass


def load_clean(path, pin):
    """The cleaner at `path` as the module `clean`, once its sha256 is `pin`. The bytes that are hashed are the bytes that
    run. The module is not registered in sys.modules, so nothing else in the process sees it."""
    global clean
    path = Path(path)
    if not path.is_file():
        raise JobError(f'the cleaner {path} is not there')
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != pin:
        raise JobError(f'clean.py differs from the pin: {path} has sha256 {hashlib.sha256(source).hexdigest()[:12]}…, '
                       f'the config pins {pin[:12]}…')
    module = types.ModuleType('clean')
    module.__file__ = str(path)
    exec(compile(source, str(path), 'exec'), module.__dict__)
    clean = module
    return module


def drop_ledger():
    """The cleaner's optional DROP_REASONS object, or None (the pinned clean.py has none)."""
    return getattr(clean, 'DROP_REASONS', None)


QUARANTINE_SAMPLES = 20  # quarantined documents named in a part's report; the count of them is exact


def ledger_counts(ledger):
    """What a part's report records of the ledger: {'drop_reasons': {reason: documents}, 'quarantined': n}, and, when the
    ledger names the documents it quarantined, the first few as 'quarantine_samples' (doc_id, reason, chars: never text)."""
    result = {'drop_reasons': dict(sorted(ledger.counts.items())), 'quarantined': int(getattr(ledger, 'quarantined', 0))}
    named = [{k: e.get(k) for k in ('doc_id', 'reason', 'chars')} for e in getattr(ledger, 'entries', ()) if e.get('quarantined')]
    if named:
        result['quarantine_samples'] = named[:QUARANTINE_SAMPLES]
    return result

def refuse_unknown_packs(shards):
    """Policy 'refuse': stop, before anything is written, when a part's pack is not in the cleaner's table (clean._FAMILY, the table
    clean() itself checks from cleaner v1.3). Names every such pack and how many parts it has."""
    unknown = {}
    for shard in shards:
        if shard['pack_id'] not in clean._FAMILY:
            unknown.setdefault(shard['pack_id'], []).append(shard['path'])
    if unknown:
        raise JobError(f"{len(unknown)} pack(s) of the manifest are not in the cleaner's table ({clean.__file__}): "
                       + '; '.join(f'{pack} ({len(parts)} part(s))' for pack, parts in sorted(unknown.items()))
                       + ". Register them in the cleaner and pin its new sha256, or take them out of the manifest.")
    # a pack in the table must also run the shared cards (audit V2, PA-001); a cleaner without the check is an older one
    bare = set(getattr(clean, 'packs_missing_required_rules', lambda packs: [])({shard['pack_id'] for shard in shards}))
    if bare:
        raise JobError(f"{len(bare)} pack(s) of the manifest are in the cleaner's table ({clean.__file__}) but run none of its shared rules "
                       f"({', '.join(clean.REQUIRED_SHARED_RULES)}): {', '.join(sorted(bare))}. Scope them in the cleaner and pin its new sha256.")


@cache
def h1_tools():
    """(h1_key, NORMALIZE_ID) from dedup/h1_sha256.py, the H1 key the overlap stages hash. Loaded only when "text_hash" is
    on, so a job without it imports nothing more than before."""
    sys.path.insert(0, str(HERE.parent / 'dedup'))
    from h1_sha256 import NORMALIZE_ID, h1_key
    return h1_key, NORMALIZE_ID


def minhash_tools():
    """dedup/part_signature.py, loaded only when "minhash" is on."""
    sys.path.insert(0, str(HERE.parent / 'dedup'))
    import part_signature
    return part_signature


def text_hash_spec():
    """What the text_hash and key_words columns hold: recorded in the job's fingerprint and summary when they are written."""
    return {'columns': [f.name for f in HASH_FIELDS], 'hash': 'sha256 of the UTF-8 H1 key, hex',
            'key': 'h1_key of dedup/h1_sha256.py: normalize.match_key, then NFKC, casefold, whitespace runs to one space',
            'normalize_id': h1_tools()[1]}


def hash_columns(text):
    """(text_hash, key_words) of one cleaned text."""
    key = h1_tools()[0](text)
    return hashlib.sha256(key.encode('utf-8')).hexdigest(), len(key.split(' ')) if key else 0


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def peak_rss_mib():
    if resource is None:
        return None
    # the largest of this process and of its finished worker processes (the peak of one process, not their sum)
    rss = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    unit = 1024 * 1024 if sys.platform == 'darwin' else 1024
    return round(rss / unit, 3)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def safe_path(value):
    try:
        return clean_manifest.part_path(value)
    except clean_manifest.ManifestError as exc:
        raise JobError(str(exc)) from None


def output_folder(value):
    allowed = (Path.cwd() / 'out').resolve()
    path = Path(value).resolve()
    if path == allowed or not path.is_relative_to(allowed):
        raise JobError('output must be a named subfolder of ./out/')
    return path


def manifest(config, only=()):
    """The input set: the manifest, once it is the pinned file and matches expected_parts (clean_manifest.validate, the
    check --plan runs too) and holds every part in `only`."""
    try:
        return clean_manifest.validate(REPO / config['manifest'], config['manifest_sha256'], config['expected_parts'], only)
    except clean_manifest.ManifestError as exc:
        raise JobError(str(exc)) from None


def claimed(path):
    """(input set, claim) of a streamed part: --claim's one part, in the manifest's shape; JobError when the claim is not a
    part-claim-v1 object with a split/pack/file part, whole-number rows and bytes, and a hex sha256."""
    try:
        claim = read_json(path)
    except (OSError, ValueError):
        raise JobError(f'the claim {path} cannot be read as JSON') from None
    if not isinstance(claim, dict) or claim.get('schema') != CLAIM_SCHEMA:
        raise JobError(f'the claim {path} is not a {CLAIM_SCHEMA} object')
    p = safe_path(claim.get('part'))
    rows, size, sha = claim.get('rows'), claim.get('bytes'), claim.get('sha256')
    if not (type(rows) is int and rows >= 0 and type(size) is int and size > 0 and isinstance(sha, str) and len(sha) == 64
            and all(c in '0123456789abcdef' for c in sha)):
        raise JobError(f'the claim {path} needs whole-number rows and bytes and a lowercase hex sha256')
    has_piece = 'piece_sha256' in claim  # a .txt piece's own bytes as downloaded (teams/04-ke2/txt_pieces, TSAI on #1511)
    piece = claim.get('piece_sha256')  # optional; when the key is there, it must be 64 lowercase hex (null and lists too)
    if has_piece and not (isinstance(piece, str) and len(piece) == 64 and all(c in '0123456789abcdef' for c in piece)):
        raise JobError(f'the claim {path} has a piece_sha256 that is not a lowercase hex sha256')
    shard = {'path': p.as_posix(), 'split': p.parts[0], 'pack_id': p.parts[1], 'rows': rows, 'bytes': size, 'sha256': sha}
    kept = {k: claim[k] for k in ('schema', 'part', 'sha256', 'bytes', 'rows')}
    for k in CLAIM_EXTRA:  # the converter's source revision, extraction settings and filter counters (PA-005)
        if k in claim:
            kept[k] = claim[k]
    if has_piece:
        kept['piece_sha256'] = piece  # recorded with the claim, so it reaches the part manifest and the done marker
    return {'name': f'claim {p.as_posix()}', 'shards': [shard], 'total_docs': rows}, kept


def resolve_input(root, shard, hashes, alone=False):
    p = safe_path(shard['path'])
    # Official layout split/pack/part, or the user's organized pack/split/part.
    candidates = [root / p, root / p.parts[1] / p.parts[0] / p.parts[2]]
    if alone:  # a claimed part may also sit alone in root, as the stream downloads it
        candidates += [root / p.name, *sorted(root.glob('*.parquet'))]
    for folder in (root / p.parts[0] / p.parts[1], root / p.parts[1] / p.parts[0]):
        candidates.extend(sorted(folder.glob('*.parquet')))
    for candidate in dict.fromkeys(candidates):
        if not candidate.is_file() or candidate.stat().st_size != shard['bytes']:
            continue
        if candidate not in hashes:
            hashes[candidate] = digest(candidate)
        if hashes[candidate] == shard['sha256']:
            return candidate
    raise JobError('missing or checksum-mismatched sample part: ' + shard['path'])


STATE = 'job_state.json'


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def open_output(output, fingerprint, resume):
    """(state, resumed) for the output folder; nothing is written or deleted here.

    No folder (or an empty one): a new job. A folder with job_summary.json is a finished job: never touched. Otherwise it
    must hold this runner's job_state.json, and `resume` must be set, and the job must have been started with the same
    clean.py, runner, manifest and parts."""
    if not output.exists() or not any(output.iterdir()):
        return {'fingerprint': fingerprint, 'attempts': []}, False
    if (output / 'job_summary.json').exists():
        raise JobError('output folder holds a finished job; choose a fresh ./out/<job>/')
    if not (output / STATE).is_file():
        raise JobError('output folder already exists and is not an interrupted job (no ' + STATE + '); choose a fresh ./out/<job>/')
    if not resume:
        raise JobError('output folder holds an interrupted job: set "resume": true in the config (or pass --resume) to '
                       'continue it, or choose a fresh ./out/<job>/')
    state = read_json(output / STATE)
    started = state.get('fingerprint') if isinstance(state, dict) else None
    if started != fingerprint:
        either = fingerprint.keys() | (started.keys() if isinstance(started, dict) else set())  # text_hash is there only when on
        keys = sorted(k for k in either if not isinstance(started, dict) or started.get(k) != fingerprint.get(k))
        raise JobError('cannot resume: the job was started with another ' + ', '.join(keys) + '; choose a fresh ./out/<job>/')
    if not isinstance(state.get('attempts'), list):
        raise JobError('cannot resume: ' + STATE + ' has no attempts list')
    return state, True


def verify_part(output, shard, supported, audit_samples=0, minhash=None):
    """Why a finished part (its part and its report both exist) does not verify, or None. Cheap checks first, then the
    sha256 of the part, which the report recorded when the part was published."""
    relative = shard['path']
    destination, report_path = output / relative, output / 'reports' / (relative + '.json')
    try:
        report = read_json(report_path)
    except (OSError, ValueError):
        return 'its report cannot be read as JSON', None
    if not isinstance(report, dict):
        return 'its report is not a JSON object', None
    expected = {'part': relative, 'pack_id': shard['pack_id'], 'split': shard['split'], 'input_sha256': shard['sha256'],
                'input_rows': shard['rows'], 'status': 'cleaned' if supported else 'unsupported_passthrough', 'errors': 0}
    for key, value in expected.items():
        if report.get(key) != value:
            return f'its report says {key} = {report.get(key)!r}, the job expects {value!r}', None
    actions = report.get('actions')
    if not isinstance(actions, dict) or not isinstance(report.get('output_rows'), int) or not isinstance(report.get('rule_counts'), dict) \
            or sum(actions.values()) != report['input_rows'] or report['output_rows'] + actions.get('drop', 0) != report['input_rows']:
        return 'its report does not add up (actions, output_rows, input_rows)', None
    try:
        rows = pq.ParquetFile(destination).metadata.num_rows
    except Exception as exc:
        return f'the part cannot be read as Parquet ({type(exc).__name__})', None
    if rows != report['output_rows']:
        return f'the part has {rows} rows, its report says {report["output_rows"]}', None
    if audit_samples and not (output / 'audit' / (relative + '.json')).is_file():
        return f'its audit file audit/{relative}.json is missing', None
    if digest(destination) != report.get('output_sha256'):
        return 'the part has another sha256 than its report records', None
    if minhash:
        record = minhash_tools().verify(output / 'minhash', relative, minhash)
        if record is None or record.get('cleaned_part_sha256') != report['output_sha256'] \
                or record.get('documents') != report['output_rows'] or report.get('minhash', {}).get('files') != record.get('files'):
            return 'its MinHash signature files are missing or do not match the part', None
    return None, report


def shown(path):
    """The path as the person who has to delete it types it: relative to where the job runs."""
    try:
        return path.relative_to(Path.cwd()).as_posix()
    except ValueError:
        return str(path)


def plan_resume(output, shards, audit_samples=0, minhash=None):
    """({part path: its report} for the parts to keep, [paths to delete before redoing the others]).

    Every part is looked at before anything is changed, and a finished part that does not verify stops the job
    naming the part and the two files to delete."""
    kept, cleanup, problems = {}, [], []
    for shard in shards:
        relative = shard['path']
        destination, report_path = output / relative, output / 'reports' / (relative + '.json')
        leftovers = [destination.with_name(destination.name + '.tmp'), report_path.with_name(report_path.name + '.tmp')]
        cleanup += [p for p in leftovers if p.exists()]
        if destination.is_file() and report_path.is_file():
            why, report = verify_part(output, shard, shard['pack_id'] in clean._FAMILY, audit_samples, minhash)
            if why:
                problems.append(f'{relative}: {why} (delete {shown(destination)} and '
                                f'{shown(report_path)} to redo it)')
            else:
                kept[relative] = report
        elif report_path.exists():
            problems.append(f'{relative}: a report without its part (delete {shown(report_path)} to redo it)')
        elif destination.exists():  # published, but the report was never written: not a finished part
            cleanup.append(destination)
        if minhash and relative not in kept:  # signature files of a part that is redone are written again
            stem = minhash_tools().stem_of(output / 'minhash', relative)
            cleanup += [p for p in stem.parent.glob(stem.name + '.*') if p.is_file()]
    if minhash:  # spool files of workers killed mid-part (only this job's workers write there; none run yet)
        cleanup += sorted(p for p in (output / 'minhash' / '.spool').glob('sig-*') if p.is_file())
    if problems:
        more = f' (and {len(problems) - 5} more)' if len(problems) > 5 else ''
        raise JobError(f'cannot resume: {len(problems)} part(s) do not verify, nothing was changed. ' + '; '.join(problems[:5]) + more)
    return kept, cleanup


class RuleCounter:
    def __init__(self, audit_samples=0):
        self.counts = defaultdict(Counter)
        self.audit_samples = audit_samples  # documents to remember per rule; 0 remembers none
        self.samples = defaultdict(list)  # rule id -> up to audit_samples (key, doc_id, action, chars_before, chars_after)

    def note(self, rid, doc, action, text):
        """Remember a document this rule fixed or dropped, if it is among the audit_samples lowest keys so far. The key is a
        hash of rule id and doc_id, so the same documents are picked whatever the order of rows or parts, and after a resume."""
        doc_id = doc.get('doc_id')
        key = zlib.crc32(f'{rid}\0{doc_id}'.encode())
        picked = self.samples[rid]
        if len(picked) < self.audit_samples or key < picked[-1][0]:
            bisect.insort(picked, (key, doc_id, action, len(doc['text']), None if action == 'drop' else len(text)))
            del picked[self.audit_samples:]

    @contextmanager
    def instrument(self):
        original_run = clean._run
        original_ids = dict(clean._ID)
        wrappers = {}

        def wrap(make, rid):
            @cache
            def factory():
                rule = make()

                def counted(doc):
                    try:
                        result = rule(doc)
                        if (not isinstance(result, tuple) or len(result) != 2
                                or result[0] not in {'keep', 'fix', 'drop'} or not isinstance(result[1], str)):
                            raise JobError('invalid rule result')
                    except Exception:
                        self.counts[rid]['error'] += 1
                        raise
                    self.counts[rid][result[0]] += 1
                    if result[0] != 'keep' and self.audit_samples:  # the keep path, nearly all calls, does nothing extra
                        self.note(rid, doc, *result)
                    return result
                return counted
            return factory

        for rid, make in clean._RULE.items():
            wrapped = wrap(make, rid)
            wrappers[make] = wrapped
            clean._ID[wrapped] = rid

        def counted_run(doc, *factories):
            return original_run(doc, *(wrappers[make] for make in factories))

        clean._run = counted_run
        try:
            yield
        finally:
            clean._run = original_run
            clean._ID.clear()
            clean._ID.update(original_ids)


def applicable_rules(pack):
    return [rid for rid in clean._RULE if pack in clean.SCOPE[rid]]


def process_part(source, shard, output, batch_size, audit_samples=0, write_failure=True, text_hash=False, minhash=None):
    """Clean one part and write it with its report. A cleaner error raises a JobError whose `failure` is the record for
    failure.json; process_part writes that file itself unless `write_failure` is False (a worker of the pool: the job writes
    the record of the first failure, so the file always belongs to the failure the job reports). With `text_hash` the part
    gets the text_hash and key_words columns of each kept document (hash_columns). With `minhash` (settings) every kept
    document is signed from its cleaned text, and the part's signature files are written after the part, before the report."""
    started = time.monotonic()
    relative, pack = shard['path'], shard['pack_id']
    destination = output / relative
    report_path = output / 'reports' / (relative + '.json')
    if destination.exists() or report_path.exists():
        raise JobError('refusing to overwrite existing part: ' + relative)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + '.tmp')
    source_file = pq.ParquetFile(source)
    if source_file.metadata.num_rows != shard['rows']:
        raise JobError('input row count differs from sample manifest: ' + relative)
    if not {'doc_id', 'text', 'pack_id', 'lang_label'}.issubset(source_file.schema_arrow.names):
        raise JobError('missing required input columns: ' + relative)
    schema = source_file.schema_arrow
    if text_hash:
        clash = sorted({f.name for f in HASH_FIELDS} & set(schema.names))
        if clash:
            raise JobError(f'the input part already has a column named {", ".join(clash)}: ' + relative)
        for field in HASH_FIELDS:
            schema = schema.append(field)
    counter, actions, rows, tags, seen = RuleCounter(audit_samples), Counter(), 0, set(), set()
    supported = pack in clean._FAMILY
    ledger = drop_ledger()
    if ledger is not None:
        ledger.reset()  # Counts and cleaner failure limits are per part.

    signature_root = output / 'minhash'
    if minhash and minhash_tools().stem_of(signature_root, relative).with_suffix('.json').exists():
        raise JobError('refusing to overwrite existing MinHash signature files: ' + relative)
    # spooled hashes go under the signature root, on the same disk as the files they become
    signer = minhash_tools().PartSigner(minhash, spool_dir=signature_root / '.spool') if minhash else None
    written = 0
    try:
        with counter.instrument(), pq.ParquetWriter(temporary, schema, compression='zstd') as writer:
            for batch in at.iter_sized(source_file, at.READ_TARGET_BYTES, batch_size):
                kept = []
                for row in batch.to_pylist():
                    doc_id = row['doc_id']
                    if not isinstance(doc_id, str) or doc_id in seen or not isinstance(row['text'], str):
                        raise JobError('invalid text or duplicate doc_id: ' + relative)
                    if row['pack_id'] != pack:
                        raise JobError('pack_id differs from manifest: ' + relative)
                    seen.add(doc_id)
                    tags.add(row['lang_label'])
                    try:
                        action, text = clean.clean(row)
                    except Exception as exc:
                        failure = {'part': relative, 'doc_id': doc_id, 'error_type': type(exc).__name__, 'processed_rows': rows,
                                   'rule_counts': {rid: dict(counts) for rid, counts in counter.counts.items()}}
                        if ledger is not None:
                            failure.update(ledger_counts(ledger))
                        if write_failure:
                            write_json(output / 'failure.json', failure)
                        error = JobError('cleaner error: ' + relative + ' doc_id=' + doc_id + ' type=' + type(exc).__name__)
                        error.failure = failure  # travels with the exception out of a worker process
                        raise error from None
                    actions[action] += 1
                    if action != 'drop':
                        out = dict(row, text=text)
                        if text_hash:
                            out['text_hash'], out['key_words'] = hash_columns(text)
                        if signer is not None:
                            signer.add(written, pack, doc_id, text, row.get('url'))
                        written += 1
                        kept.append(out)
                    rows += 1
                if kept:
                    writer.write_table(pa.Table.from_pylist(kept, schema=schema))
        if rows != shard['rows']:
            raise JobError('processed rows disagree with manifest: ' + relative)
        if digest(source) != shard['sha256']:
            raise JobError('input changed during processing: ' + relative)
        os.replace(temporary, destination)
    except BaseException:
        if signer is not None:
            signer.close()
        raise
    finally:
        temporary.unlink(missing_ok=True)
    kept_count, signature = actions['keep'] + actions['fix'], None
    try:  # every exit before signer.write() (which cleans up itself) removes the spool files
        if pq.ParquetFile(destination).metadata.num_rows != kept_count:
            raise JobError('output row count mismatch: ' + relative)
        per_rule = {}
        for rid in applicable_rules(pack):
            counts = counter.counts[rid]
            invoked = sum(counts.values())
            per_rule[rid] = {kind: counts[kind] for kind in ('keep', 'fix', 'drop', 'error')}
            per_rule[rid].update(invocations=invoked, eligible_by_pack=rows, not_reached=rows-invoked)
        if signer is not None:  # after the part is published, before the report that marks it finished
            output_sha256 = digest(destination)
    except BaseException:
        if signer is not None:
            signer.close()
        raise
    if signer is not None:
        record = signer.write(signature_root, relative, shard['split'], pack, output_sha256,
                              url_column='url' in schema.names)
        signature = {'documents': record['documents'], 'code_documents': record['code_documents'],
                     'files': record['files']}
    result = {'part': relative, 'pack_id': pack, 'split': shard['split'],
              'status': 'cleaned' if supported else 'unsupported_passthrough',
              'input_sha256': shard['sha256'], 'output_sha256': digest(destination),
              'input_rows': rows, 'output_rows': kept_count,
              'actions': dict(actions), 'errors': 0, 'rule_counts': per_rule,
              'language_tags': sorted(tags, key=str), 'seconds': round(time.monotonic()-started, 3)}
    if ledger is not None:
        result.update(ledger_counts(ledger))
    if signature is not None:
        result['minhash'] = signature
    assert sum(actions.values()) == rows and kept_count + actions['drop'] == rows
    if audit_samples:  # before the report: the report is what marks the part as finished
        write_json(output / 'audit' / (relative + '.json'),
                   {'part': relative, 'pack_id': pack, 'samples_per_rule': audit_samples,
                    'rules': {rid: [dict(zip(('key', 'doc_id', 'action', 'chars_before', 'chars_after'), s)) for s in picked]
                              for rid, picked in sorted(counter.samples.items())}})
    write_json(report_path, result)
    print(json.dumps({k: result[k] for k in ('part', 'status', 'input_rows', 'output_rows', 'actions', 'errors', 'seconds')}, sort_keys=True), flush=True)
    return result


def start_method():
    """spawn everywhere: each worker is a fresh interpreter that loads the pinned cleaner itself. fork would be quicker to start
    (seconds, on a job of minutes) but copies a process that already runs pyarrow's threads, which Python warns can deadlock,
    and macOS and Windows have no safe fork. Tests that patch the job in-process ask for fork instead."""
    return 'spawn'


def _worker_start(path, pin):
    load_clean(path, pin)  # each worker process holds the cleaner, checked against the pin like the parent's copy


def _clean_one(task):
    source, shard, output, batch_size, audit_samples, text_hash, minhash = task
    return process_part(source, shard, output, batch_size, audit_samples=audit_samples, write_failure=False,
                        text_hash=text_hash, minhash=minhash)


def clean_in_pool(todo, resolved, output, batch_size, audit_samples, workers, pin, text_hash=False, minhash=None):
    """{part path: report} for the parts in `todo`, cleaned by up to `workers` processes at once, the biggest parts first so
    that none is left to finish alone at the end. A worker prints its own progress line when it finishes a part. The first
    failure cancels the parts that have not started; the running ones finish and stay on disk for a resume. That failure is
    raised once everything has stopped, and a cleaner error's record is written to failure.json then."""
    ordered = sorted(todo, key=lambda s: (-s['rows'], s['path']))
    reports, failed = {}, None
    sys.stdout.flush()  # a forked worker must not inherit unflushed output and print it again
    sys.stderr.flush()
    with ProcessPoolExecutor(max_workers=min(workers, len(ordered)), mp_context=mp.get_context(start_method()),
                             initializer=_worker_start, initargs=(clean.__file__, pin)) as pool:
        futures = {pool.submit(_clean_one, (resolved[s['path']], s, output, batch_size, audit_samples, text_hash, minhash)): s
                   for s in ordered}
        for future in as_completed(futures):
            if future.cancelled():
                continue
            try:
                reports[futures[future]['path']] = future.result()
            except BrokenProcessPool:
                error = JobError('a worker process died (killed, or out of memory); parts that finished are kept: run again '
                                 'with "resume": true, with fewer workers if memory is short')
            except Exception as exc:
                error = exc
            else:
                continue
            if failed is None:
                failed = error
                for other in futures:
                    other.cancel()
    if failed is not None:
        if getattr(failed, 'failure', None):  # the first failure the job saw is the one it reports and records
            write_json(output / 'failure.json', failed.failure)
        raise failed
    return reports


EXAMPLE_COLUMNS = ['pack_id', 'rule_id', 'rank', 'doc_id', 'split', 'part', 'action', 'chars_before', 'chars_after',
                   'pack_fixes', 'pack_drops']


def write_examples(output, reports, audit_samples):
    """rule_examples.csv: for every rule that applies to a pack, the audit_samples documents with the lowest keys over all the
    pack's parts (every part uses the same key, so these are the lowest of the parts' lowest), and the rule's fix and drop
    counts in the pack. A rule that changed nothing in the pack has one row with no document: it never fired."""
    picked, totals = defaultdict(list), defaultdict(Counter)
    for report in reports:
        pack, sidecar = report['pack_id'], output / 'audit' / (report['part'] + '.json')
        if not sidecar.is_file():
            raise JobError(f"the audit file of {report['part']} is missing: delete its part and report to redo it")
        for rid, counts in report['rule_counts'].items():
            totals[pack, rid].update(fix=counts['fix'], drop=counts['drop'])
        for rid, docs in read_json(sidecar)['rules'].items():
            picked[pack, rid] += [dict(doc, part=report['part'], split=report['split']) for doc in docs]
    order = {rid: n for n, rid in enumerate(clean._RULE)}
    with (output / 'rule_examples.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=EXAMPLE_COLUMNS)
        writer.writeheader()
        for pack, rid in sorted(totals, key=lambda k: (k[0], order[k[1]])):
            base = dict(pack_id=pack, rule_id=rid, pack_fixes=totals[pack, rid]['fix'], pack_drops=totals[pack, rid]['drop'])
            docs = sorted(picked[pack, rid], key=lambda d: d['key'])[:audit_samples]
            if not docs:
                writer.writerow(base)
            for rank, doc in enumerate(docs, 1):
                writer.writerow(dict(base, rank=rank, **{k: doc[k] for k in EXAMPLE_COLUMNS[3:9]}))


def write_aggregate(output, reports, provenance, expected_count, audit_samples=0):
    aggregate = {rid: Counter() for rid in clean._RULE}
    for report in reports:
        for rid, counts in report['rule_counts'].items():
            aggregate[rid].update(counts)
    with (output / 'rule_counts.csv').open('w', newline='', encoding='utf-8') as stream:
        columns = ['rule_id', 'eligible_by_pack', 'invocations', 'keep', 'fix', 'drop', 'error', 'not_reached']
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for rid, counts in aggregate.items():
            writer.writerow(dict(rule_id=rid, **{key:counts[key] for key in columns[1:]}))
    if audit_samples:
        write_examples(output, reports, audit_samples)
    summary = dict(provenance, completed_parts=len(reports), expected_parts=expected_count,
                   input_rows=sum(r['input_rows'] for r in reports), output_rows=sum(r['output_rows'] for r in reports),
                   actions=dict(sum((Counter(r['actions']) for r in reports), Counter())),
                   errors=sum(r['errors'] for r in reports),
                   unsupported_parts=[r['part'] for r in reports if r['status']=='unsupported_passthrough'],
                   parts=reports,
                   rule_count_semantics='sequential invocations inside actual clean.clean/_run; fixes on later-dropped docs still count; not independent rule hits')
    if any('drop_reasons' in r for r in reports):  # only a cleaner with a DROP_REASONS ledger has them
        summary['drop_reasons'] = dict(sorted(sum((Counter(r.get('drop_reasons', {})) for r in reports), Counter()).items()))
        summary['quarantined'] = sum(r.get('quarantined', 0) for r in reports)
    write_json(output / 'job_summary.json', summary)
    write_json(output / 'cleaned_manifest.json', {'sample':provenance['sample'], 'complete_sample':len(reports)==expected_count,
               'parts':[{k:r[k] for k in ('part','pack_id','split','status','output_rows','output_sha256')} for r in reports]})
    return summary


def print_kept(report):
    print(json.dumps({**{k: report[k] for k in ('part', 'status', 'input_rows', 'output_rows', 'actions', 'errors', 'seconds')},
                      'resumed': True}, sort_keys=True), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--input-root', type=Path, help='the folder with the raw parts, instead of input_root in the config')
    parser.add_argument('--out', type=Path, help='the output folder, instead of output_root in the config; still restricted to ./out/<job>/')
    parser.add_argument('--only', action='append', default=[], help='manifest part path for a trial on some parts; repeatable')
    parser.add_argument('--claim', type=Path, help='streaming: a part-claim-v1 JSON file naming the one part to clean, '
                                                   'checked in place of the manifest (see "Streaming")')
    parser.add_argument('--resume', action='store_true', help='continue an interrupted job in its output folder (same as "resume": true in the config)')
    args = parser.parse_args(argv)
    started = time.monotonic()
    config = read_json(args.config)
    missing = [key for key in REQUIRED if key not in config]
    if missing:
        raise JobError('the config lacks ' + ', '.join(missing))
    if not (args.input_root or config.get('input_root')) or not (args.out or config.get('output_root')):
        raise JobError('the config lacks input_root or output_root (or pass --input-root and --out)')
    if config.get('optional_f2'):
        raise JobError('this job runs clean.py only; F2 is its own stage')
    if config['unsupported_policy'] not in POLICIES:
        raise JobError('unsupported pack policy must be explicit: ' + ' or '.join(POLICIES))
    if type(config['batch_size']) is not int or config['batch_size'] < 1:
        raise JobError('batch_size must be a positive integer')
    if type(config['audit_samples']) is not int or config['audit_samples'] < 0:
        raise JobError('audit_samples must be a whole number, 0 or more (0 writes no audit samples)')
    workers = config.get('workers', 1)
    if type(workers) is not int or workers < 1:
        raise JobError('workers must be a whole number, 1 or more')
    if not isinstance(config.get('resume', False), bool):
        raise JobError('resume must be true or false')
    text_hash = config.get('text_hash', False)
    if not isinstance(text_hash, bool):
        raise JobError('text_hash must be true or false')
    minhash = config.get('minhash', False)
    if minhash is not False:
        if not (minhash is True or isinstance(minhash, dict)):
            raise JobError('minhash must be false, true or a settings object')
        try:
            minhash = minhash_tools().check_settings(minhash)
        except ValueError as exc:
            raise JobError(str(exc)) from None
    minhash = minhash or None
    required = config.get('required_columns', [])
    if not (isinstance(required, list) and len(set(required)) == len(required) and all(isinstance(c, str) and c for c in required)):
        raise JobError('required_columns must be a list of different column names')
    resume = config.get('resume', False) or args.resume
    if args.claim and args.only:
        raise JobError('--claim names the one part to clean; it does not go with --only')
    load_clean(REPO / config['clean'], config['clean_sha256'])
    if args.claim:  # streaming: the claimed part, not the manifest, is the input set; the config is unchanged
        data, claim = claimed(args.claim)
    else:
        data, claim = manifest(config, args.only), None
    shards = [s for s in data['shards'] if not args.only or s['path'] in args.only]
    if config['unsupported_policy'] == 'refuse':  # before the output folder is made: the run does not start
        refuse_unknown_packs(shards)
    output = output_folder(args.out or config['output_root'])
    fingerprint = {'clean_sha256': config['clean_sha256'], 'runner_sha256': digest(Path(__file__)),
                   'manifest_sha256': config['manifest_sha256'], 'selected_parts': sorted(s['path'] for s in shards),
                   'audit_samples': config['audit_samples']}
    if text_hash:  # only when on: a job without it has the fingerprint and summary it always had
        fingerprint['text_hash'] = text_hash_spec()
    if required:  # likewise
        fingerprint['required_columns'] = required
    if minhash:  # likewise
        fingerprint['minhash'] = minhash_tools().spec(minhash)
    if claim:  # likewise: a resume of a streamed part must be for the same claim
        fingerprint['claim'] = claim
    state, resumed = open_output(output, fingerprint, resume)
    # A resumed job looks at every finished part before it changes anything, and keeps those that verify.
    kept, cleanup = plan_resume(output, shards, config['audit_samples'], minhash) if resumed else ({}, [])
    todo = [s for s in shards if s['path'] not in kept]
    input_root = (args.input_root or Path(config['input_root'])).resolve()
    # All inputs still to be cleaned are checksummed before creating or changing outputs (a kept part's input was
    # checked against the manifest when it was cleaned: its report records that sha256).
    hashes = {}
    resolved = {s['path']: resolve_input(input_root, s, hashes, alone=True) if claim else resolve_input(input_root, s, hashes)
                for s in todo}
    lacking = {path: [c for c in required if c not in pq.read_schema(file).names] for path, file in resolved.items()} if required else {}
    lacking = {path: gone for path, gone in lacking.items() if gone}
    if lacking:  # before anything is written: the whole job would carry the gap into the corpus
        first = sorted(lacking)[:5]
        raise JobError(f'{len(lacking)} input part(s) lack required column(s): ' + '; '.join(f'{p}: {", ".join(lacking[p])}' for p in first)
                       + (f'; and {len(lacking) - 5} more' if len(lacking) > 5 else ''))
    for leftover in cleanup:
        leftover.unlink()
    output.mkdir(parents=True, exist_ok=True)
    if resumed:
        for earlier in state['attempts']:
            if earlier.get('status') == 'running':  # killed before it could say how it ended
                earlier['status'] = 'interrupted'
        failure = output / 'failure.json'
        if failure.exists():  # the earlier attempt's failure is kept in its record
            state['attempts'][-1].setdefault('failure', read_json(failure))
            failure.unlink()
    packages = {name:importlib.metadata.version(name) for name in ('pyarrow','ftfy','tree-sitter','tree-sitter-language-pack')}
    attempt = {'started': now(), 'resumed': resumed, 'kept_parts': len(kept), 'python': sys.version.split()[0],
               'packages': packages, 'status': 'running'}
    state['attempts'].append(attempt)
    write_json(output / STATE, state)
    provenance = {'sample':config.get('sample') or data.get('name'), 'manifest_sha256':config['manifest_sha256'],
                  'clean_sha256':fingerprint['clean_sha256'], 'runner_sha256':fingerprint['runner_sha256'],
                  'clean_path':config['clean'], 'config_sha256':digest(args.config), 'audit_samples':config['audit_samples'],
                  'scope':CLAIM_SCOPE if claim else 'partial (--only)' if args.only else 'full manifest',
                  'optional_f2':False, 'python':sys.version.split()[0],
                  'packages':packages,
                  'rule_scope':{rid:sorted(packs) for rid,packs in clean.SCOPE.items()}}
    if text_hash:
        provenance['text_hash'] = fingerprint['text_hash']
    if required:
        provenance['required_columns'] = required
    if minhash:
        provenance['minhash'] = fingerprint['minhash']
    if claim:
        provenance['claim'] = claim
    print(json.dumps({'event':'start', 'selected_parts':len(shards), 'manifest_parts':len(data['shards']),
                      'sample_rows':data['total_docs'], 'clean_sha256':provenance['clean_sha256'],
                      'runner_sha256':provenance['runner_sha256'], 'scope':provenance['scope'],
                      'resumed':resumed, 'kept_parts':len(kept), 'workers':min(workers, len(todo)) or 1}, sort_keys=True), flush=True)
    reports = []
    try:
        if workers > 1 and len(todo) > 1:
            for shard in shards:  # the kept parts first; the others are reported by the workers as they finish
                if shard['path'] in kept:
                    print_kept(kept[shard['path']])
            done = clean_in_pool(todo, resolved, output, config['batch_size'], config['audit_samples'], workers,
                                 config['clean_sha256'], text_hash, minhash)
            reports = [kept.get(s['path']) or done[s['path']] for s in shards]  # manifest order, whoever finished first
        else:
            for shard in shards:
                if shard['path'] in kept:
                    reports.append(kept[shard['path']])
                    print_kept(kept[shard['path']])
                else:
                    reports.append(process_part(resolved[shard['path']], shard, output, config['batch_size'],
                                                audit_samples=config['audit_samples'], text_hash=text_hash,
                                                minhash=minhash))
    except JobError as exc:
        attempt.update(status='failed', error=str(exc), ended=now())
        write_json(output / STATE, state)
        raise
    attempt.update(status='complete', ended=now())
    provenance.update(wall_seconds=round(time.monotonic()-started,3),
                      workers=min(workers, len(todo)) or 1, peak_rss_mib=peak_rss_mib(), resumed_parts=len(kept), attempts=state['attempts'])
    summary = write_aggregate(output, reports, provenance, len(data['shards']), config['audit_samples'])
    write_json(output / STATE, state)
    print(json.dumps({'event':'complete', **{key:summary[key] for key in ('completed_parts','input_rows','output_rows','errors','actions','wall_seconds','peak_rss_mib')}}, sort_keys=True), flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except JobError as exc:
        print('ERROR: '+str(exc), file=sys.stderr)
        raise SystemExit(1)
