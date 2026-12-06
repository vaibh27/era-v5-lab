"""PRD-2: seeded representative samples and real-row privacy evidence for B2 candidate packs.

Three groups of packs, all read with HTTP range requests under transfer caps, in memory only:

* shell/build (8 packs): 24 seeded rows per pack across up to three assets and six row groups;
* Jupyter scripts (Julia, Python, R): the same design, filtered by each record's ``lang``/``ext``
  labels before rows are chosen (``language_sample``), so rare languages get their own rows;
* the historical 168-row OPC web-code, notebook and issues collection, replayed with its exact
  2 Dec design (seed 974, 3 assets x 2 groups x 4 rows, 12/32 MiB) against the integrated candidate.

``scan`` then cleans EVERY row of the selected row groups and counts what each route masks
(real-row masking evidence, not only unchanged samples). Committed outputs hold counts, hashes,
ordinals and design only. Source text, and the local review file of short diff contexts, stay
under the chosen output directory, which must be outside the repository.

    python prd2_sampling.py assets --out results/production-readiness/prd2/assets.json     # Hub file lists (metadata)
    python prd2_sampling.py run --work <dir outside the repo> --evidence results/production-readiness/prd2
    python prd2_sampling.py bench --out results/production-readiness/prd2/cli_benchmark.json  # synthetic text only
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import time
import unicodedata

from adapters import AdapterError, RangeFile, TransferBudget, hub_token, hub_url
from record_routing import NOTEBOOK_SUBSET, record_language
from source_catalog import heldout_asset
from stratified_sampling import rng_for, sample_reader, spread

ROOT = Path(__file__).resolve().parent
SEED, ROWS = 974, 4
STARCODER = ('bigcode/starcoderdata', '9fc30b578cedaec69e47302df72cf00feed7c8c4')
SHELL = ('awk', 'batchfile', 'cmake', 'dockerfile', 'makefile', 'powershell', 'shell', 'tcsh')
NOTEBOOK_LANGUAGES = ('julia', 'python', 'r')
NOTEBOOK_PREFIX = 'b2-starcoderdata-jupyter-jupyter-scripts-dedup-filtered-'
# Historical 168-row collection (validation.json `opc_notebook_issues_sampling`): pack -> (hub, revision, prefix, field).
REPLAY = {
    'b2-opc-fineweb-code-corpus': ('OpenCoder-LLM/opc-fineweb-code-corpus', '9e8e48e666c226294d6f9e6c2e13f2c84c1c06f3', 'data/', 'text'),
    'b2-starcoderdata-github-issues': (*STARCODER, 'github-issues-filtered-structured/', 'content'),
    'b2-starcoderdata-jupyter-jupyter-structured-clean-dedup': (*STARCODER, 'jupyter-structured-clean-dedup/', 'content'),
    'b2-starcoder2data-extras-issues-kaggle-issues': ('bigcode/starcoder2data-extras', '1ba0d4f31e4c3b6d8586505669841432a19b8c16', 'issues/', 'content'),
    'b2-starcoder2data-extras-issues-kaggle-kaggle': ('bigcode/starcoder2data-extras', '1ba0d4f31e4c3b6d8586505669841432a19b8c16', 'kaggle/', 'content'),
    'b2-issues-kaggle-notebooks-issues': ('HuggingFaceTB/issues-kaggle-notebooks', 'ef882ad1ed8274340e8fc9bac087c903f2f75396', 'issues/', 'text'),
    'b2-the-stack-github-issues': ('bigcode/the-stack-github-issues', 'cc9b33d634f468760e05aead182e722ad2242c08', 'data/', 'content'),
}
ASSETS = ROOT / 'results/production-readiness/prd2/assets.json'
TAGS = ('<EMAIL>', '<SECRET>', '<PHONE>', '<ADDRESS>')
# Credential forms that NO candidate rule masks (outside URLs), counted in the cleaned output so the
# outstanding secret-rule gap is measured, not assumed. Variable and placeholder values are not counted.
_LITERAL = r'''(?!["']?(?:\$|%|\{|<|\*))'''
CREDENTIAL_FORMS = {
    'mysql_p_flag': re.compile(r'(?m)\bmysql(?:admin|dump)?\b[^\n]*?[ \t]-p' + _LITERAL + r'[^\s;&|]+'),
    'password_option': re.compile(r'--password[= ]' + _LITERAL + r'[^\s;&|]+'),
    'sshpass_p': re.compile(r'\bsshpass[ \t]+-p[ \t]*' + _LITERAL + r'[^\s;&|]+'),
    'password_env_assignment': re.compile(r'(?m)(?:^|[\s;])(?:export[ \t]+)?[A-Z_]*PASS(?:WORD|WD)?=' + _LITERAL + r'[^\s;&|]+'),
    'curl_user_password': re.compile(r'\bcurl\b[^\n]*?[ \t](?:-u|--user)[ \t]*["\']?[^\s:"\']+:' + _LITERAL + r'[^\s"\']+'),
}
URL_PASSWORD_VARIABLE = re.compile(r'://[^\s/@:]+:\$[a-z_]\w*@')   # lowercase $name in the password slot (masked today)


def packs():
    """pack_id -> design. Group counts keep six row groups per pack where the source has them."""
    out = {}
    for syntax in SHELL:
        out['b2-starcoderdata-other-languages-' + syntax] = dict(
            hub=STARCODER[0], revision=STARCODER[1], prefix=syntax + '/', field='content', kind='shell/build',
            assets=3, rows_per_group=ROWS, groups_total=6, asset_mib=12, pack_mib=32)
    for language in NOTEBOOK_LANGUAGES:
        out[NOTEBOOK_PREFIX + language] = dict(
            hub=STARCODER[0], revision=STARCODER[1], prefix=NOTEBOOK_SUBSET + '/', field='content',
            kind='notebook-script', language=language, assets=3, rows_per_group=ROWS, groups_total=6,
            asset_mib=24, pack_mib=64)
    for pack, (hub, revision, prefix, field) in REPLAY.items():
        out[pack] = dict(hub=hub, revision=revision, prefix=prefix, field=field, kind='historical-168-replay',
                         assets=3, rows_per_group=ROWS, groups_total=6, asset_mib=12, pack_mib=32)
    return out


def asset_lists(design):
    from huggingface_hub import HfApi
    api, out = HfApi(), {}
    for key in sorted({(d['hub'], d['revision'], d['prefix']) for d in design.values()}):
        hub, revision, prefix = key
        files = api.list_repo_files(hub, repo_type='dataset', revision=revision, token=hub_token())
        out[f'{hub}@{revision}:{prefix}'] = sorted(f for f in files if f.startswith(prefix)
                                                   and f.endswith('.parquet') and not heldout_asset(f))
    return out


def plan(design, assets):
    """Seeded choice of assets and per-asset row-group count; identical to the 2 Dec rule for replay packs."""
    paths = assets[f"{design['hub']}@{design['revision']}:{design['prefix']}"]
    if not paths:
        raise AdapterError('no train Parquet assets for ' + design['prefix'])
    count = min(design['assets'], len(paths))
    return paths, count, max(1, design['groups_total'] // count)


def language_sample(reader, *, language, field, rows_per_group, groups_per_asset, seed, identity):
    """Seeded Jupyter-script rows of ONE language: choose row groups, then rows among that language's records.

    Labels are read first (``lang``, ``ext``: small columns); a row is eligible only when
    ``record_language`` routes it to ``language``. Groups with fewer eligible rows give all they have;
    the shortfall is recorded, never filled from other groups or a prefix.
    """
    import pyarrow as pa
    names = set(reader.schema_arrow.names)
    labels = [c for c in ('lang', 'ext') if c in names]
    if 'lang' not in labels or field not in names:
        raise AdapterError('language-filtered sampling needs content and lang columns')
    provenance = {'max_stars_repo_path', 'max_stars_repo_name', 'max_stars_repo_licenses', 'id', 'path', 'repo_name'} & names
    columns = sorted({field, *labels} | provenance)
    rng = rng_for(seed, identity + ':' + language)
    sizes = [reader.metadata.row_group(i).num_rows for i in range(reader.num_row_groups)]
    groups = spread([i for i, n in enumerate(sizes) if n], groups_per_asset, rng)
    rows, ordinals, selections = [], [], []
    for group in groups:
        tags = reader.read_row_group(group, columns=labels).to_pylist()
        eligible = [i for i, t in enumerate(tags)
                    if (record_language(dict(t, content=''), NOTEBOOK_SUBSET)[0] or {}).get('language') == language]
        chosen = sorted(rng.sample(eligible, min(rows_per_group, len(eligible))))
        if chosen:
            table = reader.read_row_group(group, columns=columns)
            rows.extend(table.take(pa.array(chosen, type=pa.int64())).to_pylist())
        offset = sum(sizes[:group])
        ordinals.extend(offset + i for i in chosen)
        selections.append({'row_group': group, 'group_rows': sizes[group], 'eligible_rows': len(eligible),
                           'upstream_row_ordinals': [offset + i for i in chosen],
                           'shortfall': rows_per_group - len(chosen)})
    return rows, ordinals, selections


class Evaluator:
    """Integrated candidate vs the pinned email-only route, per document; counts only."""

    def __init__(self, candidate, pinned, baseline=None):
        self.candidate, self.pinned, self.baseline = candidate, pinned, baseline

    def __call__(self, pack, text, counts, review, where):
        text = unicodedata.normalize('NFC', text or '')
        doc = {'doc_id': hashlib.sha256(where.encode()).hexdigest(), 'pack_id': pack, 'lang_label': 'en', 'text': text}
        action, out = self.candidate.clean(doc)
        again = self.candidate.clean(dict(doc, text=out)) if action != 'drop' else ('drop', out)
        old = self.pinned._f1_emails_only(text)
        counts['rows'] += 1
        counts['action_' + action] += 1
        counts['changed'] += out != text
        counts['second_pass_changes'] += action != 'drop' and (again[0] != 'keep' or again[1] != out)
        counts['differs_from_pinned_email_only'] += out != old
        for tag in TAGS:
            name = tag.strip('<>').lower()
            new = out.count(tag) - text.count(tag)
            counts['masked_' + name] += new
            counts['rows_masked_' + name] += new > 0
            counts['pinned_email_only_masked_' + name] += old.count(tag) - text.count(tag)
        if self.baseline is not None:      # the integrated candidate before this change
            base = self.baseline.clean(doc)[1]
            counts['differs_from_baseline_candidate'] += out != base
            for tag in TAGS:
                counts['baseline_masked_' + tag.strip('<>').lower()] += base.count(tag) - text.count(tag)
            if review is not None and out != base:
                for route, value in (('candidate', out), ('baseline_candidate', base)):
                    for m in re.finditer('|'.join(map(re.escape, TAGS)), value):
                        review.append({'pack': pack, 'where': where, 'route': 'vs_baseline:' + route,
                                       'context': value[max(0, m.start() - 80):m.end() + 60]})
        for name, pattern in CREDENTIAL_FORMS.items():
            hits = list(pattern.finditer(out))
            counts['unmasked_' + name] += len(hits)
            if review is not None:
                review.extend({'pack': pack, 'where': where, 'route': 'unmasked_' + name,
                               'context': out[max(0, m.start() - 40):m.end() + 20]} for m in hits)
        variables = list(URL_PASSWORD_VARIABLE.finditer(text))
        counts['url_password_lowercase_variable'] += len(variables)
        if review is not None:
            review.extend({'pack': pack, 'where': where, 'route': 'url_password_lowercase_variable',
                           'context': text[max(0, m.start() - 40):m.end() + 30]} for m in variables)
        if review is not None and (out != text or out != old):
            for route, value in (('candidate', out), ('pinned_email_only', old)):
                for m in re.finditer('|'.join(map(re.escape, TAGS)), value):
                    review.append({'pack': pack, 'where': where, 'route': route,
                                   'context': value[max(0, m.start() - 80):m.end() + 60]})
        return out


def read_pack(pack, design, assets, token, evaluate, review, *, scan):
    paths, count, groups = plan(design, assets)
    chosen = spread(paths, count, rng_for(SEED, design['hub'] + design['revision'] + pack))
    shared = TransferBudget(design['pack_mib'] * 1024 * 1024)
    sample, full = Counter(), Counter()
    report = {'pack_id': pack, 'hub_id': design['hub'], 'revision': design['revision'], 'kind': design['kind'],
              'design': {'seed': SEED, 'assets': count, 'groups_per_asset': groups, 'rows_per_group': design['rows_per_group'],
                         'per_asset_mib': design['asset_mib'], 'per_pack_mib': design['pack_mib'],
                         'language_filter': design.get('language'), 'no_prefix_fallback': True},
              'available_assets': len(paths), 'selected_assets': chosen, 'assets_read': [], 'asset_errors': []}
    import pyarrow.parquet as pq
    for path in chosen:
        identity = design['hub'] + design['revision'] + path
        try:
            with RangeFile(hub_url(design['hub'], design['revision'], path), design['asset_mib'] * 1024 * 1024,
                           shared, token=token) as raw:
                with pq.ParquetFile(raw) as reader:
                    if design.get('language'):
                        rows, ordinals, selections = language_sample(
                            reader, language=design['language'], field=design['field'],
                            rows_per_group=design['rows_per_group'], groups_per_asset=groups, seed=SEED, identity=identity)
                    else:
                        rows, ordinals, selections = sample_reader(
                            reader, fields=[design['field']], rows_per_group=design['rows_per_group'],
                            groups_per_asset=groups, seed=SEED, identity=identity)
                sample_bytes = raw.transferred
        except Exception as error:  # budget or access failure: recorded; no prefix fallback
            report['asset_errors'].append({'asset': path, 'stage': 'sample', 'error': type(error).__name__ + ': ' + str(error)[:160]})
            continue
        for ordinal, row in zip(ordinals, rows):
            if design.get('language'):
                route, _ = record_language(row, NOTEBOOK_SUBSET)
                if not route or route['language'] != design['language']:
                    raise AdapterError('language-filtered row does not route to its pack')
            evaluate(pack, row[design['field']], sample, review, f'{path}#{ordinal}')
        entry = {'asset': path, 'remote_bytes_read': sample_bytes, 'row_group_selections': selections,
                 'upstream_row_ordinals': ordinals}
        if scan:
            try:
                full_budget = TransferBudget(160 * 1024 * 1024)
                with RangeFile(hub_url(design['hub'], design['revision'], path), 64 * 1024 * 1024, full_budget, token=token) as raw:
                    with pq.ParquetFile(raw) as reader:
                        names = set(reader.schema_arrow.names)
                        columns = [design['field']] + [c for c in ('lang', 'ext') if design.get('language') and c in names]
                        for selection in selections:
                            group = selection['row_group']
                            offset = sum(reader.metadata.row_group(i).num_rows for i in range(group))
                            for i, row in enumerate(reader.read_row_group(group, columns=columns).to_pylist()):
                                if design.get('language'):
                                    route, _ = record_language(dict(row, content=row.get('content') or ''), NOTEBOOK_SUBSET)
                                    if not route or route['language'] != design['language']:
                                        continue
                                evaluate(pack, row[design['field']], full, review, f'{path}#{offset + i}')
                    entry['scan_remote_bytes_read'] = raw.transferred
            except Exception as error:
                report['asset_errors'].append({'asset': path, 'stage': 'scan', 'error': type(error).__name__ + ': ' + str(error)[:160]})
        report['assets_read'].append(entry)
    report['remote_bytes_read'] = sum(a['remote_bytes_read'] for a in report['assets_read'])
    report['sample'] = dict(sample)
    if scan:
        report['group_scan'] = dict(full)
        report['scan_remote_bytes_read'] = sum(a.get('scan_remote_bytes_read', 0) for a in report['assets_read'])
    return report


def run(work, evidence, *, only=(), scan=True, baseline=None):
    """Build the integrated candidate in ``work`` (outside the repository), sample, replay and scan."""
    import sys
    work, evidence = Path(work).resolve(), Path(evidence).resolve()
    if ROOT.parent.parent.parent in work.parents or work == ROOT:
        raise ValueError('work directory must be outside the repository: it receives candidate and review files')
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    sys.modules.setdefault('resource', None)  # clean_job imports it on POSIX only
    import integration_proposal as integration
    from cleaning_trial import load_cleaner
    out = Path('out/prd2-candidate')
    if out.exists():
        raise ValueError('use a fresh work directory (out/prd2-candidate exists)')
    proposal = integration.prepare(out, login_markup_experiments=True)
    candidate = load_cleaner(out / 'candidate_clean.py', proposal['candidate_sha256'])
    pinned = load_cleaner(integration.CLEAN)
    base = None
    if baseline:
        baseline = Path(baseline).resolve()
        lf_base = hashlib.sha256(baseline.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        base = load_cleaner(baseline, hashlib.sha256(baseline.read_bytes()).hexdigest())
    evaluate = Evaluator(candidate, pinned, base)
    design, assets = packs(), json.loads(ASSETS.read_text())
    token, review, reports, started = hub_token(), [], [], time.perf_counter()
    for pack in sorted(design):
        if only and pack not in only:
            continue
        report = read_pack(pack, design[pack], assets, token, evaluate, review, scan=scan)
        reports.append(report)
        print(pack, report['sample'], report.get('group_scan'), report['asset_errors'] or '', flush=True)
    lf = (out / 'candidate_clean.py').read_bytes().replace(b'\r\n', b'\n')
    summary = {'candidate_sha256': proposal['candidate_sha256'], 'candidate_sha256_lf': hashlib.sha256(lf).hexdigest(),
               'sampler_sha256': hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest(),
               'assets_sha256': hashlib.sha256(ASSETS.read_bytes().replace(b'\r\n', b'\n')).hexdigest(),
               'baseline_candidate_sha256_lf': lf_base if baseline else None,
               'packs': len(reports), 'seconds': round(time.perf_counter() - started, 1),
               'storage': 'in memory; counts, ordinals and hashes only are written to evidence',
               'gold_harm_status': 'NOT_ESTABLISHED', 'training_admission': 'BLOCKED'}
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / 'pack_reports.json').write_text(json.dumps({'packs': reports}, indent=1, sort_keys=True) + '\n')
    (evidence / 'summary.json').write_text(json.dumps(summary, indent=1, sort_keys=True) + '\n')
    (work / 'review.local.json').write_text(json.dumps(review, indent=1, ensure_ascii=False), encoding='utf-8')
    return summary


def report(evidence):
    """Markdown tables for the README, generated from pack_reports.json (no hand-copied numbers)."""
    packs_ = json.loads((Path(evidence) / 'pack_reports.json').read_text())['packs']
    g = lambda x, k: x.get('group_scan', {}).get(k, 0)
    lines = ['| Pack | Kind | Assets / groups | Sampled rows (changed, 2nd pass) | Scanned rows | Rows changed | '
             '`<EMAIL>` | `<SECRET>` | `<PHONE>`/`<ADDRESS>` | Differs from 2 Dec candidate | Differs from pinned email-only |',
             '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in packs_:
        s, groups = x['sample'], sum(len(a['row_group_selections']) for a in x['assets_read'])
        lines.append(f"| `{x['pack_id']}` | {x['kind']} | {len(x['assets_read'])} / {groups} | "
                     f"{s.get('rows', 0)} ({s.get('changed', 0)}, {s.get('second_pass_changes', 0)}) | {g(x, 'rows'):,} | "
                     f"{g(x, 'changed')} | {g(x, 'masked_email')} | {g(x, 'masked_secret')} | "
                     f"{g(x, 'masked_phone')}/{g(x, 'masked_address')} | {g(x, 'differs_from_baseline_candidate')} | "
                     f"{g(x, 'differs_from_pinned_email_only')} |")
    total = lambda k: sum(g(x, k) for x in packs_)
    lines.append(f"| **total** | | | {sum(x['sample'].get('rows', 0) for x in packs_)} "
                 f"({sum(x['sample'].get('changed', 0) for x in packs_)}, {sum(x['sample'].get('second_pass_changes', 0) for x in packs_)}) | "
                 f"{total('rows'):,} | {total('changed')} | {total('masked_email')} | {total('masked_secret')} | "
                 f"{total('masked_phone')}/{total('masked_address')} | {total('differs_from_baseline_candidate')} | "
                 f"{total('differs_from_pinned_email_only')} |")
    forms = [k for k in sorted({k for x in packs_ for k in x.get('group_scan', {})}) if k.startswith('unmasked_')]
    lines += ['', '| Credential form left unmasked (scan) | ' + ' | '.join(f'`{f[9:]}`' for f in forms) + ' |',
              '|---|' + '---:|' * len(forms),
              '| matches | ' + ' | '.join(str(total(f)) for f in forms) + ' |']
    return '\n'.join(lines)


def bench_text(n):
    """Synthetic shell document with n literal password assignments (no source text)."""
    return ''.join(f'DB_PASSWORD=Synth3tic{i}\n' for i in range(n))


def bench(sizes=(2000, 4000, 8000), candidates=(), repeat=3):
    """Best-of-`repeat` seconds for the CLI-credential rule; `candidates` are earlier candidate_clean.py files."""
    import types
    import candidate_privacy
    rules = {'this branch': candidate_privacy._b2_cli_credentials}
    for path in candidates:
        raw = Path(path).read_bytes()
        mod = types.ModuleType('bench_candidate')
        exec(compile(raw, str(path), 'exec'), mod.__dict__)
        rules[f"candidate {hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest()[:8]}"] = mod._b2_cli_credentials
    rows = []
    for n in sizes:
        text, row = bench_text(n), {'assignments': n}
        expected = rules['this branch'](text)
        assert expected.count('<SECRET>') == n
        for name, rule in rules.items():
            best = float('inf')
            for _ in range(repeat):
                start = time.perf_counter()
                out = rule(text)
                best = min(best, time.perf_counter() - start)
            assert out == expected, name
            row[name] = round(best, 4)
        rows.append(row)
    return {'rule': 'B2-PROPOSAL-CLI-CREDENTIAL-001 (_b2_cli_credentials)', 'text': 'DB_PASSWORD=Synth3tic<i> per line',
            'repeat': repeat, 'seconds_best_of_repeat': rows}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('assets'); a.add_argument('--out', type=Path, required=True)
    t = sub.add_parser('report'); t.add_argument('--evidence', type=Path, required=True)
    r = sub.add_parser('run'); r.add_argument('--work', type=Path, required=True); r.add_argument('--evidence', type=Path, required=True)
    r.add_argument('--pack', action='append', default=[]); r.add_argument('--no-scan', action='store_true')
    r.add_argument('--baseline', type=Path, help='an earlier candidate_clean.py to compare row by row')
    b = sub.add_parser('bench'); b.add_argument('--out', type=Path)
    b.add_argument('--candidate', type=Path, action='append', default=[], help='an earlier candidate_clean.py to time too')
    args = p.parse_args()
    if args.command == 'assets':
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(asset_lists(packs()), indent=1, sort_keys=True) + '\n')
    elif args.command == 'report':
        print(report(args.evidence))
    elif args.command == 'bench':
        result = json.dumps(bench(candidates=args.candidate), indent=1) + '\n'
        if args.out:
            args.out.write_text(result)
        print(result, end='')
    else:
        print(json.dumps(run(args.work, args.evidence, only=tuple(args.pack), scan=not args.no_scan, baseline=args.baseline), indent=1))
