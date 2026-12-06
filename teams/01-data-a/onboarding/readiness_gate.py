"""Offline preflight only; never launches jobs or grants training admission."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import jsonschema
from readiness_tracker import GATES, APPROVALS
import onboarding

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
TOKENIZER = 'teams/03-tokenizer/release/tokenizer.json'
CAPS = Path('teams/02-data-b/supply/source_list_v1_caps_1t.csv')
CAPS_PATH = REPO / CAPS
SAMPLER_DIR = ROOT.parent / 'jobs/logs/2026-12-05-special-tags-reasoning-packs'
sys.path.insert(0, str(SAMPLER_DIR))
try:
    import sample_special
finally:
    sys.path.pop(0)


class GateError(ValueError):
    """Safe diagnostic authored by the validator, never raw report contents."""


STAGES = {
    'acquisition': (GATES[:2], ('source_selection', 'acquisition')),
    'production': (GATES, APPROVALS[:-1]),
    'training': (GATES, APPROVALS),
}


def require(condition, message):
    if not condition:
        raise GateError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, 'duplicate JSON key: ' + key)
            result[key] = value
        return result
    return json.loads(path.read_text(), object_pairs_hook=unique)


def pinned_file(root, reference):
    relative = Path(reference['path'])
    require(not relative.is_absolute() and '..' not in relative.parts,
            'evidence path must be relative without traversal')
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()) and path.is_file(),
            'evidence file missing or outside evidence root')
    require(re.fullmatch('[0-9a-f]{64}', reference['sha256']) is not None,
            'invalid evidence hash')
    require(digest(path) == reference['sha256'], 'evidence hash mismatch')
    return path


def tokenizer_scope():
    raw = (REPO / TOKENIZER).read_bytes()
    special = {token['content'] for token in json.loads(raw)['added_tokens'] if token['special']}
    return hashlib.sha256(raw).hexdigest(), special


def count(value, limit, minimum=0):
    return type(value) is int and minimum <= value <= limit


def check_special(report, source, entry, tokenizer_sha, special, decisions, scope, root):
    sample_pin = report['sample']
    sample = read(pinned_file(root, sample_pin))
    require(sample['tokenizer'] == TOKENIZER and sample['tokenizer_sha256'] == tokenizer_sha
            and sample['special_added_tokens'] == len(special), 'sampler tokenizer pin or special set size differs')
    pack = source['pack_id']
    fields = report.get('sampled_fields')
    require(isinstance(fields, list) and fields and all(isinstance(field, str) for field in fields)
            and len(set(fields)) == len(fields)
            and set(fields) == set(entry['text_mapping']['fields']), 'sampled fields differ from mapped text fields')
    require(isinstance(report.get('count_reference'), str)
            and re.fullmatch(r'https://[^\s]+', report['count_reference']),
            'published special-token count reference required')
    rows = [row for row in sample['files'] if row['pack'] == pack]
    require(rows and len({row['path'] for row in rows}) == len(rows), 'missing or duplicate sampled assets')
    paths = {asset['path'] for asset in source['assets']}
    # Routed Parquet assets preserve ordinals from their named upstream asset.
    if entry.get('upstream_asset_path'):
        paths = {entry['upstream_asset_path']}
    docs_per_file = sample['docs_per_file']
    require(type(docs_per_file) is int and docs_per_file > 0, 'invalid sample document limit')
    per_pack = sample['files_per_pack']
    require(type(per_pack) is int and per_pack > 0 and len(rows) == min(per_pack, len(paths)),
            'incomplete sample file count')
    for row in rows:
        key = row['key']
        require(row['status'] == 'read' and row['hub_id'] == source['source_id'] and row['path'] in paths
                and row['revision'] == key['revision'] == source['revision']
                and key['format'] == sample_special.FORMAT and key['tokenizer_sha256'] == tokenizer_sha
                and key['docs'] == docs_per_file, 'sample asset, status, revision, format or tokenizer mismatch')
        require('off_hub_url_sha256' not in key, 'B2 sampling requires a pinned upstream asset')
        if row['path'].lower().endswith('.parquet'):
            require(key.get('all_parquet_fields') is True, 'B2 sample must scan all Parquet fields')
        limit = docs_per_file * (sample_special.TXT_WINDOWS if row['path'].endswith('.txt') else 1)
        docs = row['docs']
        affected, reasoning = row['docs_with_special'], row['docs_with_think_or_tool_call']
        require(count(docs, limit, minimum=1) and count(affected, docs) and count(reasoning, affected),
                'invalid special-token document counts')
        tags = row['per_tag']
        require(set(tags) <= special and all(count(n, affected, minimum=1) for n in tags.values()),
                'invalid special-token literal counts')
        tagged = [n for tag, n in tags.items() if tag in sample_special.REASONING_TAGS]
        require(max(tagged, default=0) <= reasoning <= sum(tagged)
                and max(tags.values(), default=0) <= affected <= sum(tags.values()),
                'inconsistent special-token prevalence counts')
        for stats in row['fields'].values():
            presence = [stats[k] for k in ('nonempty', 'empty', 'null', 'missing')]
            require(all(count(n, docs) for n in presence) and sum(presence) == docs
                    and count(stats['docs_with_special'], min(stats['nonempty'], affected)),
                    'invalid sampled field counts')
    summary = sample['packs'][pack]
    require(summary == sample_special.pack_summary(rows, summary['converter_field']),
            'sampler pack summary does not match its file counts')
    require(all(summary['fields'].get(field, {}).get('nonempty', 0) > 0 for field in fields),
            'sample does not cover every mapped text field')
    if summary['docs_with_think_or_tool_call'] * 1000 > summary['docs']:
        decision = decisions.get(report.get('tsai_disposition'), {})
        require(decision.get('status') == 'APPROVED' and decision.get('kind') == 'special_tokens'
                and decision.get('authority') == 'TSAI' and decision.get('reference')
                and decision.get('execution_request_sha256') == scope
                and pack in decision.get('pack_ids', [])
                and decision.get('sample_sha256') == sample_pin['sha256'],
                'think/tool-call prevalence requires a current TSAI disposition')


def check_downstream(report, request, entry, root):
    sys.path.insert(0, str(ROOT.parent / 'dedup'))
    try:
        import global_dedup_sharded as r2b
        from overlap_rules import domain, lexer
    finally:
        sys.path.pop(0)

    pack = entry['pack_id']
    downstream = request.get('downstream')
    require(isinstance(downstream, dict), 'missing downstream config pins')
    configs = {}
    for kind in ('global_dedup', 'r2b'):
        require(isinstance(downstream.get(kind), dict), 'missing downstream config pin: ' + kind)
        configs[kind] = config = read(pinned_file(root, downstream[kind]))
        order = config.get('pack_order')
        require(isinstance(order, list) and all(isinstance(p, str) and p for p in order)
                and len(set(order)) == len(order) and pack in order, 'missing or invalid pack_order: ' + kind)
        licences = config.get('licence_usable')
        require(isinstance(licences, dict) and type(licences.get(pack)) is bool,
                'explicit licence_usable entry required: ' + kind)
        require(licences[pack], 'licence_usable is false: ' + kind)
    require(configs['r2b'].get('lanes_file') == CAPS.as_posix(), 'R2b must use the approved caps table')
    require(downstream.get('caps_sha256') == digest(CAPS_PATH), 'missing or stale R2b caps table pin')
    try:
        lanes, caps = r2b.read_lanes_file(CAPS_PATH)
    except r2b.Fatal:
        raise GateError('invalid R2b caps table') from None
    lane = report.get('lane')
    require(isinstance(lane, str) and lane and lanes.get(pack) == lane, 'invalid or unregistered R2b lane')
    require('lane_cap_b' in report, 'missing R2b lane cap')
    cap = report['lane_cap_b']
    require((cap is None or type(cap) in (int, float)) and cap == caps[lane],
            'R2b lane cap differs from the approved table')
    metadata = entry['metadata']
    if pack.startswith('code-') or metadata['lane'] == 'code' or metadata['domain'] == 'code':
        try:
            registered = domain(pack) == 'code' and lexer(pack) is not None
        except (ValueError, KeyError, ImportError):
            registered = False
        require(registered, 'pack has no supported downstream code lexer')


def require_gold_harm_tiers(reports, decision, pack_id):
    plans = decision.get('gold_harm_tiers')
    require(isinstance(plans, dict), 'gold/harm requires a reviewed tier plan by pack')
    approved = plans.get(pack_id)
    require(approved in (['R', 'T'], ['R', 'N']),
            'gold/harm requires an approved R+T or R+N plan for this pack')
    tiers = [report.get('tier') for report in reports]
    require(len(tiers) == len(approved) and all(tier in approved for tier in tiers)
            and all(tier in tiers for tier in approved),
            'gold/harm requires exactly one passing report per approved tier')
    for report in reports:
        if report['tier'] == 'R':
            continue
        reviewers, authors = report.get('reviewers'), report.get('authors')
        require(all(isinstance(names, list) and names
                    and all(isinstance(name, str) and name.strip() for name in names)
                    for names in (reviewers, authors)),
                'gold/harm reader and author lists must be nonempty')
        readers = {name.strip().casefold() for name in reviewers}
        author_ids = {name.strip().casefold() for name in authors}
        require(len(readers) >= 2 and readers.isdisjoint(author_ids),
                'gold/harm requires two independent readers distinct from authors')


def validate(request_path, assessment, decisions, evidence_root, stage):
    request = read(request_path)
    schema = read(ROOT / 'contracts/execution-request.schema.json')
    jsonschema.Draft202012Validator(schema).validate(request)
    request_hash = digest(request_path)
    require(re.fullmatch('[0-9a-f]{40}', request['implementation_revision'] or '') is not None,
            'implementation revision unresolved')
    require(re.fullmatch('[0-9a-f]{64}', request['cleaner_sha256'] or '') is not None,
            'cleaner hash unresolved')
    require(all(type(v) is int and v > 0 for v in request['resources'].values()),
            'resource limits unresolved')
    require(all(request['outputs'].values()), 'output locations unresolved')
    require(assessment['schema_version'] == 1 and decisions['schema_version'] == 1,
            'unsupported assessment/decision schema')
    require(assessment['execution_request_sha256'] == request_hash,
            'assessment scope is stale')
    registry_pin = request.get('source_registry')
    require(registry_pin is not None, 'missing source registry pin')
    registry = onboarding.validate_registry(read(pinned_file(evidence_root, registry_pin)))
    tokenizer_sha, special = tokenizer_scope()
    require(request.get('tokenizer_sha256') == tokenizer_sha, 'request tokenizer pin is missing or stale')
    sources = request['sources']
    by_source = {source['pack_id']: source for source in sources}
    ids = [s['pack_id'] for s in sources]
    require(len(set(ids)) == len(ids), 'duplicate request pack ID')
    for source in sources:
        entry = registry.get(source['pack_id'])
        require(entry is not None and entry['source_id'] == source['source_id']
                and entry['revision'] == source['revision'] and entry['upstream_split'] == 'train',
                'source registry identity or revision mismatch')
        require(source['pack_id'].startswith('b2-') and source['selection'] == 'proposed',
                'pack must be an explicitly proposed B2 candidate')
        require(source['revision'] and source['volume']['limit'] is not None,
                'source revision or volume unresolved')
        require(source['source_id'] != 'UNRESOLVED' and all(
            a['path'] != 'UNRESOLVED' and a['sha256'] for a in source['assets']),
            'source assets unresolved')
    packs = assessment['packs']
    require(len({p['pack_id'] for p in packs}) == len(packs), 'duplicate assessment pack ID')
    require({p['pack_id'] for p in packs} == set(ids), 'assessment pack scope differs')
    decision_rows = decisions['decisions']
    require(len({d['id'] for d in decision_rows}) == len(decision_rows), 'duplicate decision ID')
    by_decision = {d['id']: d for d in decision_rows}
    gates, approvals = STAGES[stage]
    for pack in packs:
        require(pack['implementation_revision'] == request['implementation_revision'],
                'pack implementation revision mismatch')
        pack_id = pack['pack_id']
        source = by_source[pack_id]
        entry = registry[pack_id]
        for name in gates:
            gate = pack['gates'].get(name)
            require(gate is not None, 'missing required gate: ' + name)
            require(gate['status'] == 'PASS' and not gate['blockers'],
                    pack['pack_id'] + ': gate not passed: ' + name)
            require(bool(gate['evidence']), 'missing gate evidence: ' + name)
            reports = []
            for evidence in gate['evidence']:
                report = read(pinned_file(evidence_root, evidence))
                require(report['result'] == 'PASS' and report['gate'] == name
                        and report['pack_id'] == pack['pack_id'], 'report result or scope mismatch')
                require(report['implementation_revision'] == request['implementation_revision']
                        and report['cleaner_sha256'] == request['cleaner_sha256']
                        and report['execution_request_sha256'] == request_hash,
                        'stale report revision, cleaner or input scope')
                reports.append(report)
            if name == 'special_tokens':
                require(len(reports) == 1, 'exactly one special-token report is required')
                check_special(reports[0], source, entry, tokenizer_sha, special,
                              by_decision, request_hash, evidence_root)
            if name == 'dispatch_downstream':
                require(len(reports) == 1, 'exactly one downstream registration report is required')
                check_downstream(reports[0], request, entry, evidence_root)
            if name == 'gold_harm':
                adoption = by_decision[request['decision_references']['cleaner_adoption']]
                require_gold_harm_tiers(reports, adoption, pack['pack_id'])
        for name in approvals:
            approval = pack['approvals'][name]
            require(approval['status'] == 'APPROVED', 'approval pending: ' + name)
            ref = approval['decision_reference']
            require(ref == request['decision_references'][name], 'decision reference mismatch')
            decision = by_decision[ref]
            require(decision['status'] == 'APPROVED' and decision['kind'] == name
                    and decision['execution_request_sha256'] == request_hash
                    and pack['pack_id'] in decision['pack_ids']
                    and decision['authority'] and decision['reference'],
                    'decision pending, revoked or scope mismatch')
    return {'schema_version': 1, 'result': 'PASS', 'stage': stage,
            'execution_request_sha256': request_hash, 'packs': sorted(ids),
            'limitation': 'Offline preflight; decision authenticity and authority require human review.'}


def validate_files(request, assessment, decisions, decisions_sha256, evidence_root, stage):
    require(digest(decisions) == decisions_sha256, 'decision registry hash mismatch')
    return validate(request, read(assessment), read(decisions), evidence_root, stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('request', 'assessment', 'decisions', 'evidence-root'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--decisions-sha256', required=True)
    parser.add_argument('--stage', choices=STAGES, required=True)
    args = parser.parse_args()
    try:
        result = validate_files(args.request, args.assessment, args.decisions,
                                args.decisions_sha256, args.evidence_root, args.stage)
        result['assessment_sha256'] = digest(args.assessment)
        result['decisions_sha256'] = args.decisions_sha256
    except (ValueError, KeyError, TypeError, OSError, jsonschema.ValidationError) as exc:
        # Do not echo input payloads or report content into terminal logs.
        print(json.dumps({'result': 'BLOCKED', 'error_type': type(exc).__name__,
                          'reason': str(exc) if isinstance(exc, GateError)
                          else 'Malformed or missing input; check the documented contract.'}))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
