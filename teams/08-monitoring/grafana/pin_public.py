"""Generate a fixed-run local public dashboard; review and test before sharing."""
import argparse
import copy
import hashlib
import json
import re
from pathlib import Path


def pin_dashboard(source, run_id, datasource='era-v5-clickhouse', bucket='100', dataset_version=''):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', run_id):
        raise ValueError('run id must contain only letters, digits, dot, underscore or hyphen')
    if not re.fullmatch(r'[0-9]+', bucket):
        raise ValueError('bucket must be numeric')
    if not re.fullmatch(r'[A-Za-z0-9_.-]*', dataset_version):
        raise ValueError('invalid dataset version')
    result = copy.deepcopy(source)
    def visit(obj):
        if isinstance(obj, dict):
            for key, val in list(obj.items()):
                if isinstance(val, str) and key in ('rawSql', 'uid'):
                    substituted = (val.replace('${dataset_version:singlequote}', "'" + dataset_version + "'")
                                   .replace('${bucket}', bucket).replace('${ds}', datasource))
                    obj[key] = re.sub(r'\$run\b', lambda _: "'" + run_id + "'", substituted)
                else:
                    visit(val)
        elif isinstance(obj, list):
            for item in obj:
                visit(item)
    visit(result)
    result['templating']['list'] = []
    result['id'] = None
    suffix = hashlib.sha256(run_id.encode('utf8')).hexdigest()[:10]
    result['uid'] = (str(source.get('uid', 'dashboard'))[:25] + '-' + suffix)[:40]
    result['title'] = str(source.get('title', 'Dashboard')) + ' | ' + run_id
    for panel in result.get('panels', []):
        if panel.get('id') == 800:
            panel['options']['content'] = panel['options']['content'].replace('Run: Dry run 2', 'Run: ' + run_id)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('run_id')
    parser.add_argument('--datasource', default='era-v5-clickhouse')
    parser.add_argument('--bucket', default='100')
    parser.add_argument('--dataset-version', default='')
    args = parser.parse_args()
    result = pin_dashboard(json.loads(args.source.read_text(encoding='utf-8-sig')), args.run_id,
                           args.datasource, args.bucket, args.dataset_version)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
