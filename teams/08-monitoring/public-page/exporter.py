"""Export public ClickHouse records to a static JSON file."""
import argparse
import base64
import datetime as dt
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import urllib.parse
import urllib.request

from queries import QUERIES

HERE = Path(__file__).resolve().parent
TEAM_TEXT = HERE.parents[1] / '11-release' / 'dashboard' / 'dashboard_text.md'
HARDWARE_OR_COST = re.compile('\\b(h100|h200|h800|a100|a10g|a6000|b200|gb200|l4|l40s?|t4|v100|rtx\\s?\\d+|nvidia|amd|mi300x?|tpu|cuda|runpod|modal|kaggle|colab|aws|gcp|azure|lambda labs|vram|tflops|petaflops|gpu[- ]hours?|hostnames?|dollars?|rupees?|usd|inr)\\b|[$₹€]\\s?\\d', re.I)

TITLES = {
 'heldout_bpb': 'Held-Out Validation Bits per Byte',
 'training_loss': 'Training Loss (Next-Token)',
 'heldout_loss': 'Held-Out Validation Loss',
 'tokens_per_second': 'Training Pace: Tokens per Second',
 'learning_rate': 'Learning Rate Schedule',
 'bucket_loss': 'Training Loss (Step-Bucket Mean)',
 'tokens_per_byte': 'Tokens per Byte (All Text & by Language)',
 'expert_balance': 'Mixture-of-Experts Load Balance',
 'step_time': 'Training Pace: Step Time',
 'composition': 'Dataset and Shard Composition',
}


def descriptions():
    """Read approved chart sentences."""
    return dict(re.findall(r'^\|\s*(.+?)\s*\|\s*(This panel .+?)\s*\|\s*$', TEAM_TEXT.read_text(encoding='utf8'), re.M))


def validate_public(value):
    """Reject unsafe public strings."""
    if isinstance(value, str):
        if HARDWARE_OR_COST.search(value) or re.search(r'@[A-Za-z0-9_-]+|[\u2013\u2014]', value):
            raise ValueError('public text failed safety rules')
    elif isinstance(value, dict):
        for key, item in value.items():
            validate_public(key)
            validate_public(item)
    elif isinstance(value, list):
        for item in value:
            validate_public(item)


def without_initial_training(sql):
    """Remove training fields from a step-zero record containing evaluation fields."""
    source = ("(SELECT * FROM metrics_raw WHERE step != 0 OR name LIKE 'val/%' "
              "OR name IN ('validation_loss', 'validation_bpb') OR (run_id, rank, time) NOT IN "
              "(SELECT run_id, rank, time FROM metrics_raw WHERE run_id = {run:String} "
              "AND step = 0 AND name LIKE 'val/%'))")
    return re.sub(r'\bmetrics_raw\b', lambda _: source, sql)


def chart_query(key, sql):
    """Select at most roughly 400 samples per series, retaining endpoints."""
    sql = without_initial_training(sql)
    series = 'series' if key in ('heldout_bpb', 'heldout_loss', 'tokens_per_byte') else 'run_id'
    val = 'smooth_value' if key.endswith('_smooth') else 'value'
    base = f'SELECT step, {series} AS series, {val} AS value FROM ({sql})'
    if key == 'heldout_bpb':
        return base + ' ORDER BY step'
    is_eval = "endsWith(series, ' validation_loss')" if key == 'heldout_loss' else '0'
    bucket = 'series, intDiv(step - first_step, greatest(1, intDiv(last_step - first_step + 398, 399)))'
    return ("SELECT step, series, if(step = first_step OR step = last_step OR " + is_eval +
            ", value, bucket_mean) AS value FROM (SELECT *, row_number() OVER (PARTITION BY " + bucket +
            " ORDER BY (step = first_step OR step = last_step), step DESC) AS bucket_row, "
            "avgIf(value, step != first_step AND step != last_step) OVER (PARTITION BY " + bucket +
            ") AS bucket_mean FROM (SELECT *, min(step) OVER (PARTITION BY series) AS first_step, "
            "max(step) OVER (PARTITION BY series) AS last_step FROM (" + base + "))) "
            "WHERE step = first_step OR step = last_step OR bucket_row = 1 OR " + is_eval + " ORDER BY step")



def read_query(sql, run):
    """Run a parameterised ClickHouse query using environment credentials."""
    user = os.environ['PUBLIC_CH_USER']
    password = os.environ['PUBLIC_CH_PASSWORD']
    endpoint = os.environ.get('PUBLIC_CH_URL', 'http://127.0.0.1:8123/')
    parsed = urllib.parse.urlsplit(endpoint)
    if (parsed.scheme not in ('http', 'https') or not parsed.hostname or
            parsed.username is not None or parsed.password is not None or
            parsed.query or parsed.fragment):
        raise ValueError('PUBLIC_CH_URL must be an HTTP(S) URL without credentials, query or fragment')
    url = endpoint + ('&' if '?' in endpoint else '?') + urllib.parse.urlencode({'param_run': run})
    token = base64.b64encode((user + ':' + password).encode()).decode()
    request = urllib.request.Request(url, data=(sql + ' FORMAT JSONEachRow').encode(), headers={'Authorization': 'Basic ' + token})
    with urllib.request.urlopen(request, timeout=15) as response:
        return [json.loads(line) for line in response.read().decode().splitlines() if line]


LANGUAGES = {'en': 'English', 'hi': 'Hindi', 'bn': 'Bengali', 'ta': 'Tamil', 'te': 'Telugu',
             'mr': 'Marathi', 'gu': 'Gujarati', 'kn': 'Kannada', 'ml': 'Malayalam',
             'pa': 'Punjabi', 'or': 'Odia', 'as': 'Assamese', 'ur': 'Urdu'}


def series_name(key, name):
    """Convert stored series identifiers into public labels."""
    if name in ('Each step', 'Smoothed'):
        return name
    if key == 'heldout_loss':
        return 'Held-out loss' if name.endswith(' validation_loss') else 'Training loss'
    if key == 'tokens_per_byte':
        code = name.rsplit(' ', 1)[-1]
        return 'All text' if code == 'all' else LANGUAGES.get(code.lower(), 'Language ' + code.upper())
    return {'heldout_bpb': 'Held-out bits per byte', 'training_loss': 'Training loss',
            'tokens_per_second': 'Tokens per second', 'learning_rate': 'Learning rate',
            'bucket_loss': 'Training loss', 'expert_balance': 'Expert balance', 'step_time': 'Step time'}.get(key, 'Training')


def rounded(value):
    """Keep five significant digits for chart values."""
    return None if value is None else float(format(float(value), '.5g'))


def run_details(rows, now=None):
    """Expose only fields supported by unambiguous, timestamped job events.

    No heartbeat contract exists here, so a start alone never proves a job is
    still running. Elapsed is wall time including pauses, shown after completion.
    """
    now = now or dt.datetime.now(dt.timezone.utc)
    events = []
    for row in rows:
        try:
            stamp = dt.datetime.fromisoformat(str(row['event_time']).replace('Z', '+00:00'))
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=dt.timezone.utc)
            stamp = stamp.astimezone(dt.timezone.utc)
            if stamp > now:
                return {}
            detail = json.loads(row.get('detail') or '{}')
            if not isinstance(detail, dict):
                return {}
            events.append((stamp, row['event'], detail))
        except (KeyError, TypeError, ValueError):
            return {}
    if not events:
        return {}
    events.sort(key=lambda item: item[0])
    starts = [t for t, event, _ in events if event == 'job.started']
    result = {}
    if starts:
        ist = starts[0].astimezone(dt.timezone(dt.timedelta(hours=5, minutes=30)))
        result['started'] = ist.strftime('%d %b %Y, %H:%M')
    # Simultaneous distinct events have no trustworthy order.
    latest_time = events[-1][0]
    latest = [event for event in events if event[0] == latest_time]
    if len(latest) != 1:
        return result
    end, name, detail = latest[0]
    status = {'job.held': 'Held', 'job.requeued': 'Restarting'}.get(name)
    if name == 'job.ended' and detail.get('cause') == 'done':
        status = 'Finished'
        if starts and end >= starts[0]:
            minutes = int((end - starts[0]).total_seconds() // 60)
            result['elapsed'] = f'{minutes // 60} h {minutes % 60:02d} m'
    if status:
        result['status'] = status
    return result


def build_data(run, label, query=read_query, sample_preview=False, rehearsal_composition=False):
    """Collect a complete snapshot before writing."""
    approved = descriptions()
    charts = {}
    for key, title in TITLES.items():
        if key == 'composition':
            continue
        rows = query(chart_query(key, QUERIES[key]), run)
        if key in ('training_loss', 'tokens_per_second'):
            for row in rows: row['series'] = 'Each step'
            extra = query(chart_query(key + '_smooth', QUERIES[key + '_smooth']), run)
            for row in extra: row['series'] = 'Smoothed'
            rows += extra
        series = {}
        for row in rows:
            name = series_name(key, str(row.get('series') or ''))
            item = series.setdefault(name, {'name': name, 'x': [], 'y': []})
            item['x'].append(int(row['step']))
            item['y'].append(rounded(row['value']))
        charts[key] = {'title': title, 'description': approved[title], 'series': list(series.values())}
    tile = lambda key: (query(without_initial_training(QUERIES[key]), run) or [{}])[0]
    bpb, tok, step, pace = (tile(k) for k in ('tile_bpb', 'tile_tokens', 'tile_step', 'tile_throughput'))
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).isoformat(timespec='seconds')
    notices = query(QUERIES['notices'], run)
    for notice in notices:
        if notice.get('Step') is not None:
            notice['Step'] = int(notice['Step'])
    composition_sql = QUERIES['composition']
    if rehearsal_composition:
        composition_sql = composition_sql.replace('WHERE 0', "WHERE dataset_version = 'rehearsal-p1536'")
    composition = query(composition_sql, run)
    result = {'schema': 1, 'generated_at': now, 'run': {'label': label, 'step': int(step['value']) if step.get('value') is not None else None},
              'tiles': {'bpb': bpb.get('Latest BPB'), 'bpb_change': bpb.get('Change vs previous eval'),
                        'tokens': tok.get('tokens_trained'), 'throughput': pace.get('throughput')},
              'charts': charts, 'notices': notices,
              'composition': {'title': TITLES['composition'], 'description': approved[TITLES['composition']],
                              'rows': composition, 'source': 'Team 01 rehearsal, not this run' if rehearsal_composition else None}}
    result['run'].update(run_details(query(QUERIES['job_events'], run)))
    if sample_preview:
        result['run']['illustrative'] = {'status': 'Finished', 'elapsed': '1 h 01 m', 'started': '4 Dec, 10:30'}
    validate_public(result)
    return result


def atomic_write(path, payload):
    """Atomically replace a file."""
    name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.data-', delete=False) as temp:
            name = temp.name
            temp.write(payload)
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


def write_snapshot(path, result):
    """Atomically update changed data, then publish the latest status."""
    validate_public(result)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = dict(result)
    generated_at = content.pop('generated_at')
    payload = (json.dumps(content, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n').encode('utf8')
    digest = hashlib.sha256(payload).hexdigest()
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        atomic_write(path, payload)
    status = {'generated_at': generated_at, 'data_hash': digest}
    atomic_write(path.parent / 'status.json', (json.dumps(status, separators=(',', ':')) + '\n').encode('utf8'))
    return len(payload)


def main():
    """Run once or repeat at a fixed interval."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--out', type=Path, default=HERE / 'site' / 'data.json')
    parser.add_argument('--sample-preview', action='store_true', help='Show clearly labelled example run details')
    parser.add_argument('--rehearsal-composition', action='store_true', help='Show Team 01 rehearsal composition, labelled separately')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--once', action='store_true')
    mode.add_argument('--every', type=float)
    args = parser.parse_args()
    if args.every is not None and args.every <= 0: parser.error('--every must be positive')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    while True:
        start = time.monotonic()
        try:
            size = write_snapshot(args.out, build_data(args.run, args.label, sample_preview=args.sample_preview, rehearsal_composition=args.rehearsal_composition))
            logging.info('cycle seconds=%.3f bytes=%s', time.monotonic() - start, size)
        except Exception as exc:
            logging.error('snapshot retained: %s', exc)
            if args.once: return 1
        if args.once: return 0
        time.sleep(max(0, args.every - (time.monotonic() - start)))


if __name__ == '__main__':
    raise SystemExit(main())
