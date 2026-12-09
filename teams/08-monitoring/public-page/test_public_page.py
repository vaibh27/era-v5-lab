"""Tests for the public page and exporter."""
import importlib.util
import json
from pathlib import Path
import re
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'grafana'))
import exporter
import queries
import test_public_dashboard as public


def test_queries_use_only_public_sources_and_parameter():
    for key, sql in queries.QUERIES.items():
        assert not any(term in sql.lower() for term in public.FORBIDDEN_SQL_TERMS), key
        for table in re.findall(r'\b(?:FROM|JOIN)\s+([A-Za-z_][\w]*)', sql, re.I):
            assert table in public.ALLOWED_TABLES or public.ROLLUP_TABLE.match(table), (key, table)
        assert '$run' not in sql
        assert not re.search(r'\{(?!run:String\})', sql)
        if key != 'composition': assert '{run:String}' in sql


def test_clickhouse_endpoint_is_configurable_and_run_is_encoded(monkeypatch):
    monkeypatch.setenv('PUBLIC_CH_USER', 'reader')
    monkeypatch.setenv('PUBLIC_CH_PASSWORD', 'secret')
    monkeypatch.setenv('PUBLIC_CH_URL', 'https://clickhouse.example:8443/')
    requests = []

    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return b'{"value":1}\n'

    def open_request(request, timeout):
        requests.append(request)
        return Response()

    monkeypatch.setattr(exporter.urllib.request, 'urlopen', open_request)
    assert exporter.read_query('SELECT 1', 'run 1') == [{'value': 1}]
    assert requests[0].full_url == 'https://clickhouse.example:8443/?param_run=run+1'


@pytest.mark.parametrize('endpoint', ['file:///etc/passwd', 'http://user:secret@localhost/',
                                      'http://example.com/?x=1', 'http://example.com/#fragment'])
def test_clickhouse_endpoint_rejects_invalid_urls(monkeypatch, endpoint):
    monkeypatch.setenv('PUBLIC_CH_USER', 'reader')
    monkeypatch.setenv('PUBLIC_CH_PASSWORD', 'secret')
    monkeypatch.setenv('PUBLIC_CH_URL', endpoint)
    with pytest.raises(ValueError, match='PUBLIC_CH_URL'):
        exporter.read_query('SELECT 1', 'run')


@pytest.mark.parametrize('bad', ['h100', '@someone', 'bad\u2014text', 'bad\u2013text'])
def test_safety_failure_retains_previous_file(tmp_path, bad):
    target = tmp_path / 'data.json'
    target.write_text('previous', encoding='utf8')
    with pytest.raises(ValueError): exporter.write_snapshot(target, {'notice': bad})
    assert target.read_text(encoding='utf8') == 'previous'


def test_atomic_serialization_error_retains_file(tmp_path):
    target = tmp_path / 'data.json'
    target.write_text('previous', encoding='utf8')
    with pytest.raises(ValueError): exporter.write_snapshot(target, {'generated_at': '2026-12-05T00:00:00+05:30', 'value': float('nan')})
    assert target.read_text(encoding='utf8') == 'previous'


def test_page_has_no_external_script_or_data_innerhtml():
    text = (HERE / 'site/index.html').read_text(encoding='utf8')
    assert not re.search(r'<script[^>]+src\s*=', text, re.I)
    assert 'innerHTML' not in text
    assert '\u2013' not in text and '\u2014' not in text


def test_approved_descriptions_cover_panels():
    approved = public._approved_sentences()
    assert set(exporter.TITLES.values()) == set(approved)
    assert exporter.descriptions() == approved


def test_pin_identity_and_bom(tmp_path):
    sys.path.insert(0, str(HERE.parent / 'grafana'))
    from pin_public import pin_dashboard
    original = {'uid': 'original', 'title': 'Trial', 'panels': [], 'templating': {'list': []}}
    a, b = pin_dashboard(original, 'run-a'), pin_dashboard(original, 'run-b')
    assert a['uid'] != b['uid'] and a['uid'] != original['uid']
    assert 'run-a' in a['title'] and 'run-b' in b['title']


@pytest.mark.skipif(not public._ch_moe_up(), reason='local ClickHouse unavailable')
def test_bucket_averages_and_exact_endpoints_and_evaluations():
    source = "SELECT number AS step, 'Training' AS run_id, toFloat64(number * number + 1) AS value FROM numbers(1200)"
    sql = exporter.chart_query('training_loss', source)
    rows = [json.loads(line) for line in public._ch_moe(sql + ' FORMAT JSONEachRow').splitlines()]
    assert len(rows) <= 401
    assert (int(rows[0]['step']), float(rows[0]['value'])) == (0, 1)
    assert (int(rows[-1]['step']), float(rows[-1]['value'])) == (1199, 1199**2 + 1)
    sample = next(row for row in rows if int(row['step']) == 3)
    assert float(sample['value']) == pytest.approx((2 + 5 + 10) / 3)
    eval_source = "SELECT number AS step, 'run validation_loss' AS series, toFloat64(number) AS value FROM numbers(500)"
    eval_sql = exporter.chart_query('heldout_loss', eval_source)
    evaluations = [json.loads(line) for line in public._ch_moe(eval_sql + ' FORMAT JSONEachRow').splitlines()]
    assert len(evaluations) == 500
    assert all(int(row['step']) == float(row['value']) for row in evaluations)


def test_public_rule_patterns_match():
    assert exporter.HARDWARE_OR_COST.pattern == public.HARDWARE_OR_COST.pattern
    assert exporter.HARDWARE_OR_COST.flags == public.HARDWARE_OR_COST.flags


@pytest.mark.skipif(not public._ch_moe_up(), reason='local ClickHouse unavailable')
def test_dryrun_queries_and_thinning():
    def q(sql):
        return [json.loads(line) for line in public._ch_moe(sql.replace('{run:String}', "'dryrun2-1234'") + ' FORMAT JSONEachRow').splitlines() if line]
    assert int(q(queries.QUERIES['tile_step'])[0]['value']) == 1221
    assert float(q(queries.QUERIES['tile_bpb'])[0]['Latest BPB']) == pytest.approx(2.0560865)
    assert float(q(queries.QUERIES['tile_bpb'])[0]['Change vs previous eval']) == pytest.approx(-.037023, abs=.00001)
    assert int(q(queries.QUERIES['tile_tokens'])[0]['tokens_trained']) == 8365665
    rows = q(exporter.chart_query('training_loss', queries.QUERIES['training_loss']))
    assert len(rows) <= 400
    assert int(rows[0]['step']) == 1 and int(rows[-1]['step']) == 1221
    assert len(q(exporter.chart_query('heldout_bpb', queries.QUERIES['heldout_bpb']))) == 26


@pytest.mark.skipif(not public._ch_moe_up(), reason='local ClickHouse unavailable')
def test_duplicate_steps_and_multiple_ranks():
    import uuid
    run = 'test-public-' + uuid.uuid4().hex[:12]
    rows = [
        {'run_id':run, 'step':1, 'time':'2026-12-01 00:00:01.000', 'rank':0, 'name':'train/scored_tokens', 'value':100},
        {'run_id':run, 'step':1, 'time':'2026-12-01 00:00:02.000', 'rank':0, 'name':'train/scored_tokens', 'value':120},
        {'run_id':run, 'step':1, 'time':'2026-12-01 00:00:02.000', 'rank':0, 'name':'perf/step_ms', 'value':1000},
        {'run_id':run, 'step':2, 'time':'2026-12-01 00:00:03.000', 'rank':0, 'name':'train/scored_tokens', 'value':80},
        {'run_id':run, 'step':2, 'time':'2026-12-01 00:00:03.000', 'rank':0, 'name':'perf/step_ms', 'value':1000},
    ]
    def read(key):
        sql = queries.QUERIES[key].replace('{run:String}', "'" + run + "'")
        return json.loads(public._ch_moe(sql + ' FORMAT JSONEachRow').strip())
    try:
        public._ch_moe('INSERT INTO metrics_raw FORMAT JSONEachRow', '\n'.join(map(json.dumps, rows)).encode())
        assert float(read('tile_tokens')['tokens_trained']) == 200
        assert float(read('tile_throughput')['throughput']) == 100
        extra = dict(rows[-2], rank=1)
        public._ch_moe('INSERT INTO metrics_raw FORMAT JSONEachRow', json.dumps(extra).encode())
        assert read('tile_tokens')['tokens_trained'] is None
        assert read('tile_throughput')['throughput'] is None
    finally:
        public._ch_moe("ALTER TABLE metrics_raw DELETE WHERE run_id = '" + run + "' SETTINGS mutations_sync = 2")


def test_exported_chart_descriptions_match_approved():
    data = exporter.build_data('run', 'Test run', query=lambda sql, run: [])
    approved = public._approved_sentences()
    for chart in data['charts'].values():
        assert chart['description'] == approved[chart['title']]
    assert data['composition']['description'] == approved[data['composition']['title']]


def test_pinning_accepts_bom_and_sets_identity(tmp_path):
    import subprocess
    source = tmp_path / 'source.json'
    output = tmp_path / 'pinned.json'
    source.write_text(json.dumps({'uid': 'original', 'title': 'Trial', 'panels': [], 'templating': {'list': []}}), encoding='utf-8-sig')
    script = HERE.parent / 'grafana' / 'pin_public.py'
    subprocess.run([sys.executable, str(script), str(source), str(output), 'run-a'], check=True)
    actual = json.loads(output.read_text(encoding='utf8'))
    assert actual['uid'] != 'original' and actual['title'] == 'Trial | run-a'
    assert not output.read_bytes().startswith(b'\xef\xbb\xbf')


def test_section_navigation_anchors_and_targets():
    from html.parser import HTMLParser

    class Sections(HTMLParser):
        def __init__(self):
            super().__init__()
            self.links = set()
            self.ids = set()

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag == 'a':
                self.links.add(attrs.get('href'))
            if 'id' in attrs:
                self.ids.add(attrs['id'])

    parser = Sections()
    parser.feed((HERE / 'site/index.html').read_text(encoding='utf8'))
    assert {'#overview', '#details', '#about'} <= parser.links
    assert {'overview', 'details', 'about'} <= parser.ids


def test_public_series_names_and_parallel_arrays():
    assert exporter.series_name('heldout_loss', 'some-run validation_loss') == 'Held-out loss'
    assert exporter.series_name('heldout_loss', 'some-run loss_ntp') == 'Training loss'
    assert exporter.series_name('tokens_per_byte', 'some-run all') == 'All text'
    assert exporter.series_name('tokens_per_byte', 'some-run hi') == 'Hindi'
    assert exporter.rounded(2.056086544) == 2.0561
    data = exporter.build_data('run', 'Test run', query=lambda sql, run: [])
    assert all('series' in chart for chart in data['charts'].values())


def test_exported_series_have_numeric_parallel_arrays_and_public_labels():
    def fake_query(sql, run):
        if 'row_number()' in sql:
            return [{'step': '1', 'series': 'internal-run loss_ntp', 'value': 1.23456789}]
        return []
    data = exporter.build_data('internal-run', 'Test run', query=fake_query)
    for chart in data['charts'].values():
        for series in chart['series']:
            assert set(series) == {'name', 'x', 'y'}
            assert 'internal-run' not in series['name']
            assert series['x'] == [1] and series['y'] == [1.2346]


def test_unchanged_data_keeps_mtime_and_status_updates(tmp_path):
    path = tmp_path / 'data.json'
    data = {'generated_at': '2026-12-05T12:00:00+05:30', 'value': 42}
    exporter.write_snapshot(path, data)
    previous_mtime = path.stat().st_mtime_ns
    first = json.loads((tmp_path / 'status.json').read_text(encoding='utf8'))
    data['generated_at'] = '2026-12-05T12:00:10+05:30'
    exporter.write_snapshot(path, data)
    second = json.loads((tmp_path / 'status.json').read_text(encoding='utf8'))
    assert path.stat().st_mtime_ns == previous_mtime
    assert first['data_hash'] == second['data_hash']
    assert first['generated_at'] != second['generated_at']
    data['value'] = 43
    exporter.write_snapshot(path, data)
    third = json.loads((tmp_path / 'status.json').read_text(encoding='utf8'))
    assert third['data_hash'] != second['data_hash']
    assert json.loads(path.read_text(encoding='utf8'))['value'] == 43


@pytest.mark.skipif(not public._ch_moe_up(), reason='local ClickHouse unavailable')
def test_step_zero_without_evaluation_is_not_excluded():
    base = "SELECT number AS step, 'run' AS run_id, toFloat64(number) AS value FROM numbers(4)"
    for key in ('training_loss', 'tokens_per_second', 'step_time'):
        rows = [json.loads(line) for line in public._ch_moe(exporter.chart_query(key, base) + ' FORMAT JSONEachRow').splitlines()]
        assert [int(row['step']) for row in rows] == [0, 1, 2, 3]
    eval_source = "SELECT number AS step, 'run validation_loss' AS series, toFloat64(number) AS value FROM numbers(4)"
    rows = [json.loads(line) for line in public._ch_moe(exporter.chart_query('heldout_loss', eval_source) + ' FORMAT JSONEachRow').splitlines()]
    assert int(rows[0]['step']) == 0
    rows = [json.loads(line) for line in public._ch_moe(exporter.chart_query('learning_rate', base) + ' FORMAT JSONEachRow').splitlines()]
    assert int(rows[0]['step']) == 0


@pytest.mark.skipif(not public._ch_moe_up(), reason='local ClickHouse unavailable')
def test_smoothed_training_starts_after_initial_placeholder():
    for key, raw in (('training_loss_smooth', 'training_loss'), ('tokens_per_second_smooth', 'tokens_per_second')):
        sql = exporter.chart_query(key, queries.QUERIES[key]).replace('{run:String}', "'dryrun2-1234'")
        smoothed = [json.loads(line) for line in public._ch_moe(sql + ' FORMAT JSONEachRow').splitlines()]
        assert int(smoothed[0]['step']) == 1
        source = queries.QUERIES[raw].replace('{run:String}', "'dryrun2-1234'")
        row = json.loads(public._ch_moe('SELECT * FROM (' + source + ') WHERE step = 1 FORMAT JSONEachRow').splitlines()[0])
        assert float(smoothed[0]['value']) == pytest.approx(float(row['value']))


@pytest.mark.skipif(not public._ch_moe_up(), reason='local ClickHouse unavailable')
def test_without_source_identity_does_not_drop_zero_training_loss():
    source = ("SELECT number AS step, 'run loss_ntp' AS series, toFloat64(number) AS value FROM numbers(4) "
              "UNION ALL SELECT number AS step, 'run validation_loss' AS series, toFloat64(number) AS value FROM numbers(4)")
    sql = exporter.chart_query('heldout_loss', source)
    rows = [json.loads(line) for line in public._ch_moe(sql + ' FORMAT JSONEachRow').splitlines()]
    assert any(int(row['step']) == 0 and row['series'].endswith('loss_ntp') for row in rows)
    assert any(int(row['step']) == 0 and row['series'].endswith('validation_loss') for row in rows)


@pytest.mark.skipif(not public._ch_moe_up(), reason='local ClickHouse unavailable')
def test_initial_evaluation_removes_all_training_fields_but_preserves_other_step_zero():
    import uuid
    run = 'test-public-' + uuid.uuid4().hex[:12]
    initial = '2026-12-01 00:00:00.000'
    separate = '2026-12-01 00:00:01.000'
    rows = [{'run_id': run, 'step': 0, 'rank': 0, 'time': initial, 'name': name, 'value': value}
            for name, value in [('val/bpb', 2.0), ('lr', .001), ('loss_ntp', 0),
                                ('tokens_per_second', 0), ('perf/step_ms', 0), ('train/scored_tokens', 4)]]
    rows += [{'run_id': run, 'step': 0, 'rank': 0, 'time': separate, 'name': 'lr', 'value': .00002},
             {'run_id': run, 'step': 1, 'rank': 0, 'time': separate, 'name': 'lr', 'value': .0000164}]
    try:
        public._ch_moe('INSERT INTO metrics_raw FORMAT JSONEachRow', '\n'.join(map(json.dumps, rows)).encode())
        sql = exporter.without_initial_training('SELECT name, step, time, value FROM metrics_raw WHERE run_id = {run:String}')
        sql = sql.replace('{run:String}', "'" + run + "'")
        got = [json.loads(line) for line in public._ch_moe(sql + ' FORMAT JSONEachRow').splitlines()]
        assert sorted(row['name'] for row in got) == ['lr', 'lr', 'val/bpb']
        assert sorted(float(row['value']) for row in got) == pytest.approx([.0000164, .00002, 2.0])
        chart = exporter.chart_query('learning_rate', queries.QUERIES['learning_rate']).replace('{run:String}', "'" + run + "'")
        values = [json.loads(line) for line in public._ch_moe(chart + ' FORMAT JSONEachRow').splitlines()]
        assert [float(row['value']) for row in values] == pytest.approx([.00002, .0000164])
    finally:
        public._ch_moe("ALTER TABLE metrics_raw DELETE WHERE run_id = '" + run + "' SETTINGS mutations_sync = 2")


@pytest.mark.skipif(not public._ch_moe_up(), reason='local ClickHouse unavailable')
def test_dryrun_initial_learning_rate_placeholder_is_removed():
    sql = exporter.chart_query('learning_rate', queries.QUERIES['learning_rate']).replace('{run:String}', "'dryrun2-1234'")
    rows = [json.loads(line) for line in public._ch_moe(sql + ' FORMAT JSONEachRow').splitlines()]
    assert int(rows[0]['step']) == 1
    assert float(rows[0]['value']) == pytest.approx(1.64e-5, rel=.01)


@pytest.mark.skipif(not public._ch_moe_up(), reason='local ClickHouse unavailable')
def test_step_bucket_loss_recomputes_without_initial_placeholder():
    run = "'dryrun2-1234'"
    sql = exporter.chart_query('bucket_loss', queries.QUERIES['bucket_loss']).replace('{run:String}', run)
    rows = [json.loads(line) for line in public._ch_moe(sql + ' FORMAT JSONEachRow').splitlines()]
    expected = json.loads(public._ch_moe(
        "SELECT avg(value) AS v FROM metrics_raw WHERE run_id = " + run +
        " AND name = 'loss_ntp' AND step BETWEEN 1 AND 99 FORMAT JSONEachRow").splitlines()[0])
    assert int(rows[0]['step']) == 0
    assert float(rows[0]['value']) == pytest.approx(float(expected['v']))


def test_rehearsal_composition_is_opt_in_and_labelled():
    def query(sql, run):
        return [{'pack_id': 'en-dclm'}] if "dataset_version = 'rehearsal-p1536'" in sql else []
    ordinary = exporter.build_data('run', 'Test run', query=query)
    assert ordinary['composition']['rows'] == []
    assert ordinary['composition']['source'] is None
    assert 'illustrative' not in ordinary['run']
    preview = exporter.build_data('run', 'Test run', query=query, sample_preview=True, rehearsal_composition=True)
    assert preview['composition']['rows'] == [{'pack_id': 'en-dclm'}]
    assert preview['composition']['source'] == 'Team 01 rehearsal, not this run'
    assert preview['run']['illustrative']['elapsed'] == '1 h 01 m'
    exporter.validate_public(preview)


def test_run_details_require_trustworthy_events():
    import datetime as dt
    now = dt.datetime(2026, 12, 5, tzinfo=dt.timezone.utc)
    def event(name, timestamp, cause=None):
        return {'event': name, 'event_time': timestamp, 'detail': json.dumps({'cause': cause})}
    start = event('job.started', '2026-12-04 00:00:00')
    assert exporter.run_details([], now) == {}
    assert exporter.run_details([start], now) == {'started': '04 Dec 2026, 05:30'}
    ended = event('job.ended', '2026-12-04 02:15:00', 'done')
    assert exporter.run_details([start, ended], now) == {
        'started': '04 Dec 2026, 05:30', 'status': 'Finished', 'elapsed': '2 h 15 m'}
    held = event('job.held', '2026-12-04 02:16:00')
    assert exporter.run_details([start, ended, held], now)['status'] == 'Held'
    queued = event('job.requeued', '2026-12-04 02:17:00')
    assert exporter.run_details([start, held, queued], now)['status'] == 'Restarting'
    assert 'status' not in exporter.run_details([start, queued, event('job.started', '2026-12-04 02:18:00')], now)
    assert 'status' not in exporter.run_details([start, ended, event('job.held', '2026-12-04 02:15:00')], now)
    assert exporter.run_details([start, event('job.ended', None)], now) == {}
    assert exporter.run_details([event('job.started', '2027-01-01 00:00:00')], now) == {}


def test_run_details_exported_individually():
    def query(sql, run):
        if sql == queries.JOB_EVENTS:
            return [{'event': 'job.started', 'event_time': '2026-01-01 00:00:00', 'detail': '{}'}]
        return []
    data = exporter.build_data('run', 'Test run', query=query)
    assert data['run']['started'] == '01 Jan 2026, 05:30'
    assert 'status' not in data['run'] and 'elapsed' not in data['run']
    page = (HERE / 'site/index.html').read_text(encoding='utf8')
    assert "byId('preview-'+key+'-wrap').hidden=!details[key]" in page


def test_notices_include_event_kind_for_public_marker():
    assert 'step AS Step, kind, multiIf' in queries.NOTICES
    page = (HERE / 'site/index.html').read_text(encoding='utf8')
    assert "checkpoint:'cp',alarm:'al',restart:'restart'" in page


def test_bucket_query_reads_raw_metrics():
    sql = queries.QUERIES['bucket_loss']
    assert 'metrics_raw' in sql and 'metrics_rollup' not in sql
    assert 'bucket_average AS value' in sql
    assert 'GROUP BY run_id, bucket_step' in sql
    assert queries.BUCKET_LOSS == sql


def test_page_assets_are_local():
    from html.parser import HTMLParser
    from urllib.parse import urlsplit

    class Assets(HTMLParser):
        def __init__(self):
            super().__init__()
            self.urls = []
        def handle_starttag(self, tag, attrs):
            self.urls.extend(value for name, value in attrs if name in ('src', 'href') and value)

    text = (HERE / 'site/index.html').read_text(encoding='utf8')
    parser = Assets()
    parser.feed(text)
    urls = parser.urls + re.findall(r'url\(\s*[\'"]?([^\s)\'"]+)', text, re.I)
    assert not re.search(r'@import\b', text, re.I)
    assert all(not urlsplit(url).netloc and not urlsplit(url).scheme for url in urls)
    for name in ('inter-latin.woff2', 'source-serif-4-latin-600.woff2'):
        assert (HERE / 'site/fonts' / name).read_bytes().startswith(b'wOF2')
        assert f'fonts/{name}' in text
    assert (HERE / 'site/fonts/OFL.txt').is_file()


def test_pinning_only_replaces_complete_run_variable():
    from pin_public import pin_dashboard
    source = {'uid': 'dashboard', 'title': 'Test', 'templating': {'list': []},
              'panels': [{'targets': [{'rawSql': 'run_id IN ($run) AND label = $run_label'}]}]}
    result = pin_dashboard(source, 'run-1')
    assert result['panels'][0]['targets'][0]['rawSql'] == "run_id IN ('run-1') AND label = $run_label"
