"""PRD-2 sampling design: seeded, language-filtered, no fallback; synthetic Parquet only."""
import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import prd2_sampling as prd2
from adapters import AdapterError


def reader(langs, *, group_rows=10, exts=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    n = len(langs)
    columns = {'content': [f'row {i}' for i in range(n)], 'lang': langs,
               'max_stars_repo_path': [f'nb{i}.ipynb' for i in range(n)]}
    if exts is not None:
        columns['ext'] = exts
    sink = io.BytesIO()
    pq.write_table(pa.table(columns), sink, row_group_size=group_rows)
    return pq.ParquetFile(io.BytesIO(sink.getvalue()))


def sample(r, language, groups=3, rows=4, seed=974):
    return prd2.language_sample(r, language=language, field='content', rows_per_group=rows,
                                groups_per_asset=groups, seed=seed, identity='hub/rev/asset')


def test_language_sample_returns_only_that_language_with_true_ordinals():
    langs = (['python'] * 8 + ['julia', 'r']) * 6
    rows, ordinals, selections = sample(reader(langs), 'julia')
    assert rows and all(r['lang'] == 'julia' for r in rows)
    assert all(langs[i] == 'julia' for i in ordinals)
    assert [r['content'] for r in rows] == [f'row {i}' for i in ordinals]
    assert [s['eligible_rows'] for s in selections] == [1, 1, 1]
    assert sum(s['shortfall'] for s in selections) == 9          # recorded, never filled from elsewhere


def test_language_sample_is_seeded_and_independent_per_language():
    langs = ['python', 'julia', 'r', 'python', 'julia'] * 24
    r = reader(langs)
    assert sample(r, 'python')[1] == sample(r, 'python')[1]
    assert sample(r, 'python')[1] != sample(r, 'python', seed=975)[1]
    assert not set(sample(r, 'python')[1]) & set(sample(r, 'julia')[1])


def test_language_sample_checks_extension_and_aliases():
    langs = ['Python', 'python', 'py', 'julia']
    rows, ordinals, _ = sample(reader(langs * 5, exts=['py', 'jl', 'py', 'jl'] * 5, group_rows=20), 'python', groups=1, rows=10)
    assert ordinals and all(i % 4 in (0, 2) for i in ordinals)     # row 1 claims python but ext jl: unresolved, excluded


def test_language_sample_requires_labels():
    import pyarrow as pa
    import pyarrow.parquet as pq
    sink = io.BytesIO()
    pq.write_table(pa.table({'content': ['x']}), sink)
    with pytest.raises(AdapterError):
        sample(pq.ParquetFile(io.BytesIO(sink.getvalue())), 'python')


def test_plan_keeps_six_groups_and_the_2_dec_replay_design():
    design = prd2.packs()
    assets = {'bigcode/starcoderdata@' + prd2.STARCODER[1] + ':awk/': ['awk/a.parquet'],
              'bigcode/starcoderdata@' + prd2.STARCODER[1] + ':makefile/': ['makefile/a.parquet', 'makefile/b.parquet']}
    assert prd2.plan(design['b2-starcoderdata-other-languages-awk'], assets)[1:] == (1, 6)
    assert prd2.plan(design['b2-starcoderdata-other-languages-makefile'], assets)[1:] == (2, 3)
    replay = [p for p, d in design.items() if d['kind'] == 'historical-168-replay']
    assert len(replay) == 7 and all((design[p]['asset_mib'], design[p]['pack_mib'], design[p]['rows_per_group']) == (12, 32, 4)
                                    for p in replay)
    assert sum(d['kind'] == 'notebook-script' for d in design.values()) == 3


@pytest.mark.parametrize('text,form', [
    ('mysql -u root -prealpass9 app', 'mysql_p_flag'), ('mysqldump --password=realpass9 db', 'password_option'),
    ('sshpass -p realpass9 ssh h', 'sshpass_p'), ('export DB_PASSWORD=realpass9', 'password_env_assignment'),
    ('curl -u admin:realpass9 https://x', 'curl_user_password'),
])
def test_unmasked_credential_forms_count_literals(text, form):
    assert prd2.CREDENTIAL_FORMS[form].search(text)


@pytest.mark.parametrize('text', ['mysql -u root -p$PW app', 'mysql -u root -p app', '--password="$PW"', 'sshpass -p "$PASS" ssh h',
                                  'DB_PASSWORD=${SECRET}', 'curl -u admin:$TOKEN https://x', 'curl -u "${U}:${P}" https://x'])
def test_unmasked_credential_forms_skip_variables(text):
    assert not any(p.search(text) for p in prd2.CREDENTIAL_FORMS.values())


def test_built_candidate_applies_prd2_rules_on_the_real_route(tmp_path, monkeypatch):
    """The real cleaner path (rule registry), not only the helper functions."""
    from cleaning_trial import load_cleaner
    import integration_proposal as integration
    monkeypatch.chdir(tmp_path)
    proposal = integration.prepare(tmp_path / 'out/proposal', login_markup_experiments=True)
    candidate = load_cleaner(tmp_path / 'out/proposal/candidate_clean.py', proposal['candidate_sha256'])
    login = '@'.join(('deploy', 'web01.internal.io'))
    mail = '@'.join(('jane.doe', 'gmail.com'))
    pad = 'Build notes for the service.\n'
    cases = [
        ('b2-starcoderdata-other-languages-shell', 'mysql -u root -pSynth3tic9 app\n', 'mysql -u root -p<SECRET> app\n'),
        ('b2-starcoderdata-other-languages-dockerfile', 'ENV MYSQL_PASS=Synth3ticRandomValue0\n', 'ENV MYSQL_PASS=<SECRET>\n'),
        ('b2-starcoderdata-other-languages-shell', 'sudo -u app ssh ' + login + '\n', 'sudo -u app ssh ' + login + '\n'),
        ('b2-starcoderdata-other-languages-shell', 'git push https://$($env:GH_TOKEN)@github.com/o/r\n',
         'git push https://$($env:GH_TOKEN)@github.com/o/r\n'),
        ('b2-starcoderdata-github-issues', 'Mail jane.doe&#64;gmail.com\n', 'Mail <EMAIL>\n'),
        ('b2-starcoderdata-other-languages-markdown', '<p>jane.doe&#x40;gmail.com</p>\n', '<p><EMAIL></p>\n'),
        ('b2-starcoderdata-other-languages-shell', 'echo ' + mail + '\n', 'echo <EMAIL>\n'),
        # review of cee3d4b3: a trailing colon does not exempt a literal password ...
        ('b2-starcoderdata-other-languages-shell', 'mysql -pSynth3tic9: app\n', 'mysql -p<SECRET> app\n'),
        ('b2-starcoderdata-other-languages-shell', 'sshpass -p Synth3tic9: ssh host\n', 'sshpass -p <SECRET> ssh host\n'),
        ('b2-starcoderdata-other-languages-dockerfile', 'ENV DB_PASSWORD=Synth3tic9:\n', 'ENV DB_PASSWORD=<SECRET>\n'),
        ('b2-starcoderdata-other-languages-shell', 'DB_PASSWORD=Synth3tic9:\n', 'DB_PASSWORD=<SECRET>\n'),
        # ... while a batch prompt (set /p) keeps its prompt text.
        ('b2-starcoderdata-other-languages-batchfile', 'set /p PASSWORD=Password:\n', 'set /p PASSWORD=Password:\n'),
        ('b2-starcoderdata-other-languages-batchfile', 'set PASSWORD=Synth3tic9:\n', 'set PASSWORD=<SECRET>\n'),
    ]
    for pack, text, expected in cases:
        action, out = candidate.clean({'pack_id': pack, 'lang_label': 'en', 'text': pad + text})
        assert out == pad + expected, (pack, text, out)
        assert action == ('keep' if expected == text else 'fix')
        assert candidate.clean({'pack_id': pack, 'lang_label': 'en', 'text': out})[1] == out
    row = next(p for p in proposal['packs'] if p['pack_id'] == 'b2-starcoderdata-other-languages-shell')
    assert 'B2-PROPOSAL-CLI-CREDENTIAL-001' in row['route']['rule_ids']
