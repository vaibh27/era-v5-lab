"""Synthetic desired-behaviour controls; these are not independent source gold."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cleaning_trial import load_cleaner
import candidate_privacy as privacy
import integration_proposal as integration

MAIL = '@'.join(('jane.doe', 'gmail.com'))
LOGIN = '@'.join(('ubuntu', 'host.internal.io'))
JUMP = '@'.join(('alice', 'jump.internal.io'))
PADDING = ('The note explains a calculation and gives a reproducible result. ' * 8) + '\n\n'
CONTACT = 'Personal email: ' + MAIL + '\nHome phone: 212-555-0199\nHome: 123 Cedar Street\n'


@pytest.fixture(scope='module')
def cleaner():
    return load_cleaner(integration.CLEAN)


def safe(text, cleaner):
    return privacy._b2_safe_emails(privacy._b2_url_credentials(text), cleaner._f1_emails_only)


@pytest.mark.parametrize('text', [
    'ssh ' + LOGIN + " 'uptime'", 'ssh -p 2222 -i key.pem ' + LOGIN,
    'ssh -p2222 ' + LOGIN, 'ssh -o StrictHostKeyChecking=no ' + LOGIN,
    '@ssh ' + LOGIN, 'ssh.exe ' + LOGIN, '$ ssh ' + LOGIN, 'sudo ssh ' + LOGIN,
    'scp ' + LOGIN + ':/srv/app.tar .', 'scp -P 2222 file ' + LOGIN + ':/srv/app.tar',
    'rsync -avz file ' + LOGIN + ':/srv/', 'sftp ' + LOGIN,
    'psql ' + LOGIN, 'mysql ' + LOGIN,
    'value = "ssh ' + LOGIN + '"', '`ssh ' + LOGIN + '`',
    '<ssh://' + LOGIN + '>', 'ssh://' + LOGIN + ':2222/path',
    # Notebook and issue forms.
    '!ssh ' + LOGIN + ' uptime', '!scp ' + LOGIN + ':/srv/x.csv .', '%sx ssh ' + LOGIN,
    '@'.join(('root', 'web01.internal.io')) + ':~# ssh ' + LOGIN,
    '[' + '@'.join(('deploy', 'web01.internal.io')) + ' app]$ psql ' + LOGIN,
    '(venv) ' + LOGIN + ':~/repo$ ls',
    'subprocess.run(["ssh", "' + LOGIN + '", "uptime"])',
    "subprocess.run(['scp', 'a b', '" + LOGIN + ":/srv/'])",
    'subprocess.run(["ssh", "-o", "ProxyJump=' + JUMP + '", "' + LOGIN + '"])',
    'git clone ' + '@'.join(('git', 'github.com')) + ':org/repo.git',
])
def test_connection_targets_survive(text, cleaner):
    assert safe(text, cleaner) == text
    assert safe(safe(text, cleaner), cleaner) == text


@pytest.mark.parametrize('text', [
    'Personal email: ' + MAIL, 'mailto:' + MAIL, 'A note mentioning ssh then ' + MAIL,
    'ssh server "echo Personal email: ' + MAIL + '"',
    'ssh --unknown-option ' + MAIL, 'A quoted contact "' + MAIL + '"',
    'https://server.internal.io/contact?email=' + MAIL,
    'scp local-file-' + MAIL + ' ./destination',
    '!echo ' + MAIL, 'x = ["echo", "' + MAIL + '"]', 'Personal email: ' + MAIL + ':~# ls',
    'subprocess.run(["ssh", "' + LOGIN + '", "echo ' + MAIL + '"])',
    'Contact ' + MAIL + ': she maintains the repo',
])
def test_login_guard_does_not_exempt_contact_emails(text, cleaner):
    output = safe(text, cleaner)
    assert MAIL not in output and '<EMAIL>' in output


def test_login_and_contact_on_same_line_keep_separate_roles(cleaner):
    text = 'ssh ' + LOGIN + ' "echo Personal email: ' + MAIL + '"'
    output = safe(text, cleaner)
    assert LOGIN in output and MAIL not in output and '<EMAIL>' in output


@pytest.mark.parametrize('command', ['ssh', 'scp', 'sftp'])
@pytest.mark.parametrize('option', [
    '-J {hops}', '-J{hops}', '-J "{hops}"',
    '-o ProxyJump={hops}', '-oProxyJump={hops}',
    '-o "ProxyJump={hops}"', '-o "ProxyJump {hops}"',
    '-o \'proxyjump={hops}\'',
])
def test_jump_hosts_survive_with_ports_quotes_and_multiple_hops(command, option, cleaner):
    hops = JUMP + ':2222,gateway.internal.io,' + '@'.join(('bob', '[2001:db8::1]')) + ':22'
    destination = LOGIN + (':/srv/app.tar .' if command == 'scp' else '')
    text = command + ' ' + option.format(hops=hops) + ' ' + destination
    assert safe(text, cleaner) == text
    assert safe(safe(text, cleaner), cleaner) == text


@pytest.mark.parametrize('command', ['scp', 'rsync'])
@pytest.mark.parametrize('sources', ['one two', '"one file" two three', '-- -one two'])
def test_copy_target_after_multiple_sources_preserves_only_login(command, sources, cleaner):
    text = command + ' ' + sources + ' ' + LOGIN + ':/tmp/' + MAIL
    out = safe(text, cleaner)
    assert out == text.replace(MAIL, '<EMAIL>')
    assert safe(out, cleaner) == out


@pytest.mark.parametrize('text', [
    'ssh -J ' + JUMP + ' ' + LOGIN + ' "echo Personal email: ' + MAIL + '"',
    'ssh -oProxyJump=' + JUMP + ' ' + LOGIN + ' "echo ' + MAIL + '"',
    'scp -J ' + JUMP + ' one two ' + LOGIN + ':/tmp/' + MAIL,
])
def test_jump_hosts_do_not_exempt_remote_commands_or_copy_paths(text, cleaner):
    out = safe(text, cleaner)
    assert out == text.replace(MAIL, '<EMAIL>')
    assert safe(out, cleaner) == out


@pytest.mark.parametrize('option', [
    '-o UserKnownHostsFile=' + MAIL,
    '-o "ProxyCommand=echo ' + MAIL + '"',
    '-o "ProxyJump=' + JUMP + ',Personal email: ' + MAIL + '"',
    '-J "' + JUMP + ',Personal email: ' + MAIL + '"',
    '-J ' + MAIL + ':/contact',
    '--unknown-option ' + MAIL,
])
def test_unrelated_or_invalid_jump_options_do_not_exempt_contacts(option, cleaner):
    out = safe('ssh ' + option + ' ' + LOGIN, cleaner)
    assert MAIL not in out and '<EMAIL>' in out


@pytest.mark.parametrize('scheme', ['https', 'git+https', 'ssh', 'postgresql', 'mysql',
                                    'mysql+pymysql', 'postgresql+psycopg2', 'mongodb+srv'])
def test_url_passwords_are_masked_without_corrupting_structure(scheme, cleaner):
    text = scheme + '://user:' + '@'.join(('synthetic-password', 'host.internal.io')) + ':2222/path?q=value'
    expected = scheme + '://user:<SECRET>@host.internal.io:2222/path?q=value'
    assert safe(text, cleaner) == expected
    assert safe(expected, cleaner) == expected


@pytest.mark.parametrize('password', ['{DB_PASS}', '${PW}', '$PW', '%(pw)s', '%s', '<password>', '***',
                                      '$(DB_PASS)', '%DB_PASS%', '$env:DB_PASS', '{{password}}', '$(pw)'])
def test_url_password_template_placeholders_are_code_not_secrets(password, cleaner):
    text = 'create_engine(f"postgresql://{user}:' + password + '@localhost:5432/db")'
    assert safe(text, cleaner) == text


@pytest.mark.parametrize('host', ['$HOST', '${HOST}', '{{host}}', '%HOST%', '$env:HOST'])
@pytest.mark.parametrize('password', ['synthetic-password', '${DB_PASS:-fallback123}', '{literal:password}'])
def test_credentials_are_masked_with_template_hosts_and_literal_defaults(host, password, cleaner):
    text = 'postgres://app:' + password + '@' + host + '/db'
    expected = 'postgres://app:<SECRET>@' + host + '/db'
    assert safe(text, cleaner) == expected
    assert safe(expected, cleaner) == expected


@pytest.mark.parametrize('prefix', ['RUN ', 'COMMAND ', 'then ', 'do ', 'exec ', 'env ', 'time ', '$('])
def test_build_and_shell_command_wrappers_preserve_targets(prefix, cleaner):
    text = prefix + 'ssh ' + LOGIN + (')' if prefix == '$(' else '')
    assert safe(text, cleaner) == text


@pytest.mark.parametrize('text', [
    # PRD-2: wrappers that were masked at 7d46f0bb.
    'add_custom_target(push COMMAND scp app.tar ' + LOGIN + ':/srv/)',
    'execute_process(COMMAND ssh ' + LOGIN + ' uptime)',
    'env FOO=1 ssh ' + LOGIN, 'env -i PATH=/bin ssh ' + LOGIN, 'PGHOST=db psql ' + LOGIN,
    'sudo -u app ssh ' + LOGIN, 'sudo -E ssh ' + LOGIN, 'nohup ssh ' + LOGIN + ' &',
    'timeout 10 ssh ' + LOGIN, 'timeout -s KILL 5m ssh ' + LOGIN,
    'sshpass -p "$PASS" ssh ' + LOGIN, 'sshpass -e scp f ' + LOGIN + ':/srv/',
    'autossh -M 0 -N ' + LOGIN, 'ssh-copy-id -i key.pub ' + LOGIN,
    '\t-ssh ' + LOGIN + ' uptime', '\t@-scp f ' + LOGIN + ':/srv/', 'call ssh ' + LOGIN, 'start ssh ' + LOGIN,
    '& ssh.exe ' + LOGIN, '$ sudo -u app ssh ' + LOGIN,
    'Host web\n  HostName web01.internal.io\n  ProxyJump ' + JUMP,
    'Host web\n  ProxyJump=' + JUMP + ',' + LOGIN + ':2222',
])
def test_prd2_wrappers_and_ssh_config_preserve_targets(text, cleaner):
    assert safe(text, cleaner) == text
    assert safe(safe(text, cleaner), cleaner) == text


@pytest.mark.parametrize('text', [
    'nohup echo ' + MAIL, 'sudo -u app ssh ' + LOGIN + ' "echo ' + MAIL + '"',
    'CONTACT=' + MAIL + ' ssh ' + LOGIN, 'timeout 10 ssh ' + LOGIN + ' "mail ' + MAIL + '"',
    'ProxyJump ' + MAIL + ':/srv/x', 'ssh-keygen -C ' + MAIL, 'mysqldump ' + MAIL,
])
def test_prd2_wrappers_do_not_exempt_contacts(text, cleaner):
    out = safe(text, cleaner)
    assert MAIL not in out and '<EMAIL>' in out
    if LOGIN in text:
        assert LOGIN in out


@pytest.mark.parametrize('password', ['{self.password}', '{cfg.db.password}', "{cfg['pw']}", '{env["DB_PASS"]}',
                                      '${db.password}'])
def test_prd2_template_expressions_are_code_not_secrets(password, cleaner):
    text = 'url = f"postgresql://app:' + password + '@db.internal.io:5432/app"'
    assert safe(text, cleaner) == text


CLI_MASKED = [
    # Shapes seen on real shell/build rows in the PRD-2 scan; the values here are synthetic.
    ('mysql -h db.internal.io -u app -pSynth3tic9 appdb', 'mysql -h db.internal.io -u app -p<SECRET> appdb'),
    ('mysqldump group_2 -u root -pSynth3tic9 > dump.sql', 'mysqldump group_2 -u root -p<SECRET> > dump.sql'),
    ('until mysqladmin -uroot -psecret ping; do sleep 1; done', 'until mysqladmin -uroot -p<SECRET> ping; do sleep 1; done'),
    ("mysql -uroot -p'Synth 3tic' app", "mysql -uroot -p'<SECRET>' app"),
    ('mysql --user=root --password=Synth3tic9 -e "SELECT 1"', 'mysql --user=root --password=<SECRET> -e "SELECT 1"'),
    ('\tsshpass -p Synth@3tic scp -r maps/ root@$(REMOTE):/var/bin', '\tsshpass -p <SECRET> scp -r maps/ root@$(REMOTE):/var/bin'),
    ('curl --digest -u test:Synth3tic9 -T a.jpg "$url"/store/', 'curl --digest -u test:<SECRET> -T a.jpg "$url"/store/'),
    ('curl -s -u "ftp:Synth3tic9" "$url"', 'curl -s -u "ftp:<SECRET>" "$url"'),
    ('curl -X GET http://localhost:8080/data --user -786:Synth3tic9 > d.csv', 'curl -X GET http://localhost:8080/data --user -786:<SECRET> > d.csv'),
    ('ENV MYSQL_PASS=Synth3ticRandomValue0', 'ENV MYSQL_PASS=<SECRET>'),
    ('ENV MYSQL_ROOT_PASSWORD="Synth3tic9"', 'ENV MYSQL_ROOT_PASSWORD="<SECRET>"'),
    ('docker run -e POSTGRES_PASSWORD=Synth3tic9 -d postgres', 'docker run -e POSTGRES_PASSWORD=<SECRET> -d postgres'),
    ('export ADMIN_PASSWORD="Synth3tic9"', 'export ADMIN_PASSWORD="<SECRET>"'),
    ('ENV MYSQL_PASS Synth3ticRandomValue0', 'ENV MYSQL_PASS <SECRET>'),
    ('C:\\xampp\\mysql\\bin\\mysqldump -P 33061 -u app -pSynth3tic9 app > a.sql',
     'C:\\xampp\\mysql\\bin\\mysqldump -P 33061 -u app -p<SECRET> app > a.sql'),
    ('!mysql -uroot -pSynth3tic9 -e "DROP DATABASE x"', '!mysql -uroot -p<SECRET> -e "DROP DATABASE x"'),
    ('\tPASS=Synth3tic9', '\tPASS=<SECRET>'),
]
CLI_COLON_SUFFIX = [  # review of cee3d4b3: a trailing colon is not a prompt
    ('mysql -pSynth3tic9: app', 'mysql -p<SECRET> app'),
    ('sshpass -p Synth3tic9: ssh host', 'sshpass -p <SECRET> ssh host'),
    ('DB_PASSWORD=Synth3tic9:', 'DB_PASSWORD=<SECRET>'),
    ('set PASSWORD=Synth3tic9:', 'set PASSWORD=<SECRET>'),
    ('set /p NAME=Name: & set PASSWORD=Synth3tic9:', 'set /p NAME=Name: & set PASSWORD=<SECRET>'),
]


@pytest.mark.parametrize('text,expected', CLI_MASKED + CLI_COLON_SUFFIX)
def test_prd2_command_line_credentials_are_masked(text, expected, cleaner):
    assert safe(privacy._b2_cli_credentials(text), cleaner) == expected
    assert privacy._b2_cli_credentials(expected) == expected


CLI_STAY = [
    'mysql -u root -p app', 'mysql -u root -p$MYSQL_PW app', 'mysql -u root -p"${PW}" app', 'mysql -P3333 -u root app',
    'gcc -I/usr/local/include/mysql -DX -g -pipe -c a.c', 'mysqldump --password="$(cat /run/secrets/pw)" db',
    '--password=\\"$(<"$PASSWORD_FILE")\\"', 'geth --password node2/keystore/password.txt', 'zenity --password --width=560',
    'sshpass -p "$PASS" ssh h', 'sshpass -e ssh h', 'curl -u "$USER:$TOKEN" https://x', 'curl -u admin https://x',
    'docker run -u 1000:1000 img', 'sudo -u app:grp id', 'ROOT_DB_PASS=""', "ENV ROOT_DB_PASS=''", 'REQUIRE_PASSWORD=false',
    'BYPASS=true', 'MYSQL_ALLOW_EMPTY_PASSWORD=yes', 'set /p PASSWORD=Password:', 'DB_PASSWORD=${DB_PASSWORD:-}',
    "SHARE_PASSWORD=os.environ['SHARE_PASSWORD']", 'PW=getpass(', 'ETH_PASSWORD="/<PASSWORD>"',
    'export FASTLANE_PASSWORD=...', 'MYSQL_ROOT_PASSWORD=`<PASSWORD>`', 'db_password = "x"',
    'export GIT_ASKPASS=echo', 'SSH_ASKPASS=/usr/bin/ksshaskpass', 'PASS="\\033[32mPASS\\033[0m"',
    'gcc -I/usr/local/Cellar/mysql/8.0.23/include/mysql -DX -g -pthread -c a.c',
]
CLI_PROMPTS = ['SET /P DB_PASSWORD=Enter', 'set /p ADMIN_PASSWORD=Password: ', '\tset  /p PASS=Password for %USER%:']


@pytest.mark.parametrize('text', CLI_STAY + CLI_PROMPTS)
def test_prd2_command_line_variables_and_switches_stay(text):
    assert privacy._b2_cli_credentials(text) == text


def _cee3d4b3_cli_credentials(text):
    """The reviewed cee3d4b3 rule (colon exemption, string rebuilt per match), kept to pin the one-pass output."""
    not_secret = privacy._b2_re.compile(r'(?i)(?:true|false|yes|no|on|off|0|1|\.{2,}|x{3,}|none|null|prompt|.*:)\Z')
    spans = []
    for match in privacy._B2_CLI_CREDENTIAL.finditer(text):
        group = next((g for g, v in match.groupdict().items() if v is not None and len(g) == 2 and g[1] in 'dsb'), None)
        if group is None:
            continue
        value = match[group]
        if group == 'cb' and match['cq']:
            value = value.rstrip('"\'')
        if (not value or value[0] in '$%{<`*~/.\\' or privacy._B2_PASSWORD_PLACEHOLDER.fullmatch(value)
                or not_secret.fullmatch(value) or value == '<SECRET>'
                or text[match.end(group):match.end(group) + 1] in ('(', '[')):
            continue
        start = match.start(group)
        spans.append((start, start + len(value)))
    for start, end in reversed(spans):
        text = text[:start] + '<SECRET>' + text[end:]
    return text


def test_one_pass_cli_rule_matches_reviewed_output_on_existing_fixtures():
    texts = [t for t, _ in CLI_MASKED] + CLI_STAY + ['\n'.join(t for t, _ in CLI_MASKED), '; '.join(CLI_STAY)]
    for text in texts:
        assert privacy._b2_cli_credentials(text) == _cee3d4b3_cli_credentials(text), text


def test_cli_rule_scales_linearly():
    import time
    import prd2_sampling

    def best(n):
        text, times = prd2_sampling.bench_text(n), []
        for _ in range(3):
            start = time.perf_counter()
            assert privacy._b2_cli_credentials(text).count('<SECRET>') == n
            times.append(time.perf_counter() - start)
        return min(times)
    small, large = best(2000), best(8000)
    assert large < 8 * small + 0.05  # linear is about 4x; the rebuild-per-match rule was about 27x


@pytest.mark.parametrize('text', [
    'git push https://$($env:GITHUB_TOKEN)@github.com/org/repo.git',
    'git push "https://${1}:${2}@github.com/org/data.git" master', 'git push https://$1:' + '@'.join(('$2', 'github.com')) + '/org/data.git',
    'git clone https://$GITHUB_ACTOR:' + '@'.join(('$GITHUB_TOKEN', 'github.com')) + '/org/repo', 'url = "https://u:$(DB_PASS)@db.internal.io/x"',
])
def test_prd2_url_template_users_and_positional_parameters_stay(text, cleaner):
    assert safe(text, cleaner) == text


@pytest.mark.parametrize('password', ['$password', '$pwd', '$pw', '$Pass_1',
                                      '$ecret123'])  # documented limit: a literal spelled like a variable stays
def test_prd2_lowercase_dollar_names_are_variables_in_url_passwords(password, cleaner):
    text = 'curl -T a.cfg http://w:' + password + '@127.0.0.1:6583/drivers'
    assert safe(text, cleaner) == text


@pytest.mark.parametrize('at', ['&#64;', '&#064;', '&#x40;', '&#X40;', '&commat;'])
def test_prd2_entity_encoded_personal_emails_are_masked(at, cleaner):
    text = PADDING + '<p>Write to jane.doe' + at + 'gmail.com today.</p>\n'
    out = privacy._b2_entity_emails(text, cleaner._f1_emails_only)
    assert out == text.replace('jane.doe' + at + 'gmail.com', '<EMAIL>')
    assert privacy._b2_entity_emails(out, cleaner._f1_emails_only) == out


@pytest.mark.parametrize('address', ['person&#64;example.net', 'a&#64;b'])
def test_prd2_entity_forms_follow_the_email_rule_exemptions(address, cleaner):
    text = PADDING + 'Contact ' + address + '\n'
    assert privacy._b2_entity_emails(text, cleaner._f1_emails_only) == text


@pytest.mark.parametrize('command', ['mosh', 'plink', 'pscp'])
def test_additional_remote_commands_preserve_only_their_target(command, cleaner):
    text = command + ' ' + LOGIN + (':/srv/x .' if command == 'pscp' else ' "echo ' + MAIL + '"')
    assert safe(text, cleaner) == text.replace(MAIL, '<EMAIL>')


@pytest.mark.parametrize('suffix', ['md', 'py', 'rs', 'ac.rs'])
def test_real_domain_emails_are_not_exempt_as_file_names(suffix, cleaner):
    address = '@'.join(('personal.contact', 'private-domain.' + suffix))
    assert safe('Contact: ' + address, cleaner) == 'Contact: <EMAIL>'
    longer_domain = '@'.join(('personal.contact', 'private-domain.' + suffix + '.com'))
    assert safe('Contact: ' + longer_domain, cleaner) == 'Contact: <EMAIL>'
    profile = privacy.ExperimentalProfile({'mode': 'markup_prose', 'syntax': 'markdown'}, cleaner)
    _, output = profile.clean({'pack_id': 'b2-prose-control', 'text': PADDING + 'Contact: ' + address})
    assert address not in output and '<EMAIL>' in output


@pytest.mark.parametrize('syntax', ['html', 'markdown', 'restructuredtext', 'tex', 'rmarkdown'])
@pytest.mark.parametrize('body', ['$5\nHome phone: 212-555-0199\n$10',
                                 '$HOME\nHome phone: 212-555-0199\n$PATH'])
def test_currency_and_shell_variables_do_not_hide_private_prose(syntax, body, cleaner):
    profile = privacy.ExperimentalProfile({'mode': 'markup_prose', 'syntax': syntax}, cleaner)
    _, output = profile.clean({'pack_id': 'b2-prose-control', 'text': PADDING + body + '\n' + PADDING})
    assert '212-555-0199' not in output and '<PHONE>' in output


@pytest.mark.parametrize('user', ['ghp_' + 'A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8',
                                  '0bab4064545e4a95b35d4e73f20f7632'])
def test_token_in_url_user_part_is_masked_not_preserved_as_login(user, cleaner):
    text = '!git remote add origin https://' + user + '@github.com/org/repo'
    expected = '!git remote add origin https://<SECRET>@github.com/org/repo'
    assert safe(text, cleaner) == expected
    assert safe(expected, cleaner) == expected


@pytest.mark.parametrize('text', ['@'.join(('https://$GITHUB_AUTH', 'github.com/org/repo')),
                                  'ssh://' + LOGIN + ':2222/path', '@'.join(('https://ec2-user', 'host.internal.io/'))])
def test_short_or_placeholder_url_users_stay(text, cleaner):
    assert safe(text, cleaner) == text


def test_retina_file_names_survive_prose_path(cleaner):
    retina, icon = '@'.join(('Default', '2x.png')), '@'.join(('icon', '3x.jpeg'))  # built, as above: no literal for the hygiene scan
    text = PADDING + f'Use Default.png, {retina} and {icon} for the launch image.\n' + CONTACT
    profile = privacy.ExperimentalProfile({'mode': 'markup_prose', 'syntax': 'markdown'}, cleaner)
    _, out = profile.clean({'pack_id': 'b2-web-code-control', 'text': text})
    assert retina in out and icon in out and MAIL not in out


def markup(syntax):
    expression = '555-010-0199'
    return {
        'markdown': '```python\nx = ' + expression + '\n```\n\n$' + expression + '$',
        'html': '<pre><code>x = ' + expression + '</code></pre>\n<p data-value="' + expression + '">A result</p>',
        'restructuredtext': '.. code-block:: python\n\n    x = ' + expression + '\n\n.. math::\n\n    ' + expression + '\n',
        'rmarkdown': '```{r}\nx <- ' + expression + '\n```\n\n$$' + expression + '$$',
        'tex': '\\begin{verbatim}\nx = ' + expression + '\n\\end{verbatim}\n\\begin{equation} ' + expression + ' \\end{equation}',
        'literate-agda': '\\begin{code}\nx = ' + expression + '\n\\end{code}',
        'literate-coffeescript': '    x = ' + expression + '\n',
        'literate-haskell': '> x = ' + expression + '\n',
    }[syntax]


@pytest.mark.parametrize('syntax', integration.MARKUP_SYNTAXES)
def test_eight_markup_formats_mask_prose_but_preserve_code_math_and_layout(syntax, cleaner):
    body = markup(syntax)
    text = PADDING + CONTACT + '\n' + PADDING + body + '\n\n' + PADDING
    profile = privacy.ExperimentalProfile({'mode': 'markup_prose', 'syntax': syntax}, cleaner)
    action, out = profile.clean({'pack_id': 'b2-markup-control', 'text': text})
    assert action == 'fix'
    assert MAIL not in out and '212-555-0199' not in out and '123 Cedar Street' not in out
    assert all(tag in out for tag in ('<EMAIL>', '<PHONE>', '<ADDRESS>'))
    assert body in out
    assert not any(0xF0000 <= ord(c) <= 0xFFFFD for c in out)
    assert profile.clean({'pack_id': 'b2-markup-control', 'text': out}) == ('keep', out)


def test_python_fence_privacy_checks_strings_without_masking_expressions(cleaner):
    body = 'x = 555-010-0199\nemail = "' + MAIL + '"\ncommand = "ssh ' + LOGIN + '"\n'
    text = PADDING + '```python\n' + body + '```\n'
    profile = privacy.ExperimentalProfile({'mode': 'markup_prose', 'syntax': 'markdown'}, cleaner)
    action, out = profile.clean({'pack_id': 'b2-markup-control', 'text': text})
    assert action == 'fix' and '<EMAIL>' in out and MAIL not in out
    assert 'x = 555-010-0199' in out and LOGIN in out
    assert out.count('```') == 2


def test_existing_private_use_characters_and_joiners_survive(cleaner):
    text = PADDING + '\U000f0000 a\u200db\u200cc ﬁ Ａ x²\n`ssh ' + LOGIN + '`\n'
    profile = privacy.ExperimentalProfile({'mode': 'markup_prose', 'syntax': 'markdown'}, cleaner)
    assert profile.clean({'pack_id': 'b2-markup-control', 'text': text}) == ('keep', text)


def test_web_code_prose_path_keeps_git_remotes_unfenced_code_and_upstream_masks(cleaner):
    remote = 'git clone ' + '@'.join(('git', 'github.com')) + ':org/repo.git\n'
    code = 'app.run(host="0.0.0.0", port=5000)\nip = "192.168.1.10"\nprint(2023-10-01)\n'
    upstream = 'Reported by <EMAIL> from <IP_ADDRESS> with key <KEY>; cc @alice-dev\n'
    text = PADDING + remote + code + upstream + PADDING + CONTACT
    profile = privacy.ExperimentalProfile({'mode': 'markup_prose', 'syntax': 'markdown'}, cleaner)
    action, out = profile.clean({'pack_id': 'b2-web-code-control', 'text': text})
    assert action == 'fix' and remote in out and code in out and upstream in out
    assert MAIL not in out and '212-555-0199' not in out
    assert profile.clean({'pack_id': 'b2-web-code-control', 'text': out}) == ('keep', out)


def test_unsupported_code_coverage_is_explicit_not_claimed_as_prose(cleaner):
    text = PADDING + '```unrecognised\nvalue = "Home phone: 212-555-0199"\nemail = "' + MAIL + '"\n```'
    profile = privacy.ExperimentalProfile({'mode': 'markup_prose', 'syntax': 'markdown'}, cleaner)
    _, out = profile.clean({'pack_id': 'b2-markup-control', 'text': text})
    assert '<EMAIL>' in out and '212-555-0199' in out  # This limit must block full privacy approval.
