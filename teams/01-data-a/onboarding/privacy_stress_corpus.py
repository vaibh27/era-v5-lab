"""Deterministic synthetic stress documents for the B2 privacy cleaner.

Every document embeds the same sentinels so a test can check, at any size, that
prose contact details are masked, login targets and code survive, and no
internal protection marker escapes. Nothing here is source data.
"""
import random

# Addresses are assembled so no literal mailbox appears in the repository.
MAIL = '@'.join(('jane.doe', 'gmail.com'))
LOGIN = '@'.join(('ubuntu', 'host.internal.io'))
PHONE = '212-555-0199'
ADDRESS = '123 Cedar Street'
CONTACT = 'Personal email: ' + MAIL + '\nHome phone: ' + PHONE + '\nHome: ' + ADDRESS + '\n'
PADDING = ('The note explains a calculation and gives a reproducible result. ' * 8) + '\n\n'
SSH_LINE = "ssh " + LOGIN + " 'uptime'"
CODE_LINE = 'x = compute(1, 2, 3)  # kept verbatim'

KINDS = ('html', 'markdown', 'shell', 'prose', 'html_astral')
# Cleaner experiment (mode, syntax) that each kind is meant to exercise.
KIND_PROFILE = {
    'html': {'mode': 'markup_prose', 'syntax': 'html'},
    'markdown': {'mode': 'markup_prose', 'syntax': 'markdown'},
    'shell': {'mode': 'email_login_safe', 'syntax': 'shell'},
    'prose': {'mode': 'markup_prose', 'syntax': 'markdown'},
    'html_astral': {'mode': 'markup_prose', 'syntax': 'html'},
}


def _grow(head, unit, tail, target_bytes):
    """head + as many numbered units as fit in target_bytes + tail."""
    parts, size, i = [head], len(head) + len(tail), 0
    while size < target_bytes:
        piece = unit(i)
        parts.append(piece)
        size += len(piece)
        i += 1
    parts.append(tail)
    return ''.join(parts)


def html_page(target_bytes):
    """Many short tags (one protected span each) plus code, prose and contacts."""
    def unit(i):
        if i % 500 == 0:
            return f'<pre><code>{CODE_LINE}\n{SSH_LINE}</code></pre>\n'
        return f'<li class="a">item {i}</li>\n'
    return _grow('<html><body>\n' + PADDING + CONTACT, unit,
                 '\n<p>' + CONTACT + '</p>\n' + PADDING + '</body></html>\n', target_bytes)


def html_astral_page(target_bytes):
    """An HTML page that also holds an emoji, which makes the string 4 bytes/char.

    Real web text often does. The original cleaner's per-span marker search
    cannot short-circuit on such a string, so this kind exposes that cost.
    """
    return html_page(target_bytes).replace('<body>', '<body>\U0001F600 ', 1)


def markdown_doc(target_bytes):
    """Many inline code and math spans plus fenced code and contacts."""
    def unit(i):
        if i % 500 == 0:
            return f'\n```bash\n{SSH_LINE}\n```\n'
        return f'value `x{i}` and $y{i}$ here.\n'
    return _grow(PADDING + CONTACT + '\n', unit, '\n' + CONTACT + PADDING, target_bytes)


def shell_script(target_bytes):
    """Many recognised login targets, each of which is a protected span."""
    def unit(i):
        if i % 500 == 0:
            return f'echo "Personal email: {MAIL}"\n'
        return SSH_LINE + f' # step {i}\n'
    return _grow('#!/bin/sh\n', unit, f'echo "Personal email: {MAIL}"\n', target_bytes)


def prose_doc(target_bytes):
    """Plain prose with contacts and almost no protected spans."""
    def unit(i):
        return f'Paragraph {i} describes a calculation and gives a reproducible result.\n'
    return _grow(PADDING + CONTACT + '\n', unit, '\n' + CONTACT, target_bytes)


GENERATORS = {'html': html_page, 'html_astral': html_astral_page, 'markdown': markdown_doc, 'shell': shell_script, 'prose': prose_doc}


def make_doc(kind, target_bytes, doc_id=None, pack_id='b2-stress'):
    return {'doc_id': doc_id or f'{kind}-{target_bytes}', 'pack_id': pack_id,
            'text': GENERATORS[kind](target_bytes), 'kind': kind}


# Enough protected spans (> 65,534) to exhaust the original marker range.
OVERSIZED_BYTES = {'html': 1_600_000, 'markdown': 1_600_000, 'shell': 4_200_000}


def mixed_batch(count=120, seed=974, oversized=3):
    """A realistic skewed batch: mostly small documents, a few large, some oversized.

    Sizes follow a heavy tail (median a few KiB). `oversized` documents are placed
    at fixed positions and carry enough protected spans to exceed the 65,534
    private-use marker characters the original cleaner could allocate.
    """
    rng = random.Random(seed)
    docs = []
    for index in range(count):
        kind = KINDS[index % len(KINDS)]
        size = int(min(400_000, max(1_500, rng.lognormvariate(8.8, 1.3))))
        docs.append(make_doc(kind, size, f'mixed-{index:04d}'))
    positions = sorted(rng.sample(range(count), oversized)) if oversized else []
    kinds = ('html', 'markdown', 'shell')
    for n, position in enumerate(positions):
        kind = kinds[n % len(kinds)]
        size = OVERSIZED_BYTES[kind]
        docs[position] = make_doc(kind, size, f'mixed-{position:04d}-oversized')
    return docs


def count_markers(text):
    """Characters in the private-use plane the original cleaner used as markers."""
    return sum(1 for c in text if 0xF0000 <= ord(c) <= 0xFFFFD)


def edge_docs():
    """Small documents for byte-equivalence checks between cleaner implementations."""
    code = '```bash\n' + SSH_LINE + '\n```\n'
    return [
        {'doc_id': 'edge-private-use-input', 'kind': 'markdown', 'pack_id': 'b2-stress',
         'text': PADDING + CONTACT + 'raw markers \U000F0000 \U000F0001 `code \U000F0002`\n' + code},
        {'doc_id': 'edge-crlf', 'kind': 'markdown', 'pack_id': 'b2-stress',
         'text': (PADDING + CONTACT + code).replace('\n', '\r\n')},
        {'doc_id': 'edge-blank', 'kind': 'markdown', 'pack_id': 'b2-stress', 'text': ' \n\t\n'},
        {'doc_id': 'edge-url-credential', 'kind': 'html', 'pack_id': 'b2-stress',
         'text': PADDING + '<a href="https://user:pa55word' + '@example.com/x">x</a>\n' + CONTACT},
        {'doc_id': 'edge-adjacent-spans', 'kind': 'markdown', 'pack_id': 'b2-stress',
         'text': PADDING + CONTACT + '`a``b` `c`$d$`e`\n' * 30},
        {'doc_id': 'edge-astral-text', 'kind': 'html', 'pack_id': 'b2-stress',
         'text': '<p>\U0001F600 ' + PADDING + CONTACT + '</p><code>' + CODE_LINE + '</code>'},
    ]


SMALL_SIZES = (2_000, 20_000, 100_000)


def equivalence_docs():
    """Documents the original cleaner handles, whose output any change must reproduce byte for byte."""
    docs = [make_doc(kind, size) for kind in KINDS for size in SMALL_SIZES]
    return docs + edge_docs()
