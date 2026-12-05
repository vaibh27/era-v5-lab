"""Every match of the ASCII address pattern left in a clean_job output, redacted. Not repo code.

    python3 -I -B leftover_addresses.py OUT_DIR > listing.txt

File-name matches (the part after the last dot is a file extension) are only counted. Every other match is printed with
its pack, doc_id, the redacted match (first character of the local part, its length, the domain) and 30 characters either
side with any address in them redacted the same way.
"""
import re, sys
from collections import Counter
from pathlib import Path
import pyarrow.compute as pc, pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_clean_runs import ASCII_ADDR

ADDR = re.compile(ASCII_ADDR)
FILES = {'png', 'jpg', 'jpeg', 'gif', 'svg', 'webp', 'js', 'json', 'css', 'ts', 'py', 'md', 'txt', 'html', 'xml', 'yml',
         'yaml', 'map', 'ico', 'pdf', 'zip', 'gz', 'tar', 'mp4', 'mp3', 'wav', 'woff', 'woff2', 'ttf'}


def red(m):
    local, _, domain = m.partition('@')
    return f'{local[:1]}*({len(local)})@{domain}'


def ctx(s):
    return ADDR.sub(lambda m: red(m.group(0)), s).replace('\n', '⏎')


out = Path(sys.argv[1])
by_label, by_pack, shown = Counter(), Counter(), 0
for part in sorted(out.glob('*/*/*.parquet')):
    t = pq.read_table(part, columns=['doc_id', 'text'])
    t = t.filter(pc.match_substring_regex(t['text'], ASCII_ADDR))
    pack = part.parent.name
    for doc_id, text in zip(t['doc_id'].to_pylist(), t['text'].to_pylist()):
        for m in ADDR.finditer(text):
            label = m.group(0).rsplit('.', 1)[-1].lower()
            by_label[label] += 1
            if label in FILES:
                by_pack[(pack, 'file name')] += 1
                continue
            by_pack[(pack, 'other')] += 1
            shown += 1
            print(f'{pack}\t{doc_id}\t{red(m.group(0))}\t…{ctx(text[max(0, m.start() - 30):m.start()])}[X]{ctx(text[m.end():m.end() + 30])}…')
print('# matches by last label:', by_label.most_common())
print('# by pack:', sorted(by_pack.items()))
print('# printed (not file names):', shown)
