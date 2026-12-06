"""Keep local document payloads out of Git and protect the production pack table."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PRODUCTION_TABLE = ROOT.parent / 'shards/pack_table.json'


def check_output(path):
    if Path(path).resolve() == PRODUCTION_TABLE.resolve():
        raise ValueError('B2 tools must not write the production pack table')


def protect_raw_directory(path):
    """Create a local ignore boundary before writing any raw or expected text.

    This works even when the repository root has no tracked out/ ignore rule.
    A forced git add can override ignore rules; published evidence is separate.
    """
    path = Path(path)
    if path.resolve().is_relative_to((ROOT / 'results').resolve()):
        raise ValueError('raw document outputs must not be written into published results')
    path.mkdir(parents=True, exist_ok=True)
    ignore = path / '.gitignore'
    if ignore.exists():
        if ignore.read_text() != '*\n':
            raise ValueError('raw output directory has an incompatible ignore rule')
    else:
        ignore.write_text('*\n', encoding='utf-8')
