"""Last stage of the two-part stream rehearsal: pass the shards stage's output on unchanged, and keep the part's clean output.

    python3 -I keep_clean.py <shards output> <this stage's output> <clean output> <keep folder>

stream_v1.py uploads only the last stage's output, then deletes the part's local folders. verify_shards.py needs the
final data of a streamed folder (--final; in no-F2 mode, the clean job's output), so this stage copies the shards output to
its own output byte for byte (that is what gets uploaded) and copies the clean output to <keep folder>, outside the
worker's folder. Validation, not pipeline code.
"""
import shutil
import sys
from pathlib import Path


def main(argv):
    shards, out, clean, keep = (Path(a) for a in argv)
    if keep.exists():
        raise SystemExit(f"keep_clean: {keep} exists")
    shutil.copytree(shards, out, dirs_exist_ok=True)
    shutil.copytree(clean, keep)
    print(f"keep_clean: {sum(1 for p in out.rglob('*') if p.is_file())} files passed on, clean output kept in {keep}")


if __name__ == "__main__":
    main(sys.argv[1:])
