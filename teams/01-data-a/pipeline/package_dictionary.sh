#!/bin/bash
# Build the top-1M dictionary package (KE2, 4 Dec 2026). Build machine only; needs python3 with numpy, tar, pigz or gzip. Deterministic: the same inputs give the same archive bytes.
# usage:  package_dictionary.sh OUT_DIR
# inputs (environment variables, all required, no defaults: the script holds no path of any machine):
#   TABLES    encoder tables folder incl. inv.u32 (identity: ids = dictionary order) and units_bytes.pkl
#   TOKENIZER the frozen p1536 tokenizer.json
#   SPEC      spec.json of the dictionary build
#   SOURCES   folder with units.tsv and merges.npz (recorded by sha256 in the manifest, not shipped)
#   ENCODER   the supertok_enc binary used to make the golden ids
#   GOLDEN_IN golden_in.jsonl (default: golden_dictionary_in.jsonl next to this script)
#   VERSION   dictionary version string (required)
set -euo pipefail
OUT=${1:?usage: package_dictionary.sh OUT_DIR}
HERE=$(cd "$(dirname "$0")" && pwd)
for v in TABLES TOKENIZER SPEC SOURCES ENCODER VERSION; do [ -n "${!v:-}" ] || { echo "$v is required (see the header)" >&2; exit 2; }; done
GOLDEN_IN=${GOLDEN_IN:-$HERE/golden_dictionary_in.jsonl}; PY=${PY:-python3}
NAME=top1m-$VERSION; W=$OUT/build; rm -rf "$W"; mkdir -p "$W/$NAME/tables" "$W/$NAME/golden"
export SUPERTOK_INDEX="$W/unit_index.bin"     # the derived index is built outside the package dir (it is not part of the dictionary)
for f in atoms.bin left.u32 right.u32 rowpos.u32 rules.u32 inv.u32 meta.json uni.txt units_bytes.pkl; do cp "$TABLES/$f" "$W/$NAME/tables/$f"; done
cp "$TOKENIZER" "$W/$NAME/tokenizer_p1536.json"; cp "$SPEC" "$W/$NAME/spec.json"; cp "$GOLDEN_IN" "$W/$NAME/golden/golden_in.jsonl"
# golden ids: the encoder's own docs mode on the golden input, EOS off; the sha of the concatenated little-endian uint32 ids
"$ENCODER" docs unit "$W/$NAME/tokenizer_p1536.json" "$W/$NAME/golden/golden_in.jsonl" "$W/golden_ids.bin" 2 "$W/$NAME/tables" 2>/dev/null
sha256sum "$W/golden_ids.bin" | cut -d' ' -f1 > "$W/$NAME/golden/golden_ids.sha256"
"$PY" "$HERE/make_dictionary_manifest.py" "$W/$NAME" --version "$VERSION" --encoder "$ENCODER" --source units.tsv="$SOURCES/units.tsv" --source merges.npz="$SOURCES/merges.npz"
( cd "$W/$NAME" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum | sed 's# \./# #' ) > "$W/$NAME/SHA256SUMS"      # convenience for `sha256sum -c` on a worker; MANIFEST.json is the authority
# verify the package the way a worker does, then archive
"$PY" - <<PYEOF
import sys; sys.path.insert(0, "$HERE")
from tokenize_stage import Dictionary, UnitTokenizer
d = Dictionary("$W/$NAME"); print("verified", d.version, "V", d.vocab_size, "EOS", d.eos_id, "dictionary_sha256", d.sha)
with UnitTokenizer(d, threads=2, binary="$ENCODER") as tk: print("golden selfcheck passed")
PYEOF
ARCH=$OUT/$NAME.tar.gz
tar --sort=name --mtime='2026-12-03 00:00:00Z' --owner=0 --group=0 --numeric-owner -C "$W" -cf - "$NAME" | { command -v pigz >/dev/null && pigz -9 -n -c || gzip -9 -n -c; } > "$ARCH"
( cd "$W/$NAME" && find . -type f | sort | while read f; do printf '%s  %s  %s\n' "$(sha256sum "$f" | cut -d' ' -f1)" "$(stat -c %s "$f")" "${f#./}"; done ) > "$OUT/$NAME.FILELIST.txt"
DSHA=$("$PY" -c "import json;print(json.load(open('$W/$NAME/MANIFEST.json'))['dictionary_sha256'])")
echo "$DSHA" > "$OUT/$NAME.dictionary_sha256"; sha256sum "$ARCH" | cut -d' ' -f1 > "$OUT/$NAME.tar.gz.sha256"
echo "dictionary_sha256 $DSHA"; echo "archive $ARCH sha256 $(cat "$OUT/$NAME.tar.gz.sha256") bytes $(stat -c %s "$ARCH")"; cat "$OUT/$NAME.FILELIST.txt"
