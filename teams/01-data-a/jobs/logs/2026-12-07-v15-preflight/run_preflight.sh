#!/usr/bin/env bash
# T01 preflight on cleaner v1.5 (pin 2cac1622, #1590 and #1605), run once. From the repository root:
#   PY=<python with tree-sitter 0.26.0 and tree-sitter-language-pack 1.22.1> PACKS=<folder with the 38 sample pack Parquets> \
#     bash teams/01-data-a/jobs/logs/2026-12-07-v15-preflight/run_preflight.sh
# Writes into this folder. Local paths in the outputs are replaced by <repo>, <packs>, <python> and <tmp>.
# Exits non-zero when any check fails: pipefail makes a pipe through scrub carry the exit status of the check, not of sed.
set -u -o pipefail
: "${PY:?set PY}" "${PACKS:?set PACKS}"
REPO=$(git rev-parse --show-toplevel)
REL=teams/01-data-a/jobs/logs/2026-12-07-v15-preflight
OUT="$REPO/$REL"
TMP=$(mktemp -d)
PYDIR=$(cd "$(dirname "$PY")/.." && pwd)
cd "$REPO"
scrub() { sed -e "s|$REPO|<repo>|g" -e "s|$PACKS|<packs>|g" -e "s|$PYDIR|<python>|g" -e "s|$TMP|<tmp>|g"; }
status=0

{
  echo "commit:   $(git rev-parse HEAD) (the checked-out commit; the README names the upstream main commit it is based on)"
  echo "tree:     $(git status --porcelain -- . ":!$REL" | wc -l | tr -d ' ') changed files outside this folder"
  git status --porcelain -- . ":!$REL" | sed 's/^/          /'
  echo "python:   $("$PY" -c 'import sys; print(sys.version.split()[0])')"
  "$PY" - <<'PYEOF' || status=1
import importlib.metadata as m
for name in ("tree-sitter", "tree-sitter-language-pack", "pyarrow", "ftfy", "pytest", "numpy", "pandas", "regex", "tokenizers", "torch"):
    print(f"{name + ':':27s}{m.version(name)}")
from tree_sitter_language_pack import get_parser
langs = ["python", "javascript", "go", "java", "c", "cpp", "rust", "ruby", "php", "bash"]
[get_parser(lang) for lang in langs]
print("tree-sitter parsers load for:", ", ".join(langs))
PYEOF
  echo "platform: $(uname -sm)"
} > "$OUT/environment.txt" 2>&1

# the inputs: the 38 sample packs, the same bytes as the v1.3 and v1.4 preflights' (#1449, input_packs_expected.sha256)
(cd "$PACKS" && shasum -a 256 *.parquet) > "$OUT/input_packs.sha256" || status=1
if cmp -s <(sort "$OUT/input_packs.sha256") <(sort "$OUT/input_packs_expected.sha256"); then
  echo "packs: $(wc -l < "$OUT/input_packs.sha256" | tr -d ' '), the same as the v1.3 and v1.4 preflights' (#1449)"
else
  echo "packs: DIFFER from input_packs_expected.sha256"; status=1
fi

{
  echo "################ python -I $REL/config_check.py"
  "$PY" -I "$REL/config_check.py"; rc=$?; echo "exit: $rc"; [ "$rc" = 0 ] || exit 1
} 2>&1 | scrub > "$OUT/pin_and_config.txt" || status=1
grep -E "checks pass|byte for byte" "$OUT/pin_and_config.txt"

"$PY" -I "$REL/harm_v1_4_v1_5.py" --packs "$PACKS" --records "$TMP/harm" --out "$OUT" 2>&1 | scrub > "$OUT/harm.txt" || status=1
sed -i '' -e "s|$PACKS|<packs>|g" "$OUT/harm_v1_4_v1_5.json"
"$PY" -I "$REL/check_harm.py" "$OUT/harm_v1_4_v1_5.json" 2>&1 | scrub > "$OUT/harm_check.txt" || status=1
grep -E "^v1\.[45]|^disabled|^waiver|^harm against" "$OUT/harm_check.txt"

"$PY" -I "$REL/compare_v1_4_v1_5.py" --packs "$PACKS" 2>&1 | scrub > "$OUT/compare_v1_4_v1_5.txt" || status=1
tail -1 "$OUT/compare_v1_4_v1_5.txt"

: > "$OUT/tests.txt"
for suite in teams/01-data-a/spec_v1_5/tests teams/01-data-a/spec_v1_4/tests teams/01-data-a/spec_v1_3/tests teams/01-data-a/spec_v1_1/tests \
             teams/01-data-a/pipeline/tests teams/01-data-a/ke2/tests teams/01-data-a/shards/tests/test_streaming_provenance.py \
             "teams/02-data-b/pipeline/test_stream_v1.py teams/02-data-b/pipeline/test_pack_stages.py"; do
  # shellcheck disable=SC2206
  cmd=(-m pytest $suite -v -rs -p no:cacheprovider)
  echo "################ python ${cmd[*]}" >> "$OUT/tests.txt"
  "$PY" "${cmd[@]}" 2>&1 | scrub >> "$OUT/tests.txt"; rc=${PIPESTATUS[0]}
  echo "exit: $rc" >> "$OUT/tests.txt"; echo >> "$OUT/tests.txt"
  [ "$rc" = 0 ] || status=1
  echo "$suite: $(grep -E '^=+ .*(passed|failed|error).* =+$' "$OUT/tests.txt" | tail -1)"
done

rm -rf "$TMP"
echo "preflight exit: $status"
exit $status
