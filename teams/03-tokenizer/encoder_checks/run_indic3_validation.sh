#!/usr/bin/env bash
# T03: validate the released indic3 share (dictionary + plain byte table + encoder v2) in the order of the release
# checklist. Every step prints PASS, FAIL or BLOCKED; a step that cannot run is BLOCKED, never PASS.
#
#   bash teams/03-tokenizer/encoder_checks/run_indic3_validation.sh <indic3_share> <recipe_1510_dir> [sample-1pct dir] [out dir]
#
# <indic3_share>     dictionary/, byte_table/, supertok_enc_v2_linux_x86_64, BUNDLE_SHA256SUMS.txt
# <recipe_1510_dir>  #1510's teams/04-ke2/dictionary_recipe (docs/duplicate_rows.tsv, golden/ with the serve-check files):
#                    git fetch upstream pull/1510/head:pr-1510 && git archive pr-1510 teams/04-ke2/dictionary_recipe | tar -x -C <dir>
# The encoder binary runs natively on Linux x86_64; elsewhere through `docker run --platform linux/amd64` (ENCODER_IMAGE,
# default debian:bookworm-slim). PYTHON picks the interpreter (needs tokenizers, numpy).
set -u
SHARE=$(cd "$1" && pwd); RECIPE=$(cd "$2" && pwd); SAMPLE=${3:-}; OUT=${4:-$(mktemp -d)}
PY=${PYTHON:-python3}; HERE=$(cd "$(dirname "$0")" && pwd); mkdir -p "$OUT"
DICT_SHA=12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584
ENC_SHA=f88045b11fb765172cebb7c0cab4eb6e5d8eb6fd4eb9b3b952010834359b1b44
BIN=supertok_enc_v2_linux_x86_64
fail=0; blocked=0
say() { echo "[$1] $2"; [ "$1" = FAIL ] && fail=$((fail + 1)); [ "$1" = BLOCKED ] && blocked=$((blocked + 1)); return 0; }
sha() { shasum -a 256 "$1" 2>/dev/null | cut -d' ' -f1 || sha256sum "$1" | cut -d' ' -f1; }

# 1. availability
missing=()
for f in BUNDLE_SHA256SUMS.txt "$BIN" dictionary/MANIFEST.json dictionary/SHA256SUMS dictionary/spec.json \
         dictionary/tokenizer_p1536.json dictionary/tables/meta.json dictionary/tables/units_bytes.pkl \
         dictionary/golden/golden_in.jsonl dictionary/golden/golden_ids.sha256 byte_table/byte_table.sha256 \
         byte_table/byte_table_lengths.u8 byte_table/byte_table_bytes.bin byte_table/byte_table_offsets.u32; do
  [ -f "$SHARE/$f" ] || missing+=("$f")
done
for f in docs/duplicate_rows.tsv golden/golden_serve_check.json golden/golden_serve_check_in.jsonl; do
  [ -f "$RECIPE/$f" ] || missing+=("recipe:$f")
done
if [ ${#missing[@]} -eq 0 ]; then say PASS "1 artifacts present"; else say BLOCKED "1 artifacts missing: ${missing[*]}"; fi

# 2. bundle: every listed file (bundle sums are file-level; not the dictionary digest)
if [ -f "$SHARE/BUNDLE_SHA256SUMS.txt" ]; then
  if (cd "$SHARE" && shasum -a 256 -c BUNDLE_SHA256SUMS.txt >"$OUT/bundle.log" 2>&1); then
    say PASS "2 bundle: $(grep -c ': OK$' "$OUT/bundle.log") files OK"
  else say FAIL "2 bundle: $(grep -vc ': OK$' "$OUT/bundle.log") lines not OK (see $OUT/bundle.log)"; fi
else say BLOCKED "2 bundle: no BUNDLE_SHA256SUMS.txt"; fi

# 3. dictionary: SHA256SUMS, MANIFEST pin, byte table vs #1510's published list, then dict_checks (no encoder)
if [ -f "$SHARE/dictionary/SHA256SUMS" ]; then
  (cd "$SHARE/dictionary" && shasum -a 256 -c SHA256SUMS >"$OUT/dict_sums.log" 2>&1) \
    && say PASS "3a dictionary/SHA256SUMS: $(grep -c ': OK$' "$OUT/dict_sums.log") files OK" \
    || say FAIL "3a dictionary/SHA256SUMS (see $OUT/dict_sums.log)"
  m=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['dictionary_sha256'])" "$SHARE/dictionary/MANIFEST.json")
  [ "$m" = "$DICT_SHA" ] && say PASS "3b MANIFEST dictionary_sha256 == pin" || say FAIL "3b MANIFEST dictionary_sha256 $m != pin"
else say BLOCKED "3a/3b dictionary files missing"; fi
if [ -f "$RECIPE/docs/byte_table.sha256" ] && [ -d "$SHARE/byte_table" ]; then
  bad=0
  while read -r h n; do [ "$h" = rows ] && continue; [ "$(sha "$SHARE/byte_table/$n")" = "$h" ] || bad=$((bad + 1)); done \
    < "$RECIPE/docs/byte_table.sha256"
  [ $bad -eq 0 ] && say PASS "3c plain byte table == #1510 docs/byte_table.sha256 (3 files)" || say FAIL "3c byte table: $bad files differ from #1510"
else say BLOCKED "3c byte table or #1510 list missing"; fi
COMMON=(--package "$SHARE/dictionary" --byte-table "$SHARE/byte_table" --duplicates "$RECIPE/docs/duplicate_rows.tsv"
        --encoder-bin "$SHARE/$BIN" --golden "$RECIPE/golden")
"$PY" "$HERE/dict_checks.py" "${COMMON[@]}" --out "$OUT/dict_reference" >"$OUT/dict_reference.log" 2>&1 \
  && say PASS "3d dict_checks D1-D10 (reference encoder for E1/E3/E4): $(tail -1 "$OUT/dict_reference.log")" \
  || say FAIL "3d dict_checks: $(tail -1 "$OUT/dict_reference.log") (see $OUT/dict_reference.log)"

# 4. encoder v2: binary sha256, then dict_checks with the real serve command (E1, E3, E4, E5, E6)
[ "$(sha "$SHARE/$BIN")" = "$ENC_SHA" ] && say PASS "4a encoder binary sha256 == pin" || say FAIL "4a encoder binary sha256 != pin"
if [ "$(uname -s)-$(uname -m)" = Linux-x86_64 ]; then
  ENC="$SHARE/$BIN serve unit $SHARE/dictionary/tokenizer_p1536.json $SHARE/dictionary/tables 4 130822 text check"
elif docker info >/dev/null 2>&1; then
  ENC="docker run --rm -i --platform linux/amd64 -v $SHARE:/indic3:ro ${ENCODER_IMAGE:-debian:bookworm-slim}"
  ENC="$ENC /indic3/$BIN serve unit /indic3/dictionary/tokenizer_p1536.json /indic3/dictionary/tables 4 130822 text check"
else ENC=""; fi
if [ -z "$ENC" ]; then
  say BLOCKED "4b encoder v2 checks: host is $(uname -s)-$(uname -m) and no Docker daemon to run a linux/amd64 binary"
else
  echo "    encoder command: $ENC"
  "$PY" "$HERE/dict_checks.py" "${COMMON[@]}" --encoder-cmd "$ENC" --eos 130822 --out "$OUT/dict_encoder_v2" \
    >"$OUT/dict_encoder_v2.log" 2>&1 \
    && say PASS "4b dict_checks with encoder v2 (E1, E3, E4, E5, E6): $(tail -1 "$OUT/dict_encoder_v2.log")" \
    || say FAIL "4b dict_checks with encoder v2: $(tail -1 "$OUT/dict_encoder_v2.log") (see $OUT/dict_encoder_v2.log)"
fi
"$PY" "$HERE/encoder_checks.py" --out "$OUT/results_p1536" --fixture "$OUT/fixture_p1536.json" \
    >"$OUT/encoder_checks.log" 2>&1 \
  && say PASS "4c encoder_checks.py (p1536 base layer, ids 0..131071): $(tail -1 "$OUT/encoder_checks.log")" \
  || say FAIL "4c encoder_checks.py (see $OUT/encoder_checks.log)"

# 5. corpus: sample-1pct with #1478's corpus_checks (p1536 shards) and, with encoder v2, dict_checks per pack
if [ -n "$SAMPLE" ] && [ -d "$SAMPLE/shards" ]; then
  "$PY" "$HERE/corpus_checks.py" --sample-1pct "$SAMPLE" --out "$OUT/corpus_p1536" >"$OUT/corpus.log" 2>&1 \
    && say PASS "5a corpus_checks C1 on sample-1pct: $(tail -1 "$OUT/corpus.log")" \
    || say FAIL "5a corpus_checks: $(tail -1 "$OUT/corpus.log") (see $OUT/corpus.log)"
  if [ -n "$ENC" ]; then
    "$PY" "$HERE/dict_checks.py" "${COMMON[@]}" --encoder-cmd "$ENC" --eos 130822 --sample-1pct "$SAMPLE" \
      --out "$OUT/dict_encoder_v2_sample1pct" >"$OUT/dict_encoder_v2_sample1pct.log" 2>&1 \
      && say PASS "5b encoder v2 on sample-1pct (per pack E1/E3/E4): $(tail -1 "$OUT/dict_encoder_v2_sample1pct.log")" \
      || say FAIL "5b encoder v2 on sample-1pct: $(tail -1 "$OUT/dict_encoder_v2_sample1pct.log")"
  else say BLOCKED "5b encoder v2 on sample-1pct: no way to run the linux/amd64 binary"; fi
else say BLOCKED "5 corpus: no sample-1pct folder given (unzip sample-1pct-p1536-v1.zip, sha256 59fa869f…b928)"; fi

echo "SUMMARY: $fail failed, $blocked blocked; logs in $OUT"
[ $fail -eq 0 ] && [ $blocked -eq 0 ] && exit 0
[ $fail -eq 0 ] && exit 2
exit 1
