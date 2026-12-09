#!/bin/bash
# Worker bootstrap for the top-1M tokenize stage (KE2, 4 Dec 2026). A fragment for user-data / the AMI bake: fetch the encoder and the dictionary, verify by sha256, run the
# conformance check, and warm the index. Needs: bash, sha256sum, tar, gzip, python3, and (for FETCH) the AWS CLI with the instance role. Needs ROOT only to write under DEST.
# The URIs below are placeholders until the two files are uploaded to the project bucket (an upload needs the project lead's approval). The three sha256 values are the FROZEN ones (4 Dec 2026) and are the defaults here;
# a value in the environment overrides them (a different dictionary or encoder then needs new pins on purpose).
#
#   DICT_URI              s3://<bucket>/<prefix>/top1m-v5p-top1m-indic3-forced6-2026-12-06.tar.gz
#   DICT_ARCHIVE_SHA256   sha256 of that archive (frozen: 6a97af187e332ba5f6a24a97c372bf62fc88524001cac106c6ee3d6a0de00714)
#   DICTIONARY_SHA256     the dictionary sha the pipeline pins (MANIFEST.json "dictionary_sha256"; frozen: 12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584)
#   ENC_URI               s3://<bucket>/<prefix>/supertok_enc      (x86-64 Linux, dynamically linked against glibc >= 2.34: Ubuntu 22.04+, Amazon Linux 2023)
#   BYTE_TABLE_URI        s3://<bucket>/<prefix>/byte_table_<version>.tar.gz: the plain byte table folder of the dictionary (byte_table_lengths.u8, byte_table_bytes.bin, byte_table_offsets.u32, byte_table.sha256), no defaults
#   BYTE_TABLE_SHA256     the sha256 of that folder's byte_table.sha256 (teams/06-performance/configs/mixture/byte_table_pins.json lists the pair for the dictionary; the shards stage gets it as --byte-table-sha256)
#   ENC_SHA256            sha256 of that binary (production encoder v2, with the decode round-trip check: f88045b11fb765172cebb7c0cab4eb6e5d8eb6fd4eb9b3b952010834359b1b44)
# Python side (once per AMI): python3 -m pip install -r teams/01-data-a/pipeline/requirements_worker_top1m.txt (numpy pyarrow scipy pandas pygments ftfy tree-sitter tree-sitter-language-pack torch tokenizers zstandard, pinned; torch = CPU wheel). shard_writer imports dataio.loader, which imports torch; the cleaner v1.3 needs ftfy and the two tree-sitter packages, its MinHash stage pandas and pygments, the global dedup scipy.
set -euo pipefail
: "${DICT_ARCHIVE_SHA256:=6a97af187e332ba5f6a24a97c372bf62fc88524001cac106c6ee3d6a0de00714}" "${DICTIONARY_SHA256:=12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584}" "${ENC_SHA256:=f88045b11fb765172cebb7c0cab4eb6e5d8eb6fd4eb9b3b952010834359b1b44}"
: "${DICT_URI:?}" "${ENC_URI:?}" "${BYTE_TABLE_URI:?}" "${BYTE_TABLE_SHA256:?}"
DEST=${DEST:-/opt/top1m}; FETCH=${FETCH:-aws s3 cp}; VERSION=${VERSION:-v5p-top1m-indic3-forced6-2026-12-06}
mkdir -p "$DEST/dl"
$FETCH "$DICT_URI" "$DEST/dl/dictionary.tar.gz"
echo "$DICT_ARCHIVE_SHA256  $DEST/dl/dictionary.tar.gz" | sha256sum -c -
$FETCH "$ENC_URI" "$DEST/supertok_enc"
echo "$ENC_SHA256  $DEST/supertok_enc" | sha256sum -c -
chmod 755 "$DEST/supertok_enc"
tar -xzf "$DEST/dl/dictionary.tar.gz" -C "$DEST"
# the plain byte table folder ($DEST/byte_table; the shards stage reads it with --byte-table and pins it with --byte-table-sha256)
$FETCH "$BYTE_TABLE_URI" "$DEST/dl/byte_table.tar.gz"
mkdir -p "$DEST/byte_table" && tar -xzf "$DEST/dl/byte_table.tar.gz" -C "$DEST/byte_table"
[ "$(sha256sum "$DEST/byte_table/byte_table.sha256" | cut -d' ' -f1)" = "$BYTE_TABLE_SHA256" ] || { echo "byte_table.sha256 does not have the pinned sha256 $BYTE_TABLE_SHA256" >&2; exit 1; }
( cd "$DEST/byte_table" && tail -n +2 byte_table.sha256 | sha256sum -c --quiet - ) || { echo "a byte table file differs from byte_table.sha256" >&2; exit 1; }
D="$DEST/top1m-$VERSION"
# 1. every shipped file against the package's own SHA256SUMS
( cd "$D" && sha256sum -c --quiet SHA256SUMS )
# 2. the dictionary sha the pipeline pins equals the one inside MANIFEST.json (tokenize_stage.Dictionary recomputes it from the manifest content again at every start)
GOT=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['dictionary_sha256'])" "$D/MANIFEST.json")
[ "$GOT" = "$DICTIONARY_SHA256" ] || { echo "dictionary sha256 $GOT, expected $DICTIONARY_SHA256" >&2; exit 1; }
# 3. conformance + index warm-up: the encoder must reproduce the golden ids (also builds tables/unit_index.bin, 300 MB, once per node; later processes mmap it)
"$DEST/supertok_enc" docs unit "$D/tokenizer_p1536.json" "$D/golden/golden_in.jsonl" "$DEST/dl/golden_ids.bin" 2 "$D/tables" 2>/dev/null
[ "$(sha256sum "$DEST/dl/golden_ids.bin" | cut -d' ' -f1)" = "$(cut -d' ' -f1 "$D/golden/golden_ids.sha256")" ] || { echo "encoder does not reproduce the golden ids" >&2; exit 1; }
chmod -R a+rX "$D"; rm -rf "$DEST/dl"
echo "top1m ready: dictionary_sha256 $GOT, encoder $ENC_SHA256, byte table $DEST/byte_table ($BYTE_TABLE_SHA256), dir $D"
# The stage then runs, per part (stream_v1 stage command, KE2 branch):
#   shard_writer.py ... --dictionary $D --encoder $DEST/supertok_enc --threads <vCPU> --vocab-size 1287967 --eos-id 130822 --tokenizer-sha256 $DICTIONARY_SHA256 --byte-table $DEST/byte_table --byte-table-sha256 $BYTE_TABLE_SHA256 --special-start 130725 --special-end 131072 --forced-rows 12 --forced-start 1131072 --forced-placeholders $D/MANIFEST.json --rt-check
