"""Make two broken copies of an R5 shard folder (only the copies are changed):
  zero/      one shard's header slots 3-10 set to zero, its manifest's payload_sha256 and payload_bytes made to agree
  nopart/    one written part's tokenizer_sha256 removed from shards_summary.json
python3 -I break_copy.py <R5 shard folder> <scratch dir> <shard id> <part name>
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

src, scratch, sid, part = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
for name in ("zero", "nopart"):
    dst = scratch / name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)

b = scratch / "zero" / f"{sid}.bin"
raw = bytearray(b.read_bytes())
raw[12:44] = bytes(32)
b.write_bytes(bytes(raw))
m_path = scratch / "zero" / f"{sid}.json"
m = json.loads(m_path.read_text(encoding="utf-8"))
m["payload_sha256"], m["payload_bytes"] = hashlib.sha256(bytes(raw)).hexdigest(), len(raw)
m_path.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8", newline="\n")

s_path = scratch / "nopart" / "shards_summary.json"
s = json.loads(s_path.read_text(encoding="utf-8"))
del s["parts"][part]["tokenizer_sha256"]
s_path.write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8", newline="\n")
print(f"zero/{sid}.bin: bytes 12-43 zeroed, manifest rehashed; nopart/shards_summary.json: {part} has no tokenizer_sha256")
print(f"part entry {part} in the R5 summary: tokenizer_sha256 {json.loads((src / 'shards_summary.json').read_text())['parts'][part]['tokenizer_sha256']}")
