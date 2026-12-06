"""Size and speed of a dictionary of the production size in the shard writer: a word-level tokenizer of 1,131,072 ids (p1536's 131,072
with its reserved block, then a million dictionary ids, as in shards/tests/test_large_vocab.py), built with the Rust
`tokenizers` library. Our own dictionary, not KE2's (not public yet). Validation, not pipeline code.

    python -I teams/01-data-a/jobs/logs/2026-12-05-c6-production-checks/scripts/measure_dictionary.py <scratch dir>

Prints JSON: the tokenizer.json size, the time and resident memory to load it (each writer process loads it once:
run_shards.py starts one per part), encode throughput, and the .bin write rate of shard_writer.write_payload.
"""
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(REPO / "teams/01-data-a/shards"))
BASE, START, EOS, VOCAB = 131_072, 130_725, 130_822, 131_072 + 1_000_000


def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2 ** 20
    except ImportError:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: kB, the peak so far


def main(scratch):
    import numpy as np
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    path = scratch / "tokenizer.json"
    t = time.perf_counter()
    words = {(f"r{i}" if START <= i < BASE else f"w{i}"): i for i in range(VOCAB)}
    del words[f"r{EOS}"]
    words["<|endoftext|>"] = EOS
    tok = Tokenizer(models.WordLevel(words, unk_token="w0"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens([AddedToken("<|endoftext|>", special=True)])
    tok.save(str(path))
    build = time.perf_counter() - t
    del tok, words
    import subprocess  # the load in a fresh process, as a writer process does it (this one's memory is not released)
    probe = ("import json, sys, time; sys.path.insert(0, sys.argv[2]); from measure_dictionary import rss_mb; "
             "from tokenizers import Tokenizer; b = rss_mb(); t = time.perf_counter(); tok = Tokenizer.from_file(sys.argv[1]); "
             "print(json.dumps([time.perf_counter() - t, b, rss_mb()]))")
    load, before, after = json.loads(subprocess.run([sys.executable, "-c", probe, str(path), str(Path(__file__).parent)],
                                                    capture_output=True, text=True, check=True).stdout)
    tok = Tokenizer.from_file(str(path))
    rng = random.Random(0)
    docs = [" ".join(f"w{rng.randrange(BASE, VOCAB)}" for _ in range(500)) for _ in range(2000)]
    t = time.perf_counter()
    enc = tok.encode_batch_fast(docs, add_special_tokens=False)
    encode = time.perf_counter() - t
    ids = np.concatenate([np.asarray(e.ids, dtype=np.uint32) for e in enc])
    import shard_writer
    big = np.tile(ids, 64)  # 64 M tokens, the default --tokens of a shard
    t = time.perf_counter()
    shard_writer.write_payload(scratch / "x.bin", big, VOCAB)
    write = time.perf_counter() - t
    out = {"vocab": VOCAB, "tokenizer_json_mb": round(path.stat().st_size / 2 ** 20, 1),
           "tokenizer_json_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "build_s": round(build, 1),
           "load_s": round(load, 2), "rss_before_load_mb": round(before), "rss_after_load_mb": round(after),
           "encode_tokens": len(ids), "encode_tokens_per_s": round(len(ids) / encode), "max_id": int(ids.max()),
           "write_payload_tokens": len(big), "write_payload_s": round(write, 2),
           "write_payload_mb_per_s": round(big.nbytes / 2 ** 20 / write), "cpus": os.cpu_count(),
           "python": sys.version.split()[0], "platform": sys.platform}
    (scratch / "x.bin").unlink()
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
