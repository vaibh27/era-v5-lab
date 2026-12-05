"""Team 1's tests of the shard-number blocks (#1422, TSAI's decision of 4 Dec, block of 64 from 5 Dec): run_shards.py and
shard_writer.py with --first-shard and --max-shards, and the queue that gives each part its first_shard and max_shards
(stream_v1.SHARD_BLOCK, or a smaller power of two for a pack of more than 15,625 parts).
The full-chain cases use one synthetic pipeline run (synthetic_run.py) for the whole module; the streamed cases use
test_streaming_provenance.py's streamed parts, sharded in the production shape (--no-f2). Every run writes in this process
(--in-process) with test_streaming_provenance.py's small dictionary, so the file runs in seconds; the writer's child
process and G6's baseline tokenizer are covered by test_run_shards.py. Block numbers come from SHARD_BLOCK, not a literal.
New file: no existing test is changed, and the cases #1422's own tests cover are not repeated.

  python -m pytest teams/01-data-a/shards/tests/test_shard_blocks.py
"""
import functools
import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synthetic_run  # noqa: E402  (puts shards/ and pipeline/ on the path)
import test_run_shards as trs  # noqa: E402  (its helpers only: its tests are not collected here)
import test_streaming_provenance as sp  # noqa: E402
import provenance  # noqa: E402
import reconcile_drop_list as rdl  # noqa: E402
import run_shards as rs  # noqa: E402
import shard_writer  # noqa: E402
from test_streaming_provenance import cfg, dictionary, run, table  # noqa: E402,F401  (fixtures)

REPO = HERE.parents[3]
PIPELINE = REPO / "teams/02-data-b/pipeline"  # Team 2's stream_v1.py and its stages files
LIMIT = 10 ** 6  # shard ids have six digits: <pack>-<split>-000000 to 999999
PK_A = ("train/pk-a/part-00000.parquet", "train/pk-a/part-00001.parquet")
PK_B = "train/pk-b/part-00000.parquet"


@functools.cache
def stream_v1():
    """Team 2's stream_v1.py (standard library only at import), loaded from its file once."""
    spec = importlib.util.spec_from_file_location("stream_v1", PIPELINE / "stream_v1.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BLOCK = stream_v1().SHARD_BLOCK


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """One finished full-chain run for the module (the runs below only read it): pk-a part-00000 and part-00001, pk-b
    part-00000, three docs each."""
    parts = {("train", p[len("train/"):]): sp.rows(p.split("/")[1], f"{p.split('/')[1]}{k}_")
             for k, p in enumerate((*PK_A, PK_B))}
    with pytest.MonkeyPatch.context() as m:  # make_run sets the stand-in F2's environment for its own run only
        return synthetic_run.make_run(tmp_path_factory.mktemp("chain"), m, parts)


@pytest.fixture(scope="module")
def one_doc_a_shard(dictionary):
    """--tokens that gives every doc a shard of its own: the longest doc with its EOS fits, two docs never do."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(dictionary))
    return ("--tokens", str(max(len(tok.encode(t, add_special_tokens=False).ids) for t in sp.TEXTS) + 1))


def shards(chain, table, dictionary, out, *extra):
    """run_shards.py on the full-chain run, in this process; returns (exit code, summary)."""
    code = rs.main(["--input", str(chain / "final"), "--manifest", str(chain / "pipeline_manifest.json"),
                    "--tokenizer", str(dictionary), *sp.spec_argv(dictionary), "--dataset-version", "corpus-v1",
                    "--pack-table", str(table), "--out", str(out), "--in-process", *extra])
    return code, json.loads((out / "shards_summary.json").read_text(encoding="utf-8"))


def ids(summary, *parts):
    return [x["shard_id"] for p in parts for x in summary["parts"][p]["shards"]]


def numbered(pack, first, n):
    return [f"{pack}-train-{k:06d}" for k in range(first, first + n)]


def shard_stages(name):
    """The commands of a stages file's stages that run run_shards.py."""
    stages = json.loads((PIPELINE / name).read_text(encoding="utf-8"))["stages"]
    return [st for st in stages if any(arg.endswith("/run_shards.py") for arg in st["cmd"])]


# --- the writer -------------------------------------------------------------------------------------------------------

def test_each_part_fills_its_block_exactly_and_one_more_shard_is_refused(chain, table, dictionary, one_doc_a_shard, tmp_path):
    """--max-shards counts a part's shards, not the pack's: pk-a's two parts need 3 each and are written from the second block
    (BLOCK to BLOCK + 5); pk-b, which needs 3, is refused a block of 2, and the reason names the block."""
    code, s = shards(chain, table, dictionary, tmp_path / "fits", "--pack", "pk-a", *one_doc_a_shard, "--first-shard", str(BLOCK),
                     "--max-shards", "3")
    assert code == 0 and s["verified"] is True and ids(s, *PK_A) == numbered("pk-a", BLOCK, 6)
    code, s = shards(chain, table, dictionary, tmp_path / "over", "--pack", "pk-b", *one_doc_a_shard, "--first-shard", str(BLOCK),
                     "--max-shards", "2")
    e = s["parts"][PK_B]
    assert code == 1 and e["status"] == "failed" and "--max-shards 2" in e["reason"] and f"{BLOCK} to {BLOCK + 1}" in e["reason"]


def test_a_refused_part_leaves_no_shard_of_its_own(chain, table, dictionary, one_doc_a_shard, tmp_path):
    """pk-b is the pack's only part, as every streamed part is: the shard it finished before the refusal is cleared."""
    code, s = shards(chain, table, dictionary, tmp_path / "shards", "--pack", "pk-b", *one_doc_a_shard,
                     "--first-shard", str(BLOCK), "--max-shards", "2")
    assert code == 1 and s["parts"][PK_B]["status"] == "failed"
    assert not list((tmp_path / "shards").glob("pk-b-train-*"))


@pytest.mark.parametrize("where", ["payload", "publish"])
def test_a_run_stopped_inside_a_block_is_run_again_from_the_block(chain, table, dictionary, one_doc_a_shard, tmp_path,
                                                                  monkeypatch, where):
    """test_run_shards.py's stopped run, in the third block with the streaming limit (--first-shard 2 * BLOCK, --max-shards
    BLOCK): stopped in pk-a's 4th shard (the first of its second part), the rerun keeps the first three shards as they are
    and ends as the clean run."""
    first = 2 * BLOCK
    args = ("--pack", "pk-a", *one_doc_a_shard, "--first-shard", str(first), "--max-shards", str(BLOCK))
    _, want = shards(chain, table, dictionary, tmp_path / "clean", *args)
    assert ids(want, *PK_A) == numbered("pk-a", first, 6)
    out = tmp_path / "again"
    with monkeypatch.context() as m:
        trs.stop_at(m, where, 4)
        with pytest.raises(KeyboardInterrupt):
            shards(chain, table, dictionary, out, *args)
    done = [out / f"{sid}.bin" for sid in numbered("pk-a", first, 3)]
    kept = {p.name: p.stat().st_mtime_ns for p in done}
    code, got = shards(chain, table, dictionary, out, *args)
    assert code == 0 and trs.without_times(got["parts"]) == trs.without_times(want["parts"]) and got["counts"] == want["counts"]
    assert {p.name: p.stat().st_mtime_ns for p in done} == kept and got["settings"]["max_shards"] == BLOCK


def test_the_last_block_of_six_digit_numbers_is_written_and_verified(chain, table, dictionary, one_doc_a_shard, tmp_path):
    first = LIMIT - BLOCK  # first-shard + max-shards == 1,000,000: the last block that fits
    code, s = shards(chain, table, dictionary, tmp_path / "shards", "--pack", "pk-b", *one_doc_a_shard,
                     "--first-shard", str(first), "--max-shards", str(BLOCK))
    assert code == 0 and s["verified"] is True and ids(s, PK_B) == numbered("pk-b", first, 3)


def test_a_rerun_with_another_max_shards_is_refused(chain, table, dictionary, tmp_path):
    """#1422's test_run_shards.py changes --first-shard between runs; this changes --max-shards only."""
    shards(chain, table, dictionary, tmp_path / "shards", "--pack", "pk-b", "--first-shard", str(BLOCK), "--max-shards", str(BLOCK))
    with pytest.raises(SystemExit, match="was made with"):
        shards(chain, table, dictionary, tmp_path / "shards", "--pack", "pk-b", "--first-shard", str(BLOCK),
               "--max-shards", str(BLOCK // 2))


# --- bad blocks are refused before anything is written ----------------------------------------------------------------
# #1422's test_run_shards.py refuses -1, -3 and 999990 + 64 in run_shards.py. These are the edges it leaves out, and the
# writer's own check.

@pytest.mark.parametrize("block", [("--first-shard", str(LIMIT)),  # no --max-shards: one shard number past the last
                                   ("--first-shard", str(LIMIT - BLOCK + 1), "--max-shards", str(BLOCK))])  # one past the edge
def test_run_shards_refuses_a_block_past_six_digits_before_anything_is_written(chain, table, dictionary, tmp_path, block):
    with pytest.raises(SystemExit) as e:
        shards(chain, table, dictionary, tmp_path / "shards", "--pack", "pk-b", *block)
    assert e.value.code == 2 and not (tmp_path / "shards").exists()


@pytest.mark.parametrize("block", [("--index", "-1"), ("--max-shards", "-1"), ("--index", str(LIMIT)),
                                   ("--index", str(LIMIT - BLOCK + 1), "--max-shards", str(BLOCK))])
def test_the_writer_refuses_a_bad_block_itself_before_anything_is_written(chain, dictionary, tmp_path, block):
    """shard_writer.py run on its own (without run_shards.py's check) refuses the block before it reads the part."""
    out = tmp_path / "shards"
    with pytest.raises(SystemExit) as e:
        shard_writer.main(["--input", str(chain / "final" / PK_B), "--manifest", str(chain / "pipeline_manifest.json"),
                           "--tokenizer", str(dictionary), *sp.spec_argv(dictionary), "--dataset-version", "corpus-v1",
                           "--language", "en", "--script", "Latn", "--lane", "english", "--out", str(out), *block])
    assert "must not be negative" in str(e.value.code) and not out.exists()


# --- streamed parts and the queue's blocks ----------------------------------------------------------------------------

def test_two_workers_with_the_queues_blocks_reconcile_without_renaming(tmp_path, cfg, table, dictionary):
    """Two parts of one pack, as the queue numbers them (assign_first_shards: first_shard 0 and BLOCK, max_shards BLOCK),
    sharded by two workers in the production stage (--no-f2, each with its entry's block): each folder verifies, the shard
    ids are the start of each block, and the drop-list reconcile passes as they are (test_streaming_provenance.py's two
    workers had to rename by hand)."""
    names = ("pk-a/part-00000.parquet", "pk-a/part-00001.parquet")
    queue = stream_v1().assign_first_shards([{"part": f"pk-a--{n.replace('/', '__')}"} for n in names])
    assert [(p["first_shard"], p["max_shards"]) for p in queue] == [(0, BLOCK), (BLOCK, BLOCK)]
    store, cleaned = tmp_path / "store", {}
    for k, (part, entry) in enumerate(zip(names, queue)):
        work = tmp_path / f"w{k}"
        sp.stream_part(work, cfg, "train", part, sp.rows("pk-a", f"w{k}"), raw=f"src-{k}.parquet")
        assert sp.shards_no_f2(work, cfg, table, store / f"w{k}", dictionary, "--first-shard", str(entry["first_shard"]),
                               "--max-shards", str(entry["max_shards"])) == 0
        s = json.loads((store / f"w{k}" / "shards_summary.json").read_text(encoding="utf-8"))
        assert s["verified"] is True and s["settings"]["f2"] == provenance.F2_NOT_RUN
        assert ids(s, f"train/{part}") == numbered("pk-a", entry["first_shard"], 1)
        cleaned[f"train/{part}"] = sp.sha(work / f"00-clean/train/{part}")
    dl, gs = sp.global_dedup(tmp_path / "gd", cleaned, [("train", names[1], 0, "w10")])
    r = rdl.reconcile(store, dl, gs, stamp=True)
    assert r["ok"], r["problems"]
    assert {e["part"]: e["drop_list_rows"] for e in r["parts"]} == {f"train/{names[0]}": 0, f"train/{names[1]}": 1}


def test_every_stage_file_that_shards_takes_the_block_from_the_queue():
    """Every stages file whose stage runs run_shards.py passes --first-shard {first_shard} and --max-shards {max_shards}, so
    the writer's limit is the queue entry's block, with one source. The files are found by what they run, not listed as in
    test_stream_v1.py's test, so a new stages file is held to it too."""
    files = [p.name for p in sorted(PIPELINE.glob("stages*.json")) if shard_stages(p.name)]
    assert files  # the template and the production stage files
    for name in files:
        for st in shard_stages(name):
            cmd = st["cmd"]
            assert cmd[cmd.index("--first-shard") + 1] == "{first_shard}", name
            assert cmd[cmd.index("--max-shards") + 1] == "{max_shards}", name


def test_the_queue_fills_the_parts_own_block_into_the_stage_command(tmp_path):
    """run_stages fills {first_shard} and {max_shards} from the queue entry: here a big pack's smaller block (pack_block of
    15,626 parts is BLOCK // 2), not SHARD_BLOCK."""
    sv, raw = stream_v1(), tmp_path / "raw"
    raw.mkdir()
    small = sv.pack_block(LIMIT // BLOCK + 1)
    assert small == BLOCK // 2
    stages = [{"name": "echo", "cmd": ["{python}", "-c", "import sys; open(sys.argv[1] + '/n.txt', 'w').write(' '.join(sys.argv[2:]))",
                                       "{out}", "{first_shard}", "{max_shards}"]}]
    out = sv.run_stages({"part": "pk-a--x3.parquet", "first_shard": 3 * small, "max_shards": small}, raw, tmp_path / "work", stages)
    assert (out / "n.txt").read_text() == f"{3 * small} {small}"


def test_the_production_shards_stage_refuses_a_queue_entry_without_a_block(tmp_path):
    """A queue made before the blocks has no first_shard: the shards stage of stages_fw2_part_nof2.json is refused before
    its command runs, instead of numbering the part from 000000."""
    sv, raw = stream_v1(), tmp_path / "raw"
    raw.mkdir()
    with pytest.raises(sv.QueueRefused, match="no first_shard"):
        sv.run_stages({"part": "ind-sa-fw2--data__san_Deva__train__000_00000.parquet"}, raw, tmp_path / "work",
                      shard_stages("stages_fw2_part_nof2.json"))
    assert not list((tmp_path / "work").glob("*.log"))  # no command was started
