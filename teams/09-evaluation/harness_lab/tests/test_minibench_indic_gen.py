"""CPU tests for minibench_indic_gen.py.

Synthetic-fixture tests always run. The real-data tests need the 8 staged IndicGenBench files and the frozen p1536
tokenizer, so they are driven by two environment variables and are skipped, with a reason, if either is missing:

    IGB_ROOT=<dir holding xquad_in/ and crosssum_in/> P1536_TOKENIZER=<p1536 tokenizer.json> \\
        python -m pytest teams/09-evaluation/harness_lab/tests/test_minibench_indic_gen.py -q -rs
"""

import ast
import hashlib
import json
import os
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import minibench_indic_gen as gen
from minibench_items import Item

P1536_SHA256 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
IGB_ROOT = os.environ.get("IGB_ROOT")
TOKENIZER = os.environ.get("P1536_TOKENIZER")
real_data = pytest.mark.skipif(not (IGB_ROOT and TOKENIZER), reason="set IGB_ROOT and P1536_TOKENIZER")


def write_fixture(root: Path, mutate=None):
    """Write all 8 files with a few synthetic rows and return the pins (path -> sha256) for them."""
    pins = {}
    for lang in gen.LANGUAGES:
        xq = [{"id": f"x{lang}{i}", "context": f" ctx{i} word " * 3, "question": f"q{i}?", "answers": [{"text": "word", "answer_start": -1}]}
              for i in range(30)]
        xq[0]["answers"][0]["text"] = "not in the context"      # dropped: answer absent
        xq[1]["context"] = "w " * 2000                            # dropped: context over 1,536 bytes
        cs = [{"text": ("English words " * 200) + str(i), "summary": f" summary {i} ", "lang": lang} for i in range(30)]
        for path, rows in ((gen.XQUAD_PATH.format(lang=lang), xq), (gen.CROSSSUM_PATH.format(lang=lang), cs)):
            file = root / path
            file.parent.mkdir(parents=True, exist_ok=True)
            raw = json.dumps({"canary": "CANARY-SENTINEL", "examples": rows}).encode()
            file.write_bytes(raw)
            pins[path] = hashlib.sha256(raw).hexdigest()
    return pins


def write_toml(path: Path, pins):
    def section(name, prefix):
        files = ",\n".join(
            f'  {{ format = "igb_examples", path = "{p}", url = "https://x/{gen.COMMIT}/{p}", sha256 = "{h}" }}'
            for p, h in pins.items() if p.startswith(prefix))
        return f"[{name}]\nfiles = [\n{files},\n]\n"
    path.write_text(section("indicgenbench_xquad", "xquad_in/") + section("indicgenbench_crosssum", "crosssum_in/"))


@pytest.fixture
def staged(tmp_path):
    pins = write_fixture(tmp_path / "data")
    toml_path = tmp_path / "benchmarks.toml"
    write_toml(toml_path, pins)
    return tmp_path / "data", toml_path, pins


def test_wrong_sha_stops_the_run_before_parsing(staged):
    root, toml_path, _ = staged
    victim = root / gen.XQUAD_PATH.format(lang="ta")
    victim.write_bytes(victim.read_bytes() + b" ")
    with pytest.raises(ValueError, match="sha256 does not match"):
        gen.load_indic_gen_items(root, "quick", toml_path)


def test_a_missing_toml_entry_stops_the_run(staged, tmp_path):
    root, toml_path, pins = staged
    pins.pop(gen.CROSSSUM_PATH.format(lang="te"))
    write_toml(toml_path, pins)
    with pytest.raises(ValueError, match="missing"):
        gen.load_indic_gen_items(root, "quick", toml_path)


def test_items_are_the_gold_continuation_shape_and_counts(staged):
    root, toml_path, _ = staged
    for profile, count in (("full", 25), ("quick", 8)):
        tasks = gen.load_indic_gen_items(root, profile, toml_path)
        assert len(tasks) == 8 and set(gen.indic_gen_counts(tasks).values()) == {count}
        assert set(vars(Item("i", "p", ("c",), 0))) == set(vars(next(iter(tasks.values()))[0]))
        for items in tasks.values():
            for item in items:
                assert isinstance(item, Item) and len(item.choices) == 1 and item.answer == 0
                assert item.choices[0].startswith(" ") and not item.choices[0].endswith(" ")


def test_quick_is_a_prefix_of_full(staged):
    root, toml_path, _ = staged
    full, quick = gen.load_indic_gen_items(root, "full", toml_path), gen.load_indic_gen_items(root, "quick", toml_path)
    assert all(full[name][:8] == items for name, items in quick.items())


def test_xquad_keeps_file_order_and_drops_rows_that_fail_the_filter(staged):
    root, toml_path, _ = staged
    items = gen.load_indic_gen_items(root, "quick", toml_path)["igb_xquad_hi_gen"]
    assert [i.identity for i in items] == [f"xhi{n}" for n in range(2, 10)]  # rows 0 and 1 are filtered out
    for item in items:
        context, rest = item.prompt.split("\nQuestion: ", 1)
        assert len(context.encode()) <= 1536 and item.choices[0].strip() in context
        assert rest.endswith("?\nAnswer:") and item.prompt.startswith("ctx")


def test_crosssum_prompt_cuts_at_the_last_space_before_1024_bytes(staged):
    root, toml_path, _ = staged
    item = gen.load_indic_gen_items(root, "quick", toml_path)["igb_crosssum_bn_gen"][0]
    assert item.prompt.endswith("\nSummary in Bengali:") and item.choices == (" summary 0",)
    article = item.prompt.removesuffix("\nSummary in Bengali:")
    assert len(article.encode()) <= 1024 and not article.endswith(" ")
    assert article.split(" ")[-1] in {"English", "words"}  # cut on a word boundary, never mid-word
    assert len(article.encode()) > 1024 - len("English ")


def test_cut_article_edge_cases():
    assert gen.cut_article("short text") == "short text"
    assert gen.cut_article("a" * 1024) == "a" * 1024  # already fits
    assert gen.cut_article("a" * 1023 + " b") == "a" * 1023  # space exactly at byte 1023
    assert gen.cut_article("a" * 1024 + " b") == "a" * 1024  # space exactly at the limit
    assert gen.cut_article("aaa " * 400).count("aaa") == 256  # last space is at byte 1,023, before 1,024
    with pytest.raises(ValueError):
        gen.cut_article("a" * 1100)  # no space to cut at
    assert len(gen.cut_article("é " * 600).encode()) <= 1024  # multibyte text is never split mid-character


def test_canary_is_never_read_or_leaked(staged):
    root, toml_path, _ = staged
    tasks = gen.load_indic_gen_items(root, "full", toml_path)
    assert all("CANARY" not in item.prompt + "".join(item.choices) for items in tasks.values() for item in items)
    tree = ast.parse(Path(gen.__file__).read_text(encoding="utf-8"))
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value == "canary"]  # key never used


def test_identity_hashes_the_bytes_and_leaks_no_item_text(staged):
    root, toml_path, _ = staged
    tasks = gen.load_indic_gen_items(root, "quick", toml_path)
    identity = gen.indic_gen_identity(tasks)
    assert identity == gen.indic_gen_identity(gen.load_indic_gen_items(root, "quick", toml_path))
    assert len(identity) == 64 and "summary" not in identity
    changed = {name: list(items) for name, items in tasks.items()}
    first = changed["igb_crosssum_hi_gen"][0]
    changed["igb_crosssum_hi_gen"][0] = Item(first.identity, first.prompt + "x", first.choices, 0)
    assert gen.indic_gen_identity(changed) != identity
    assert all("summary" not in str(v) for v in gen.indic_gen_counts(tasks).values())


def test_task_names_are_the_scorers_indic_generation_tasks(staged):
    import minibench_lab

    root, toml_path, _ = staged
    tasks = gen.load_indic_gen_items(root, "quick", toml_path)
    assert set(tasks) == minibench_lab.INDIC_GENERATION_TASKS == minibench_lab.GOLD_TEXT_TASKS
    assert {name for name in tasks if name.startswith("igb_xquad_")} == minibench_lab.EXACT_MATCH_TASKS


def test_yaml_hashes_match_benchmarks_toml():
    pin = yaml.safe_load(gen.PIN_YAML.read_text(encoding="utf-8"))
    toml_pins = gen.pinned_hashes()
    assert pin["files"] == toml_pins and len(toml_pins) == 8
    assert pin["source"]["commit"] == gen.COMMIT
    cfg = tomllib.loads(gen.BENCHMARKS_TOML.read_text(encoding="utf-8"))
    assert all(gen.COMMIT in e["url"] for s in gen.SECTIONS.values() for e in cfg[s]["files"] if e["path"] in toml_pins)
    assert pin["profiles"]["full"]["items_per_language_per_task"] == gen.COUNTS["full"]
    assert pin["profiles"]["quick"]["items_per_language_per_task"] == gen.COUNTS["quick"]
    assert pin["xquad_max_context_bytes"] == gen.XQUAD_MAX_CONTEXT_BYTES
    assert pin["crosssum_max_article_bytes"] == gen.CROSSSUM_MAX_ARTICLE_BYTES
    assert list(pin["languages"]) == list(gen.LANGUAGES)


@real_data
def test_real_files_match_pins_and_build_both_profiles():
    for profile, count in (("full", 25), ("quick", 8)):
        tasks = gen.load_indic_gen_items(IGB_ROOT, profile)
        assert len(tasks) == 8 and set(gen.indic_gen_counts(tasks).values()) == {count}
        assert all(len({i.identity for i in items}) == count for items in tasks.values())
    for lang in gen.LANGUAGES:
        for task in (f"igb_xquad_{lang}_gen", f"igb_crosssum_{lang}_gen"):
            assert tasks[task]
    assert len(gen.indic_gen_identity(tasks)) == 64


@real_data
def test_real_xquad_answers_are_inside_their_capped_context():
    for lang in gen.LANGUAGES:
        for item in gen.load_indic_gen_items(IGB_ROOT, "full")[f"igb_xquad_{lang}_gen"]:
            context = item.prompt.split("\nQuestion: ", 1)[0]
            assert len(context.encode()) <= 1536 and item.choices[0].strip() in context


@real_data
def test_real_prompt_plus_continuation_is_at_most_1024_tokens_with_p1536():
    raw = Path(TOKENIZER).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == P1536_SHA256, "not the frozen p1536 tokenizer"
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOKENIZER)
    longest = {}
    for name, items in gen.load_indic_gen_items(IGB_ROOT, "full").items():
        longest[name] = max(len(tok.encode(item.prompt + item.choices[0]).ids) for item in items)
    assert max(longest.values()) <= 1024, longest


SUITE = gen.HERE / "minibench_v1.yaml"


def suite_with(pins):
    cfg = yaml.safe_load(SUITE.read_text(encoding="utf-8"))
    cfg["datasets"]["indicgenbench"]["files"] = pins
    return cfg


def cache_with(root: Path, data: Path, paths) -> Path:
    """An eval cache holding ``paths`` from the fixture under the suite's github layout."""
    snapshot = root / "github--google-research-datasets--indic-gen-bench" / gen.COMMIT
    for path in paths:
        (snapshot / path).parent.mkdir(parents=True, exist_ok=True)
        (snapshot / path).write_bytes((data / path).read_bytes())
    return root


def test_suite_slot_and_pins_equal_the_loader():
    import minibench_items

    cfg = yaml.safe_load(SUITE.read_text(encoding="utf-8"))
    slot, pin = cfg["indic_generation"], cfg["datasets"]["indicgenbench"]
    assert dict(slot["languages"]) == gen.LANGUAGES and slot["tasks"] == list(gen.SECTIONS)
    assert slot["xquad_max_context_bytes"] == gen.XQUAD_MAX_CONTEXT_BYTES
    assert slot["crosssum_max_article_bytes"] == gen.CROSSSUM_MAX_ARTICLE_BYTES
    assert pin["revision"] == gen.COMMIT and pin["layout"] == "github"
    assert pin["files"] == gen.pinned_hashes()
    assert minibench_items.snapshot_dir(pin).as_posix().endswith(gen.COMMIT)


def test_load_items_path_uses_suite_count_and_pins(staged, tmp_path):
    from minibench_items import indic_generation_items

    data, _, pins = staged
    cache = cache_with(tmp_path / "cache", data, pins)
    for count in (1, 8):  # smoke and quick
        tasks = indic_generation_items(suite_with(pins), count, [cache])
        assert len(tasks) == 8 and set(gen.indic_gen_counts(tasks).values()) == {count}
    assert tasks == gen.load_indic_gen_items(data, "quick", pins=pins)


def test_load_items_path_stops_on_split_cache_or_slot_mismatch(staged, tmp_path):
    from minibench_items import indic_generation_items

    data, _, pins = staged
    paths = sorted(pins)
    caches = [cache_with(tmp_path / "a", data, paths[:4]), cache_with(tmp_path / "b", data, paths[4:])]
    with pytest.raises(FileNotFoundError, match="one eval cache"):
        indic_generation_items(suite_with(pins), 1, caches)
    cfg = suite_with(pins)
    cfg["indic_generation"]["crosssum_max_article_bytes"] = 2048
    with pytest.raises(ValueError, match="disagrees"):
        indic_generation_items(cfg, 1, [cache_with(tmp_path / "c", data, paths)])
