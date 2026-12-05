"""Indic generation items for the mini-benchmark (Team 9, Lab 5 task T09 R2, Indic generation part).

Builds items in memory from IndicGenBench files staged on disk, in the same ``Item`` shape as ``minibench_items.py``
(one gold continuation, ``choices == (continuation,)``, ``answer == 0``). The task names are the scorer's
``minibench_lab.INDIC_GENERATION_TASKS`` (``igb_<task>_<lang>_gen``), so the scorer treats them as gold text tasks:
tokenizer IDs, greedy exact match for XQuAD-IN, and the diagnostic labels. Two tasks, four languages (hi, bn, ta, te):

* XQuAD-IN (reading comprehension). prompt ``"{context}\\nQuestion: {question}\\nAnswer:"``, continuation
  ``" {answer}"``. Kept: the first items in file order whose context is at most 1,536 bytes and whose first answer
  text appears in the context.
* CrossSum-IN (summarisation, English article to the language). prompt is the English article cut at the last space
  before 1,024 bytes, then ``"\\nSummary in {Language}:"``; continuation ``" {summary}"``. An article that already
  fits in 1,024 bytes is kept whole. The first items in file order.

25 items per language per task (``full``), 8 (``quick``). Every field is stripped of surrounding whitespace before use,
as ``minibench_items.question`` does. Only ``examples`` is read from a file; the ``canary`` field is never read.
Each file's sha256 is checked against ``teams/09-evaluation/decontam/benchmarks.toml`` before it is parsed, and a
mismatch stops the run. Item text never leaves this module: ``indic_gen_identity`` hashes the rendered bytes, and
``indic_gen_counts`` reports counts only.

    from minibench_indic_gen import load_indic_gen_items, indic_gen_identity
    tasks = load_indic_gen_items(data_root, profile="full")   # {task name: [Item, ...]}
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

from minibench_items import Item, json_bytes, sha256

HERE = Path(__file__).resolve().parent
BENCHMARKS_TOML = HERE.parent / "decontam" / "benchmarks.toml"
PIN_YAML = HERE / "minibench_indic_gen_v1.yaml"

COMMIT = "c96a10d90ed9b38cc2108cac6f515a1b8bfdc230"
LANGUAGES = {"hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu"}
COUNTS = {"full": 25, "quick": 8}
XQUAD_MAX_CONTEXT_BYTES = 1536
CROSSSUM_MAX_ARTICLE_BYTES = 1024
XQUAD_PATH = "xquad_in/xquad_{lang}_test.json"
CROSSSUM_PATH = "crosssum_in/crosssum_english-{lang}_test.json"
SECTIONS = {"xquad": "indicgenbench_xquad", "crosssum": "indicgenbench_crosssum"}


def pinned_hashes(toml_path: Path = BENCHMARKS_TOML) -> dict[str, str]:
    """{published path: sha256} for the 8 files, read from decontam/benchmarks.toml (the source of truth)."""
    cfg = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    wanted = {XQUAD_PATH.format(lang=l) for l in LANGUAGES} | {CROSSSUM_PATH.format(lang=l) for l in LANGUAGES}
    found = {}
    for section in SECTIONS.values():
        for entry in cfg[section]["files"]:
            if entry["path"] in wanted:
                if COMMIT not in entry["url"]:
                    raise ValueError(f"{entry['path']}: toml url is not pinned to commit {COMMIT[:8]}")
                found[entry["path"]] = entry["sha256"]
    if set(found) != wanted:
        raise ValueError(f"benchmarks.toml is missing {sorted(wanted - set(found))}")
    return found


def read_examples(data_root: Path, path: str, pins: dict[str, str]) -> list[dict]:
    """Check the file's sha256 against the pin, then parse it. Stops on a mismatch, before parsing anything."""
    raw = (Path(data_root) / path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pins[path]:
        raise ValueError(f"{path}: sha256 does not match decontam/benchmarks.toml; stop, do not use this file")
    return json.loads(raw)["examples"]  # never touch the canary field


def cut_article(text: str, limit: int = CROSSSUM_MAX_ARTICLE_BYTES) -> str:
    """The article up to the last space before ``limit`` bytes; unchanged if it already fits."""
    text = text.strip()
    raw = text.encode("utf-8")
    if len(raw) <= limit:
        return text
    head = raw[:limit].decode("utf-8", errors="ignore")
    if raw[limit:limit + 1] == b" ":  # a space exactly at the limit: the head is already a whole-word cut
        return head.rstrip()
    cut = head.rfind(" ")
    if cut <= 0:
        raise ValueError("no space inside the first 1,024 bytes of an article")
    return head[:cut].rstrip()


def xquad_items(examples: list[dict], lang: str, count: int) -> list[Item]:
    items = []
    for example in examples:
        context, question = example["context"].strip(), example["question"].strip()
        answer = example["answers"][0]["text"].strip()
        if len(context.encode("utf-8")) > XQUAD_MAX_CONTEXT_BYTES or not answer or answer not in context:
            continue
        items.append(Item(example["id"], f"{context}\nQuestion: {question}\nAnswer:", (f" {answer}",), 0))
        if len(items) == count:
            return items
    raise ValueError(f"XQuAD-IN {lang}: only {len(items)} of {count} items pass the context and answer filter")


def crosssum_items(examples: list[dict], lang: str, count: int) -> list[Item]:
    language = LANGUAGES[lang]
    items = []
    for index, example in enumerate(examples[:count]):
        summary = example["summary"].strip()
        article = cut_article(example["text"])
        if not article or not summary:
            raise ValueError(f"CrossSum-IN {lang}: example {index} has an empty article or summary")
        items.append(Item(str(index), f"{article}\nSummary in {language}:", (f" {summary}",), 0))
    if len(items) != count:
        raise ValueError(f"CrossSum-IN {lang}: only {len(items)} of {count} examples in the file")
    return items


def load_indic_gen_items(data_root, profile: str = "full", toml_path: Path = BENCHMARKS_TOML, *,
                         count: int | None = None, pins: dict[str, str] | None = None) -> dict[str, list[Item]]:
    """{task name: items} for 4 languages x 2 tasks. Task names: ``igb_xquad_<lang>_gen`` and
    ``igb_crosssum_<lang>_gen``. The suite (``minibench_items.load_items``) passes its own profile count and the file
    pins of ``minibench_v1.yaml``; a test keeps those equal to ``decontam/benchmarks.toml``."""
    count = COUNTS[profile] if count is None else count
    pins = pinned_hashes(toml_path) if pins is None else pins
    tasks = {}
    for lang in LANGUAGES:
        tasks[f"igb_xquad_{lang}_gen"] = xquad_items(
            read_examples(data_root, XQUAD_PATH.format(lang=lang), pins), lang, count)
        tasks[f"igb_crosssum_{lang}_gen"] = crosssum_items(
            read_examples(data_root, CROSSSUM_PATH.format(lang=lang), pins), lang, count)
    return tasks


def indic_gen_identity(tasks: dict[str, list[Item]]) -> str:
    """Hash of the rendered prompts and continuations: binds the exact bytes, keeps item text out of results."""
    return sha256(json_bytes({name: [vars(item) for item in items] for name, items in tasks.items()}))


def indic_gen_counts(tasks: dict[str, list[Item]]) -> dict[str, int]:
    return {name: len(items) for name, items in tasks.items()}
