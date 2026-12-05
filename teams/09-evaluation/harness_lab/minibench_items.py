"""Build the mini-benchmark in memory from exact, locally staged snapshots."""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from itertools import islice
from pathlib import Path


@dataclass(frozen=True)
class Item:
    identity: str
    prompt: str
    choices: tuple[str, ...]
    answer: int


def json_bytes(value) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def snapshot_dir(pin):
    """Where a pinned source lives inside an eval cache: Hugging Face's hub layout, or one folder per GitHub commit."""
    name = pin["repo"].replace("/", "--")
    if pin.get("layout", "hf") == "github":
        return Path("github--" + name) / pin["revision"]
    return Path("datasets--" + name) / "snapshots" / pin["revision"]


def snapshot_paths(cache_roots, pin, pattern):
    relative = snapshot_dir(pin)
    for root in cache_roots:
        paths = sorted((root / relative).glob(pattern))
        if paths:
            return paths
    raise FileNotFoundError(f"Stage {pin['repo']} at {pin['revision']} in the eval cache ({pattern})")


def verified_files(cache_roots, pin):
    """The pin's listed files from the first cache that has each, every file checked against its SHA-256."""
    paths = []
    for name, expected in pin["files"].items():
        path = next((root / snapshot_dir(pin) / name for root in cache_roots
                     if (root / snapshot_dir(pin) / name).is_file()), None)
        if path is None:
            raise FileNotFoundError(f"Stage {pin['repo']} {name} at {pin['revision']} in the eval cache "
                                    "(minibench_stage.py)")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"{pin['repo']} {name} checksum mismatch")
        paths.append(path)
    return paths


def parquet_rows(paths):
    from pyarrow.parquet import ParquetFile

    for path in paths:
        for batch in ParquetFile(path).iter_batches(batch_size=256):
            yield from batch.to_pylist()


def take_rows(paths, indices):
    by_index = {}
    remaining = set(indices)
    for index, row in enumerate(parquet_rows(paths)):
        if index in remaining:
            by_index[index] = row
            remaining.remove(index)
            if not remaining:
                break
    if remaining:
        raise ValueError(f"Missing {len(remaining)} pinned benchmark row(s)")
    return [by_index[index] for index in indices]


def numeric_choice_items(rng, count, draw, render=None):
    """Four equally spaced numeric options with a balanced gold position and numerical rank.

    `draw(rng)` returns (key, prompt, answer, stride, valid_low, valid_high): `key` rejects repeats, and the valid
    range holds every answer the task's operands can produce, so no option is ruled out by its range alone.
    `render(prompt, choices)` may rewrite the text (Devanagari digits) after the layout is fixed.
    """
    seen = set()
    items = []
    while len(items) < count:
        key, prompt, answer, stride, valid_low, valid_high = draw(rng)
        # Accept an answer only if the same spacing can put it in any rank
        # without crossing a digit boundary.
        width = len(str(answer))
        low = max(valid_low, 0 if width == 1 else 10 ** (width - 1))
        high = min(valid_high, 10 ** width - 1)
        if key in seen or answer - 3 * stride < low or answer + 3 * stride > high:
            continue
        seen.add(key)
        # Balance the gold's display position and numerical rank independently.
        # Both profiles use prefixes of the same stream.
        if len(items) % 4 == 0:
            positions = rng.sample(range(4), 4)
            ranks = rng.sample(range(4), 4)
        answer_index = positions[len(items) % 4]
        rank = ranks[len(items) % 4]
        distractors = [answer + (index - rank) * stride for index in range(4) if index != rank]
        rng.shuffle(distractors)
        distractors.insert(answer_index, answer)
        choices = tuple(f" {option}" for option in distractors)
        if render:
            prompt, choices = render(prompt, choices)
        items.append(Item(str(len(items)), prompt, choices, answer_index))
    return items


def arithmetic_items(kind, count, seed):
    # One independent stream per task. Every quick item has the same identity and
    # prompt in full, regardless of the counts or order of other tasks.
    def draw(rng):
        a, b = rng.randrange(10, 100), rng.randrange(10, 100)
        operator, answer = "+", a + b
        valid_low, valid_high = a + 10, a + 99
        stride = rng.randrange(1, 5)
        if kind == "sub2":
            a, b = max(a, b), min(a, b)
            operator, answer = "-", a - b
            valid_low, valid_high = 0, a - 10
        elif kind == "add3":
            a, b = rng.randrange(100, 1000), rng.randrange(100, 1000)
            answer = a + b
            valid_low, valid_high = a + 100, a + 999
        elif kind == "mul2x1":
            b = rng.randrange(2, 10)
            operator, answer = "×", a * b
            # Every candidate can be produced by multiplying a two-digit
            # number by b, so divisibility alone cannot identify the answer.
            valid_low, valid_high = 10 * b, 99 * b
            stride *= b
        operands = (a, b) if kind == "sub2" else tuple(sorted((a, b)))
        return operands, f"{a} {operator} {b} =", answer, stride, valid_low, valid_high

    digits = str.maketrans("0123456789", "०१२३४५६७८९")

    def devanagari(prompt, choices):
        return prompt.translate(digits), tuple(choice.translate(digits) for choice in choices)

    return numeric_choice_items(random.Random(f"{seed}/{kind}"), count, draw,
                                devanagari if kind == "add2_deva" else None)


LATEX_KINDS = ("frac", "power", "env")
LATEX_ENVIRONMENTS = ("align", "cases", "enumerate", "equation", "itemize", "pmatrix", "proof", "tabular")


def latex_env_body(name, r):
    """The text after \\begin{name}: short, in the environment's own syntax, and never naming it."""
    n = [r.randrange(2, 10) for _ in range(4)]
    if name == "align":
        return f"\n  f(x) &= {n[0]}x + {n[1]} \\\\\n  g(x) &= x^{{{n[2]}}}\n"
    if name == "cases":
        return f"\n  {n[0]} & \\text{{if }} x > 0, \\\\\n  0 & \\text{{otherwise}}\n"
    if name == "enumerate":
        return f"\n  \\item Add {n[0]}.\n  \\item Divide by {n[1]}.\n"
    if name == "equation":
        return f"\n  y = {n[0]}x^{{2}} + {n[1]}\n"
    if name == "itemize":
        return f"\n  \\item The mass is {n[0]} kg.\n  \\item The speed is {n[1]} m/s.\n"
    if name == "pmatrix":
        return f"\n  {n[0]} & {n[1]} \\\\\n  {n[2]} & {n[3]}\n"
    if name == "proof":
        return f"\n  Since ${n[0]}k$ is a multiple of ${n[0]}$, so is its square.\n"
    if name == "tabular":
        return f"{{cc}}\n  $n$ & $n^2$ \\\\\n  {n[0]} & {n[0] * n[0]} \\\\\n"
    raise ValueError(f"Unknown LaTeX environment {name}")


def latex_items(kind, count, seed):
    """Seeded LaTeX tasks: evaluate \\frac, evaluate a power and \\sqrt, or close the open environment."""
    rng = random.Random(f"{seed}/latex/{kind}")
    if kind == "frac":
        def draw(r):
            # The fraction is a whole two-digit number q. The answer q + c can be any of 90 values given c alone.
            b, q, c = r.randrange(2, 10), r.randrange(10, 100), r.randrange(10, 100)
            return (b, q, c), f"$\\frac{{{b * q}}}{{{b}}} + {c} =", q + c, r.randrange(1, 5), c + 10, c + 99

        return numeric_choice_items(rng, count, draw)
    if kind == "power":
        def draw(r):
            # x^2 + sqrt(s^2). Given x alone, the answer can be any of 30 values.
            x, s = r.randrange(4, 32), r.randrange(2, 32)
            return (x, s), f"${x}^{{2}} + \\sqrt{{{s * s}}} =", x * x + s, r.randrange(1, 5), x * x + 2, x * x + 31

        return numeric_choice_items(rng, count, draw)
    if kind != "env":
        raise ValueError(f"Unknown LaTeX kind {kind}")
    items = []
    while len(items) < count:
        # Every environment is gold once per block of eight and the gold position is balanced in blocks of four,
        # so a rule that always prefers one environment name scores chance.
        if len(items) % len(LATEX_ENVIRONMENTS) == 0:
            golds = rng.sample(LATEX_ENVIRONMENTS, len(LATEX_ENVIRONMENTS))
        if len(items) % 4 == 0:
            positions = rng.sample(range(4), 4)
        gold = golds[len(items) % len(LATEX_ENVIRONMENTS)]
        options = rng.sample([name for name in LATEX_ENVIRONMENTS if name != gold], 3)
        answer_index = positions[len(items) % 4]
        options.insert(answer_index, gold)
        prompt = f"\\begin{{{gold}}}{latex_env_body(gold, rng)}"
        items.append(Item(str(len(items)), prompt, tuple(f"\\end{{{name}}}" for name in options), answer_index))
    return items


def question(identity, text, options, answer):
    return Item(identity, f"Question: {text.strip()}\nAnswer:", tuple(" " + x.strip() for x in options), answer)


def mmlu_pro_science_items(rows, categories, count):
    """The first `count` rows per category, in file order, that are not MMLU questions and have ten distinct options.

    MMLU-Pro reuses some MMLU test questions (`src` "ori_mmlu-..."); those would repeat mmlu_cloze, so only the
    STEM-Ez, SciBench and TheoremQA rows are kept. Ten options keep chance at 10% for every item.
    """
    picked = {category: [] for category in categories}
    remaining = len(picked)
    for row in rows:
        items = picked.get(row["category"])
        if items is None or len(items) == count or row["src"].startswith("ori_mmlu"):
            continue
        if len({option.strip() for option in row["options"]}) != 10:
            continue
        items.append(question(f"{row['category']}/{row['question_id']}", row["question"], row["options"],
                              row["answer_index"]))
        remaining -= len(items) == count
        if not remaining:
            break
    short = sorted(category for category, items in picked.items() if len(items) != count)
    if short:
        raise ValueError(f"Too few MMLU-Pro science rows for {', '.join(short)}")
    return {f"science_mmlu_pro_{category}_cloze": items for category, items in picked.items()}


def clean_hellaswag(text):
    return re.sub(r"\[.*?\]", "", text.strip().replace(" [title]", ". ")).replace("  ", " ")


def load_items(cfg, profile, cache_roots, milu_spec_path):
    counts = cfg["profiles"][profile]
    pins = cfg["datasets"]

    def paths(source, pattern):
        return snapshot_paths(cache_roots, pins[source], pattern)

    def first(source, pattern, count):
        return take_rows(paths(source, pattern), list(range(count)))

    tasks = {}
    for level in ("Easy", "Challenge"):
        rows = enumerate(parquet_rows(paths("arc", f"ARC-{level}/test-*.parquet")))
        four_option_rows = ((i, row) for i, row in rows if len(row["choices"]["text"]) == 4)
        items = [
            question(str(i), row["question"], row["choices"]["text"], row["choices"]["label"].index(row["answerKey"]))
            for i, row in islice(four_option_rows, counts["arc"])
        ]
        if len(items) != counts["arc"]:
            raise ValueError(f"Too few four-choice ARC-{level} rows")
        tasks[f"arc_{level.lower()}_cloze"] = items

    rows = first("hellaswag", "data/validation-*.parquet", counts["hellaswag"])
    tasks["hellaswag_cloze"] = [
        Item(str(i), clean_hellaswag(f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}"),
             tuple(" " + clean_hellaswag(x) for x in row["endings"]), int(row["label"]))
        for i, row in enumerate(rows)
    ]

    subjects = {}
    for path in paths("mmlu", "*/test-*.parquet"):
        subject = path.parent.name
        if subject not in {"all", "auxiliary_train"}:
            subjects.setdefault(subject, []).append(path)
    if len(subjects) != 57:
        raise ValueError(f"Expected all 57 MMLU subject test files, found {len(subjects)}")
    tasks["mmlu_cloze"] = [
        question(f"{subject}/{i}", row["question"], row["choices"], row["answer"])
        for subject, subject_paths in sorted(subjects.items())
        for i, row in enumerate(take_rows(subject_paths, list(range(counts["mmlu_per_subject"]))))
    ]

    rows = parquet_rows(verified_files(cache_roots, pins["mmlu_pro"]))
    tasks.update(mmlu_pro_science_items(rows, cfg["science"]["categories"], counts["science_per_category"]))

    raw = milu_spec_path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw) != cfg["milu_item_spec_sha256"]:
        raise ValueError("MILU item spec checksum mismatch")
    milu = json.loads(raw)["tasks"]
    for lang in ("Hindi", "Telugu", "Tamil", "Bengali"):
        pin = milu[f"milu_{lang}"]
        if pin["dataset_revision"] != pins["milu"]["revision"]:
            raise ValueError("MILU revision disagrees with the pinned Team 9 spec")
        ids = pin["doc_ids"][:counts["milu_per_language"]]
        rows = take_rows(paths("milu", f"{lang}/test-*.parquet"), ids)
        tasks[f"milu_{lang}_cloze"] = [
            question(str(i), row["question"], [row[f"option{k}"] for k in range(1, 5)],
                     int(row["target"].removeprefix("option")) - 1)
            for i, row in zip(ids, rows)
        ]

    rows = first("humaneval", "openai_humaneval/test-*.parquet", counts["code_per_set"])
    tasks["humaneval_gold"] = [
        Item(row["task_id"], row["prompt"], (row["canonical_solution"],), 0) for row in rows
    ]
    rows = first("mbpp", "full/test-*.parquet", counts["code_per_set"])
    tasks["mbpp_gold"] = [
        Item(str(row["task_id"]), f"{row['text']}\n{row['test_list'][0]}\n", (row["code"],), 0) for row in rows
    ]
    for kind in cfg["arithmetic"]["kinds"]:
        tasks[f"arith_v1_{kind}"] = arithmetic_items(kind, counts["arithmetic_per_kind"], cfg["arithmetic"]["seed"])
    for kind in cfg["latex"]["kinds"]:
        tasks[f"latex_v1_{kind}"] = latex_items(kind, counts["latex_per_kind"], cfg["latex"]["seed"])
    tasks.update(indic_generation_items(cfg, counts["indic_gen_per_language"], cache_roots))
    return tasks


def indic_generation_items(cfg, count, cache_roots):
    """The 8 IndicGenBench tasks (minibench_indic_gen.py) from the suite's indicgenbench pin."""
    import minibench_indic_gen as gen  # it imports Item from here

    pin, slot = cfg["datasets"]["indicgenbench"], cfg["indic_generation"]
    if (pin["revision"] != gen.COMMIT or dict(slot["languages"]) != gen.LANGUAGES
            or slot["xquad_max_context_bytes"] != gen.XQUAD_MAX_CONTEXT_BYTES
            or slot["crosssum_max_article_bytes"] != gen.CROSSSUM_MAX_ARTICLE_BYTES):
        raise ValueError("minibench_v1.yaml indic_generation slot disagrees with minibench_indic_gen.py")
    roots = {path.parents[1] for path in verified_files(cache_roots, pin)}  # <root>/github--…/<commit>/<dir>/<file>
    if len(roots) != 1:
        raise FileNotFoundError("Stage all eight IndicGenBench files in one eval cache (minibench_stage.py)")
    return gen.load_indic_gen_items(roots.pop(), count=count, pins=pin["files"])


def item_identity(tasks):
    # Include rendered bytes, not just row IDs. The hash binds the exact prompt
    # and continuation while keeping all item text out of results.
    return sha256(json_bytes({name: [vars(item) for item in items] for name, items in tasks.items()}))
