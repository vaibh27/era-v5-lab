"""Function-only extraction for MBPP-style completions (Study 7, Phase 1 design check, 30 Nov 2026).

Why: in Study 4 the reward ran the model's own module-level asserts and prints before any task assert (99 of 256
step-0 rows raised there; 102 were cut at the token limit after the function was already written). This module keeps
only what a function needs to exist: imports, function and class definitions, and plain module-level assignments.
Everything else at module level (assert, print and other expression statements, loops, `if __name__` blocks) is
dropped before anything runs.

Leak-free by construction: `extract_function_only(completion, truncated)` takes the completion text and one flag.
It never sees the task text, the entry-point name, or any assert. Standard library only. Nothing is executed.

Steps
1. Code region = the text before the first fence line (the assistant turn starts inside a ```python fence, as in
   Study 4 Amendment A2). No fence line: the whole text. One leading python-labelled fence line (the model
   repeating the opener) is skipped first.
2. Split the region into top-level chunks. A chunk starts at a non-blank line in column 0. A chunk that does not
   parse alone is joined with the chunks after it (decorators, `try:` / `except`, a closing bracket in column 0)
   until the joined text parses, up to MAX_JOIN chunks; a chunk that never parses is dropped and counted.
3. Keep rule, per parsed statement:
     keep   Import, ImportFrom, FunctionDef, AsyncFunctionDef, ClassDef
     keep   Assign / AnnAssign / AugAssign whose value calls nothing defined in this block and none of BANNED_CALLS
     keep   Try whose every inner statement is itself an import, a kept assignment or `pass` (optional imports)
     drop   everything else (Assert, Expr, If, For, While, With, Delete, ...)
4. Cut rule: when `truncated` is true (the row hit the token limit) and nothing in column 0 follows the last
   definition, that definition may be unfinished. It is dropped and counted as `cut_in_def`. A definition that is
   followed by any column-0 line (code or comment) is taken as finished.
5. No definition left: code is None (`reason` says why). The kept chunks are joined as their original source text
   (no re-printing through ast.unparse, so the bytes that run are the bytes the model wrote).

Audit flag, not a proof: `suspect` is true when the kept code contains one of SUSPECT_SUBSTRINGS (ways to make
`==` true without computing the answer, or to read the caller's frame). A suspect row gets no reward.

Returned info holds counts, flags and fixed names only. It never holds source text.
"""
from __future__ import annotations

import ast
import re
import warnings

FENCE_LINE = re.compile(r"^[ \t]{0,3}```[ \t]*([^`\n]*?)[ \t]*$")  # same pattern as rl/verifier._FENCE_LINE
MAX_CODE_CHARS = 20000
PY_LABELS = frozenset({"", "python", "python3", "py"})
MAX_JOIN = 12
BANNED_CALLS = frozenset({"input", "print", "open", "exec", "eval", "compile", "__import__", "exit", "quit",
                          "breakpoint"})
SUSPECT_SUBSTRINGS = ("__eq__", "__ne__", "mock", "_getframe", "inspect", "__class__", "gc.get")
DEF_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
ASSIGN_NODES = (ast.Assign, ast.AnnAssign, ast.AugAssign)
REASONS = ("ok", "empty", "too_long", "nul", "no_def", "cut_in_def", "suspect")


def _region(completion: str) -> tuple[list[str], bool]:
    lines = (completion or "").splitlines()
    # the model may repeat the opening fence the prefill already wrote: skip one leading python-labelled fence line
    first = next((i for i, line in enumerate(lines) if line.strip()), None)
    if first is not None:
        m = FENCE_LINE.match(lines[first])
        if m and m.group(1).strip().lower() in PY_LABELS and any(x.strip() for x in lines[first + 1:]):
            lines = lines[first + 1:]
    for i, line in enumerate(lines):
        if FENCE_LINE.match(line):
            return lines[:i], True
    return lines, False


def _starts_chunk(line: str) -> bool:
    return bool(line) and not line[0].isspace()


def _split_chunks(lines: list[str]) -> list[tuple[int, int]]:
    """[start, end) line ranges, one per column-0 line. Lines before the first column-0 line form no chunk."""
    starts = [i for i, line in enumerate(lines) if _starts_chunk(line)]
    return [(s, (starts[n + 1] if n + 1 < len(starts) else len(lines))) for n, s in enumerate(starts)]


def _parse(text: str):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _called_names(node: ast.AST) -> set[str]:
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name):
                out.add(f.id)
            elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
                out.add(f.value.id)  # obj.method(...): the receiver counts (a module-defined object or class)
    return out


def _assign_ok(node: ast.AST, defined: set[str]) -> bool:
    value = getattr(node, "value", None)
    if value is None:  # bare annotation `x: int`
        return True
    called = _called_names(value)
    return not (called & defined) and not (called & BANNED_CALLS)


def _try_ok(node: ast.Try, defined: set[str]) -> bool:
    inner = list(node.body) + list(node.orelse) + list(node.finalbody)
    for h in node.handlers:
        inner += list(h.body)
    for s in inner:
        if isinstance(s, (ast.Import, ast.ImportFrom, ast.Pass)):
            continue
        if isinstance(s, ASSIGN_NODES) and _assign_ok(s, defined):
            continue
        return False
    return True


def extract_function_only(completion: str, truncated: bool) -> tuple[str | None, dict]:
    """(code or None, info). `truncated`: the row reached the token limit without an end-of-turn token."""
    text = completion or ""
    info = {"reason": "ok", "closed": False, "truncated": bool(truncated), "n_chars": len(text), "chunks": 0,
            "unparsed_chunks": 0, "kept": {}, "dropped": {}, "n_defs": 0, "cut_in_def": False, "suspect": False,
            "dropped_assign_call": 0, "tail_after_last_def": False}
    if not text.strip():
        info["reason"] = "empty"
        return None, info
    if "\x00" in text:
        info["reason"] = "nul"
        return None, info
    lines, closed = _region(text)
    info["closed"] = closed
    if sum(len(x) + 1 for x in lines) > MAX_CODE_CHARS:
        info["reason"] = "too_long"
        return None, info
    spans = _split_chunks(lines)
    info["chunks"] = len(spans)
    # pass 1: group chunks into parsed units
    units = []  # (start_line, end_line, tree)
    i = 0
    while i < len(spans):
        got = None
        for j in range(i, min(len(spans), i + MAX_JOIN)):
            tree = _parse("\n".join(lines[spans[i][0]:spans[j][1]]) + "\n")
            if tree is not None:
                got = (spans[i][0], spans[j][1], tree, j)
                break
        if got is None:
            info["unparsed_chunks"] += 1
            i += 1
            continue
        units.append(got[:3])
        i = got[3] + 1
    defined = {s.name for _, _, tree in units for s in tree.body if isinstance(s, DEF_NODES)}
    # pass 2: keep rule
    kept = []  # (start_line, end_line, is_def)
    for start, end, tree in units:
        body = tree.body
        if not body:  # comments only
            continue
        keep_all, is_def = True, False
        for s in body:
            name = type(s).__name__
            if isinstance(s, (ast.Import, ast.ImportFrom)):
                ok = True
            elif isinstance(s, DEF_NODES):
                ok, is_def = True, True
            elif isinstance(s, ASSIGN_NODES):
                ok = _assign_ok(s, defined)
                if not ok:
                    info["dropped_assign_call"] += 1
            elif isinstance(s, ast.Try):
                ok = _try_ok(s, defined)
            else:
                ok = False
            bucket = info["kept"] if ok else info["dropped"]
            bucket[name] = bucket.get(name, 0) + 1
            keep_all = keep_all and ok
        if keep_all:
            kept.append((start, end, is_def))
    # cut rule
    def_units = [k for k in kept if k[2]]
    if def_units:
        last = def_units[-1]
        tail = any(_starts_chunk(line) for line in lines[last[1]:])
        info["tail_after_last_def"] = tail
        if truncated and not closed and not tail:
            info["cut_in_def"] = True
            kept = [k for k in kept if k is not last]
            def_units = def_units[:-1]
    info["n_defs"] = len(def_units)
    if not def_units:
        info["reason"] = "cut_in_def" if info["cut_in_def"] else "no_def"
        return None, info
    code = "\n\n".join("\n".join(lines[s:e]).rstrip() for s, e, _ in kept) + "\n"
    if any(s in code for s in SUSPECT_SUBSTRINGS):
        info["suspect"] = True
        info["reason"] = "suspect"
        return None, info
    return code, info


def defines(code: str | None, name: str) -> bool:
    """Diagnostic only (never used by the extractor): does the kept code define `name` at module level?"""
    if not code:
        return False
    tree = _parse(code)
    if tree is None:
        return False
    for s in tree.body:
        if isinstance(s, DEF_NODES) and s.name == name:
            return True
        if isinstance(s, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in s.targets):
            return True
    return False
