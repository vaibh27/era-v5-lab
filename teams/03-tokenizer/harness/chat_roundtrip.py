"""T03 R3: chat-template round trip on the frozen tokenizer, with Team 10's chat format. CPU only.

    messages -> render -> encode -> decode -> parse -> messages

  render  Team 10's chat-format/render.py (training). It must give the same text as the chat_template embedded in
          release/tokenizer_config.json (serving), compiled the way transformers and vLLM compile it.
  encode  the tokenizer file (default release/tokenizer.json, the frozen p1536); every chat marker is exactly one id.
  decode  two ways, both must give back the rendered text as p1536's normalizer writes it (NFC, Malayalam chillu,
          Bengali/Gurmukhi nukta join: part of the frozen tokenizer, TheAdmin 28 Nov):
            - tokenizers' decode(ids, skip_special_tokens=False)
            - the production byte table: b"".join(token_bytes(path)[i] for i in ids), with token_bytes from
              v5/data/tokenizer_p1536.py (era-v5-review-team-03) when it is on PYTHONPATH, else an identical local copy.
  parse   Team 10's render.parse(): the same messages and effort come back.

Runs again whenever the tokenizer file changes: nothing is cached or copied into this file. Each run reads the tokenizer
file, release/SHA256SUMS, release/tokenizer_config.json and Team 10's render.py, chat template and marker spec as they
are on disk, so re-running after any change tests the new files. A tokenizer that is not the sha pinned in SHA256SUMS
is refused (pin a new tokenizer there first).

Interface:
    roundtrip(messages, effort=None, tools=None, request=None, tokenizer_path=None) -> RoundTrip
    cases() -> list[Case]                      the standard conversations (G10-shaped and OpenAI-shaped)
    run(tokenizer_path=None) -> Report         every case, with the checks above

CLI:  python teams/03-tokenizer/harness/chat_roundtrip.py [--tokenizer PATH]
      (PATH defaults to $V5_TOKENIZER, else teams/03-tokenizer/release/tokenizer.json)
Needs: tokenizers, jinja2.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, List, Optional

HERE = Path(__file__).resolve().parent                       # teams/03-tokenizer/harness
TEAM3 = HERE.parent
REPO = TEAM3.parents[1]
RELEASE = TEAM3 / "release"
CHAT_FORMAT_CHECK = HERE / "chat_format_check.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=None)
def _ctx():
    """chat_format_check reads every expected value from the file that owns it (SHA256SUMS, SPECIAL_TOKENS.md,
    G10's special_tokens_v1.md, render.py, sft/convert.py); reuse it, and its test conversations."""
    cfc = _load("g3_chat_format_check", CHAT_FORMAT_CHECK)
    return cfc, cfc.Expected()


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tokenizer_path(path: Optional[str] = None) -> Path:
    return Path(path or os.environ.get("V5_TOKENIZER") or RELEASE / "tokenizer.json")


# ------------------------------------------------------------------ loading

@lru_cache(maxsize=None)
def _tokenizer(path: str):
    from tokenizers import Tokenizer
    _, E = _ctx()
    got = _sha(Path(path))
    if got != E.frozen_sha:
        raise ValueError(f"{path}: sha256 {got[:12]}… is not the tokenizer pinned in release/SHA256SUMS "
                         f"({E.frozen_sha[:12]}…). Pin a new tokenizer in SHA256SUMS first.")
    return Tokenizer.from_file(path)


def _local_token_bytes(path: str) -> List[bytes]:
    """Same algorithm as v5/data/tokenizer_p1536.token_bytes: ByteLevel vocab strings through the inverse of GPT-2's
    bytes_to_unicode table; added tokens as UTF-8 of their content."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    inv = {chr(c): b for b, c in zip(bs, cs)}
    t = json.loads(Path(path).read_bytes())
    out: List[Optional[bytes]] = [None] * len(t["model"]["vocab"])
    for s, i in t["model"]["vocab"].items():
        out[i] = bytes(inv[c] for c in s)
    for a in t["added_tokens"]:
        out[a["id"]] = a["content"].encode("utf-8")
    return out


@lru_cache(maxsize=None)
def _byte_table(path: str):
    """(table, source). Production token_bytes when v5 (era-v5-review-team-03) is importable, else the local copy."""
    try:
        from v5.data.tokenizer_p1536 import token_bytes  # production interface
        return token_bytes(path), "v5.data.tokenizer_p1536.token_bytes"
    except ImportError:
        return _local_token_bytes(path), "local copy of token_bytes (v5 not on PYTHONPATH)"


@lru_cache(maxsize=None)
def _release_template():
    """The chat_template embedded in release/tokenizer_config.json, compiled the way transformers and vLLM do."""
    from jinja2.ext import loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def raise_exception(message):
        raise ValueError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    src = json.loads((RELEASE / "tokenizer_config.json").read_text(encoding="utf-8"))["chat_template"]
    return env.from_string(src)


# ------------------------------------------------------------------ the round trip

@dataclass
class RoundTrip:
    rendered: str
    ids: List[int]
    decoded: str
    decoded_bytes: str
    parsed: dict
    problems: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def _normalize(obj, norm: Callable[[str], str]):
    if isinstance(obj, str):
        return norm(obj)
    if isinstance(obj, list):
        return [_normalize(x, norm) for x in obj]
    if isinstance(obj, dict):
        return {k: _normalize(v, norm) for k, v in obj.items()}
    return obj


def roundtrip(messages: Optional[list] = None, effort: Optional[str] = None, tools: Optional[list] = None,
              request: Optional[list] = None, tokenizer_path_: Optional[str] = None) -> RoundTrip:
    """One conversation through render -> encode -> decode -> parse.

    messages  G10-shaped messages (think, tool_calls with dict arguments), rendered by render.py.
    request   instead of messages: an OpenAI-shaped request; the training text is G10's convert.nemotron_chat + render.py,
              and the release template renders the request itself. tools go with request.
    effort    reasoning effort; default render.py's default.
    """
    _, E = _ctx()
    R = E.render
    path = str(tokenizer_path(tokenizer_path_))
    tok, tmpl = _tokenizer(path), _release_template()
    effort = effort or E.default_effort
    norm = tok.normalizer.normalize_str if tok.normalizer is not None else (lambda s: s)
    problems: List[str] = []

    if request is None:
        rendered = R.render(messages, effort=effort)
        served = tmpl.render(messages=messages, effort=effort, add_generation_prompt=False)
        if served != rendered:
            problems.append("release template != render.py")
    else:
        row = {"messages": request, **({"tools": tools} if tools else {})}
        rendered = R.render(E.convert.nemotron_chat(row), effort=effort)
        served = tmpl.render(messages=request, tools=tools, effort=effort, add_generation_prompt=False)
        if served != rendered:
            problems.append("release template (OpenAI request) != G10 training text")

    ids = tok.encode(rendered, add_special_tokens=False).ids
    marker_ids = set(E.chat.values())
    n_text, n_ids = sum(rendered.count(s) for s in E.chat), sum(i in marker_ids for i in ids)
    if n_text != n_ids:
        problems.append(f"{n_text} chat markers in the text but {n_ids} marker ids")

    expected = norm(rendered)
    decoded = tok.decode(ids, skip_special_tokens=False)
    if decoded != expected:
        problems.append("tokenizers decode != normalized rendered text")
    table, _src = _byte_table(path)
    try:
        decoded_bytes = b"".join(table[i] for i in ids).decode("utf-8")
    except UnicodeDecodeError as e:
        decoded_bytes = ""
        problems.append(f"byte-table decode is not UTF-8: {e}")
    if decoded_bytes and decoded_bytes != expected:
        problems.append("byte-table (token_bytes) decode != normalized rendered text")

    try:
        parsed = R.parse(decoded)
    except R.RenderError as e:
        return RoundTrip(rendered, ids, decoded, decoded_bytes, {}, problems + [f"render.parse failed: {e}"])
    if parsed.get("effort") != effort:
        problems.append(f"parsed effort {parsed.get('effort')!r} != {effort!r}")
    if request is None:
        if parsed["messages"] != _normalize(messages, norm):
            problems.append("parsed messages != original messages (after normalization)")
    elif R.render(parsed["messages"], effort=parsed["effort"]) != decoded:
        problems.append("render(parse(decoded)) != decoded")
    return RoundTrip(rendered, ids, decoded, decoded_bytes, parsed, problems)


# ------------------------------------------------------------------ standard cases and a full run

@dataclass
class Case:
    name: str
    kwargs: dict


def cases() -> List[Case]:
    """35 G10-shaped conversations (English, code, think + tool call + tool result, every effort, 28 Indic forms:
    each of G3's 11 samples, NFD, ZWJ/ZWNJ, old-style chillu, split nukta) and the OpenAI-shaped requests whose
    raw form the template accepts (the client JSON-string arguments request is rewritten by vLLM first, see
    results/chat_format_check.md finding 6)."""
    cfc, E = _ctx()
    out = [Case(f"g10 / {n}", {"messages": m, "effort": e}) for n, m, e in cfc.conversations(E)]
    for n, row, msgs, kw in cfc.serving_cases(E):
        if "client JSON string" in n:
            continue
        out.append(Case(f"openai / {n}", {"request": msgs, "tools": row.get("tools"), "effort": kw["effort"]}))
    return out


@dataclass
class Report:
    tokenizer: str
    tokenizer_sha256: str
    template_sha256: str
    render_sha256: str
    byte_table: str
    results: List[tuple]

    @property
    def passed(self) -> int:
        return sum(r.ok for _, r in self.results)


def run(tokenizer_path_: Optional[str] = None) -> Report:
    cfc, E = _ctx()
    path = str(tokenizer_path(tokenizer_path_))
    _tokenizer(path)
    embedded = json.loads((RELEASE / "tokenizer_config.json").read_text(encoding="utf-8"))["chat_template"]
    results = [(c.name, roundtrip(tokenizer_path_=path, **c.kwargs)) for c in cases()]
    return Report(path, _sha(Path(path)), hashlib.sha256(embedded.encode()).hexdigest(),
                  _sha(cfc.CHAT_DIR / "render.py"), _byte_table(path)[1], results)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="T03 R3 chat-template round trip")
    ap.add_argument("--tokenizer", help="tokenizer.json (default $V5_TOKENIZER, else release/tokenizer.json)")
    args = ap.parse_args(argv)
    import tokenizers
    rep = run(args.tokenizer)
    print(f"tokenizer   {Path(rep.tokenizer).resolve().relative_to(REPO) if Path(rep.tokenizer).resolve().is_relative_to(REPO) else Path(rep.tokenizer).name}"
          f"  sha256 {rep.tokenizer_sha256[:16]}…  (tokenizers {tokenizers.__version__})")
    print(f"template    release/tokenizer_config.json chat_template  sha256 {rep.template_sha256[:16]}…")
    print(f"render.py   sha256 {rep.render_sha256[:16]}…")
    print(f"byte table  {rep.byte_table}")
    for name, r in rep.results:
        print(f"[{'PASS' if r.ok else 'FAIL'}] {name}" + ("" if r.ok else f": {'; '.join(r.problems)}"))
    print(f"\nround trips: {rep.passed}/{len(rep.results)} pass")
    ok = rep.passed == len(rep.results)
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
