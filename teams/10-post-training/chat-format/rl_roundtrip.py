"""T10 R3: the RL path of the chat-template round trip, on the frozen p1536 tokenizer.

Team 3's T03 R3 (#1345) checks closed transcripts (`add_generation_prompt=False`). RL does something else:
`rl-loop/team5_adapter.py` renders the prompt with `chat_template.jinja` and `add_generation_prompt=True`, the sampler
stops at `<|im_end|>` (id 130816, a stop id), `decode_completion` keeps interior markers and drops the stop marker, and
training scores the prompt ids followed by the sampled ids. This module checks that path for each case and effort:

1. the template's closed transcript equals `render.render()` (the adapter refuses the prompt otherwise);
2. the generation prefix is that transcript without `<|endoftext|>`, plus `<|im_start|>assistant\n`, and its ids end
   with the assistant opener's ids;
3. prefix + reply body + `<|im_end|>\n<|endoftext|>` equals `render.render(messages + [reply])`, so a sampled reply is
   a training transcript;
4. the completion as decoded (cut at the stop id, stop marker dropped) is the reply body;
5. `render.parse()` of the completed transcript renders back to the same text;
6. token boundary: ids(prefix) + ids(body) + [<|im_end|>] equals ids(prefix + body + <|im_end|>), so the ids the
   sampler produced are the ids a retokenised transcript gives;
7. `<|im_end|>` is one id and a stop id.

Interface:
    rl_roundtrip(messages, reply, effort="4k", tokenizer_path=None) -> RLRoundTrip
    cases() -> list of (name, messages, reply)
    run(tokenizer_path=None) -> list[RLRoundTrip]
CLI: python teams/10-post-training/chat-format/rl_roundtrip.py [--tokenizer PATH]  (one PASS/FAIL line per case)

The tokenizer is `$V5_TOKENIZER`, else `teams/03-tokenizer/release/tokenizer.json`; one that is not p1536 is refused.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
P1536_SHA256 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
STOP_IDS = (130816, 130822)  # end_of_turn <|im_end|>, end_of_sequence <|endoftext|> (capstone/make_adapter_config.py)
EFFORTS = ("1k", "4k", "16k", "64k")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


render = _load("g10_render_rl_roundtrip", HERE / "render.py")
T = render.by_name()
OPENER = f"{T['im_start']}assistant\n"
CLOSE = f"{T['im_end']}\n{T['endoftext']}"


def tokenizer_path(path: str | Path | None = None) -> Path:
    p = Path(path or os.environ.get("V5_TOKENIZER") or REPO / "teams" / "03-tokenizer" / "release" / "tokenizer.json")
    if not p.is_file():
        raise FileNotFoundError(f"{p}: no tokenizer")
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    if sha != P1536_SHA256:
        raise ValueError(f"{p}: sha256 {sha[:12]}... is not the frozen p1536 tokenizer")
    return p


_TOK = {}


def _tokenizer(path: Path):
    if path not in _TOK:
        from tokenizers import Tokenizer  # noqa: PLC0415
        _TOK[path] = Tokenizer.from_file(str(path))
    return _TOK[path]


template_env = _load("g10_template_env_rl_roundtrip", HERE / "template_env.py")
_TMPL = None


def _template():
    """The serving environment, as team5_adapter.encode_generation_prefix compiles it."""
    global _TMPL
    if _TMPL is None:
        _TMPL = template_env.compile_template((HERE / "chat_template.jinja").read_text(encoding="utf-8"))
    return _TMPL


@dataclass
class RLRoundTrip:
    name: str
    effort: str
    checks: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return bool(self.checks) and all(self.checks.values())


def rl_roundtrip(messages: list[dict], reply: dict, effort: str = "4k", tokenizer_path_: str | Path | None = None,
                 name: str = "") -> RLRoundTrip:
    tok = _tokenizer(tokenizer_path(tokenizer_path_))
    tmpl = _template()
    out = RLRoundTrip(name, effort)
    c = out.checks
    closed = render.render(messages, effort=effort)
    # the serving wrapper (payload-marker check + render.normalize_messages), as the sampler calls it (team5_adapter): the raw
    # template differs from render.render on a tool call id or on arguments given as a JSON string
    c["template_closed_equals_render"] = template_env.render_template(tmpl, messages, effort=effort,
                                                                      add_generation_prompt=False) == closed
    prefix = template_env.render_template(tmpl, messages, effort=effort, add_generation_prompt=True)
    c["prefix_is_closed_without_eot_plus_opener"] = prefix == closed[: -len(T["endoftext"])] + OPENER
    ids_prefix = tok.encode(prefix).ids
    ids_opener = tok.encode(OPENER).ids
    c["prefix_ids_end_with_assistant_opener"] = ids_prefix[-len(ids_opener):] == ids_opener

    full = render.render(messages + [reply], effort=effort)
    body = full[len(prefix): -len(CLOSE)] if full.startswith(prefix) and full.endswith(CLOSE) else None
    c["sampled_reply_is_a_training_transcript"] = body is not None and full == prefix + body + CLOSE

    body = body or ""
    sampled_text = body + T["im_end"]
    sampled_ids = tok.encode(body).ids + tok.encode(T["im_end"]).ids
    cut = sampled_ids[: next(i for i, t in enumerate(sampled_ids) if t in STOP_IDS)]
    c["decoded_completion_is_the_body"] = tok.decode(cut, skip_special_tokens=False) == body

    parsed = render.parse(prefix + sampled_text + "\n" + T["endoftext"])
    c["parse_renders_back"] = render.render(parsed["messages"], effort=parsed["effort"]) == full \
        and parsed["effort"] == effort

    c["token_boundary_stable"] = ids_prefix + sampled_ids == tok.encode(prefix + sampled_text).ids
    c["im_end_one_id_and_a_stop_id"] = tok.encode(T["im_end"]).ids == [STOP_IDS[0]]
    return out


def cases() -> list[tuple[str, list[dict], dict]]:
    call = {"name": "run_tests", "arguments": {"path": "tests/test_calc.py"}}
    return [
        ("single turn, plain reply",
         [{"role": "user", "content": "What is 17 + 25?"}],
         {"role": "assistant", "content": "17 + 25 = 42."}),
        ("system + user, think + reply",
         [{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": "Is 91 prime?"}],
         {"role": "assistant", "think": "91 = 7 x 13.", "content": "No: 91 = 7 x 13."}),
        ("reply is a tool call",
         [{"role": "user", "content": "Run the tests in tests/test_calc.py."}],
         {"role": "assistant", "think": "Run the tests first.", "tool_calls": [call]}),
        ("after a tool result",
         [{"role": "user", "content": "Run the tests in tests/test_calc.py."},
          {"role": "assistant", "tool_calls": [call]},
          {"role": "tool", "content": "1 failed: test_add expected 4, got 5"}],
         {"role": "assistant", "think": "add() adds an extra 1.", "content": "add() returns a + b + 1; drop the + 1."}),
        ("tool result with a call id, arguments as a JSON string",
         [{"role": "user", "content": "Run the tests in tests/test_calc.py."},
          {"role": "assistant", "tool_calls": [{"id": "c1", "name": "run_tests", "arguments": '{"path": "tests/test_calc.py"}'}]},
          {"role": "tool", "tool_call_id": "c1", "content": "1 failed: test_add expected 4, got 5"}],
         {"role": "assistant", "content": "add() returns a + b + 1; drop the + 1."}),
        ("code answer in a fence",
         [{"role": "user", "content": "Write a Python function that reverses a string."}],
         {"role": "assistant", "content": "```python\ndef rev(s):\n    return s[::-1]\n```"}),
        ("multi turn with an earlier think",
         [{"role": "user", "content": "2 + 2?"},
          {"role": "assistant", "think": "Easy.", "content": "4"},
          {"role": "user", "content": "And times 3?"}],
         {"role": "assistant", "content": "12"}),
        ("Hindi, answer tag",
         [{"role": "user", "content": "सीता के पास 12 आम थे। उसने 5 दिए। कितने बचे? उत्तर <answer>संख्या</answer> में लिखिए।"}],
         {"role": "assistant", "content": "12 − 5 = 7\n<answer>7</answer>"}),
        ("Kannada and Tamil with ZWJ/ZWNJ",
         [{"role": "user", "content": "ಕನ್ನಡ ಸಾಹಿತ್ಯ, தமிழ் செம்மொழி, सद्‌भावना: repeat them."}],
         {"role": "assistant", "content": "ಕನ್ನಡ ಸಾಹಿತ್ಯ, தமிழ் செம்மொழி, सद्‌भावना"}),
    ]


def run(tokenizer_path_: str | Path | None = None) -> list[RLRoundTrip]:
    return [rl_roundtrip(m, r, e, tokenizer_path_, name) for name, m, r in cases() for e in EFFORTS]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tokenizer")
    a = ap.parse_args(argv)
    p = tokenizer_path(a.tokenizer)
    print(f"tokenizer sha256 {hashlib.sha256(p.read_bytes()).hexdigest()[:16]}...  template "
          f"{hashlib.sha256((HERE / 'chat_template.jinja').read_bytes()).hexdigest()[:16]}...")
    res = run(p)
    for r in res:
        bad = [k for k, v in r.checks.items() if not v]
        print(f"[{'PASS' if r.ok else 'FAIL'}] {r.name} / {r.effort}" + (f"  failed: {', '.join(bad)}" if bad else ""))
    print(f"{sum(r.ok for r in res)} of {len(res)} pass")
    return 0 if all(r.ok for r in res) else 1


if __name__ == "__main__":
    sys.exit(main())
