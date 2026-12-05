"""Compile chat_template.jinja the way transformers and vLLM render it (serving), for every Team 10 caller.

The template calls `tojson(separators=..., sort_keys=True)` for tool calls. Plain `jinja2.Environment` has no such
filter arguments and raises on any assistant turn with tool calls, so the RL sampler's generation prefix
(`rl-loop/team5_adapter.py`) and the R3 round trip (`rl_roundtrip.py`) both use this function, the same environment as
`tests/test_chat_template_parity.py`: transformers' own compiler when it is installed, else a sandboxed jinja2
environment with trim_blocks, lstrip_blocks, loopcontrols and a tojson that takes those arguments.
"""
from __future__ import annotations

import json


def compile_template(source: str):
    try:
        from transformers.utils.chat_template_utils import _compile_jinja_template  # noqa: PLC0415
        return _compile_jinja_template(source)
    except Exception:  # noqa: BLE001  (no transformers, or a private-API change)
        from jinja2.sandbox import ImmutableSandboxedEnvironment  # noqa: PLC0415

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = tojson
        return env.from_string(source)
