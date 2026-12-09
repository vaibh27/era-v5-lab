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


def _render_module():
    """chat-format/render.py: the copy a caller already imported (so RenderError is the caller's class), else loaded by path next to this
    file once and kept in sys.modules (callers load these files by path, so there is no package import)."""
    import importlib.util  # noqa: PLC0415
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415
    here = Path(__file__).resolve().parent / "render.py"
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if f and hasattr(mod, "validate_messages") and Path(f).resolve() == here:
            return mod
    spec = importlib.util.spec_from_file_location("g10_render_for_template_env", here)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g10_render_for_template_env"] = mod
    spec.loader.exec_module(mod)
    return mod


def render_template(template, messages, tools=None, **kwargs):
    """Render `messages` through the compiled chat template after the same payload-marker check render.render applies (PT-004): a
    payload that holds any live marker spelling (FIM, file markers, chat markers, reserved slots, in any field) raises render.RenderError
    before anything is rendered. Serving and sampler code must call this, not template.render directly."""
    mod = _render_module()
    mod.validate_messages(messages, tools)
    messages = mod.normalize_messages(messages)        # PT-005/PT-006: the same canonical messages render.render writes
    return template.render(messages=messages, **({"tools": tools} if tools else {}), **kwargs)
