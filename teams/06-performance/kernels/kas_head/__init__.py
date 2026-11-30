"""KAS v2 head + softcapped CE implementations for jobs/bench_kas_head.py (arms kas_<version>).

Each module here that defines Config and kas_head_ce(head, h, y, cfg) is one version; VERSIONS lists them, sorted.
New versions (e.g. a fused Triton kernel) are added as new modules; nothing here needs editing.
"""
from __future__ import annotations

import importlib
import pkgutil

VERSIONS = tuple(sorted(m.name for m in pkgutil.iter_modules(__path__) if not m.name.startswith("_")))


def get(version: str):
    if version not in VERSIONS:
        raise KeyError(f"unknown KAS head version {version!r}; known {VERSIONS}")
    mod = importlib.import_module(f"{__name__}.{version}")
    if not (hasattr(mod, "Config") and hasattr(mod, "kas_head_ce")):
        raise AttributeError(f"kernels/kas_head/{version}.py needs Config and kas_head_ce(head, h, y, cfg)")
    return mod
