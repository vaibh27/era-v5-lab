"""Redact hardware identifiers and machine paths from benchmark diagnostics."""

import re

# These are redaction patterns for diagnostic text, not the hardware that was used.
_DEVICE = re.compile(
    r"\b(?:NVIDIA\s+)?(?:GeForce\s+|Tesla\s+|Quadro\s+)?"
    r"(?:[HALB]\d{2,3}(?:\s+PCIe|NVL|S|i)?|L[4-9]|RTX\s+(?:A|PRO\s+)?\d{3,4}(?:\s+Ti|\s+SUPER)?)"
    r"(?:\s+\d+\s*(?:GB|GiB))?(?:\s+HBM\d+e?)?\b",
    re.IGNORECASE,
)
_CAPABILITY = re.compile(
    r"\b(?:sm[_ -]?\d{2,3}[a-z]?|(?:CUDA\s+)?compute capability(?:\s+of)?[\s:=]+\d+\.\d+)\b",
    re.IGNORECASE,
)
_ARCH = re.compile(r"\b(?:Ampere|Hopper|Blackwell|Ada(?: Lovelace)?|Volta|Turing)\b", re.IGNORECASE)
_ABSOLUTE_PATH = re.compile(r"""(?<![\w/:])/(?:[\w.@+~=-]+/)*[\w.@+~=-]+(?:/[\w.@+~=-]+)*""")
_USDT_PROCESS = re.compile(r"(?m)^((?:USDT:\d{4}-\d\d)?-\d\d \d\d:\d\d:\d\d) \d+:\d+ (?=SyncActivityProfilerHandler)")


def _relative_path(match):
    path = match[0]
    for root in ("/site-packages/", "/aten/src/", "/torch/csrc/"):
        if root in path:
            return root.strip("/") + "/" + path.split(root, 1)[1]
    return path.rsplit("/", 1)[-1]


def public_diagnostic(text: str) -> str:
    """Keep the exception or warning and its source location in relative form."""
    text = _DEVICE.sub("cloud GPU", text)
    text = _CAPABILITY.sub("a compatible GPU", text)
    text = _ARCH.sub("GPU architecture", text)
    text = _ABSOLUTE_PATH.sub(_relative_path, text)
    return _USDT_PROCESS.sub(r"\1 ", text)
