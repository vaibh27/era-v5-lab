#!/usr/bin/env python3
"""Read a pull request diff and report hygiene violations.

The program reads git blobs and the pull request body as text. It does not
import, eval, or execute that content.

Hostname values are read only after the labels hostname, host_name, nodename,
and machine_name, with "=" or ":" before the value. A hostname with no label
is missed. An IP address, or a value that starts a URL (https://...), is
skipped. A single DNS label such as hostname=build-box is reported.

Personal paths are /home/, /Users/, C:\\Users (either separator, any case),
WSL /mnt/<drive>/Users/, and Colab /content/. Temp paths are /tmp, /private/tmp,
and C:\\tmp, and only inside JSON and Markdown files. A line that only lists
two or more bare scrub prefixes, such as "/Users/", "/home/", "/content/",
is not a finding. Secret patterns match the whole added or modified file,
not only the added diff lines, and include Hugging Face hf_ tokens and
Google AIza keys. The log shows the kind of secret, and masks emails and
the part of a path after its prefix.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

LIMIT = 5 * 1024 * 1024
TOKEN = r"[^\s\"'`<>|]{0,200}"

EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9][A-Za-z0-9._%+-]*@"
    r"(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}\b"
)
PERSONAL_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9])(?:"
    r"/mnt/[a-z]/users/" + TOKEN +
    r"|/(?:home|users)/" + TOKEN +
    r"|/content/" + TOKEN +
    r"|[a-z]:[\\/]+users(?![\w])(?:[\\/]" + TOKEN + r")?"
    r")"
)
TEMP_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9])(?:"
    r"/private/tmp(?![\w])(?:/" + TOKEN + r")?"
    r"|/tmp(?![\w])(?:/" + TOKEN + r")?"
    r"|[a-z]:[\\/]+tmp(?![\w])(?:[\\/]" + TOKEN + r")?"
    r")"
)
GPU_RE = re.compile(
    r"\bGPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
HOSTNAME_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(?:hostname|host_name|nodename|machine_name)"
    r"(?![A-Za-z0-9_])\s*[=:]\s*[\"']?"
    r"([A-Za-z](?:[A-Za-z0-9-]{0,62}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,62}[A-Za-z0-9])?)*)"
)
SECRETS = (
    (re.compile(r"AKIA[0-9A-Z]{16}"), "AWS key"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "private key"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"), "GitHub token"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"), "API key"),
    (re.compile(r"\bhf_[A-Za-z0-9]{34,}\b"), "Hugging Face token"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"), "Google API key"),
    (re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"), "Slack token"),
)
PATH_RULES = {"PERSONAL_PATH", "TEMP_PATH"}
_BARE_PREFIX = re.compile(
    r"(?i)^(?:/mnt/[a-z]/users|[a-z]:/+users|[a-z]:/+tmp"
    r"|/(?:private/tmp|home|users|content|tmp))$"
)
TEMP_SUFFIXES = {".json", ".md", ".markdown"}
DEFAULT_ALLOWLIST = Path(__file__).with_name("pr_hygiene_allowlist.txt")


@dataclass(frozen=True)
class Finding:
    path: str
    line: int | None
    rule: str
    value: str


@dataclass
class Record:
    path: str
    data: bytes | None = None
    size: int | None = None
    lfs: bool = False
    missing: bool = False
    unreadable: bool = False


def normalize_rel(path: str) -> str:
    rel = path.replace("\\", "/").strip()
    if rel.startswith("./"):
        rel = rel[2:]
    return rel


def load_allowlist(path: Path) -> dict[str, str]:
    """Exact paths only. A missing file, a wildcard, or a missing reason grants nothing."""
    if not path.is_file():
        return {}
    allowed: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    for raw in text.splitlines():
        if not raw.strip() or raw.strip().startswith("#") or "\t" not in raw:
            continue
        rel, reason = raw.split("\t", 1)
        rel = normalize_rel(rel)
        reason = reason.strip()
        parts = rel.split("/")
        if not rel or not reason or rel.endswith("/") or "*" in rel or "?" in rel or ".." in parts:
            continue
        allowed[rel] = reason
    return allowed


def is_lfs_pointer(data: bytes) -> bool:
    if len(data) > 1024 or b"\0" in data:
        return False
    try:
        lines = data.decode("ascii").splitlines()
    except UnicodeDecodeError:
        return False
    if not lines or lines[0] != "version https://git-lfs.github.com/spec/v1":
        return False
    oid = any(re.fullmatch(r"oid sha256:[0-9a-f]{64}", line) for line in lines)
    size = any(re.fullmatch(r"size [0-9]+", line) for line in lines)
    return oid and size


def wants_temp(path: str) -> bool:
    return Path(path).suffix.lower() in TEMP_SUFFIXES


def _is_ip(value: str) -> bool:
    try:
        ipaddress.ip_address(value)
    except ValueError:
        return False
    return True


def _hostnames(line: str) -> list[tuple[int, str]]:
    found = []
    for match in HOSTNAME_RE.finditer(line):
        value = match.group(1)
        if line[match.end(1):].startswith("://"):
            continue
        token = re.match(r"[A-Za-z0-9:.]+", line[match.start(1):])
        if token and _is_ip(token.group(0)):
            continue
        found.append((match.start(1), value))
    return found


def _hits(pattern: re.Pattern[str], line: str, rule: str) -> list[tuple[int, str, str]]:
    return [(match.start(), rule, match.group(0)) for match in pattern.finditer(line)]


def scan_line(path: str, lineno: int, line: str, *, temp: bool) -> list[Finding]:
    found: list[tuple[int, str, str]] = []
    found.extend(_hits(EMAIL_RE, line, "EMAIL"))
    found.extend(_hits(PERSONAL_RE, line, "PERSONAL_PATH"))
    if temp:
        found.extend(_hits(TEMP_RE, line, "TEMP_PATH"))
    found.extend(_hits(GPU_RE, line, "GPU_UUID"))
    found.extend((pos, "HOSTNAME", value) for pos, value in _hostnames(line))
    for pattern, label in SECRETS:
        found.extend((match.start(), "SECRET", label) for match in pattern.finditer(line))
    found.sort(key=lambda item: (item[0], item[1]))
    findings = [Finding(path, lineno, rule, value) for _, rule, value in found]
    return _drop_prefix_list(findings)


def _bare_prefix(value: str) -> bool:
    return _BARE_PREFIX.fullmatch(value.replace("\\", "/").rstrip("/")) is not None


def _drop_prefix_list(findings: list[Finding]) -> list[Finding]:
    """A line that only names scrub prefixes is the list, not a leaked path."""
    paths = [item for item in findings if item.rule in PATH_RULES]
    if len(paths) >= 2 and all(_bare_prefix(item.value) for item in paths):
        return [item for item in findings if item.rule not in PATH_RULES]
    return findings


def scan_text(path: str, text: str, *, temp: bool | None = None) -> list[Finding]:
    use_temp = wants_temp(path) if temp is None else temp
    findings: list[Finding] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        findings.extend(scan_line(path, lineno, line, temp=use_temp))
    return findings


def _byte_size(record: Record) -> int | None:
    if record.size is not None:
        return record.size
    if record.data is not None:
        return len(record.data)
    return None


def scan_record(record: Record, allow: dict[str, str]) -> list[Finding]:
    findings: list[Finding] = []
    exempt = record.path != "PR_BODY" and normalize_rel(record.path) in allow
    data = record.data
    if record.missing or record.unreadable or data is None:
        size = _byte_size(record)
        if size is not None and size > LIMIT and not record.lfs:
            findings.append(Finding(record.path, None, "OVERSIZE", f"{size} bytes"))
        return findings
    if not exempt and b"\0" not in data:
        text = data.decode("utf-8", errors="replace")
        if wants_temp(record.path) and len(data) <= LIMIT:
            try:
                json.loads(text)
            except (json.JSONDecodeError, ValueError):
                pass
        findings.extend(scan_text(record.path, text))
    size = _byte_size(record)
    if size is not None and size > LIMIT and not record.lfs:
        findings.append(Finding(record.path, None, "OVERSIZE", f"{size} bytes"))
    return findings


def scan_records(records: list[Record], allow: dict[str, str]) -> list[Finding]:
    findings: list[Finding] = []
    for record in records:
        findings.extend(scan_record(record, allow))
    return findings


def _mask_path(value: str) -> str:
    folded = value.replace("\\", "/")
    for pattern in (
        r"/mnt/[a-z]/users",
        r"[a-z]:/+users",
        r"[a-z]:/+tmp",
        r"/private/tmp",
        r"/home",
        r"/users",
        r"/content",
        r"/tmp",
    ):
        match = re.match("(?i)" + pattern, folded)
        if match:
            return folded[:match.end()].rstrip("/") + "/***"
    return "/***"


def mask_value(rule: str, value: str) -> str:
    if rule == "EMAIL":
        return "***@***"
    if rule in PATH_RULES:
        return _mask_path(value)
    return value.replace("\n", "\\n")


def render(finding: Finding) -> str:
    line = "N/A" if finding.line is None else str(finding.line)
    return f"[FAIL] {finding.path}:{line} | {finding.rule} | {mask_value(finding.rule, finding.value)}"


def changed_paths(repo: Path, base: str, head: str) -> list[str]:
    out = subprocess.check_output(
        ["git", "-C", str(repo), "diff", "--name-status", "--find-renames", f"{base}...{head}"],
        text=True, errors="replace")
    paths = []
    for raw in out.splitlines():
        parts = raw.split("\t")
        if not parts or "\n" in raw:
            continue
        status = parts[0]
        if status.startswith(("A", "M", "T")) and len(parts) >= 2:
            paths.append(parts[1])
        elif status.startswith(("R", "C")) and len(parts) >= 3:
            paths.append(parts[2])
    return paths


def read_blob(repo: Path, rev: str, path: str) -> bytes | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), "cat-file", "blob", f"{rev}:{path}"],
            stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, OSError):
        return None


def records_from_git(repo: Path, base: str, head: str) -> list[Record]:
    records = []
    for path in changed_paths(repo, base, head):
        data = read_blob(repo, head, path)
        if data is None:
            records.append(Record(path, missing=True))
            continue
        records.append(Record(path, data, len(data), lfs=is_lfs_pointer(data)))
    return records


def _body_text(args: argparse.Namespace) -> str:
    if args.body_file:
        path = Path(args.body_file)
        try:
            return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
        except OSError:
            return ""
    return os.environ.get("PR_BODY") or ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report PR hygiene violations.")
    parser.add_argument("--repo", default=".", help="repository that contains base and head")
    parser.add_argument("--base", required=True, help="pull request base sha")
    parser.add_argument("--head", required=True, help="pull request head sha")
    parser.add_argument("--allowlist", default=str(DEFAULT_ALLOWLIST))
    parser.add_argument("--body-file", help="pull request body; otherwise PR_BODY is used")
    args = parser.parse_args(argv)
    repo = Path(args.repo)
    try:
        records = records_from_git(repo, args.base, args.head)
    except (subprocess.CalledProcessError, OSError):
        sys.stderr.write("pr-hygiene: unable to read the pull request diff\n")
        return 1
    body = _body_text(args)
    records.append(Record("PR_BODY", body.encode("utf-8"), len(body.encode("utf-8"))))
    findings = scan_records(records, load_allowlist(Path(args.allowlist)))
    for finding in findings:
        print(render(finding))
    print(f"{len(findings)} violation(s)")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
