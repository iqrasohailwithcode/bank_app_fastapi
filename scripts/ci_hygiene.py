#!/usr/bin/env python3
"""Repository hygiene gate for Bank API.

This script fails on non-UTF-8 files, BOMs, CRLF line endings, missing final
newlines, trailing whitespace, merge conflict markers, forbidden tracked paths,
and likely hardcoded secrets. Findings never echo matched secret values.
"""

from __future__ import annotations

import codecs
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
MAX_LINE_LENGTH = 2000

FORBIDDEN_DIRECTORIES = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "htmlcov",
        "node_modules",
        "venv",
    }
)
FORBIDDEN_SUFFIXES = frozenset({".pyc", ".pyo"})

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Google API key pattern", re.compile(r"AIza[0-9A-Za-z_-]{30,40}")),
    ("OpenAI API key pattern", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}")),
    (
        "GitHub token pattern",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"),
    ),
    ("Slack token pattern", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
    ("AWS access key pattern", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Stripe live key pattern", re.compile(r"\b(?:sk|rk)_live_[A-Za-z0-9]{16,}")),
    (
        "Private key block",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----"),
    ),
    (
        "Credentialed database URL",
        re.compile(
            r"\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|amqp)://"
            r"[^/\s:@'\"]+:[^/\s@'\"]+@"
        ),
    ),
    (
        "Hardcoded secret assignment",
        re.compile(
            r"(?i)\b(?:api_key|apikey|secret_key|jwt_secret|bank_jwt_secret|client_secret|"
            r"database_url|db_password|password|passwd|access_token|auth_token)\b\s*[:=]\s*"
            r"['\"]([^'\"\n]{8,})['\"]"
        ),
    ),
    (
        "Environment secret value",
        re.compile(
            r"(?im)^[ \t]*(?:BANK_JWT_SECRET|API_KEY|SECRET_KEY|JWT_SECRET|DATABASE_URL|"
            r"DB_PASSWORD|PASSWORD|ACCESS_TOKEN|CLIENT_SECRET)[ \t]*=[ \t]*([^\s#][^\r\n]*)"
        ),
    ),
)

ENV_STYLE_SUFFIXES = frozenset(
    {
        ".bash",
        ".cfg",
        ".conf",
        ".env",
        ".ini",
        ".properties",
        ".ps1",
        ".sh",
        ".yaml",
        ".yml",
    }
)
ENV_STYLE_NAMES = frozenset({"Dockerfile"})

PLACEHOLDER_VALUE = re.compile(
    r"(?i)^(?:"
    r"replace(?:[-_]|$)|change[-_]?me|your[-_]|example|placeholder|dummy|sample|"
    r"<[^>]+>|\$\{[^}]+\}|(?:sk|rk|pk)_test_"
    r")"
)
CONFLICT_MARKER = re.compile(r"^(?:<{7}(?: |$)|={7}$|>{7}(?: |$))")


def _tracked_and_candidate_files(root: Path) -> list[str]:
    output = subprocess.check_output(
        [
            "git",
            "-C",
            str(root),
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
        ],
    )
    return sorted({entry.decode("utf-8") for entry in output.split(b"\0") if entry})


def _is_placeholder(value: str) -> bool:
    candidate = value.strip().strip("'\"")
    return bool(PLACEHOLDER_VALUE.match(candidate))


def _check_path(relative_path: str) -> list[str]:
    path = PurePosixPath(relative_path)
    errors: list[str] = []
    if any(part in FORBIDDEN_DIRECTORIES for part in path.parts):
        errors.append("forbidden tracked directory (virtualenv or cache)")
    if path.suffix in FORBIDDEN_SUFFIXES:
        errors.append("forbidden tracked bytecode file")
    if path.name == ".env" or (path.name.startswith(".env.") and path.name != ".env.example"):
        errors.append("forbidden tracked environment file")
    return errors


def _is_env_style_file(relative_path: str) -> bool:
    path = PurePosixPath(relative_path)
    return (
        path.name == ".env"
        or path.name.startswith(".env.")
        or path.name in ENV_STYLE_NAMES
        or path.suffix in ENV_STYLE_SUFFIXES
    )


def _check_text(relative_path: str, data: bytes) -> list[str]:
    errors: list[str] = []

    if data.startswith((codecs.BOM_UTF8, codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        errors.append("file must be UTF-8 without a BOM")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        errors.append("file must be valid UTF-8")
        return errors

    crlf_count = data.count(b"\r\n")
    bare_cr_count = data.count(b"\r") - crlf_count
    if crlf_count or bare_cr_count:
        errors.append("line endings must be LF only")

    if data and not data.endswith(b"\n"):
        errors.append("file must end with a newline")
    for line_number, line in enumerate(text.splitlines(), start=1):
        if len(line) > MAX_LINE_LENGTH:
            errors.append(f"line {line_number}: exceeds {MAX_LINE_LENGTH} characters")
        if line.rstrip(" \t") != line:
            errors.append(f"line {line_number}: trailing whitespace")
        if CONFLICT_MARKER.match(line):
            errors.append(f"line {line_number}: merge conflict marker")

    for label, pattern in SECRET_PATTERNS:
        if label == "Environment secret value" and not _is_env_style_file(relative_path):
            continue
        for match in pattern.finditer(text):
            captured_value = match.group(1) if match.lastindex else ""
            if captured_value and _is_placeholder(captured_value):
                continue
            line_number = text.count("\n", 0, match.start()) + 1
            errors.append(f"line {line_number}: possible secret ({label})")
    return errors


def main() -> int:
    try:
        relative_paths = _tracked_and_candidate_files(ROOT)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: unable to list repository files: {exc}")
        return 1

    failures: list[str] = []
    checked_files = 0
    for relative_path in relative_paths:
        path_errors = _check_path(relative_path)
        absolute_path = ROOT / relative_path
        if not absolute_path.is_file():
            if path_errors:
                failures.extend(f"{relative_path}: {message}" for message in path_errors)
            continue
        checked_files += 1
        file_errors = [*path_errors, *_check_text(relative_path, absolute_path.read_bytes())]
        failures.extend(f"{relative_path}: {message}" for message in file_errors)

    if failures:
        print("Repository hygiene failed:")
        for failure in failures:
            print(f"  - {failure}")
        print(f"{len(failures)} issue(s) across {checked_files} checked file(s).")
        return 1

    print(f"Repository hygiene passed: {checked_files} file(s) checked.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
