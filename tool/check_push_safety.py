#!/usr/bin/env python3
"""Pre-push scan: long API-style keys, local paths, tokens. Exit 0 if clean, 1 if issues."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

# Allow obvious placeholders (avoid doc false positives)
_RE_SK_PLACEHOLDER = re.compile(r"sk-\.\.\.|\bsk-test\b", re.I)

_RE_SK_LONG = re.compile(r"sk-[a-zA-Z0-9]{24,}")
_RE_GH = re.compile(r"(ghp_|github_pat_)[a-zA-Z0-9]{20,}")
_RE_SLACK = re.compile(r"xoxb-[0-9]{8,}-[0-9]{8,}-[0-9a-zA-Z]{20,}")
_RE_ASSIGN_LONG = re.compile(
    r'(?:TRUESIM_API_KEY|OPENAI_API_KEY|API_KEY)\s*[:=]\s*["\'][^"\'\s]{12,}["\']'
)
_RE_WIN_USER = re.compile(r'C:\\\\Users\\\\[^"\'\s`]+|\\\\Users\\\\[A-Za-z0-9._-]+')
_RE_PHONE = re.compile(r"(?<![0-9])1[3-9]\d{9}(?![0-9])")


def _read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def _check_file(path: Path) -> list[str]:
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".zip"}:
        return []
    try:
        t = _read_text(path)
    except OSError:
        return [f"Unreadable: {path}"]
    issues: list[str] = []
    s = t
    s = _RE_SK_PLACEHOLDER.sub("", s)
    if _RE_SK_LONG.search(s):
        issues.append(f"Possible long sk- key: {path}")
    if _RE_GH.search(t):
        issues.append(f"Possible GitHub token: {path}")
    if _RE_SLACK.search(t):
        issues.append(f"Possible Slack token: {path}")
    for m in _RE_ASSIGN_LONG.finditer(t):
        val = m.group(0)
        if "..." in val or "sk-..." in val:
            continue
        if "key" in val.lower() and len(val) < 30:
            continue
        issues.append(f"Env/assign may hold secret: {path} | {m.group(0)[:80]}...")
    if _RE_WIN_USER.search(t):
        issues.append(f"Possible local user path: {path}")
    if _RE_PHONE.search(t):
        issues.append(f"Possible 11-digit phone: {path}")
    return issues


def _paths_to_scan(argv: list[str]) -> list[Path]:
    if argv:
        return [Path(a) for a in argv if Path(a).is_file()]
    root = Path(__file__).resolve().parent.parent
    r = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"],
        capture_output=True,
        text=True,
        cwd=root,
    )
    if r.returncode != 0:
        print('git diff --cached failed; try: python tool/check_push_safety.py <file> ...')
        return []
    paths = [root / line.strip() for line in r.stdout.splitlines() if line.strip()]
    if not paths:
        print("Staging area empty. git add first, or pass file paths explicitly.")
    return [p for p in paths if p.is_file()]


def main() -> int:
    files = _paths_to_scan(sys.argv[1:])
    if not files:
        print("No files to scan. git add first, or: python tool/check_push_safety.py run_FallibleUser.python")
        return 0
    all_issues: list[str] = []
    for f in files:
        if not f.is_file():
            continue
        all_issues.extend(_check_file(f))
    if all_issues:
        print("Check failed:")
        for i in all_issues:
            print("  -", i)
        return 1
    print("OK (no common key/path patterns).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
