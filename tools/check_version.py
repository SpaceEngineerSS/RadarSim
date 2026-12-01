"""
Check that one version number is written everywhere it has to be.

    python tools/check_version.py            # the files agree with pyproject.toml
    python tools/check_version.py 5.0.0      # and with this number (the release tag)

pyproject.toml is the source. The same number has to be the fallback in
``radarsim/__init__.py`` (used from a checkout that is not installed), in
CITATION.cff, and has to have a section in CHANGELOG.md.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _find(path: str, pattern: str) -> str:
    match = re.search(pattern, (ROOT / path).read_text(encoding="utf-8"), re.M)
    if not match:
        raise SystemExit(f"{path}: no version found")
    return match.group(1)


def versions() -> dict:
    return {
        "pyproject.toml": _find("pyproject.toml", r'^version = "([^"]+)"'),
        "radarsim/__init__.py": _find("radarsim/__init__.py", r'__version__ = "([^"]+)"'),
        "CITATION.cff": _find("CITATION.cff", r"^version: (\S+)"),
    }


def problems(expected: str = "") -> list:
    found = versions()
    wanted = expected or found["pyproject.toml"]
    out = [f"{path} says {value}, expected {wanted}" for path, value in found.items() if value != wanted]
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    if not re.search(rf"^## \[{re.escape(wanted)}\]", changelog, re.M):
        out.append(f"CHANGELOG.md has no section for {wanted}")
    return out


def main() -> int:
    found = problems(sys.argv[1] if len(sys.argv) > 1 else "")
    for line in found:
        print(line, file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
