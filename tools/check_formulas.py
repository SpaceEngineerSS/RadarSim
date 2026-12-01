r"""
Look for formulas in the documentation that MathJax would not typeset.

    python tools/check_formulas.py

Checks that every \( has its \) and every \[ its \], that braces and
\left ... \right pairs balance inside each formula, and that \begin and \end
match. It does not typeset anything; it catches the slips that leave raw TeX on
a page.
"""

import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
FORMULA = re.compile(r"\\\[(.+?)\\\]|\\\((.+?)\\\)", re.S)


def problems(text: str) -> list:
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"`[^`\n]*`", "", text)
    found = []
    for opening, closing in ((r"\(", r"\)"), (r"\[", r"\]")):
        if text.count(opening) != text.count(closing):
            found.append(f"{text.count(opening)} {opening} but {text.count(closing)} {closing}")
    for match in FORMULA.finditer(text):
        formula = match.group(1) or match.group(2)
        plain = formula.replace(r"\{", "").replace(r"\}", "")
        where = formula.strip().split("\n")[0][:50]
        if plain.count("{") != plain.count("}"):
            found.append(f"braces do not balance in: {where}")
        if len(re.findall(r"\\left\b", formula)) != len(re.findall(r"\\right\b", formula)):
            found.append(f"\\left and \\right do not pair in: {where}")
        if re.findall(r"\\begin\{(\w+)\}", formula) != re.findall(r"\\end\{(\w+)\}", formula):
            found.append(f"\\begin and \\end do not match in: {where}")
    return found


def main() -> int:
    failed = False
    for page in sorted(DOCS.rglob("*.md")):
        for problem in problems(page.read_text(encoding="utf-8")):
            failed = True
            print(f"{page.relative_to(DOCS)}: {problem}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
