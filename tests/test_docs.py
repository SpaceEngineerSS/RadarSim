"""
The documentation says what the program does: its Python examples run, the
console output it quotes is what the program prints, and it names every
built-in scenario.
"""

import io
import os
import re
from pathlib import Path

import pytest
import yaml

from radarsim.cli import run_headless
from radarsim.io.scenario_loader import ScenarioLoader, builtin_scenarios, resolve_scenario

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"

# The source archive on PyPI carries the tests without the documentation.
pytestmark = pytest.mark.skipif(not DOCS.is_dir(), reason="the documentation is not part of this copy")


def _blocks(path: Path, language: str):
    text = path.read_text(encoding="utf-8")
    return re.findall(rf"```{language}\n(.*?)```", text, flags=re.S)


def _console_runs(path: Path):
    """(arguments, quoted output) of every ``$ radarsim --headless ...`` block that quotes a table."""
    runs = []
    for block in _blocks(path, "text"):
        lines = block.strip("\n").split("\n")
        if not lines[0].startswith("$ radarsim --headless") or "..." in lines:
            continue
        runs.append((lines[0].split()[3:], lines[1:]))
    return runs


def _headless_output(arguments):
    scenario = arguments[0]
    options = dict(zip(arguments[1::2], arguments[2::2]))
    stream = io.StringIO()
    code = run_headless(
        scenario,
        duration_s=float(options["--duration"]) if "--duration" in options else None,
        seed=int(options["--seed"]) if "--seed" in options else None,
        stream=stream,
    )
    assert code == 0
    return stream.getvalue().rstrip("\n").split("\n")


def _same_but_for_the_timing(quoted, printed):
    def strip(line):
        return re.sub(r"simulated in [0-9.]+ s", "simulated in", line).rstrip()

    assert [strip(line) for line in quoted] == [strip(line) for line in printed]


@pytest.mark.parametrize("page", ["headless.md"])
def test_quoted_console_output_is_what_the_program_prints(page):
    runs = _console_runs(DOCS / page)
    assert runs
    for arguments, quoted in runs:
        _same_but_for_the_timing(quoted, _headless_output(arguments))


def test_readme_console_output_is_what_the_program_prints():
    runs = _console_runs(ROOT / "README.md")
    assert runs
    for arguments, quoted in runs:
        _same_but_for_the_timing(quoted, _headless_output(arguments))


def test_python_examples_of_the_command_line_page_run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    namespace: dict = {}
    blocks = _blocks(DOCS / "headless.md", "python")
    assert len(blocks) >= 5
    for block in blocks:
        exec(compile(block, "headless.md", "exec"), namespace)  # noqa: S102
    printed = capsys.readouterr().out
    assert "first_detection" in printed and "confirmed" in printed


def test_python_examples_of_the_output_files_page_run(tmp_path, monkeypatch, capsys):
    pytest.importorskip("h5py")
    monkeypatch.chdir(tmp_path)
    engine = ScenarioLoader(resolve_scenario("basic_tracking")).create_simulation_engine()
    engine.seed = 3
    engine.run(20.0)
    assert run_headless("basic_tracking", duration_s=20.0, seed=3, stream=io.StringIO(), record_path="run.h5") == 0
    namespace = {"engine": engine}
    blocks = _blocks(DOCS / "formats.md", "python")
    assert len(blocks) == 2
    for block in blocks:
        exec(compile(block, "formats.md", "exec"), namespace)  # noqa: S102
    assert os.path.exists("report.json")
    assert len(namespace["confirmed"]) > 0
    assert namespace["frame"].time == pytest.approx(12.0, abs=0.11)
    assert "Basic Tracking" in capsys.readouterr().out


def test_looks_file_has_the_columns_the_page_lists(tmp_path):
    out = tmp_path / "looks.csv"
    assert run_headless("basic_tracking", duration_s=10.0, seed=3, stream=io.StringIO(), out_path=str(out)) == 0
    columns = out.read_text(encoding="utf-8").split("\n")[0].split(",")
    page = (DOCS / "formats.md").read_text(encoding="utf-8")
    looks_section = page.split("## Looks")[1].split("## Report")[0]
    documented = set(re.findall(r"`([a-z0-9_]+)`", looks_section))
    assert set(columns) <= documented, sorted(set(columns) - documented)


def test_scenario_page_covers_exactly_the_built_in_scenarios():
    page = (DOCS / "scenarios.md").read_text(encoding="utf-8")
    described = set(re.findall(r"^## ([a-z0-9_]+)$", page, flags=re.M))
    assert described == {path.stem for path in builtin_scenarios()}


def test_scenario_names_in_the_documentation_exist():
    names = {path.stem for path in builtin_scenarios()}
    pages = list(DOCS.rglob("*.md")) + [ROOT / "README.md"]
    for page in pages:
        if page.name == "changelog.md":
            continue
        for name in re.findall(r"radarsim (?:--headless )?([a-z][a-z0-9]*_[a-z0-9_]+)(?![a-z0-9_.])", page.read_text(encoding="utf-8")):
            assert name in names, (page.name, name)


def test_pages_of_the_navigation_exist_and_every_page_is_in_it():
    config = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    listed = set(re.findall(r":\s*([A-Za-z0-9_/-]+\.md)\s*$", config, flags=re.M))
    on_disk = {path.relative_to(DOCS).as_posix() for path in DOCS.rglob("*.md")}
    assert listed == on_disk


def test_relative_links_between_pages_resolve():
    for page in DOCS.rglob("*.md"):
        text = page.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)#:]+\.(?:md|png|svg|gif))(?:#[^)]*)?\)", text):
            assert (page.parent / target).exists(), (page.name, target)


def test_old_scenario_name_still_opens_the_renamed_scenario():
    assert Path(resolve_scenario("f16_vs_sa6")).stem == "escort_jamming"
    assert ScenarioLoader(resolve_scenario("f16_vs_sa6")).get_scenario_name() == "Escort Jamming"


def test_minimal_scenario_of_the_format_page_loads_without_warnings(tmp_path):
    block = _blocks(DOCS / "scenario-format.md", "yaml")[0]
    path = tmp_path / "minimal.yaml"
    path.write_text(block, encoding="utf-8")
    loader = ScenarioLoader(str(path))
    assert loader.warnings == []
    engine = loader.create_simulation_engine()
    engine.run(5.0)
    assert yaml.safe_load(block)["targets"][0]["name"] == engine.targets[0].name


def test_worked_example_prints_what_the_page_says(tmp_path, monkeypatch, capsys):
    page = DOCS / "tutorial.md"
    (tmp_path / "worked_example.yaml").write_text(_blocks(page, "yaml")[0], encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    namespace: dict = {}
    for block in _blocks(page, "python"):
        exec(compile(block, "tutorial.md", "exec"), namespace)  # noqa: S102
    printed = capsys.readouterr().out.strip().split("\n")
    quoted = [line for block in _blocks(page, "text") for line in block.strip().split("\n")]
    assert printed == quoted


def test_formulas_are_well_formed():
    tool = ROOT / "tools" / "check_formulas.py"
    if not tool.exists():
        pytest.skip("the tools are not part of this copy")
    import importlib.util

    spec = importlib.util.spec_from_file_location("check_formulas", tool)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for page in DOCS.rglob("*.md"):
        assert module.problems(page.read_text(encoding="utf-8")) == [], page.name
    # The check itself has to notice a slip.
    assert module.problems(r"\( \frac{a}{b \)") != []
    assert module.problems(r"\[ \left( x \]") != []
