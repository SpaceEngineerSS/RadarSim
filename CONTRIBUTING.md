# Contributing

Thank you for looking. Reports that a model disagrees with a book, a paper or a
measurement are the most useful thing you can send; they do not need code.

## Setting up

```bash
git clone https://github.com/SpaceEngineerSS/RadarSim.git
cd RadarSim
python -m venv .venv
.venv/bin/pip install -e ".[gui,dev,docs]"      # .venv\Scripts\pip on Windows
```

Work on a branch of your fork and open a pull request against `main`.

## Before a pull request

```bash
ruff check .
mypy radarsim
pytest
python tools/i18n_check.py tr
mkdocs build --strict
```

On a machine without a display, set `QT_QPA_PLATFORM=offscreen` for the tests.
The whole suite takes several minutes; `pytest -m "not slow"` and
`pytest tests/test_<area>.py` are enough while you work.

## Changing a model

A change to the physics, the signal processing or the tracker comes with

- its source: author, title, year. Please do not quote equation or page numbers
  unless you have the source open in front of you;
- units and sign conventions as in `docs/conventions.md`;
- the range in which the model holds, and what the code does outside it. The
  rule here is not to extrapolate: refuse the setting, or leave the model out
  of the look and say so in the event log;
- a test against something that does not share the implementation: a closed
  form, a published number, a hand calculation, or a Monte Carlo run with a
  fixed seed and a tolerance that follows from the number of trials;
- the corresponding section of the model page under `docs/models/`, including
  the limits.

If the change alters the results of existing scenarios, say so in the pull
request and in `CHANGELOG.md`, and update the numbers in `docs/scenarios.md`.
The tests in `tests/test_docs.py` and `tests/test_scenarios.py` will tell you
which.

## Changing the interface

Run the application and try what you changed. Keep the offscreen tests passing.
New strings go through `tr()` and need an entry in
`radarsim/ui/assets/i18n/tr.json`. If the change is visible, regenerate the
screenshots with `python tools/capture_screenshots.py`.

The packages `physics`, `signal`, `tracking`, `simulation` and `io` do not
import Qt, and the interface does not contain formulas: it shows what the
engine computed.

## Scenarios

No real equipment names and no claimed performance of real systems. Parameters
should be typical of a class of radar or target, and the header comment should
say what the scenario is meant to show.

## Style

Type hints on public functions. Docstrings where units or a contract are not
obvious. Comments say why, not what. No decorative comment banners.

Changes to the scenario format or the recording format need a round-trip test,
and a breaking change needs a note under *Migrating* in the changelog.

Contributions are accepted under the repository's MIT licence.
