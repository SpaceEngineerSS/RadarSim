# Development

## Setup

```bash
git clone https://github.com/SpaceEngineerSS/RadarSim.git
cd RadarSim
python -m venv .venv && source .venv/bin/activate
pip install -e ".[gui,dev,docs]"
```

## Checks

```bash
pytest                                   # tests; the interface runs off screen
pytest --cov=radarsim                    # with coverage of the core package
ruff check .                             # lint
mypy radarsim                            # types
python tools/i18n_check.py tr            # untranslated interface strings
python tools/check_formulas.py           # formulas MathJax would not typeset
python tools/check_version.py            # one version number everywhere
python benchmarks/engine_benchmark.py    # step and frame cost per scenario
mkdocs serve                             # documentation at http://127.0.0.1:8000
```

The interface tests set `QT_QPA_PLATFORM=offscreen` themselves and keep their
settings in a temporary folder, so they neither open windows nor touch your own
RadarSim settings. Should a Qt build crash while the interpreter shuts down
after the tests have passed, `RADARSIM_TEST_EXIT=hard` skips that shutdown.

## Layout

```text
radarsim/
  physics/      radar equation, the dwell, propagation, clutter, RCS, jamming,
                terrain, detection probability
  signal/       waveforms, CFAR, pulse-Doppler, antenna patterns, SAR/ISAR
  tracking/     plots, Kalman, extended and IMM filters, track manager, monopulse
  simulation/   engine, objects, frames, events, analysis, imaging, A-scope
                profile, radar network, headless runner
  io/           scenario schema, loader, exporter, recordings, reports
  ui/           desktop interface (theme, widgets, views, panels, controller)
  scenarios/    built-in scenarios (package data)
tests/          pytest suite
tools/          figure, screenshot, translation and release helpers
examples/       runnable API examples
benchmarks/     performance scripts
```

![How the packages fit together](assets/architecture.svg)

Physics, signal, tracking, simulation and io never import Qt; the interface talks to
the engine only through `ui/controller.py` and receives immutable `FrameState`
snapshots from the simulation thread. A recording is a sequence of the same
snapshots, which is why a replay looks like the run.

One step of the engine, in order: move the objects; for every object the beam
swept, one dwell (`SimulationEngine.evaluate_look`: geometry, line of sight,
radar equation, losses, clutter, jamming, Pd, a draw, a measurement); the same
for the false echoes of repeaters; noise and clutter alarms; the tracker; in a
network, the link and the fusion centre.

## Rules I keep

- Every model states its reference and validity range, and comes with a test against
  something independent of the implementation.
- A reference is author, title and year. No equation, section or page numbers
  unless the book is open on the desk while writing them.
- A model used outside its range is not extrapolated. The engine either refuses
  the setting or leaves the model out of the look and says so in the event log.
- No unexplained constants: a number that is not a physical constant has a comment
  saying where it comes from.
- Random draws go through the engine's `numpy.random.Generator`, so a seed
  reproduces a run.
- Conventions in [Conventions](conventions.md) are not negotiable.

## Adding a translation

Interface strings are wrapped in `tr("…")`. Add `radarsim/ui/assets/i18n/<code>.json`,
run `python tools/i18n_check.py <code> --write` to fill in the missing keys, translate
them and add the language to `LANGUAGES` in `radarsim/ui/i18n.py`.

## Desktop builds

```bash
pip install -e ".[gui,build]"
pyinstaller --noconfirm --clean RadarSim.spec    # dist/RadarSim/
```

## Releasing

1. Update `version` in `pyproject.toml` and `CITATION.cff`, and date the section
   in `CHANGELOG.md`.
2. Tag `vX.Y.Z` and push the tag.
3. The release workflow runs the full CI, builds the wheel and the source
   archive and the Windows, Linux and macOS applications, publishes them on
   GitHub with checksums and the changelog section, and uploads the wheel and
   the source archive to PyPI by trusted publishing: no token is stored in the
   repository.

The documentation is deployed from `main` on every push.
