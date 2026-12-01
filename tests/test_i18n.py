"""Turkish catalogue: complete, with the same placeholders, and used for events."""

import json
import string
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from radarsim.simulation.events import EventKind, SimEvent  # noqa: E402
from radarsim.ui import i18n  # noqa: E402
from radarsim.ui.panels.events import _TEMPLATES, describe_event, kind_name  # noqa: E402

ROOT = Path(__file__).parents[1]
CATALOGUE = ROOT / "radarsim" / "ui" / "assets" / "i18n" / "tr.json"


def fields(text):
    """Names and format specs of the ``{...}`` fields of a template."""
    return sorted((name, spec) for _, name, spec, _ in string.Formatter().parse(text) if name is not None)


@pytest.fixture
def turkish():
    before = i18n.language()
    i18n.set_language("tr")
    yield
    i18n.set_language(before)


def test_every_interface_string_has_a_translation():
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import i18n_check
    finally:
        sys.path.pop(0)
    catalogue = json.loads(CATALOGUE.read_text(encoding="utf-8"))
    used = set(i18n_check.interface_strings())
    assert sorted(used - set(catalogue)) == []
    assert sorted(set(catalogue) - used) == []


def test_translations_keep_the_fields_of_the_original():
    catalogue = json.loads(CATALOGUE.read_text(encoding="utf-8"))
    different = [key for key, value in catalogue.items() if fields(key) != fields(value)]
    assert different == []


def test_no_translation_is_empty():
    catalogue = json.loads(CATALOGUE.read_text(encoding="utf-8"))
    assert [key for key, value in catalogue.items() if not value.strip()] == []


def test_events_are_worded_in_turkish(turkish):
    event = SimEvent(
        12.0,
        EventKind.FIRST_DETECTION,
        "Bandit first detected at 41.3 km",
        target_id=1,
        params={"name": "Bandit", "range_km": "41.3"},
    )
    assert describe_event(event) == "Bandit ilk kez 41.3 km'de tespit edildi"
    assert kind_name(EventKind.TRACK_LOST) == "İz kaybedildi"


def test_every_event_template_fills_in_turkish(turkish):
    values = {
        "name": "A", "range_km": "1.0", "track": 3, "loss_db": "12", "radars": "R1, R2",
        "sigma_km": "0.4", "shown_km": "2.0", "ghz": "9.4",
    }
    for (kind, what), template in _TEMPLATES.items():
        params = dict(values)
        if what is not None:
            params["what"] = what
        text = describe_event(SimEvent(0.0, kind, template.format(**values), params=params))
        assert text == i18n.tr(template).format(**values)
        assert text != template.format(**values), template


def test_an_event_without_parameters_keeps_its_message(turkish):
    event = SimEvent(0.0, EventKind.TRACK_LOST, "Track 4 lost")
    assert describe_event(event) == "Track 4 lost"


@pytest.mark.parametrize(
    "scenario", ["basic_tracking", "ecm_environment", "mountain_ambush", "radar_network", "escort_jamming"]
)
def test_the_interface_words_an_event_as_the_engine_does(scenario):
    """In English the sentence built from an event's parameters is the engine's own message."""
    from radarsim.io.scenario_loader import ScenarioLoader, resolve_scenario

    assert i18n.language() == "en"
    engine = ScenarioLoader(resolve_scenario(scenario)).create_simulation_engine()
    engine.seed = 2
    for _ in range(int(round(60.0 / engine.dt))):
        engine.step()
    events = list(engine.event_log)
    assert events
    for event in events:
        assert event.params, event
        assert (event.kind, event.params.get("what")) in _TEMPLATES, event
        assert describe_event(event) == event.message
