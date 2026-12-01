"""Scenario schema: unknown keys are reported with a suggestion, wrong shapes are refused."""

import copy
from pathlib import Path

import pytest

from radarsim.io.exporter import scenario_dict
from radarsim.io.scenario_loader import ScenarioLoader
from radarsim.io.scenario_schema import validate

SCENARIOS = sorted(
    p for p in (Path(__file__).parents[1] / "radarsim" / "scenarios").iterdir() if p.suffix in (".json", ".yaml")
)


@pytest.mark.parametrize("path", SCENARIOS, ids=lambda p: p.stem)
def test_built_in_scenarios_use_known_keys_only(path):
    loader = ScenarioLoader(str(path))
    assert loader.warnings == []
    assert validate(loader.data) == []


@pytest.mark.parametrize("path", SCENARIOS, ids=lambda p: p.stem)
def test_a_saved_scenario_uses_known_keys_only(path):
    loader = ScenarioLoader(str(path))
    engine = loader.create_simulation_engine()
    saved = scenario_dict(engine, loader.get_scenario_name(), "", 60.0)
    assert validate(saved) == []
    # and loads again into the same number of objects
    again = ScenarioLoader.from_dict(saved).create_simulation_engine()
    assert len(again.targets) == len(engine.targets)


def test_a_misspelt_key_is_reported_with_the_key_meant():
    data = copy.deepcopy(ScenarioLoader(str(SCENARIOS[0])).data)
    data["radar"]["frequncy_hz"] = 3e9
    warnings = validate(data)
    assert warnings == ["Unknown key 'radar.frequncy_hz' is ignored (did you mean 'frequency_hz'?)"]


def test_a_key_unlike_any_other_is_reported_without_a_suggestion():
    assert validate({"radar": {"zzz": 1}}) == ["Unknown key 'radar.zzz' is ignored"]
    assert validate({"nonsense": {}}) == ["Unknown key 'nonsense' is ignored"]


def test_unknown_keys_inside_a_list_carry_their_index():
    warnings = validate({"targets": [{"name": "a"}, {"name": "b", "rcs_m": 1.0}]})
    assert len(warnings) == 1
    assert warnings[0].startswith("Unknown key 'targets[1].rcs_m' is ignored")


def test_sections_of_the_wrong_shape_are_refused():
    with pytest.raises(ValueError, match="must be a mapping"):
        validate([1, 2, 3])
    with pytest.raises(ValueError, match="'radar' must be a mapping"):
        validate({"radar": 5})
    with pytest.raises(ValueError, match="'targets' must be a list"):
        validate({"targets": {"name": "a"}})


def test_empty_sections_are_accepted():
    assert validate({"radar": None, "targets": None}) == []
    assert validate({}) == []
