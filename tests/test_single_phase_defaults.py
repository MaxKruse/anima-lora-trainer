"""The simplified Automagic3 training defaults."""

import pytest

from scripts.constants import CHARACTER_DEFAULTS, CONCEPT_DEFAULTS, STYLE_DEFAULTS
from scripts.validation import build_training_phases, calculate_max_steps


def test_type_defaults_use_the_requested_ranks_and_bs4_budgets():
    assert CHARACTER_DEFAULTS["network_dim"] == 8
    assert CHARACTER_DEFAULTS["max_steps"] == 1000
    assert STYLE_DEFAULTS["network_dim"] == 16
    assert STYLE_DEFAULTS["max_steps"] == 1600
    assert CONCEPT_DEFAULTS["network_dim"] == 4
    assert CONCEPT_DEFAULTS["max_steps"] == 1000
    assert CONCEPT_DEFAULTS["learning_rate"] == 0.0002
    assert CONCEPT_DEFAULTS["learning_rate"] > STYLE_DEFAULTS["learning_rate"]
    assert all(
        defaults["optimizer"] == "Automagic3"
        for defaults in (CHARACTER_DEFAULTS, STYLE_DEFAULTS, CONCEPT_DEFAULTS)
    )


@pytest.mark.parametrize(
    "training_type,expected",
    [("character", 1000), ("style", 1600), ("concept", 1000)],
)
def test_bs4_auto_budget_and_single_phase_plan(training_type, expected):
    assert calculate_max_steps(4, training_type) == expected
    phases = build_training_phases(
        training_type,
        4,
        None,
        CHARACTER_DEFAULTS["learning_rate"],
    )
    assert len(phases) == 1
    assert phases[0]["steps"] == expected
    assert phases[0]["init_from_previous"] is False


def test_concept_needs_no_strategy_or_alternative_optimizer():
    phases = build_training_phases(
        "concept", 4, None, CONCEPT_DEFAULTS["learning_rate"]
    )
    assert phases[0]["steps"] == 1000
    assert phases[0]["learning_rate"] == CONCEPT_DEFAULTS["learning_rate"]
