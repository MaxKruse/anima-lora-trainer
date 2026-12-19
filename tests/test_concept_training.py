"""Concept training defaults and single-run behavior."""

from scripts.cli_args import build_parser, parse_params
from scripts.constants import CONCEPT_DEFAULTS
from scripts.train import _build_config_from_params
from scripts.validation import build_training_phases, calculate_concept_steps, calculate_max_steps


def test_concept_defaults():
    assert CONCEPT_DEFAULTS["network_dim"] == 4
    assert CONCEPT_DEFAULTS["learning_rate"] == 0.0002
    assert CONCEPT_DEFAULTS["max_steps"] == 500
    assert CONCEPT_DEFAULTS["optimizer"] == "Automagic3"


def test_concept_budget_scales_from_bs4():
    assert calculate_concept_steps(4) == 500
    assert calculate_concept_steps(3) == 675
    assert calculate_concept_steps(2) == 1000
    assert calculate_concept_steps(1) == 2000
    assert calculate_concept_steps(8) == 500
    assert calculate_max_steps(4, "concept") == 500


def test_concept_plan_needs_no_strategy():
    phases = build_training_phases("concept", 4, None, 0.0002)
    assert len(phases) == 1
    assert phases[0]["steps"] == 500
    assert phases[0]["learning_rate"] == 0.0002
    assert phases[0]["scheduler"] == "constant"


def test_explicit_budget_and_lr_override_the_default():
    phase = build_training_phases("concept", 4, 900, 0.0003)[0]
    assert phase["steps"] == 900
    assert phase["learning_rate"] == 0.0003


def test_concept_cli_defaults():
    args = build_parser().parse_args(["--type", "concept", "--dataset", "datasets/x"])
    params = parse_params(args, "concept")
    assert params["network_dim"] == 4
    assert params["learning_rate"] == 0.0002
    assert params["optimizer"] == "Automagic3"
    assert params["max_steps"] is None
    assert not hasattr(args, "strategy")


def test_concept_config_records_one_phase():
    params = {
        "network_dim": 4,
        "network_alpha": 1,
        "learning_rate": 0.0002,
        "batch_size": 4,
        "max_steps": 500,
        "optimizer": "Automagic3",
        "scheduler": "constant",
    }
    config = _build_config_from_params(params, "concept")
    assert config["max_steps"] == 500
    assert config["network_dim"] == 4
    assert len(config["phases"]) == 1
    assert "strategy" not in config
