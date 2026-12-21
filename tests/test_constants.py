"""Tests pinning the single-source training constants tables."""

from scripts.constants import CHARACTER_DEFAULTS, CONCEPT_DEFAULTS, SHARED_DEFAULTS, STYLE_DEFAULTS


def test_character_defaults_equal_shared_plus_type_specific():
    assert CHARACTER_DEFAULTS == {
        **SHARED_DEFAULTS,
        "network_dim": 8,
        "network_alpha": 1,
        "learning_rate": 0.0002,
        "batch_size": 4,
        "max_steps": 1000,
    }


def test_style_defaults_derive_from_character():
    assert STYLE_DEFAULTS == {
        **CHARACTER_DEFAULTS,
        "network_dim": 16,
        "learning_rate": 0.0001,
        "max_steps": 1600,
    }


def test_concept_defaults_use_compact_rank_higher_lr_and_short_budget():
    assert CONCEPT_DEFAULTS == {
        **STYLE_DEFAULTS,
        "network_dim": 4,
        "learning_rate": 0.0002,
        "max_steps": 1000,
    }
    assert CONCEPT_DEFAULTS["optimizer"] == "Automagic3"
