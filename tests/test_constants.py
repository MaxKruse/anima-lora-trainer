"""Tests pinning the single-source constants tables.

CHARACTER_DEFAULTS and STYLE_DEFAULTS must derive from SHARED_DEFAULTS
so shared values (optimizer, resolution, ...) can never drift between
the tables.
"""

from scripts.constants import CHARACTER_DEFAULTS, SHARED_DEFAULTS, STYLE_DEFAULTS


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
        "max_steps": 1200,
    }
