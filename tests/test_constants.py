"""Tests pinning the single-source constants tables.

CHARACTER_DEFAULTS and STYLE_DEFAULTS must derive from SHARED_DEFAULTS
so shared values (optimizer, resolution, ...) can never drift between
the tables. infer_batch must reuse MODEL_PATHS instead of keeping its
own copy of the model file paths.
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


def test_infer_batch_uses_shared_model_paths():
    import scripts.infer_batch as ib

    assert not hasattr(ib, "_DEFAULT_MODELS"), (
        "infer_batch must reuse scripts.constants.MODEL_PATHS, "
        "not keep its own model path copy"
    )
    assert ib.MODEL_PATHS == {
        "diffusion_model": "models/diffusion_model/anima-base-v1.0.safetensors",
        "vae": "models/vae/qwen_image_vae.safetensors",
        "text_encoder": "models/text_encoder/qwen_3_06b_base.safetensors",
    }
