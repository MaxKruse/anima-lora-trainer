"""Base-model resolution and preflight: a runtime without the model files
(e.g. a fresh desktop-app install) must report exactly which files are
missing instead of failing deep inside kohya, and ANIMA_MODELS_DIR (the
Studio backend's models-directory override) must redirect resolution."""

from pathlib import Path

from scripts.constants import MODEL_PATHS, model_paths
from scripts.train import missing_base_models


def test_all_present_is_empty(tmp_path):
    for rel in MODEL_PATHS.values():
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"")
    assert missing_base_models(tmp_path) == []


def test_empty_root_reports_every_file(tmp_path):
    missing = set(missing_base_models(tmp_path))
    assert missing == {str(tmp_path / rel) for rel in MODEL_PATHS.values()}


def test_partial_root_reports_only_missing(tmp_path):
    keep = next(iter(MODEL_PATHS.values()))
    target = tmp_path / keep
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"")
    missing = set(missing_base_models(tmp_path))
    assert missing == {str(tmp_path / rel) for rel in MODEL_PATHS.values()} - {
        str(target)
    }


class TestModelPaths:
    def test_default_root_keeps_the_models_subdir(self, tmp_path):
        paths = model_paths(tmp_path)
        assert paths["vae"] == tmp_path / "models" / "vae" / "qwen_image_vae.safetensors"
        assert paths["diffusion_model"] == (
            tmp_path / "models" / "diffusion_model" / "anima-base-v1.0.safetensors"
        )
        assert paths["text_encoder"] == (
            tmp_path / "models" / "text_encoder" / "qwen_3_06b_base.safetensors"
        )

    def test_env_override_replaces_the_models_dir(self, monkeypatch, tmp_path):
        monkeypatch.setenv("ANIMA_MODELS_DIR", str(tmp_path))
        paths = model_paths()
        assert paths["vae"] == tmp_path / "vae" / "qwen_image_vae.safetensors"
        assert set(paths) == set(MODEL_PATHS)

    def test_explicit_root_wins_over_the_env_override(self, monkeypatch, tmp_path):
        monkeypatch.setenv("ANIMA_MODELS_DIR", str(tmp_path / "ignored"))
        paths = model_paths(tmp_path)
        assert paths["vae"] == tmp_path / "models" / "vae" / "qwen_image_vae.safetensors"

    def test_missing_base_models_honours_the_override(self, monkeypatch, tmp_path):
        monkeypatch.setenv("ANIMA_MODELS_DIR", str(tmp_path))
        missing = set(missing_base_models())
        assert missing == {
            str(tmp_path / Path(rel).relative_to("models"))
            for rel in MODEL_PATHS.values()
        }
