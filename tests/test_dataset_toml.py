"""Tests for dataset TOML generator."""

import os
import pytest
import toml
from scripts.dataset_toml import generate_dataset_toml


def _subsets(**overrides):
    s = {"image_dir": "/images", "num_repeats": 1}
    s.update(overrides)
    return [s]


class TestGenerateDatasetToml:
    """Test dataset TOML config generation."""

    def test_produces_valid_toml_with_correct_structure(self, tmp_path):
        output_path = tmp_path / "dataset.toml"
        generate_dataset_toml(
            subsets=_subsets(),
            batch_size=4,
            output_path=str(output_path),
        )

        assert output_path.exists()
        data = toml.load(str(output_path))

        # Check general section
        assert "general" in data
        assert data["general"]["shuffle_caption"] is True
        assert data["general"]["caption_extension"] == ".txt"
        assert data["general"]["keep_tokens"] == 1

        # Check datasets section
        assert "datasets" in data
        dataset = data["datasets"][0]
        assert dataset["resolution"] == 768
        assert dataset["batch_size"] == 4

        # Check subsets
        subset = dataset["subsets"][0]
        assert subset["image_dir"] == "/images"

    def test_num_repeats_passed_through(self, tmp_path):
        output_path = tmp_path / "dataset.toml"
        generate_dataset_toml(
            subsets=_subsets(num_repeats=10),
            batch_size=1,
            output_path=str(output_path),
        )

        data = toml.load(str(output_path))
        subset = data["datasets"][0]["subsets"][0]
        assert subset["num_repeats"] == 10

    def test_num_repeats_with_remainder(self, tmp_path):
        """When num_images doesn't divide evenly, repeats are set directly."""
        output_path = tmp_path / "dataset.toml"
        # 7 images, 15 repeats
        generate_dataset_toml(
            subsets=_subsets(num_repeats=15),
            batch_size=1,
            output_path=str(output_path),
        )

        data = toml.load(str(output_path))
        subset = data["datasets"][0]["subsets"][0]
        assert subset["num_repeats"] == 15

    def test_sets_caption_extension_txt(self, tmp_path):
        output_path = tmp_path / "dataset.toml"
        generate_dataset_toml(
            subsets=_subsets(),
            batch_size=1,
            output_path=str(output_path),
        )

        data = toml.load(str(output_path))
        assert data["general"]["caption_extension"] == ".txt"

    def test_sets_shuffle_caption_true(self, tmp_path):
        output_path = tmp_path / "dataset.toml"
        generate_dataset_toml(
            subsets=_subsets(),
            batch_size=1,
            output_path=str(output_path),
        )

        data = toml.load(str(output_path))
        assert data["general"]["shuffle_caption"] is True

    def test_writes_to_specified_output_path(self, tmp_path):
        custom_path = tmp_path / "custom" / "dir" / "my_dataset.toml"
        generate_dataset_toml(
            subsets=_subsets(),
            batch_size=2,
            output_path=str(custom_path),
        )

        assert custom_path.exists()

    def test_custom_resolution(self, tmp_path):
        output_path = tmp_path / "dataset.toml"
        generate_dataset_toml(
            subsets=_subsets(),
            batch_size=1,
            resolution=1024,
            output_path=str(output_path),
        )

        data = toml.load(str(output_path))
        assert data["datasets"][0]["resolution"] == 1024

    def test_custom_keep_tokens(self, tmp_path):
        output_path = tmp_path / "dataset.toml"
        generate_dataset_toml(
            subsets=_subsets(),
            batch_size=1,
            keep_tokens=2,
            output_path=str(output_path),
        )

        data = toml.load(str(output_path))
        assert data["general"]["keep_tokens"] == 2

    def test_default_keep_tokens_is_one(self, tmp_path):
        output_path = tmp_path / "dataset.toml"
        generate_dataset_toml(
            subsets=_subsets(),
            batch_size=1,
            output_path=str(output_path),
        )

        data = toml.load(str(output_path))
        assert data["general"]["keep_tokens"] == 1

    def test_multi_folder_subsets(self, tmp_path):
        """Base folder + outfit subfolder become two subset entries."""
        output_path = tmp_path / "dataset.toml"
        generate_dataset_toml(
            subsets=[
                {"image_dir": "/images", "num_repeats": 334},
                {"image_dir": "/images/outfit1", "num_repeats": 334},
            ],
            batch_size=4,
            output_path=str(output_path),
        )

        data = toml.load(str(output_path))
        subsets = data["datasets"][0]["subsets"]
        assert [s["image_dir"] for s in subsets] == ["/images", "/images/outfit1"]
        assert all(s["num_repeats"] == 334 for s in subsets)

    def test_legacy_single_folder_kwargs_rejected(self, tmp_path):
        """The pre-subsets signature (image_dir/num_images/epochs) is gone."""
        with pytest.raises(TypeError):
            generate_dataset_toml(
                image_dir="/images",
                num_images=16,
                epochs=4,
                output_path=str(tmp_path / "dataset.toml"),
            )
