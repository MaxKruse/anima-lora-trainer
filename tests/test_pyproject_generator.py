"""Tests for pyproject.toml generator (scripts/setup_env.py)."""

from pathlib import Path

from scripts.setup_env import generate_pyproject_toml

CANONICAL_PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"
UNUSED_OPTIMIZERS = [
    "lion-pytorch",
    "pytorch-optimizer",
    "prodigyopt",
    "prodigy-plus-schedule-free",
    "schedulefree",
]


class TestGeneratePyprojectToml:
    """Test pyproject.toml generation with correct CUDA index routing."""

    def test_cu128_routes_torch_to_cu128_index(self, tmp_path):
        output_path = tmp_path / "pyproject.toml"
        generate_pyproject_toml(str(output_path), "cu128")

        content = output_path.read_text()
        assert "pytorch-cu128" in content
        assert "pytorch-cu130" not in content or "explicit" in content  # index def ok, just not routed

    def test_cu130_routes_torch_to_cu130_index(self, tmp_path):
        output_path = tmp_path / "pyproject.toml"
        generate_pyproject_toml(str(output_path), "cu130")

        content = output_path.read_text()
        assert "pytorch-cu130" in content
        # Should route torch to cu130, not cu128
        lines = content.splitlines()
        sources_found = False
        for i, line in enumerate(lines):
            if "torch = [" in line:
                # Check next few lines for cu130 reference
                context = "\n".join(lines[i:i+3])
                assert "cu130" in context
                sources_found = True
                break
        assert sources_found, "No torch source routing found"

    def test_generated_dependencies_match_canonical_pyproject(self, tmp_path):
        output_path = tmp_path / "pyproject.toml"
        generate_pyproject_toml(str(output_path), "cu128")

        import toml

        generated = toml.loads(output_path.read_text())
        canonical = toml.loads(CANONICAL_PYPROJECT.read_text(encoding="utf-8"))
        assert set(generated["project"]["dependencies"]) == set(
            canonical["project"]["dependencies"]
        )

    def test_generated_dependencies_exclude_unused_optimizers(self, tmp_path):
        output_path = tmp_path / "pyproject.toml"
        generate_pyproject_toml(str(output_path), "cu130")

        import toml

        generated = toml.loads(output_path.read_text())
        for package in UNUSED_OPTIMIZERS:
            assert package not in generated["project"]["dependencies"]

    def test_generated_tool_configs_match_canonical_pyproject(self, tmp_path):
        output_path = tmp_path / "pyproject.toml"
        generate_pyproject_toml(str(output_path), "cu128")

        import toml

        generated = toml.loads(output_path.read_text())
        canonical = toml.loads(CANONICAL_PYPROJECT.read_text(encoding="utf-8"))
        for section in ("ruff", "pytest"):
            assert generated["tool"].get(section) == canonical["tool"].get(section)

    def test_generated_toml_has_cli_entry_points(self, tmp_path):
        """Generated toml must keep the registered CLI commands."""
        output_path = tmp_path / "pyproject.toml"
        generate_pyproject_toml(str(output_path), "cu128")

        import toml
        parsed = toml.loads(output_path.read_text())
        scripts = parsed["project"].get("scripts", {})
        assert scripts.get("lora-train") == "scripts.train:main"

    def test_generated_toml_is_valid(self, tmp_path):
        """Generated toml should parse round-trip."""
        output_path = tmp_path / "pyproject.toml"
        generate_pyproject_toml(str(output_path), "cu128")

        import toml
        parsed = toml.loads(output_path.read_text())
        assert "project" in parsed
        assert "dependencies" in parsed["project"]
        assert parsed["project"]["name"] == "lora-matrix-trainer"

    def test_generated_toml_has_both_cuda_indexes_defined(self, tmp_path):
        """Both cu128 and cu130 indexes should be defined, only one routed."""
        output_path = tmp_path / "pyproject.toml"
        generate_pyproject_toml(str(output_path), "cu128")

        import toml
        parsed = toml.loads(output_path.read_text())
        uv_config = parsed.get("tool", {}).get("uv", {})
        indexes = uv_config.get("index", [])
        index_names = [idx["name"] for idx in indexes]
        assert "pytorch-cu128" in index_names
        assert "pytorch-cu130" in index_names
