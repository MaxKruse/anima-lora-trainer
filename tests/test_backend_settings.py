"""Versioned settings store (app.backend.settings).

The backend is the single writer of config.json (docs/adr/0001-config-
ownership.md): a schema_version, strict validation with clear errors,
atomic writes, migration of hand-written configs, and preservation of
keys the app does not own.
"""

import json
from pathlib import Path

import pytest

from app.backend import settings


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """Point the settings store at a throwaway config file."""
    path = tmp_path / "config.json"
    monkeypatch.setenv("ANIMA_CONFIG", str(path))
    return path


def write_raw(path, text):
    path.write_text(text, encoding="utf-8")


class TestConfigPath:
    def test_anima_config_wins(self, tmp_path, monkeypatch):
        explicit = tmp_path / "explicit.json"
        monkeypatch.setenv("ANIMA_CONFIG", str(explicit))
        monkeypatch.setenv("ANIMA_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
        assert settings.config_path() == explicit

    def test_falls_back_to_data_dir(self, tmp_path, monkeypatch):
        monkeypatch.delenv("ANIMA_CONFIG", raising=False)
        data = tmp_path / "data"
        monkeypatch.setenv("ANIMA_DATA_DIR", str(data))
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
        assert settings.config_path() == data / "config.json"

    def test_falls_back_to_localappdata(self, tmp_path, monkeypatch):
        monkeypatch.delenv("ANIMA_CONFIG", raising=False)
        monkeypatch.delenv("ANIMA_DATA_DIR", raising=False)
        local = tmp_path / "local"
        monkeypatch.setenv("LOCALAPPDATA", str(local))
        assert settings.config_path() == local / "Anima Studio" / "config.json"

    def test_no_location_at_all(self, tmp_path, monkeypatch):
        monkeypatch.delenv("ANIMA_CONFIG", raising=False)
        monkeypatch.delenv("ANIMA_DATA_DIR", raising=False)
        monkeypatch.delenv("LOCALAPPDATA", raising=False)
        assert settings.config_path() is None
        # Without a writable location the store is read-only defaults.
        assert settings.effective()["download"]["rate_limit"] == 60
        with pytest.raises(settings.SettingsError):
            settings.save({"download": {"rate_limit": 100}})


class TestEffective:
    def test_defaults_without_file(self, cfg):
        eff = settings.effective()
        assert eff["schema_version"] == settings.SCHEMA_VERSION
        assert eff["dataset_dir"] is None
        assert eff["models_dir"] is None
        assert eff["download"] == {
            "rate_limit": 60,
            "max_files": 1000,
            "default_query_mode": "auto",
            "rule34_api_key": None,
            "rule34_user_id": None,
        }
        assert eff["training"] == {
            "default_type": "character",
            "default_batch_size": 4,
            "default_preset": None,
            "default_steps_character": 1000,
            "default_steps_style": 1600,
            "default_steps_concept": 1000,
        }
        assert eff["ui"] == {"last_dataset": None, "last_page": None}

    def test_nested_partial_merge_keeps_other_defaults(self, cfg):
        settings.save({"download": {"rate_limit": 100}})
        eff = settings.effective()
        assert eff["download"]["rate_limit"] == 100
        assert eff["download"]["max_files"] == 1000

    def test_malformed_stored_value_falls_back_and_is_reported(self, cfg):
        write_raw(cfg, json.dumps({"download": {"rate_limit": "fast", "max_files": 50}}))
        eff = settings.effective()
        assert eff["download"]["rate_limit"] == 60
        assert eff["download"]["max_files"] == 50
        problems = settings.problems()
        assert any("rate_limit" in p for p in problems)

    def test_effective_is_a_copy(self, cfg):
        eff = settings.effective()
        eff["download"]["rate_limit"] = 1
        assert settings.effective()["download"]["rate_limit"] == 60


class TestSave:
    def test_roundtrip_writes_schema_version(self, cfg):
        settings.save({"download": {"rate_limit": 100}})
        raw = json.loads(cfg.read_text(encoding="utf-8"))
        assert raw["schema_version"] == settings.SCHEMA_VERSION
        assert raw["download"]["rate_limit"] == 100
        assert settings.effective()["download"]["rate_limit"] == 100

    def test_legacy_config_is_accepted_as_version_1(self, cfg):
        write_raw(cfg, json.dumps({"dataset_dir": "my-datasets"}))
        assert settings.effective()["dataset_dir"] == "my-datasets"
        settings.save({})
        raw = json.loads(cfg.read_text(encoding="utf-8"))
        assert raw["schema_version"] == 1
        assert raw["dataset_dir"] == "my-datasets"

    def test_unknown_keys_are_preserved(self, cfg):
        write_raw(cfg, json.dumps({"custom": {"a": 1}, "dataset_dir": "keep"}))
        settings.save({"ui": {"last_page": "train"}})
        raw = json.loads(cfg.read_text(encoding="utf-8"))
        assert raw["custom"] == {"a": 1}
        assert raw["dataset_dir"] == "keep"
        assert raw["ui"]["last_page"] == "train"

    def test_unknown_top_level_key_rejected(self, cfg):
        with pytest.raises(settings.SettingsError, match="bogus"):
            settings.save({"bogus": 1})

    def test_unknown_nested_key_rejected(self, cfg):
        with pytest.raises(settings.SettingsError, match="nope"):
            settings.save({"download": {"nope": 1}})

    @pytest.mark.parametrize(
        "payload",
        [
            {"dataset_dir": 5},
            {"dataset_dir": "   "},
            {"download": {"rate_limit": "fast"}},
            {"download": {"rate_limit": True}},
            {"download": {"rate_limit": 0}},
            {"download": {"default_query_mode": "bogus"}},
            {"download": {"rule34_api_key": 5}},
            {"download": {"rule34_api_key": "short"}},
            {"download": {"rule34_api_key": "not hex! " * 4}},
            {"download": {"rule34_user_id": 123}},
            {"download": {"rule34_user_id": "abc"}},
            {"training": {"default_type": "nope"}},
            {"training": {"default_batch_size": 0}},
            {"training": {"default_steps_character": 0}},
            {"training": {"default_steps_style": "many"}},
            {"training": {"default_steps_concept": True}},
            {"ui": {"last_page": 3}},
            {"ui": {"last_dataset": ["x"]}},
        ],
    )
    def test_wrong_types_rejected(self, cfg, payload):
        with pytest.raises(settings.SettingsError):
            settings.save(payload)

    def test_non_object_payload_rejected(self, cfg):
        with pytest.raises(settings.SettingsError):
            settings.save(["not", "an", "object"])  # type: ignore[arg-type]

    def test_newer_schema_version_is_not_downgraded(self, cfg):
        write_raw(cfg, json.dumps({"schema_version": 7, "dataset_dir": "future"}))
        settings.save({"download": {"rate_limit": 10}})
        raw = json.loads(cfg.read_text(encoding="utf-8"))
        assert raw["schema_version"] == 7
        assert raw["dataset_dir"] == "future"

    def test_write_is_atomic_and_leaves_no_temp_file(self, cfg):
        settings.save({"download": {"rate_limit": 100}})
        settings.save({"download": {"rate_limit": 200}})
        leftovers = [p for p in cfg.parent.iterdir() if p.name != "config.json"]
        assert leftovers == []
        assert json.loads(cfg.read_text(encoding="utf-8"))["download"]["rate_limit"] == 200

    def test_default_steps_are_saved_per_mode(self, cfg):
        settings.save({"training": {"default_steps_style": 2000}})
        eff = settings.effective()
        assert eff["training"]["default_steps_character"] == 1000
        assert eff["training"]["default_steps_style"] == 2000
        assert eff["training"]["default_steps_concept"] == 1000

    def test_malformed_file_is_repaired_on_save(self, cfg):
        write_raw(cfg, "{not json at all")
        assert settings.load_raw() == {}
        assert settings.problems()  # the corrupt file is reported, not hidden
        settings.save({"download": {"rate_limit": 50}})
        raw = json.loads(cfg.read_text(encoding="utf-8"))
        assert raw["schema_version"] == 1
        assert raw["download"]["rate_limit"] == 50

    def test_rule34_credentials_round_trip_and_clear(self, cfg):
        key = "0123456789abcdef0123456789abcdef"
        settings.save(
            {"download": {"rule34_api_key": f" {key} ", "rule34_user_id": " 12345 "}}
        )
        eff = settings.effective()["download"]
        assert eff["rule34_api_key"] == key
        assert eff["rule34_user_id"] == "12345"
        settings.save({"download": {"rule34_api_key": "", "rule34_user_id": ""}})
        eff = settings.effective()["download"]
        assert eff["rule34_api_key"] is None
        assert eff["rule34_user_id"] is None


class TestResolvePath:
    def test_absolute_paths_pass_through(self, cfg):
        assert settings.resolve_path(r"C:\some\where") == Path(r"C:\some\where")

    def test_relative_paths_resolve_against_config_dir(self, cfg):
        assert settings.resolve_path("my-datasets") == cfg.parent / "my-datasets"

    def test_none_stays_none(self, cfg):
        assert settings.resolve_path(None) is None
