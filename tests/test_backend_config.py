"""Tests for backend path configuration (app.backend.config).

The desktop shell resolves the dataset location (its config file / AppData
default) and passes it as ANIMA_DATASETS_DIR; manual backend runs without
the variable fall back to the settings file's dataset_dir, then to the
repo's own datasets/ folder.
"""

import importlib
import os

from app.backend import config


def test_datasets_dir_env_override(tmp_path):
    old = os.environ.get("ANIMA_DATASETS_DIR")
    os.environ["ANIMA_DATASETS_DIR"] = str(tmp_path)
    # Hermetic: no settings file may leak into the fallback branches.
    old_config = os.environ.get("ANIMA_CONFIG")
    os.environ["ANIMA_CONFIG"] = str(tmp_path / "absent-config.json")
    importlib.reload(config)
    try:
        assert config.DATASETS_DIR == tmp_path
        # Without the variable the repo's datasets/ folder is the default.
        del os.environ["ANIMA_DATASETS_DIR"]
        importlib.reload(config)
        assert config.DATASETS_DIR == config.PROJECT_ROOT / "datasets"
    finally:
        if old is not None:
            os.environ["ANIMA_DATASETS_DIR"] = old
        else:
            os.environ.pop("ANIMA_DATASETS_DIR", None)
        if old_config is not None:
            os.environ["ANIMA_CONFIG"] = old_config
        else:
            del os.environ["ANIMA_CONFIG"]
        importlib.reload(config)


def test_datasets_dir_falls_back_to_settings(tmp_path):
    """A manual run without ANIMA_DATASETS_DIR picks up the settings
    file's dataset_dir (relative paths resolve against the config dir)."""
    config_file = tmp_path / "config.json"
    config_file.write_text('{"dataset_dir": "my-datasets"}', encoding="utf-8")
    old_config = os.environ.get("ANIMA_CONFIG")
    old_datasets = os.environ.get("ANIMA_DATASETS_DIR")
    os.environ["ANIMA_CONFIG"] = str(config_file)
    os.environ.pop("ANIMA_DATASETS_DIR", None)
    importlib.reload(config)
    try:
        assert config.DATASETS_DIR == tmp_path / "my-datasets"
    finally:
        if old_config is not None:
            os.environ["ANIMA_CONFIG"] = old_config
        else:
            del os.environ["ANIMA_CONFIG"]
        if old_datasets is not None:
            os.environ["ANIMA_DATASETS_DIR"] = old_datasets
        importlib.reload(config)


def test_jobs_dir_follows_the_data_root(tmp_path):
    """ANIMA_DATA_DIR (handed over by the desktop shell) moves job
    artifacts - cancel files, stale job JSON - out of the install dir
    into <data root>/jobs; without it the repo's jobs/ stays the dev
    default. Bound once at startup, like DATASETS_DIR."""
    old_data = os.environ.get("ANIMA_DATA_DIR")
    old_config = os.environ.get("ANIMA_CONFIG")
    os.environ["ANIMA_CONFIG"] = str(tmp_path / "absent-config.json")
    os.environ["ANIMA_DATA_DIR"] = str(tmp_path / "data")
    importlib.reload(config)
    try:
        assert config.JOBS_DIR == tmp_path / "data" / "jobs"
        del os.environ["ANIMA_DATA_DIR"]
        importlib.reload(config)
        assert config.JOBS_DIR == config.PROJECT_ROOT / "jobs"
    finally:
        if old_data is not None:
            os.environ["ANIMA_DATA_DIR"] = old_data
        else:
            os.environ.pop("ANIMA_DATA_DIR", None)
        if old_config is not None:
            os.environ["ANIMA_CONFIG"] = old_config
        else:
            del os.environ["ANIMA_CONFIG"]
        importlib.reload(config)