"""Tests for backend path configuration (app.backend.config).

The desktop shell resolves the dataset location (its config file / AppData
default) and passes it as ANIMA_DATASETS_DIR; manual backend runs without
the variable keep the repo's own datasets/ folder.
"""

import importlib
import os

from app.backend import config


def test_datasets_dir_env_override(tmp_path):
    old = os.environ.get("ANIMA_DATASETS_DIR")
    os.environ["ANIMA_DATASETS_DIR"] = str(tmp_path)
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
        importlib.reload(config)