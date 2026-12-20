"""Path hardening: spaces, non-ASCII characters and long Windows paths.

The datasets root, model/settings paths and existing dataset folder names
carry spaces and non-ASCII text. Commands keep those paths as single argv
entries and the route/scan/validation/storage/trash round trips work.
"""

import json
import re
from pathlib import Path
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from app.backend import config as backend_config
from app.backend import dataset_delete
from app.backend import datasets as ds
from app.backend import settings, storage
from app.backend.paths import check_dataset_name
from scripts import trash, validation
from scripts.naming import DATASET_NAME_PATTERN

DATASET_NAME = "Anima Studio Café データ"
LONG_PATH_MIN = 260


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "Anima Studio Café データ"
    (root / "datasets").mkdir(parents=True)
    return root


@pytest.fixture()
def datasets_root(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    root = workspace / "datasets"
    monkeypatch.setattr(ds, "DATASETS_DIR", root)
    monkeypatch.setattr(backend_config, "DATASETS_DIR", root)
    return root


@pytest.fixture()
def client(datasets_root: Path) -> TestClient:
    from app.backend import main

    return TestClient(main.app)


def _make_dataset(root: Path, name: str = DATASET_NAME) -> Path:
    dataset = root / name
    img = dataset / "img"
    img.mkdir(parents=True)
    (img / "photo 01.jpg").write_bytes(b"image")
    (img / "photo 01.txt").write_text("1girl", encoding="utf-8")
    return dataset


def _dataset_url(name: str = DATASET_NAME) -> str:
    return f"/api/datasets/{quote(name, safe='')}"


def test_settings_roundtrip_with_spaces_and_non_ascii(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    base = tmp_path / "Anima Studio Café データ"
    cfg = base / "config.json"
    monkeypatch.setenv("ANIMA_CONFIG", str(cfg))
    monkeypatch.delenv("ANIMA_MODELS_DIR", raising=False)
    datasets_path = base / "datasets"
    models_path = base / "models"

    settings.save({"dataset_dir": str(datasets_path), "models_dir": str(models_path)})

    effective = settings.effective()
    assert effective["dataset_dir"] == str(datasets_path)
    assert effective["models_dir"] == str(models_path)
    stored = json.loads(cfg.read_text(encoding="utf-8"))
    assert stored["models_dir"] == str(models_path)
    assert settings.resolve_path(effective["models_dir"]) == models_path
    assert settings.resolve_path("relative モデル") == base / "relative モデル"
    assert backend_config.models_dir() == models_path


def test_scan_images_and_caption_with_unicode_paths(datasets_root: Path):
    dataset = _make_dataset(datasets_root)
    assert check_dataset_name(DATASET_NAME) is None
    rel = "img/photo 01.jpg"

    status = ds.scan_dataset(DATASET_NAME)

    assert status["name"] == DATASET_NAME
    assert status["path"] == str(datasets_root / DATASET_NAME)
    assert status["images"] == 1
    assert status["captions"] == 1
    images = ds.list_images(DATASET_NAME)
    assert [image["path"] for image in images] == [rel]
    assert images[0]["name"] == "photo 01.jpg"
    assert ds.safe_dataset_path(DATASET_NAME, rel) == dataset / "img" / "photo 01.jpg"
    assert ds.read_caption(DATASET_NAME, rel) == "1girl"
    assert ds.write_caption(DATASET_NAME, rel, "1girl, café") == "1girl, café"
    assert ds.read_caption(DATASET_NAME, rel) == "1girl, café"
    assert ds.write_caption(DATASET_NAME, rel, "") is None
    assert ds.read_caption(DATASET_NAME, rel) is None


def test_routes_accept_existing_unicode_folder(client: TestClient, datasets_root: Path):
    dataset = _make_dataset(datasets_root)
    url = _dataset_url()
    rel = "img/photo 01.jpg"

    detail = client.get(url)
    assert detail.status_code == 200, detail.text
    assert detail.json()["name"] == DATASET_NAME
    images = client.get(f"{url}/images")
    assert images.status_code == 200
    assert [i["path"] for i in images.json()["images"]] == [rel]
    caption = client.get(f"{url}/caption", params={"p": rel})
    assert caption.json()["caption"] == "1girl"

    saved = client.post(
        f"{url}/caption", params={"p": rel}, json={"caption": "café caption"}
    )
    assert saved.status_code == 200, saved.text
    assert saved.json()["caption"] == "café caption"

    validated = client.post(f"{url}/validate", json={"training_type": "character"})
    assert validated.status_code == 200, validated.text
    assert validated.json()["valid"] is True
    marker = json.loads(
        (dataset / "out" / ".validation.json").read_text(encoding="utf-8")
    )
    expected_img = (dataset / "img").resolve().as_posix()
    assert marker["dataset"] == expected_img
    assert validation.check_validation(str(dataset)) is True
    assert client.get(url).json()["validated"] is True


def test_download_flow_still_restricts_new_folder_names(client: TestClient):
    assert re.fullmatch(DATASET_NAME_PATTERN, DATASET_NAME) is None
    rejected = client.post(
        "/api/download", json={"dataset": DATASET_NAME, "query": "someone"}
    )
    assert rejected.status_code == 422


def test_storage_and_cleanup_with_unicode_paths(datasets_root: Path):
    dataset = _make_dataset(datasets_root)
    downloads = dataset / "downloads"
    downloads.mkdir()
    (downloads / "clip.mp4").write_bytes(b"x" * 10)

    view = storage.dataset_storage(DATASET_NAME)
    assert view["areas"]["img"]["files"] == 2
    assert view["areas"]["downloads"]["files"] == 1
    plan = storage.cleanup_plan(DATASET_NAME, "downloads")
    assert plan["files"] == 1
    assert plan["blocked"] is None

    result = storage.run_cleanup(DATASET_NAME, "downloads")

    assert result["files_removed"] == 1
    assert not downloads.exists()


def test_delete_and_trash_restore_preserve_unicode_paths(
    datasets_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("ANIMA_CONFIG", str(tmp_path / "config.json"))
    dataset = _make_dataset(datasets_root)

    result = dataset_delete.delete_dataset(DATASET_NAME, DATASET_NAME)

    assert result["deleted"] == DATASET_NAME
    assert not dataset.exists()
    batch = Path(result["trash_dir"])
    trashed_image = batch / DATASET_NAME / "img" / "photo 01.jpg"
    assert trashed_image.is_file()

    restored = trash.restore_batch(batch)

    assert restored["restored"] == [DATASET_NAME]
    assert restored["conflicts"] == []
    assert restored["removed"] is True
    assert (dataset / "img" / "photo 01.jpg").is_file()
    assert not batch.exists()


def test_commands_keep_unicode_paths_as_single_argv_entries(datasets_root: Path):
    from app.backend.routers.prep import _stage_command
    from app.backend.routers.training import _build_train_args
    from app.backend.schemas import PrepRequest, TrainRequest

    dataset_dir = datasets_root / DATASET_NAME
    args = _build_train_args(TrainRequest(dataset=DATASET_NAME, type="character"))
    assert args[args.index("--dataset") + 1] == str(dataset_dir)

    req = PrepRequest(dataset=DATASET_NAME, stages=["dedupe"], dedupe_target="img")
    cmd = _stage_command(req, dataset_dir, "dedupe")
    assert cmd is not None
    assert cmd[2] == str(dataset_dir / "img")
    assert str(dataset_dir / "img") in cmd


def _create_long_path(img: Path) -> Path:
    """A nested outfit path beyond the Windows legacy 260-char limit."""
    outfit = img / ("outfit " + "x" * 120)
    deep = outfit
    while len(str(deep)) < LONG_PATH_MIN + 40:
        deep = deep / ("nested " + "x" * 30)
    image = deep / ("photo " + "y" * 40 + ".jpg")
    try:
        deep.mkdir(parents=True, exist_ok=True)
        outfit_image = outfit / "outfit.jpg"
        outfit_image.write_bytes(b"image")
        outfit_image.with_suffix(".txt").write_text("1girl", encoding="utf-8")
        image.write_bytes(b"image")
        image.with_suffix(".txt").write_text("1girl, café", encoding="utf-8")
    except OSError as exc:
        pytest.skip(f"OS/filesystem cannot create long paths: {exc}")
    assert len(str(image)) > LONG_PATH_MIN
    return image


def test_long_windows_paths(
    datasets_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("ANIMA_CONFIG", str(tmp_path / "config.json"))
    dataset = _make_dataset(datasets_root, "long")
    deep_image = _create_long_path(dataset / "img")
    rel = deep_image.relative_to(dataset).as_posix()

    status = ds.scan_dataset("long")
    assert status["images"] == 3
    assert status["captions"] == 3
    assert rel in [image["path"] for image in ds.list_images("long")]
    assert ds.read_caption("long", rel) == "1girl, café"
    assert ds.write_caption("long", rel, "2girls") == "2girls"
    assert ds.read_caption("long", rel) == "2girls"

    valid, warnings = validation.validate_dataset(str(dataset))
    assert valid, warnings
    assert validation.check_validation(str(dataset)) is True
    assert ds.scan_dataset("long")["validated"] is True

    result = dataset_delete.delete_dataset("long", "long")
    restored = trash.restore_batch(Path(result["trash_dir"]))
    assert restored["restored"] == ["long"]
    assert (dataset / rel).is_file()
