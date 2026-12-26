"""Dataset status and result discovery regressions for Studio."""

import json
import os
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.backend import datasets as ds
from scripts.validation import validate_dataset


@pytest.fixture()
def dataset_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "datasets"
    root.mkdir()
    monkeypatch.setattr(ds, "DATASETS_DIR", root)
    return root


@pytest.fixture()
def api_client(dataset_root: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from app.backend import config
    from app.backend import main

    monkeypatch.setattr(config, "DATASETS_DIR", dataset_root)
    return TestClient(main.app)


def _make_valid_dataset(root: Path, name: str = "sample") -> Path:
    dataset = root / name
    img = dataset / "img"
    img.mkdir(parents=True)
    (img / "one.jpg").write_bytes(b"image")
    (img / "one.txt").write_text("1girl")
    valid, _ = validate_dataset(str(dataset))
    assert valid
    return dataset


def test_scan_marks_changed_validation_stale(dataset_root: Path):
    dataset = _make_valid_dataset(dataset_root)

    status = ds.scan_dataset("sample")
    assert status["validated"] is True
    assert status["validation_stale"] is False
    assert status["validation_stale_reason"] is None

    (dataset / "img" / "one.txt").write_text("edited")
    status = ds.scan_dataset("sample")
    assert status["validated"] is False
    assert status["validation_stale"] is True
    assert status["validation_stale_reason"] == "changed"


def test_scan_reports_moved_validation_reason(dataset_root: Path):
    dataset = _make_valid_dataset(dataset_root, "old")
    old_img = (dataset / "img").resolve().as_posix()
    dataset.rename(dataset_root / "new")

    status = ds.scan_dataset("new")

    assert status["validated"] is False
    assert status["validation_stale"] is True
    assert status["validation_stale_reason"] == "moved"
    assert status["validation"]["dataset"] == old_img


def test_scan_never_validated_has_no_stale_reason(dataset_root: Path):
    dataset = dataset_root / "fresh"
    (dataset / "img").mkdir(parents=True)

    status = ds.scan_dataset("fresh")

    assert status["validated"] is False
    assert status["validation_stale"] is False
    assert status["validation_stale_reason"] is None


def test_create_dataset_makes_empty_img_and_out(
    dataset_root: Path, api_client: TestClient
):
    response = api_client.post("/api/datasets", json={"name": "my set"})

    assert response.status_code == 200, response.text
    assert response.json()["name"] == "my set"
    assert response.json()["images"] == 0
    assert (dataset_root / "my set" / "img").is_dir()
    assert (dataset_root / "my set" / "out").is_dir()

    again = api_client.post("/api/datasets", json={"name": "my set"})
    assert again.status_code == 409
    bad = api_client.post("/api/datasets", json={"name": "../evil"})
    assert bad.status_code == 422


def test_moved_dataset_route_requires_revalidation(dataset_root: Path, api_client: TestClient):
    _make_valid_dataset(dataset_root, "old-name")
    (dataset_root / "old-name").rename(dataset_root / "new-name")

    listed = api_client.get("/api/datasets").json()
    assert [d["name"] for d in listed] == ["new-name"]
    assert listed[0]["validation_stale_reason"] == "moved"
    assert api_client.get("/api/datasets/old-name").status_code == 404

    detail = api_client.get("/api/datasets/new-name").json()
    assert detail["validated"] is False
    assert detail["validation_stale"] is True
    assert detail["validation_stale_reason"] == "moved"

    rejected = api_client.post(
        "/api/train", json={"dataset": "new-name", "type": "character"}
    )
    assert rejected.status_code == 400
    assert "not validated" in rejected.json()["detail"]
    old_name = api_client.post(
        "/api/train", json={"dataset": "old-name", "type": "character"}
    )
    assert old_name.status_code == 404

    validated = api_client.post(
        "/api/datasets/new-name/validate", json={"training_type": "character"}
    )
    assert validated.status_code == 200, validated.text
    assert validated.json()["valid"] is True
    marker = json.loads(
        (dataset_root / "new-name" / "out" / ".validation.json").read_text(
            encoding="utf-8"
        )
    )
    new_img = (dataset_root / "new-name" / "img").resolve().as_posix()
    assert marker["dataset"] == new_img
    status = ds.scan_dataset("new-name")
    assert status["validated"] is True
    assert status["validation_stale"] is False
    assert status["validation_stale_reason"] is None


def test_validate_route_rejects_extreme_aspect_ratio(
    dataset_root: Path, api_client: TestClient
):
    dataset = dataset_root / "wide"
    img = dataset / "img"
    img.mkdir(parents=True)
    Image.new("RGB", (5000, 100), (10, 20, 30)).save(img / "banner.jpg", format="JPEG")
    (img / "banner.txt").write_text("tag")

    response = api_client.post(
        "/api/datasets/wide/validate", json={"training_type": "character"}
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["valid"] is False
    assert any(
        "banner.jpg" in warning and "extreme aspect ratio" in warning
        for warning in body["warnings"]
    )
    assert body["validation"] is None
    rejected = api_client.post(
        "/api/train", json={"dataset": "wide", "type": "character", "name": "Wide"}
    )
    assert rejected.status_code == 400
    assert "not validated" in rejected.json()["detail"]


def test_scan_discovers_nested_results_with_own_artifacts(dataset_root: Path):
    dataset = dataset_root / "sample"
    sweep = dataset / "out" / "sweep-1"
    sweep.mkdir(parents=True)
    model = sweep / "Sample-Concept-Sweep1.safetensors"
    model.write_bytes(b"model")
    chart = sweep / "Sample-Concept-Sweep1_training_chart.png"
    chart.write_bytes(b"chart")
    config = sweep / "Sample-Concept-Sweep1_training_config.json"
    config.write_text(json.dumps({"training_type": "concept"}))

    status = ds.scan_dataset("sample")

    assert status["training_type"] == "concept"
    assert len(status["loras"]) == 1
    lora = status["loras"][0]
    assert lora["path"] == "out/sweep-1/Sample-Concept-Sweep1.safetensors"
    assert lora["chart"] == "out/sweep-1/Sample-Concept-Sweep1_training_chart.png"
    assert lora["config"] == "out/sweep-1/Sample-Concept-Sweep1_training_config.json"
    assert lora["training_type"] == "concept"


def test_scan_maps_flat_runs_to_their_own_charts(dataset_root: Path):
    dataset = dataset_root / "sample"
    out = dataset / "out"
    out.mkdir(parents=True)
    for label in ("A", "B"):
        (out / f"Sample-{label}.safetensors").write_bytes(b"model")
        (out / f"Sample-{label}_training_chart.png").write_bytes(b"chart")
        (out / f"Sample-{label}_training_config.json").write_text(
            json.dumps({"training_type": "character"})
        )

    status = ds.scan_dataset("sample")

    charts = {lora["name"]: lora["chart"] for lora in status["loras"]}
    assert charts == {
        "Sample-A": "out/Sample-A_training_chart.png",
        "Sample-B": "out/Sample-B_training_chart.png",
    }


def test_scan_ignores_work_dir_leftovers(dataset_root: Path):
    # train.py copies (not moves) the final model into out/<run>/.work/<label>/;
    # the copy there must not surface as a second LoRA with a colliding name.
    dataset = dataset_root / "sample"
    work = dataset / "out" / ".work" / "A"
    work.mkdir(parents=True)
    (dataset / "out" / "Sample-A.safetensors").write_bytes(b"model")
    (work / "Sample-A.safetensors").write_bytes(b"model")

    status = ds.scan_dataset("sample")

    assert len(status["loras"]) == 1
    assert status["loras"][0]["path"] == "out/Sample-A.safetensors"


def test_scan_exposes_kept_work_dir_checkpoints(dataset_root: Path):
    dataset = dataset_root / "sample"
    out = dataset / "out"
    work = out / ".work" / "A"
    work.mkdir(parents=True)
    (out / "Sample-A.safetensors").write_bytes(b"final")
    checkpoint = work / "Sample-A-step00000400.safetensors"
    checkpoint.write_bytes(b"checkpoint")
    (work / "Sample-A.safetensors").write_bytes(b"final copy")

    status = ds.scan_dataset("sample")

    by_path = {lora["path"]: lora for lora in status["loras"]}
    assert set(by_path) == {
        "out/Sample-A.safetensors",
        "out/.work/A/Sample-A-step00000400.safetensors",
    }
    assert by_path["out/Sample-A.safetensors"]["is_checkpoint"] is False
    assert by_path["out/.work/A/Sample-A-step00000400.safetensors"]["is_checkpoint"] is True


def test_scan_recognizes_checkpoint_only_at_numeric_suffix(dataset_root: Path):
    dataset = dataset_root / "sample"
    out = dataset / "out"
    out.mkdir(parents=True)
    (out / "My-step-lora.safetensors").write_bytes(b"final")
    (out / "My-step-lora-step00000400.safetensors").write_bytes(b"checkpoint")

    status = ds.scan_dataset("sample")

    flags = {lora["name"]: lora["is_checkpoint"] for lora in status["loras"]}
    assert flags == {
        "My-step-lora": False,
        "My-step-lora-step00000400": True,
    }


def test_scan_reports_crop_sweep_originals(dataset_root: Path):
    """originals_available drives the dataset page's Restore-originals
    action: true only while .scratch/fullres holds files."""
    dataset = dataset_root / "sample"
    (dataset / "img").mkdir(parents=True)
    (dataset / ".scratch" / "fullres").mkdir(parents=True)

    assert ds.scan_dataset("sample")["originals_available"] is False

    (dataset / ".scratch" / "fullres" / "0001.jpg").write_bytes(b"x")
    assert ds.scan_dataset("sample")["originals_available"] is True


def test_scan_last_activity_is_the_newest_known_artifact(dataset_root: Path):
    """last_activity is the max mtime over the dataset's meaningful areas,
    so an external edit to an image, caption or result shows up on the card."""
    dataset = _make_valid_dataset(dataset_root)
    downloads = dataset / "downloads"
    downloads.mkdir()
    job_json = downloads / "download_job.json"
    job_json.write_text("{}", encoding="utf-8")
    lora = dataset / "out" / "Sample-A.safetensors"
    lora.write_bytes(b"model")
    marker = dataset / "out" / ".validation.json"
    img_file = dataset / "img" / "one.jpg"
    tracked = [
        dataset,
        dataset / "img",
        img_file,
        downloads,
        job_json,
        dataset / "out",
        marker,
        lora,
    ]
    base = time.time() + 1000

    for target in (img_file, downloads, job_json, lora, marker):
        for path in tracked:
            os.utime(path, (base, base))
        os.utime(target, (base + 10, base + 10))

        assert ds.scan_dataset("sample")["last_activity"] == pytest.approx(
            base + 10
        ), target


def test_scan_last_activity_changes_when_an_image_is_edited(dataset_root: Path):
    dataset = _make_valid_dataset(dataset_root)
    image = dataset / "img" / "one.jpg"
    os.utime(image, (time.time() - 3600, time.time() - 3600))
    before = ds.scan_dataset("sample")["last_activity"]

    newer = time.time() + 1000
    os.utime(image, (newer, newer))
    after = ds.scan_dataset("sample")["last_activity"]

    assert after == pytest.approx(newer)
    assert after > before


def test_scan_last_activity_is_a_number_without_files(dataset_root: Path):
    dataset = dataset_root / "empty"
    dataset.mkdir()

    status = ds.scan_dataset("empty")

    assert isinstance(status["last_activity"], float)
    assert status["last_activity"] > 0


def test_list_images_caches_dimensions(dataset_root: Path, monkeypatch):
    """The grid polls every 3s: unchanged images must not be re-opened just
    to read their dimensions again."""
    dataset = dataset_root / "sample"
    img = dataset / "img"
    img.mkdir(parents=True)
    image = img / "one.jpg"
    image.write_bytes(b"image")
    calls = []

    monkeypatch.setattr(ds.imagesize, "get", lambda path: calls.append(path) or (640, 480))

    first = ds.list_images("sample")
    second = ds.list_images("sample")

    assert calls == [str(image)]
    assert first[0]["width"] == 640
    assert second == first

    image.write_bytes(b"changed-image-bytes")
    monkeypatch.setattr(ds.imagesize, "get", lambda path: (320, 240))
    third = ds.list_images("sample")
    assert third[0]["width"] == 320
