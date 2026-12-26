"""Performance and scaling regressions (0.15).

Covers a 1,000+ image dataset (scan, list, validation) and a 200-record job
history with long curves. Bounds are generous so slow CI machines do not
flake; the walk-count assertion pins the single-pass tree scan and the
include_curves=false comparison pins the lighter jobs list.
"""

from __future__ import annotations

import contextlib
import io
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.backend import datasets as ds
from app.backend import job_records
from app.backend import jobs as jm
from scripts.dataset_fingerprint import dataset_fingerprint
from scripts.validation import validate_dataset

IMAGE_COUNT = 1000
JOB_COUNT = 200
CURVE_POINTS = 400
SCAN_BOUND = 5.0
LIST_DATASETS_BOUND = 5.0
LIST_IMAGES_FIRST_BOUND = 5.0
LIST_IMAGES_WARM_BOUND = 1.0
VALIDATE_BOUND = 15.0
JOBS_LIST_BOUND = 15.0


def _valid_jpeg() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (90, 120, 200)).save(buf, format="JPEG")
    return buf.getvalue()


def _write_images(img: Path, count: int, data: bytes) -> None:
    for i in range(count):
        (img / f"{i:04d}.jpg").write_bytes(data)
        (img / f"{i:04d}.txt").write_text("1girl, solo", encoding="utf-8")


def _quiet_validate(dataset: Path, batch_size: int = 4) -> tuple[bool, list[str]]:
    with (
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        return validate_dataset(str(dataset), batch_size=batch_size)


@pytest.fixture(scope="module")
def big_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("datasets")
    img = root / "big" / "img"
    img.mkdir(parents=True)
    _write_images(img, IMAGE_COUNT, _valid_jpeg())
    return root


@pytest.fixture()
def big_dataset(big_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(ds, "DATASETS_DIR", big_root)
    ds._IMAGE_DIM_CACHE.clear()
    yield big_root
    ds._IMAGE_DIM_CACHE.clear()


@pytest.fixture()
def jobs_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import app.backend.config as config

    jobs_dir = tmp_path / "jobs"
    datasets = tmp_path / "datasets"
    jobs_dir.mkdir()
    datasets.mkdir()
    monkeypatch.setattr(jm, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(jm, "DATASETS_DIR", datasets)
    monkeypatch.setattr(jm, "_JOBS", {})
    monkeypatch.setattr(config, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(config, "DATASETS_DIR", datasets)
    from app.backend import main

    return jm, jobs_dir, TestClient(main.app)


def test_scan_dataset_walks_the_image_tree_once(big_dataset, monkeypatch):
    img = big_dataset / "big" / "img"
    walks: list[str] = []
    real_rglob = Path.rglob

    def counting_rglob(self: Path, pattern: str):
        if self == img:
            walks.append(pattern)
        return real_rglob(self, pattern)

    monkeypatch.setattr(Path, "rglob", counting_rglob)

    status = ds.scan_dataset("big")

    assert status["images"] == IMAGE_COUNT
    assert status["captions"] == IMAGE_COUNT
    assert status["tags"] == 0
    assert len(walks) == 1, walks


def test_scan_and_list_datasets_on_1000_images(big_dataset):
    started = time.perf_counter()
    status = ds.scan_dataset("big")
    scan_elapsed = time.perf_counter() - started

    assert status["images"] == IMAGE_COUNT
    assert status["captions"] == IMAGE_COUNT
    assert status["tags"] == 0
    assert scan_elapsed < SCAN_BOUND, scan_elapsed

    started = time.perf_counter()
    listed = ds.list_datasets()
    list_elapsed = time.perf_counter() - started

    assert [d["name"] for d in listed] == ["big"]
    assert listed[0]["images"] == IMAGE_COUNT
    assert listed[0]["captions"] == IMAGE_COUNT
    assert list_elapsed < LIST_DATASETS_BOUND, list_elapsed


def test_list_images_caches_dimensions_across_polls(big_dataset, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(ds.imagesize, "get", lambda path: calls.append(path) or (8, 8))

    started = time.perf_counter()
    first = ds.list_images("big")
    first_elapsed = time.perf_counter() - started

    assert len(first) == IMAGE_COUNT
    assert first[0]["width"] == 8 and first[0]["height"] == 8
    assert first[0]["has_caption"] is True
    assert len(calls) == IMAGE_COUNT
    assert first_elapsed < LIST_IMAGES_FIRST_BOUND, first_elapsed

    started = time.perf_counter()
    second = ds.list_images("big")
    second_elapsed = time.perf_counter() - started

    assert second == first
    assert len(calls) == IMAGE_COUNT, "unchanged images were re-opened"
    assert second_elapsed < LIST_IMAGES_WARM_BOUND, second_elapsed


def test_validate_dataset_on_1000_images(big_dataset):
    dataset = big_dataset / "big"
    started = time.perf_counter()
    ok, warnings = _quiet_validate(dataset)
    elapsed = time.perf_counter() - started

    assert ok, warnings
    assert elapsed < VALIDATE_BOUND, elapsed
    marker = ds._read_json(dataset / "out" / ".validation.json")
    assert marker is not None
    assert marker["fingerprint"] == dataset_fingerprint(dataset / "img")
    assert marker["total_images"] == IMAGE_COUNT
    assert marker["total_captions"] == IMAGE_COUNT

    status = ds.scan_dataset("big")
    assert status["validated"] is True
    assert status["validation_stale"] is False
    assert status["validation_stale_reason"] is None


def test_validate_dataset_on_1000_images_batch_size_2(big_dataset):
    """batch_size=2 needs large repeats per epoch for 1000 images; the
    coverage model used to overflow computing min_steps_for_coverage."""
    dataset = big_dataset / "big"
    started = time.perf_counter()
    ok, warnings = _quiet_validate(dataset, batch_size=2)
    elapsed = time.perf_counter() - started

    assert ok, warnings
    assert elapsed < VALIDATE_BOUND, elapsed
    marker = ds._read_json(dataset / "out" / ".validation.json")
    assert marker["params"]["batch_size"] == 2


def test_validate_route_on_1000_images_batch_size_2(big_dataset, monkeypatch):
    """The API path behind Validate must not 500 on the large-repeats case."""
    from app.backend import config, main

    monkeypatch.setattr(config, "DATASETS_DIR", big_dataset)
    client = TestClient(main.app)

    started = time.perf_counter()
    response = client.post(
        "/api/datasets/big/validate",
        json={"training_type": "character", "batch_size": 2},
    )
    elapsed = time.perf_counter() - started

    assert response.status_code == 200, response.text
    assert response.json()["valid"] is True
    assert response.json()["validation"]["params"]["batch_size"] == 2
    assert elapsed < VALIDATE_BOUND, elapsed


def test_edits_after_warm_scan_still_make_validation_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    root = tmp_path / "datasets"
    dataset = root / "edits"
    img = dataset / "img"
    img.mkdir(parents=True)
    data = _valid_jpeg()
    (img / "a.jpg").write_bytes(data)
    (img / "a.txt").write_text("1girl", encoding="utf-8")
    monkeypatch.setattr(ds, "DATASETS_DIR", root)
    ds._IMAGE_DIM_CACHE.clear()

    assert _quiet_validate(dataset)[0] is True
    first = ds.scan_dataset("edits")
    assert first["validated"] is True
    assert ds.list_images("edits")[0]["width"] == 64

    (img / "a.txt").write_text("1girl, solo, standing", encoding="utf-8")
    caption_status = ds.scan_dataset("edits")
    assert caption_status["validated"] is False
    assert caption_status["validation_stale"] is True
    assert caption_status["validation_stale_reason"] == "changed"

    assert _quiet_validate(dataset)[0] is True
    (img / "a.jpg").write_bytes(data + b"\x00")
    image_status = ds.scan_dataset("edits")
    assert image_status["validated"] is False
    assert image_status["validation_stale"] is True
    assert image_status["validation_stale_reason"] == "changed"
    assert ds.list_images("edits")[0]["size_bytes"] == len(data) + 1


def _live_job(job_id: str = "train-curves") -> jm.Job:
    job = jm.Job(
        id=job_id,
        kind="train",
        label="Sample (character)",
        dataset="sample",
        training_type="character",
        lora_names=["Sample-Anima"],
        command=["python", "train.py"],
        status="running",
        started_at=100.0,
        runs=[
            {
                "name": "Sample-Anima",
                "status": "running",
                "phase": 0,
                "phase_count": 1,
                "step": 5,
                "total": 10,
                "avg_loss": 0.5,
                "updated": 101.0,
                "work_dir": "out/.work/A",
            }
        ],
        loss=[(1, 0.9), (2, 0.8), (3, 0.7)],
        lr=[(1, 1e-4), (2, 2e-4), (3, 3e-4)],
        request={"dataset": "sample", "type": "character", "stages": []},
        chain_id="prep-1",
        chain_stages=["dedupe"],
        chain_index=0,
    )
    return job


def test_jobs_list_default_includes_curves(jobs_env):
    jobs_module, _jobs_dir, client = jobs_env
    job = _live_job()
    jobs_module._JOBS[job.id] = job

    response = client.get("/api/jobs")

    assert response.status_code == 200
    listed = response.json()
    assert len(listed) == 1
    assert listed[0]["loss"] == [[1, 0.9], [2, 0.8], [3, 0.7]]
    assert listed[0]["lr"] == [[1, 0.0001], [2, 0.0002], [3, 0.0003]]
    assert listed[0]["status"] == "running"


def test_jobs_list_include_curves_false_keeps_every_other_field(jobs_env):
    jobs_module, _jobs_dir, client = jobs_env
    job = _live_job()
    job.error = "some late error"
    jobs_module._JOBS[job.id] = job
    full = client.get("/api/jobs").json()[0]

    response = client.get("/api/jobs", params={"include_curves": "false"})

    assert response.status_code == 200
    compact = response.json()[0]
    assert compact["loss"] == []
    assert compact["lr"] == []
    assert {k: v for k, v in compact.items() if k not in ("loss", "lr")} == {
        k: v for k, v in full.items() if k not in ("loss", "lr")
    }
    assert compact["runs"] == full["runs"]
    assert compact["request"] == full["request"]
    assert compact["chain"] == full["chain"]
    assert compact["error"] == "some late error"
    assert compact["event_count"] == full["event_count"]


def test_jobs_list_include_curves_false_shrinks_200_history_rows(jobs_env):
    jobs_module, jobs_dir, client = jobs_env
    for i in range(JOB_COUNT):
        job = jm.Job(
            id=f"train-{i:04d}",
            kind="train",
            label=f"Run {i}",
            dataset="sample",
            training_type="character",
            lora_names=[f"Run-{i}"],
            command=["python", "train.py"],
            status="completed",
            started_at=float(i),
            finished_at=float(i) + 1.0,
            exit_code=0,
            request={"dataset": "sample", "type": "character", "stages": []},
            loss=[(n, 1.0 / (n + 1)) for n in range(CURVE_POINTS)],
            lr=[(n, 1e-4 * ((n % 7) + 1)) for n in range(CURVE_POINTS)],
            runs=[
                {
                    "name": f"Run-{i}",
                    "status": "completed",
                    "phase": 0,
                    "phase_count": 1,
                    "step": 800,
                    "total": 800,
                    "avg_loss": 0.01,
                    "updated": 1.0,
                    "work_dir": "",
                }
            ],
        )
        job_records.write_record(job, jobs_dir)

    started = time.perf_counter()
    jobs_module.load_persisted_jobs()
    load_elapsed = time.perf_counter() - started
    assert load_elapsed < JOBS_LIST_BOUND, load_elapsed

    started = time.perf_counter()
    full = client.get("/api/jobs")
    full_elapsed = time.perf_counter() - started
    started = time.perf_counter()
    compact = client.get("/api/jobs", params={"include_curves": "false"})
    compact_elapsed = time.perf_counter() - started

    assert full.status_code == 200
    assert compact.status_code == 200
    full_jobs = full.json()
    compact_jobs = compact.json()
    assert len(full_jobs) == len(compact_jobs) == JOB_COUNT
    assert all(job["loss"] and job["lr"] for job in full_jobs)
    assert all(job["loss"] == [] and job["lr"] == [] for job in compact_jobs)
    for full_job, compact_job in zip(full_jobs, compact_jobs):
        assert full_job["id"] == compact_job["id"]
        stripped = {k: v for k, v in full_job.items() if k not in ("loss", "lr")}
        assert {
            k: v for k, v in compact_job.items() if k not in ("loss", "lr")
        } == stripped
    assert len(compact.content) * 5 < len(full.content)
    assert full_elapsed < JOBS_LIST_BOUND, full_elapsed
    assert compact_elapsed < JOBS_LIST_BOUND, compact_elapsed
    assert compact_elapsed <= full_elapsed + 1.0
