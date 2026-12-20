"""Prep safety (0.12): the app's dedupe stage is trash-backed, the UI
gets confirmation data before it runs (dedupe-plan), and a crop sweep
can be undone (restore-originals)."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.backend import jobs as jm
from app.backend.job_runtime import Job
from app.backend.routers.prep import _stage_command
from app.backend.schemas import PrepRequest


@pytest.fixture()
def store(tmp_path, monkeypatch):
    from app.backend import config, datasets as ds_mod

    root = tmp_path / "datasets"
    monkeypatch.setattr(config, "DATASETS_DIR", root)
    monkeypatch.setattr(ds_mod, "DATASETS_DIR", root)
    monkeypatch.setattr(jm, "_JOBS", {})
    return root


# ── Stage command ─────────────────────────────────────────────────────────


def test_dedupe_stage_always_uses_trash(tmp_path):
    """The app never unlinks duplicates: apply mode moves them to the
    dataset .trash, and even a dry run reports the trash behaviour so
    what it says matches what apply does."""
    ds = tmp_path / "sample"
    ds.mkdir()
    req_apply = PrepRequest(dataset="sample", stages=["dedupe"], dedupe_apply=True)
    cmd = _stage_command(req_apply, ds, "dedupe")
    assert cmd[2] == str(ds / "downloads")
    assert "--apply" in cmd
    assert "--trash" in cmd
    assert cmd[cmd.index("--trash-dir") + 1] == str(ds / ".trash")

    req_dry = PrepRequest(dataset="sample", stages=["dedupe"], dedupe_apply=False)
    cmd = _stage_command(req_dry, ds, "dedupe")
    assert "--apply" not in cmd
    assert "--trash" in cmd


# ── Dedupe plan ───────────────────────────────────────────────────────────


def _dup_pair(directory):
    """One duplicate group: a full PNG plus a downscaled copy."""
    xx, yy = np.meshgrid(np.arange(256), np.arange(256))
    arr = np.zeros((256, 256, 3), dtype=np.uint8)
    arr[..., 0] = (xx * 255 // 256).astype(np.uint8)
    arr[..., 1] = (yy * 255 // 256).astype(np.uint8)
    arr[..., 2] = 128
    full = directory / "full.png"
    Image.fromarray(arr, "RGB").save(full)
    drop = directory / "drop.png"
    Image.fromarray(arr, "RGB").resize((128, 128), Image.LANCZOS).save(drop)
    return full, drop


def test_dedupe_plan_counts_drops_and_bytes(store):
    scan = store / "sample" / "downloads"
    scan.mkdir(parents=True)
    full, drop = _dup_pair(scan)
    r = TestClient(_app()).get("/api/datasets/sample/dedupe-plan", params={"target": "downloads"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["drops"] == 1
    assert body["bytes"] == drop.stat().st_size
    assert body["trash_dir"].endswith(".trash")
    # The plan is read-only: nothing moved yet.
    assert full.exists() and drop.exists()


def _app():
    from app.backend import main

    return main.app


def test_dedupe_plan_validates_target_and_existence(store):
    client = TestClient(_app())
    (store / "sample" / "img").mkdir(parents=True)
    r = client.get("/api/datasets/sample/dedupe-plan", params={"target": "nope"})
    assert r.status_code == 400
    r = client.get("/api/datasets/sample/dedupe-plan", params={"target": "downloads"})
    assert r.status_code == 404  # downloads/ not there
    assert client.get("/api/datasets/other/dedupe-plan?target=img").status_code == 404


# ── Restore originals ─────────────────────────────────────────────────────


def _swept_dataset(root, name="sample"):
    """img/ with crops + .scratch/fullres originals (post crop-sweep)."""
    ds = root / name
    img = ds / "img"
    fullres = ds / ".scratch" / "fullres"
    img.mkdir(parents=True)
    fullres.mkdir(parents=True)
    for n in ("0001", "0002"):
        Image.new("RGB", (64, 64), (n == "0001") * 200).save(img / f"{n}.jpg")
        Image.new("RGB", (128, 96), (99, 99, 99)).save(fullres / f"{n}.jpg")
    return ds, img, fullres


def test_restore_originals_route(store):
    ds, img, fullres = _swept_dataset(store)
    r = TestClient(_app()).post("/api/datasets/sample/restore-originals")
    assert r.status_code == 200, r.text
    assert r.json() == {"restored": 2, "trashed": 2}
    # Originals back in img/, replaced crops restorable from .trash.
    assert Image.open(img / "0001.jpg").size == (128, 96)
    assert not fullres.exists()
    batches = list((ds / ".trash").glob("batch-*"))
    assert len(batches) == 1
    manifest = json.loads((batches[0] / "manifest.json").read_text(encoding="utf-8"))
    assert sorted(e["rel"] for e in manifest["entries"]) == [
        "img/0001.jpg",
        "img/0002.jpg",
    ]


def test_restore_originals_without_originals_400(store):
    (store / "sample" / "img").mkdir(parents=True)
    r = TestClient(_app()).post("/api/datasets/sample/restore-originals")
    assert r.status_code == 400
    assert "no originals" in r.json()["detail"].lower()


def test_restore_originals_blocked_while_a_job_runs(store):
    _swept_dataset(store)
    job = Job(
        id="prep-1", kind="prep", label="x", dataset="sample",
        training_type="", lora_names=[], command=[], status="running",
    )
    jm._JOBS[job.id] = job
    try:
        r = TestClient(_app()).post("/api/datasets/sample/restore-originals")
        assert r.status_code == 409
        # Nothing moved.
        assert (store / "sample" / ".scratch" / "fullres" / "0001.jpg").is_file()
    finally:
        jm._JOBS.pop(job.id, None)


def test_restore_originals_unknown_dataset_404(store):
    assert TestClient(_app()).post(
        "/api/datasets/nope/restore-originals"
    ).status_code == 404