"""Storage inventory and cleanup (0.12 data safety).

The dataset detail page shows per-area disk usage; cleanup actions run
with explicit confirmation data (counts + bytes) and never touch the
protected result files: final .safetensors, training_config.json and
.validation.json live at out/ root, outside every cleanup target.
"""

import json
import shutil

import pytest
from fastapi import HTTPException

from app.backend import jobs as jm
from app.backend import storage
from app.backend.job_runtime import Job

# Magic sizes so the expected totals are exact.
IMG_JPG = b"a" * 100
IMG_TXT = b"1girl"            # 5
DL_MP4 = b"b" * 500
FINAL = b"c" * 1000           # protected: out/<Name>.safetensors
CFG = b"{}"                   # protected: training_config.json
VAL = b"{}"                   # protected: out/.validation.json
CKPT = b"d" * 300             # out/.work/A/<Name>-step00000400.safetensors
TB = b"e" * 50
FRAME = b"f" * 10
FULLRES = b"g" * 70
TRASH_FILE = b"h" * 20


def _manifest(status: str) -> bytes:
    return json.dumps({"jobId": "Sample-Concept", "status": status}).encode()


@pytest.fixture()
def store(tmp_path, monkeypatch):
    """A fully shaped sample dataset + an empty job registry."""
    from app.backend import config

    root = tmp_path / "datasets"
    monkeypatch.setattr(config, "DATASETS_DIR", root)
    monkeypatch.setattr(jm, "_JOBS", {})
    ds = root / "sample"
    img = ds / "img"
    img.mkdir(parents=True)
    (img / "0001.jpg").write_bytes(IMG_JPG)
    (img / "0001.txt").write_bytes(IMG_TXT)
    dl = ds / "downloads"
    dl.mkdir()
    (dl / "clip.mp4").write_bytes(DL_MP4)
    out = ds / "out"
    out.mkdir()
    (out / "Sample-Concept.safetensors").write_bytes(FINAL)
    (out / "Sample-Concept_training_config.json").write_bytes(CFG)
    (out / ".validation.json").write_bytes(VAL)
    work = out / ".work" / "A"
    work.mkdir(parents=True)
    (work / "Sample-Concept-step00000400.safetensors").write_bytes(CKPT)
    (work / "job_manifest.json").write_bytes(_manifest("completed"))
    (work / ".tb_logs").mkdir()
    (work / ".tb_logs" / "events.out").write_bytes(TB)
    scratch = ds / ".scratch"
    (scratch / "frames").mkdir(parents=True)
    (scratch / "frames" / "f0.jpg").write_bytes(FRAME)
    fullres = scratch / "fullres"
    fullres.mkdir()
    (fullres / "0001.jpg").write_bytes(FULLRES)
    trash = ds / ".trash" / "batch-old"
    trash.mkdir(parents=True)
    (trash / "manifest.json").write_bytes(b"{}")
    (trash / "0001.jpg").write_bytes(TRASH_FILE)
    return root


def test_storage_reports_per_area_usage(store):
    view = storage.dataset_storage("sample")
    areas = view["areas"]
    assert areas["img"] == {"bytes": 105, "files": 2}
    assert areas["downloads"] == {"bytes": 500, "files": 1}
    work_bytes = len(_manifest("completed")) + len(CKPT) + len(TB)
    assert areas["out_work"] == {"bytes": work_bytes, "files": 3}
    assert areas["out_results"] == {"bytes": len(FINAL) + len(CFG) + len(VAL), "files": 3}
    assert areas["scratch"] == {"bytes": len(FRAME) + len(FULLRES), "files": 2}
    assert areas["trash"] == {"bytes": 22, "files": 2}
    assert view["originals"] == {"bytes": len(FULLRES), "files": 1}
    assert view["total_bytes"] == sum(a["bytes"] for a in areas.values() if a)
    assert view["disk_free_bytes"] > 0


def test_storage_missing_areas_are_null(tmp_path, monkeypatch):
    from app.backend import config

    root = tmp_path / "datasets"
    monkeypatch.setattr(config, "DATASETS_DIR", root)
    img = root / "fresh" / "img"
    img.mkdir(parents=True)
    (img / "0001.jpg").write_bytes(IMG_JPG)
    view = storage.dataset_storage("fresh")
    assert view["areas"]["img"] == {"bytes": len(IMG_JPG), "files": 1}
    assert view["areas"]["downloads"] is None
    assert view["areas"]["out_results"] is None
    assert view["areas"]["scratch"] is None
    assert view["originals"] is None


def test_cleanup_plan_downloads_counts_bytes_and_warns_without_img(store):
    plan = storage.cleanup_plan("sample", "downloads")
    assert plan["exists"] is True
    assert plan["files"] == 1
    assert plan["bytes"] == len(DL_MP4)
    assert plan["warnings"] == []  # img/ exists: prep already ran
    assert plan["blocked"] is None


def test_cleanup_plan_downloads_warns_when_prep_has_not_run(tmp_path, monkeypatch):
    from app.backend import config

    root = tmp_path / "datasets"
    monkeypatch.setattr(config, "DATASETS_DIR", root)
    dl = root / "fresh" / "downloads"
    dl.mkdir(parents=True)
    (dl / "clip.mp4").write_bytes(DL_MP4)
    plan = storage.cleanup_plan("fresh", "downloads")
    assert plan["warnings"], "deleting the only source media needs a warning"
    assert "img/" in plan["warnings"][0]


def test_cleanup_plan_scratch_warns_about_fullres(store):
    plan = storage.cleanup_plan("sample", "scratch")
    assert plan["exists"] is True
    assert plan["bytes"] == len(FRAME) + len(FULLRES)
    assert any("fullres" in w for w in plan["warnings"])


def test_cleanup_plan_checkpoints_targets_only_step_files(store):
    plan = storage.cleanup_plan("sample", "checkpoints")
    assert plan["exists"] is True
    assert plan["files"] == 1
    assert plan["bytes"] == len(CKPT)


def test_cleanup_plan_work_reports_finished_state(store):
    plan = storage.cleanup_plan("sample", "work")
    assert plan["exists"] is True
    assert plan["blocked"] is None
    assert plan["runs"][0]["dir"] == ".work/A"
    assert plan["runs"][0]["finished"] is True


def test_cleanup_plan_work_blocked_while_a_run_is_unfinished(tmp_path, monkeypatch):
    from app.backend import config

    root = tmp_path / "datasets"
    monkeypatch.setattr(config, "DATASETS_DIR", root)
    work = root / "sample" / "out" / ".work"
    work.mkdir(parents=True)
    (work / "job_manifest.json").write_bytes(_manifest("running"))
    plan = storage.cleanup_plan("sample", "work")
    assert plan["blocked"] is not None
    with pytest.raises(HTTPException) as exc:
        storage.run_cleanup("sample", "work")
    assert exc.value.status_code == 409


def test_cleanup_plan_all_work_splits_finished_runs(tmp_path, monkeypatch):
    from app.backend import config

    root = tmp_path / "datasets"
    monkeypatch.setattr(config, "DATASETS_DIR", root)
    work = root / "sample" / "out" / ".work"
    a = work / "A"
    b = work / "B"
    a.mkdir(parents=True)
    b.mkdir()
    (a / "job_manifest.json").write_bytes(_manifest("completed"))
    (a / "model-step00000400.safetensors").write_bytes(CKPT)
    (b / "job_manifest.json").write_bytes(_manifest("failed"))
    (b / "junk.bin").write_bytes(FRAME)
    plan = storage.cleanup_plan("sample", "all-work")
    by_dir = {r["dir"]: r for r in plan["runs"]}
    assert by_dir[".work/A"]["finished"] is True
    assert by_dir[".work/B"]["finished"] is False
    # Only the finished run counts toward what cleanup would free
    # (its whole tree: manifest + checkpoint).
    assert plan["bytes"] == len(_manifest("completed")) + len(CKPT)
    assert plan["files"] == 2


def test_run_cleanup_downloads_frees_the_folder(store):
    result = storage.run_cleanup("sample", "downloads")
    assert result == {"target": "downloads", "freed_bytes": len(DL_MP4), "files_removed": 1}
    assert not (store / "sample" / "downloads").exists()
    # The rest of the dataset is untouched.
    assert (store / "sample" / "img" / "0001.jpg").is_file()


def test_run_cleanup_checkpoints_keeps_protected_files(store):
    result = storage.run_cleanup("sample", "checkpoints")
    assert result["freed_bytes"] == len(CKPT)
    assert result["files_removed"] == 1
    out = store / "sample" / "out"
    assert not (out / ".work" / "A" / "Sample-Concept-step00000400.safetensors").exists()
    # Protected: final model, training config, validation marker.
    assert (out / "Sample-Concept.safetensors").read_bytes() == FINAL
    assert (out / "Sample-Concept_training_config.json").is_file()
    assert (out / ".validation.json").is_file()


def test_run_cleanup_work_removes_the_finished_tree(store):
    result = storage.run_cleanup("sample", "work")
    assert result["freed_bytes"] > 0
    assert not (store / "sample" / "out" / ".work").exists()
    out = store / "sample" / "out"
    assert (out / "Sample-Concept.safetensors").read_bytes() == FINAL
    assert (out / "Sample-Concept_training_config.json").is_file()
    assert (out / ".validation.json").is_file()


def test_run_cleanup_all_work_keeps_unfinished_runs(tmp_path, monkeypatch):
    from app.backend import config

    root = tmp_path / "datasets"
    monkeypatch.setattr(config, "DATASETS_DIR", root)
    work = root / "sample" / "out" / ".work"
    a = work / "A"
    b = work / "B"
    a.mkdir(parents=True)
    b.mkdir()
    (a / "job_manifest.json").write_bytes(_manifest("completed"))
    (a / "model-step00000400.safetensors").write_bytes(CKPT)
    (b / "job_manifest.json").write_bytes(_manifest("failed"))
    result = storage.run_cleanup("sample", "all-work")
    assert not a.exists()
    assert b.exists()  # the failed run stays for inspection
    assert result["freed_bytes"] == len(_manifest("completed")) + len(CKPT)


def test_cleanup_unknown_target_is_a_400(store):
    with pytest.raises(HTTPException) as exc:
        storage.cleanup_plan("sample", "nope")
    assert exc.value.status_code == 400
    with pytest.raises(HTTPException) as exc:
        storage.run_cleanup("sample", "nope")
    assert exc.value.status_code == 400


def test_cleanup_missing_target_is_a_404(store):
    shutil.rmtree(store / "sample" / ".scratch")
    with pytest.raises(HTTPException) as exc:
        storage.run_cleanup("sample", "scratch")
    assert exc.value.status_code == 404


def test_cleanup_blocked_while_a_job_references_the_dataset(store):
    job = Job(
        id="train-x",
        kind="train",
        label="x",
        dataset="sample",
        training_type="",
        lora_names=[],
        command=[],
        status="running",
    )
    jm._JOBS[job.id] = job
    try:
        plan = storage.cleanup_plan("sample", "checkpoints")
        assert plan["blocked"] is not None
        with pytest.raises(HTTPException) as exc:
            storage.run_cleanup("sample", "checkpoints")
        assert exc.value.status_code == 409
    finally:
        jm._JOBS.pop(job.id, None)


# ── Route level ───────────────────────────────────────────────────────────


@pytest.fixture()
def client(store):
    from app.backend import main
    from fastapi.testclient import TestClient

    return TestClient(main.app)


def test_storage_route(client):
    r = client.get("/api/datasets/sample/storage")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["areas"]["img"]["files"] == 2
    assert body["disk_free_bytes"] > 0


def test_storage_route_unknown_dataset_404(client):
    assert client.get("/api/datasets/nope/storage").status_code == 404


def test_cleanup_plan_route(client):
    r = client.get("/api/datasets/sample/cleanup-plan", params={"target": "downloads"})
    assert r.status_code == 200, r.text
    assert r.json()["files"] == 1


def test_cleanup_plan_route_bad_target_400(client):
    r = client.get("/api/datasets/sample/cleanup-plan", params={"target": "nope"})
    assert r.status_code == 400


def test_cleanup_route_runs_and_reports_freed_bytes(client):
    r = client.post("/api/datasets/sample/cleanup", json={"target": "downloads"})
    assert r.status_code == 200, r.text
    assert r.json()["freed_bytes"] == len(DL_MP4)


def test_cleanup_route_rejects_unknown_target_with_422(client):
    r = client.post("/api/datasets/sample/cleanup", json={"target": "nope"})
    assert r.status_code == 422