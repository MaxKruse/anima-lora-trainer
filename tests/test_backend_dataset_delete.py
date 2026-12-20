"""Dataset deletion (0.12 data safety).

DELETE /api/datasets/<name> requires the typed name, refuses while a
job references the dataset, moves the whole folder into the datasets
root's .trash batch (restorable), and drops the stale job records and
the last-dataset UI hint that referenced it.
"""

import json

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.backend import dataset_delete
from app.backend import jobs as jm
from app.backend.job_runtime import Job

FINAL = b"c" * 1000


def _terminal_job(job_id: str, dataset: str) -> Job:
    return Job(
        id=job_id,
        kind="train",
        label=job_id,
        dataset=dataset,
        training_type="character",
        lora_names=[],
        command=[],
        status="completed",
        finished_at=1.0,
    )


@pytest.fixture()
def store(tmp_path, monkeypatch):
    from app.backend import config, datasets as ds_mod

    root = tmp_path / "datasets"
    monkeypatch.setattr(config, "DATASETS_DIR", root)
    # datasets.py binds DATASETS_DIR at import; list_datasets reads its own.
    monkeypatch.setattr(ds_mod, "DATASETS_DIR", root)
    monkeypatch.setattr(jm, "_JOBS", {})
    ds = root / "sample"
    img = ds / "img"
    img.mkdir(parents=True)
    (img / "0001.jpg").write_bytes(b"a" * 100)
    out = ds / "out"
    out.mkdir()
    (out / "Sample-Concept.safetensors").write_bytes(FINAL)
    (out / ".validation.json").write_bytes(b"{}")
    return root


def test_delete_plan_lists_what_will_be_freed(store):
    jm._JOBS["train-1"] = _terminal_job("train-1", "sample")
    jm._JOBS["train-2"] = _terminal_job("train-2", "other")
    plan = dataset_delete.delete_plan("sample")
    assert plan["name"] == "sample"
    assert plan["bytes"] == 100 + len(FINAL) + 2  # img + final + marker
    assert plan["jobs"] == 1  # only records referencing this dataset
    assert plan["blocked"] is None
    assert plan["trash_dir"].endswith(".trash")


def test_delete_plan_blocked_while_a_job_runs(store):
    jm._JOBS["train-1"] = Job(
        id="train-1", kind="train", label="x", dataset="sample",
        training_type="", lora_names=[], command=[], status="running",
    )
    plan = dataset_delete.delete_plan("sample")
    assert plan["blocked"] is not None


def test_delete_requires_the_typed_name(store):
    with pytest.raises(HTTPException) as exc:
        dataset_delete.delete_dataset("sample", "wrong-name")
    assert exc.value.status_code == 400
    assert (store / "sample").is_dir()  # untouched


def test_delete_moves_the_folder_into_a_trash_batch(store):
    result = dataset_delete.delete_dataset("sample", "sample")
    assert result["deleted"] == "sample"
    assert result["bytes"] == 100 + len(FINAL) + 2
    assert not (store / "sample").exists()
    trash = store / ".trash"
    batches = [p for p in trash.glob("batch-*") if p.is_dir()]
    assert len(batches) == 1
    # The whole dataset folder sits in the batch under its own name.
    assert (batches[0] / "sample" / "img" / "0001.jpg").is_file()
    manifest = json.loads((batches[0] / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["base"] == "."  # base = the datasets root
    assert [e["rel"] for e in manifest["entries"]] == ["sample"]


def test_delete_refuses_while_a_job_references_the_dataset(store):
    jm._JOBS["train-1"] = Job(
        id="train-1", kind="train", label="x", dataset="sample",
        training_type="", lora_names=[], command=[], status="running",
    )
    with pytest.raises(HTTPException) as exc:
        dataset_delete.delete_dataset("sample", "sample")
    assert exc.value.status_code == 409
    assert (store / "sample").is_dir()


def test_delete_purges_only_this_datasets_job_records(store):
    jm._JOBS["train-1"] = _terminal_job("train-1", "sample")
    jm._JOBS["prep-2"] = _terminal_job("prep-2", "sample")
    jm._JOBS["train-3"] = _terminal_job("train-3", "other")
    result = dataset_delete.delete_dataset("sample", "sample")
    assert result["jobs_removed"] == 2
    assert set(jm._JOBS) == {"train-3"}


def test_delete_unknown_dataset_404(store):
    with pytest.raises(HTTPException) as exc:
        dataset_delete.delete_dataset("nope", "nope")
    assert exc.value.status_code == 404


def test_deleted_dataset_leaves_the_listing(store):
    from app.backend import datasets as ds_mod

    dataset_delete.delete_dataset("sample", "sample")
    names = [d["name"] for d in ds_mod.list_datasets()]
    assert "sample" not in names
    assert ".trash" not in names  # the trash never shows as a dataset


def test_delete_clears_the_last_dataset_setting(store, tmp_path, monkeypatch):
    cfg = tmp_path / "config.json"
    cfg.write_text(
        json.dumps({"schema_version": 1, "ui": {"last_dataset": "sample"}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("ANIMA_CONFIG", str(cfg))
    dataset_delete.delete_dataset("sample", "sample")
    raw = json.loads(cfg.read_text(encoding="utf-8"))
    assert raw["ui"]["last_dataset"] is None


# ── Route level ───────────────────────────────────────────────────────────


@pytest.fixture()
def client(store):
    from app.backend import main

    return TestClient(main.app)


def test_delete_plan_route(client):
    r = client.get("/api/datasets/sample/delete-plan")
    assert r.status_code == 200, r.text
    assert r.json()["name"] == "sample"


def test_delete_plan_route_unknown_dataset_404(client):
    assert client.get("/api/datasets/nope/delete-plan").status_code == 404


def test_delete_route_requires_a_body(client):
    r = client.request("DELETE", "/api/datasets/sample")
    assert r.status_code == 422


def test_delete_route_with_wrong_name_400(client):
    r = client.request("DELETE", "/api/datasets/sample", json={"confirm_name": "x"})
    assert r.status_code == 400


def test_delete_route_happy_path(client, store):
    r = client.request("DELETE", "/api/datasets/sample", json={"confirm_name": "sample"})
    assert r.status_code == 200, r.text
    assert r.json()["deleted"] == "sample"
    assert not (store / "sample").exists()