"""Backend-owned training presets (0.13).

Presets move from WebView localStorage to <data base>/presets.json:
GET returns the list, PUT replaces it (validated, atomic). The frontend
migrates a localStorage stash once, on first load.
"""

import json

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ANIMA_CONFIG", str(tmp_path / "config.json"))
    from app.backend import main

    return TestClient(main.app)


def _preset(name="my-preset", **overrides):
    base = {
        "name": name,
        "type": "character",
        "advanced": {"batch_size": "4", "rebalance": True},
        "stages": [{"id": 1, "max_steps": "", "learning_rate": ""}],
    }
    base.update(overrides)
    return base


def test_get_without_file_returns_empty(client):
    r = client.get("/api/presets")
    assert r.status_code == 200, r.text
    assert r.json() == {"presets": []}


def test_put_roundtrip_persists(client, tmp_path):
    r = client.put("/api/presets", json={"presets": [_preset()]})
    assert r.status_code == 200, r.text
    assert r.json()["presets"][0]["name"] == "my-preset"
    stored = json.loads((tmp_path / "presets.json").read_text(encoding="utf-8"))
    assert stored["schema_version"] == 1
    assert stored["presets"][0]["type"] == "character"
    # A fresh GET sees it.
    assert client.get("/api/presets").json()["presets"][0]["name"] == "my-preset"


def test_put_replaces_the_whole_list(client):
    client.put(
        "/api/presets",
        json={"presets": [_preset("a"), _preset("b")]},
    )
    r = client.put("/api/presets", json={"presets": [_preset("c")]})
    assert r.status_code == 200, r.text
    assert [p["name"] for p in r.json()["presets"]] == ["c"]


def test_api_shape_stays_presets_only(client, tmp_path):
    r = client.put("/api/presets", json={"presets": [_preset()]})
    assert r.status_code == 200, r.text
    assert set(r.json()) == {"presets"}
    assert set(client.get("/api/presets").json()) == {"presets"}
    stored = json.loads((tmp_path / "presets.json").read_text(encoding="utf-8"))
    assert set(stored) == {"schema_version", "presets"}


def test_legacy_file_without_schema_version_loads(client, tmp_path):
    legacy = {"presets": [_preset("legacy")]}
    (tmp_path / "presets.json").write_text(json.dumps(legacy), encoding="utf-8")
    r = client.get("/api/presets")
    assert r.status_code == 200, r.text
    assert r.json() == {"presets": legacy["presets"]}


def test_unknown_extra_fields_are_ignored_on_read(client, tmp_path):
    stored = {
        "schema_version": 1,
        "presets": [_preset("kept")],
        "future_field": {"not": "understood"},
    }
    (tmp_path / "presets.json").write_text(json.dumps(stored), encoding="utf-8")
    r = client.get("/api/presets")
    assert r.status_code == 200, r.text
    assert r.json() == {"presets": stored["presets"]}


def test_empty_list_is_valid(client):
    # Deleting the last preset must work (no "restore on reload").
    r = client.put("/api/presets", json={"presets": []})
    assert r.status_code == 200, r.text
    assert client.get("/api/presets").json() == {"presets": []}


def test_duplicate_names_are_rejected(client):
    r = client.put(
        "/api/presets", json={"presets": [_preset("dup"), _preset("dup")]}
    )
    assert r.status_code == 400
    assert "duplicate" in r.json()["detail"].lower()


def test_blank_name_is_rejected(client):
    r = client.put("/api/presets", json={"presets": [_preset("   ")]})
    assert r.status_code == 400


def test_bad_shape_is_a_422(client):
    # Missing fields, unknown top-level keys, bad type, non-object items.
    for bad in (
        {"presets": [{"name": "x"}]},  # missing type/advanced/stages
        {"presets": [_preset(runs=[])]},  # the old runs key is gone
        {"presets": [_preset(type="nope")]},
        {"presets": [_preset(extra=1)]},
        {"presets": ["not-an-object"]},
        {"presets": "nope"},
    ):
        r = client.put("/api/presets", json=bad)
        assert r.status_code == 422, bad


def test_corrupt_file_is_tolerated(client, tmp_path):
    (tmp_path / "presets.json").write_text("{oops", encoding="utf-8")
    assert client.get("/api/presets").json() == {"presets": []}


def test_presets_land_next_to_the_config(tmp_path, monkeypatch):
    cfg = tmp_path / "cfg" / "config.json"
    monkeypatch.setenv("ANIMA_CONFIG", str(cfg))
    from app.backend import main, presets

    assert presets.presets_path() == tmp_path / "cfg" / "presets.json"
    client = TestClient(main.app)
    client.put("/api/presets", json={"presets": [_preset()]})
    assert (tmp_path / "cfg" / "presets.json").is_file()
