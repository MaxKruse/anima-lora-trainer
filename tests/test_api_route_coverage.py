"""Backend API route inventory and test-coverage audit (0.15).

Enumerates every registered /api route (method + path template) on the
real FastAPI app and compares it with the explicit inventory below, so a
new route without an inventory entry fails here. Each route also maps to
the test file(s) that cover it; every mapped file must exist and mention
the route's literal path fragments (dynamic parameters are split out, so
concrete test URLs such as /api/datasets/sample/validate still match the
template).
"""

import re
from pathlib import Path

from app.backend import main

TESTS = Path(__file__).resolve().parent

EXPECTED_ROUTES: dict[tuple[str, str], tuple[str, ...]] = {
    ("GET", "/api/health"): (
        "test_backend_health.py",
        "test_clean_vm_workflow.py",
    ),
    ("GET", "/api/capabilities"): ("test_backend_capabilities.py",),
    ("GET", "/api/datasets"): (
        "test_backend_datasets.py",
        "test_clean_vm_workflow.py",
        "test_upgrade_compat.py",
    ),
    ("POST", "/api/datasets"): ("test_backend_datasets.py",),
    ("GET", "/api/datasets/{name}"): (
        "test_backend_datasets.py",
        "test_paths.py",
    ),
    ("GET", "/api/datasets/{name}/images"): ("test_paths.py",),
    ("GET", "/api/datasets/{name}/file"): ("test_backend_api_e2e.py",),
    ("GET", "/api/datasets/{name}/caption"): ("test_paths.py",),
    ("POST", "/api/datasets/{name}/caption"): (
        "test_paths.py",
        "test_backend_api_e2e.py",
    ),
    ("POST", "/api/datasets/{name}/validate"): (
        "test_backend_datasets.py",
        "test_paths.py",
        "test_backend_api_e2e.py",
        "test_backend_restart.py",
        "test_performance.py",
        "test_clean_vm_workflow.py",
    ),
    ("GET", "/api/datasets/{name}/storage"): (
        "test_backend_storage.py",
        "test_paths.py",
    ),
    ("GET", "/api/datasets/{name}/cleanup-plan"): ("test_backend_storage.py",),
    ("POST", "/api/datasets/{name}/cleanup"): ("test_backend_storage.py",),
    ("GET", "/api/datasets/{name}/delete-plan"): (
        "test_backend_dataset_delete.py",
    ),
    ("DELETE", "/api/datasets/{name}"): (
        "test_backend_dataset_delete.py",
        "test_clean_vm_workflow.py",
    ),
    ("GET", "/api/datasets/{name}/dedupe-plan"): (
        "test_backend_prep_safety.py",
    ),
    ("POST", "/api/datasets/{name}/restore-originals"): (
        "test_backend_prep_safety.py",
    ),
    ("POST", "/api/datasets/{name}/open"): ("test_backend_api_e2e.py",),
    ("GET", "/api/defaults"): ("test_backend_api_e2e.py",),
    ("POST", "/api/train"): (
        "test_backend_api_e2e.py",
        "test_backend_retry.py",
        "test_backend_restart.py",
        "test_clean_vm_workflow.py",
    ),
    ("POST", "/api/jobs/{job_id}/retry-lower"): ("test_backend_retry.py",),
    ("POST", "/api/prep"): (
        "test_backend_capabilities.py",
        "test_backend_api_e2e.py",
    ),
    ("POST", "/api/download"): (
        "test_backend_capabilities.py",
        "test_paths.py",
    ),
    ("GET", "/api/jobs"): (
        "test_backend_api_e2e.py",
        "test_performance.py",
        "test_backend_restart.py",
        "test_clean_vm_workflow.py",
    ),
    ("GET", "/api/jobs/{job_id}/log"): (
        "test_backend_job_logs.py",
        "test_backend_sse.py",
        "test_backend_restart.py",
        "test_clean_vm_workflow.py",
    ),
    ("POST", "/api/jobs/{job_id}/cancel"): (
        "test_backend_api_e2e.py",
        "test_backend_models.py",
    ),
    ("GET", "/api/jobs/{job_id}/stream"): (
        "test_backend_sse.py",
        "test_backend_api_e2e.py",
    ),
    ("GET", "/api/preflight"): (
        "test_backend_preflight.py",
        "test_clean_vm_workflow.py",
    ),
    ("GET", "/api/about"): (
        "test_backend_about.py",
        "test_licensing.py",
    ),
    ("GET", "/api/update-check"): ("test_backend_update_check.py",),
    ("POST", "/api/open-url"): ("test_backend_update_check.py",),
    ("GET", "/api/settings"): (
        "test_backend_settings_api.py",
        "test_backend_restart.py",
        "test_upgrade_compat.py",
    ),
    ("PUT", "/api/settings"): (
        "test_backend_settings_api.py",
        "test_backend_restart.py",
        "test_clean_vm_workflow.py",
        "test_upgrade_compat.py",
    ),
    ("GET", "/api/models"): (
        "test_backend_models.py",
        "test_upgrade_compat.py",
    ),
    ("GET", "/api/models/hub"): ("test_backend_models.py",),
    ("POST", "/api/models/download"): ("test_backend_models.py",),
    ("GET", "/api/presets"): (
        "test_backend_presets.py",
        "test_backend_restart.py",
        "test_clean_vm_workflow.py",
        "test_upgrade_compat.py",
    ),
    ("PUT", "/api/presets"): (
        "test_backend_presets.py",
        "test_backend_restart.py",
        "test_clean_vm_workflow.py",
    ),
    ("POST", "/api/diagnostics/export"): (
        "test_backend_diagnostics.py",
        "test_clean_vm_workflow.py",
        "test_upgrade_compat.py",
    ),
}


def _walk_route_entries(routes):
    """Yield (path, methods) for every leaf route, expanding the lazily
    included routers newer FastAPI versions keep in app.routes."""
    for route in routes:
        expand = getattr(route, "effective_route_contexts", None)
        if callable(expand):
            yield from _walk_route_entries(expand())
            continue
        methods = getattr(route, "methods", None)
        path = getattr(route, "path", None)
        if methods and isinstance(path, str):
            yield path, methods


def actual_api_routes() -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for path, methods in _walk_route_entries(main.app.routes):
        if not path.startswith("/api"):
            continue
        for method in methods:
            if method not in ("HEAD", "OPTIONS"):
                found.add((method, path))
    return found


def _literal_fragments(path: str) -> list[str]:
    return [part for part in re.split(r"\{[^}]+\}", path) if part not in ("", "/")]


def test_every_api_route_has_an_inventory_entry():
    actual = actual_api_routes()
    missing = sorted(actual - set(EXPECTED_ROUTES))
    stale = sorted(set(EXPECTED_ROUTES) - actual)
    assert not missing, f"routes without inventory entries: {missing}"
    assert not stale, f"inventory entries without routes: {stale}"


def test_every_route_maps_to_covering_test_files():
    problems: list[str] = []
    for (method, path), files in EXPECTED_ROUTES.items():
        fragments = _literal_fragments(path)
        assert fragments, path
        for filename in files:
            test_file = TESTS / filename
            if not test_file.is_file():
                problems.append(f"{method} {path}: missing file {filename}")
                continue
            text = test_file.read_text(encoding="utf-8")
            absent = [fragment for fragment in fragments if fragment not in text]
            if absent:
                problems.append(
                    f"{method} {path}: {filename} does not reference {absent}"
                )
    assert not problems, "\n".join(problems)
