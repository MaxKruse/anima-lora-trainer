"""Parse model download progress lines (0.15 UX polish).

The downloader prints `[models] <label> <done>/<total> (<speed>/s, <pct>%)`
(and the no-total variant) every couple of seconds; the job manager turns
those lines into the live `progress` field the Jobs page renders.
"""

from app.backend import base_models, model_download
from app.backend.job_progress import parse_model_progress


def test_parses_the_exact_progress_line_with_total():
    spec = base_models.by_key("diffusion_model")
    line = model_download._progress_line(
        spec, 1024**2, 10 * 1024**2, 512 * 1024
    )
    assert line == "[models] Diffusion model 1.0 MB/10.0 MB (512 KB/s, 10%)"
    assert parse_model_progress(line) == {
        "label": "Diffusion model",
        "done_bytes": 1024**2,
        "total_bytes": 10 * 1024**2,
        "speed_bytes_per_s": float(512 * 1024),
        "percent": 10,
    }


def test_parses_the_exact_progress_line_without_total():
    spec = base_models.by_key("vae")
    line = model_download._progress_line(spec, 1024**2, None, 2 * 1024**2)
    assert line == "[models] VAE 1.0 MB (2.0 MB/s)"
    assert parse_model_progress(line) == {
        "label": "VAE",
        "done_bytes": 1024**2,
        "total_bytes": None,
        "speed_bytes_per_s": float(2 * 1024**2),
        "percent": None,
    }


def test_parses_gb_sizes_and_rounds_the_percent():
    spec = base_models.by_key("text_encoder")
    line = model_download._progress_line(
        spec, 3 * 1024**3, 4 * 1024**3, 150 * 1024**2
    )
    assert line == "[models] Text encoder 3.0 GB/4.0 GB (150.0 MB/s, 75%)"
    parsed = parse_model_progress(line)
    assert parsed is not None
    assert parsed["label"] == "Text encoder"
    assert parsed["done_bytes"] == 3 * 1024**3
    assert parsed["total_bytes"] == 4 * 1024**3
    assert parsed["speed_bytes_per_s"] == float(150 * 1024**2)
    assert parsed["percent"] == 75


def test_labels_may_contain_spaces():
    parsed = parse_model_progress(
        "[models] Diffusion model 500 KB/1.0 GB (100 KB/s, 0%)"
    )
    assert parsed == {
        "label": "Diffusion model",
        "done_bytes": 500 * 1024,
        "total_bytes": 1024**3,
        "speed_bytes_per_s": float(100 * 1024),
        "percent": 0,
    }


def test_final_done_line_completes_the_progress():
    parsed = parse_model_progress("[models] VAE: done (1.5 GB)")
    assert parsed == {
        "label": "VAE",
        "done_bytes": int(round(1.5 * 1024**3)),
        "total_bytes": int(round(1.5 * 1024**3)),
        "speed_bytes_per_s": None,
        "percent": 100,
    }


def test_skipped_line_completes_the_progress():
    parsed = parse_model_progress(
        "[models] Text encoder: already present (1.0 GB) - skipped"
    )
    assert parsed == {
        "label": "Text encoder",
        "done_bytes": 1024**3,
        "total_bytes": 1024**3,
        "speed_bytes_per_s": None,
        "percent": 100,
    }


def test_ignores_non_progress_lines():
    ignored = [
        "",
        "plain job log line",
        "[models] warning: hub metadata unavailable - downloads will not be hash-verified",
        "[models] cancel requested - partial download removed",
        "[models] VAE: size mismatch (have 1.0 MB, expected 2.0 GB) - re-downloading",
        "[models] VAE: done",
        "[models] VAE 1.0 MB/10.0 MB (fast)",
        "[models] VAE 1.0 MB/10.0 MB (512 KB/s, 10%) trailing",
    ]
    for line in ignored:
        assert parse_model_progress(line) is None, line
