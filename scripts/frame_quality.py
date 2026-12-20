"""Luminance quality rules for prepared frames (used by unique_frames)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def luma_stats(p: Path) -> tuple[float, float, float, float]:
    """(mean, p10, p50, p90) over a 256px grayscale downsample of *p*."""
    with ImageOps.exif_transpose(Image.open(p)) as im:
        g = np.asarray(im.convert("L").resize((256, 256)), dtype=np.float32)
    m = float(g.mean())
    p10, p50, p90 = (float(v) for v in np.percentile(g, [10, 50, 90]))
    return m, p10, p50, p90


def drop_reason(m: float, p10: float, p50: float, p90: float,
                dark_mean: float, min_contrast: float,
                dim_p50: float, dim_contrast: float) -> str | None:
    """Why a candidate frame is unusable for training, or None if fine."""
    c = p90 - p10
    if m < dark_mean:
        return "dark"
    if c < min_contrast:
        return "flat"
    if p50 < dim_p50 and c < dim_contrast:
        return "dim"
    return None
