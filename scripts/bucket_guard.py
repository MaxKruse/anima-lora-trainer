"""Bucket-size guard for Anima training images.

The generated dataset.toml trains with enable_bucket,
bucket_no_upscale=True, resolution 768 and 16 px steps
(scripts/dataset_toml.py). kohya's BucketManager.select_bucket derives a
bucket from each image's pixel size. Anima's DiT positional embeddings cap
each bucket side at MAX_BUCKET_SIDE; a side below one step rounds to a
zero-width bucket. Both crash training.

The mirror below is intentionally dependency-free so validation can check
every image without importing torch; tests compare it with the real kohya
BucketManager.
"""

import math

from scripts.constants import BUCKET_RESOLUTION, BUCKET_RESO_STEPS


def _round_to_steps(value: float, reso_steps: int) -> int:
    rounded = int(value + 0.5)
    return rounded - rounded % reso_steps


def bucket_resolution(
    width: int,
    height: int,
    resolution: int = BUCKET_RESOLUTION,
    reso_steps: int = BUCKET_RESO_STEPS,
) -> tuple[int, int] | None:
    """Return the bucket kohya assigns with bucket_no_upscale=True.

    Returns None where kohya raises: an extreme ratio rounds an intermediate
    size to 0 and the branch-selection division by zero fails.
    """
    if width <= 0 or height <= 0:
        return None
    aspect_ratio = width / height
    max_area = resolution * resolution
    if width * height > max_area:
        resized_width = math.sqrt(max_area * aspect_ratio)
        resized_height = max_area / resized_width
        b_width_rounded = _round_to_steps(resized_width, reso_steps)
        b_height_in_wr = _round_to_steps(b_width_rounded / aspect_ratio, reso_steps)
        b_height_rounded = _round_to_steps(resized_height, reso_steps)
        b_width_in_hr = _round_to_steps(b_height_rounded * aspect_ratio, reso_steps)
        if b_height_in_wr == 0 or b_height_rounded == 0:
            return None
        ar_width_rounded = b_width_rounded / b_height_in_wr
        ar_height_rounded = b_width_in_hr / b_height_rounded
        if abs(ar_width_rounded - aspect_ratio) < abs(ar_height_rounded - aspect_ratio):
            resized_size = (b_width_rounded, int(b_width_rounded / aspect_ratio + 0.5))
        else:
            resized_size = (
                int(b_height_rounded * aspect_ratio + 0.5),
                b_height_rounded,
            )
    else:
        resized_size = (width, height)
    bucket = (
        resized_size[0] - resized_size[0] % reso_steps,
        resized_size[1] - resized_size[1] % reso_steps,
    )
    # kohya divides by the bucket height when computing the aspect error.
    if bucket[1] == 0:
        return None
    return bucket
