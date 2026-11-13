"""tqdm progress patching in scripts/train.py.

The patch must hold on kohya's own module binding (train_network.tqdm,
resolved at train_network import time via `from tqdm import tqdm`), not
on the tqdm module imported earlier, so it works regardless of import
order. The step callback must only fire for the main "steps" bar -
kohya also creates validation bars that would otherwise pollute the
step count.
"""

import sys
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SD_SCRIPTS = str(PROJECT_ROOT / "sd-scripts")
if SD_SCRIPTS not in sys.path:
    sys.path.insert(0, SD_SCRIPTS)

# Import kohya BEFORE any install call: worst-case import order.
import train_network  # noqa: E402

import scripts.train as train  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_tqdm():
    yield
    train._uninstall_progress_tracking()
    train._TqdmProgressWrapper.set_callbacks([], None)


def test_install_patches_kohya_module_binding():
    train._install_progress_tracking()
    assert train_network.tqdm is train._TqdmProgressWrapper
    import tqdm as tqdm_module

    assert tqdm_module.tqdm is train._TqdmProgressWrapper


def test_uninstall_restores_original_binding():
    import tqdm as tqdm_module

    original = tqdm_module.tqdm
    assert train_network.tqdm is original  # not patched yet

    train._install_progress_tracking()
    train._uninstall_progress_tracking()

    assert tqdm_module.tqdm is original
    assert train_network.tqdm is original


def test_step_callbacks_fire_only_for_main_bar():
    train._install_progress_tracking()
    calls: list[tuple[int, Any]] = []
    train._TqdmProgressWrapper.set_callbacks(
        [lambda step, bar: calls.append((step, bar))], None
    )

    # Validation bars must not advance the step count.
    for desc in ("validation steps", "epoch validation steps"):
        bar = train_network.tqdm(total=4, desc=desc)
        for _ in range(3):
            bar.update()
        bar.close()
    assert calls == []

    # The main bar drives the step callback with per-bar step counts.
    main_bar = train_network.tqdm(total=100, desc="steps")
    main_bar.update()
    main_bar.update()
    main_bar.close()

    assert [step for step, _ in calls] == [1, 2]


def test_cancel_file_raises_keyboard_interrupt(tmp_path: Path):
    train._install_progress_tracking()
    cancel = tmp_path / "job.cancel"
    train._TqdmProgressWrapper.set_callbacks([], cancel)

    bar = train_network.tqdm(total=10, desc="steps")
    cancel.write_text("")
    with pytest.raises(KeyboardInterrupt):
        bar.update()
    bar.close()
