"""Multi-phase TensorBoard event parsing.

Kohya logs each phase to its own dir (phase 1, phase 2, ...) and step
numbers restart at 1 per phase, so the chart must parse every phase dir
and offset its steps onto the overall step axis.
"""

import time
from pathlib import Path

import pytest
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from scripts.training_chart import (
    parse_multi_phase_events,
    parse_tensorboard_events,
)


def _write_events(dir_path: Path, loss_points: list[tuple[int, float]],
                  lr_points: list[tuple[int, float]] | None = None) -> Path:
    """Write a tfevents file with scalar points into *dir_path*."""
    dir_path.mkdir(parents=True, exist_ok=True)
    writer = EventFileWriter(str(dir_path))
    now = time.time()
    for step, value in loss_points:
        summary = Summary()
        summary.value.add().tag = "loss/average"
        summary.value[0].simple_value = value
        writer.add_event(Event(step=step, wall_time=now, summary=summary))
    for step, value in (lr_points or []):
        summary = Summary()
        summary.value.add().tag = "lr/model"
        summary.value[0].simple_value = value
        writer.add_event(Event(step=step, wall_time=now, summary=summary))
    writer.close()
    return dir_path


class TestParseSinglePhase:
    def test_parses_loss_and_lr(self, tmp_path: Path):
        _write_events(
            tmp_path,
            loss_points=[(1, 0.9), (2, 0.8), (3, 0.7)],
            lr_points=[(1, 0.2), (2, 0.15), (3, 0.1)],
        )
        steps, loss, lr = parse_tensorboard_events(tmp_path)
        assert steps == [1, 2, 3]
        assert loss == pytest.approx([0.9, 0.8, 0.7])
        assert lr == pytest.approx([0.2, 0.15, 0.1])

    def test_missing_dir_returns_empty(self, tmp_path: Path):
        assert parse_tensorboard_events(tmp_path / "nope") == ([], [], [])


class TestStepOffset:
    def test_offset_shifts_steps(self, tmp_path: Path):
        _write_events(tmp_path, loss_points=[(1, 0.9), (2, 0.8)])
        steps, loss, _lr = parse_tensorboard_events(tmp_path, step_offset=400)
        assert steps == [401, 402]
        assert loss == pytest.approx([0.9, 0.8])

    def test_offset_shifts_lr_lookup(self, tmp_path: Path):
        _write_events(
            tmp_path,
            loss_points=[(1, 0.9)],
            lr_points=[(1, 0.04)],
        )
        _, _, lr = parse_tensorboard_events(tmp_path, step_offset=400)
        assert lr == pytest.approx([0.04])


class TestParseMultiPhase:
    def test_merges_phases_on_overall_axis(self, tmp_path: Path):
        phase1 = _write_events(
            tmp_path / "phase1",
            loss_points=[(1, 0.9), (2, 0.8)],
            lr_points=[(1, 0.2), (2, 0.18)],
        )
        phase2 = _write_events(
            tmp_path / "phase2",
            loss_points=[(1, 0.4), (2, 0.3)],
            lr_points=[(1, 0.04), (2, 0.02)],
        )
        steps, loss, lr = parse_multi_phase_events([
            (phase1, 0),
            (phase2, 400),
        ])
        assert steps == [1, 2, 401, 402]
        assert loss == pytest.approx([0.9, 0.8, 0.4, 0.3])
        assert lr == pytest.approx([0.2, 0.18, 0.04, 0.02])

    def test_sorts_interleaved_steps(self, tmp_path: Path):
        phase1 = _write_events(tmp_path / "phase1", loss_points=[(5, 0.5), (1, 0.9)])
        phase2 = _write_events(tmp_path / "phase2", loss_points=[(2, 0.4)])
        steps, loss, _ = parse_multi_phase_events([
            (phase1, 0),
            (phase2, 10),
        ])
        assert steps == [1, 5, 12]
        assert loss == pytest.approx([0.9, 0.5, 0.4])

    def test_skips_missing_dirs(self, tmp_path: Path):
        phase2 = _write_events(tmp_path / "phase2", loss_points=[(1, 0.4)])
        steps, loss, _ = parse_multi_phase_events([
            (tmp_path / "phase1", 0),  # never trained
            (phase2, 400),
        ])
        assert steps == [401]
        assert loss == pytest.approx([0.4])

    def test_empty_phase_list(self, tmp_path: Path):
        assert parse_multi_phase_events([]) == ([], [], [])
