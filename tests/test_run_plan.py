"""Run plans (--run-plan): user-defined A/B/C... comparison runs.

A plan is a list of per-run overrides (optimizer, scheduler, step budget,
LR, concept strategy) that scripts/train.py executes sequentially - one
LoRA per run in numbered dirs, runs whose final model exists are skipped.
It generalizes the concept strategy sweep to arbitrary parameter
comparisons; the concept sweep itself stays the CLI default path.

These exercise the pure plan helpers without a GPU.
"""

import argparse
import json

import pytest

from scripts.constants import SHARED_DEFAULTS
from scripts.train import (
    _apply_run_overrides,
    _check_plan_args,
    _parse_run_plan,
    _plan_run_specs,
)


def _args(**overrides):
    """Minimal args namespace for the plan checks (defaults = CLI defaults)."""
    ns = argparse.Namespace(
        run_plan=None,
        strategy=None,
        scheduler=SHARED_DEFAULTS["scheduler"],
        optimizer=SHARED_DEFAULTS["optimizer"],
        max_steps=None,
        lr=None,
        type="character",
    )
    for k, v in overrides.items():
        setattr(ns, k, v)
    return ns


def _plan(*runs) -> str:
    return json.dumps({"runs": list(runs)})


class TestParseRunPlan:
    def test_valid_plan_normalized(self):
        runs = _parse_run_plan(
            _plan(
                {"label": "A", "optimizer": "Automagic3", "max_steps": 400},
                {"optimizer": "AdamW8Bit"},
            ),
            "character",
        )
        assert [r["label"] for r in runs] == ["A", "B"]
        assert runs[0]["optimizer"] == "Automagic3"
        assert runs[0]["max_steps"] == 400
        # Unspecified fields are absent, so type defaults apply downstream.
        assert "scheduler" not in runs[1]
        assert "max_steps" not in runs[1]

    def test_labels_auto_assigned(self):
        runs = _parse_run_plan(_plan({}, {}, {}), "character")
        assert [r["label"] for r in runs] == ["A", "B", "C"]

    def test_duplicate_labels_rejected(self):
        with pytest.raises(SystemExit):
            _parse_run_plan(_plan({"label": "A"}, {"label": "A"}), "character")

    def test_empty_runs_rejected(self):
        with pytest.raises(SystemExit):
            _parse_run_plan(_plan(), "character")

    def test_bad_json_rejected(self):
        with pytest.raises(SystemExit):
            _parse_run_plan("{not json", "character")

    def test_wrong_shape_rejected(self):
        # A bare list is not a plan; only {"runs": [...]} is accepted.
        with pytest.raises(SystemExit):
            _parse_run_plan(json.dumps([{"label": "A"}]), "character")

    def test_run_not_an_object_rejected(self):
        with pytest.raises(SystemExit):
            _parse_run_plan(json.dumps({"runs": ["A"]}), "character")

    def test_bad_steps_rejected(self):
        with pytest.raises(SystemExit):
            _parse_run_plan(_plan({"max_steps": 0}), "character")
        with pytest.raises(SystemExit):
            _parse_run_plan(_plan({"max_steps": "abc"}), "character")

    def test_bad_lr_rejected(self):
        with pytest.raises(SystemExit):
            _parse_run_plan(_plan({"learning_rate": -1}), "character")

    def test_concept_run_requires_strategy(self):
        with pytest.raises(SystemExit):
            _parse_run_plan(_plan({}), "concept")

    def test_concept_plan_accepts_strategies(self):
        runs = _parse_run_plan(
            _plan({"strategy": "constant"}, {"strategy": "cosine-floor"}),
            "concept",
        )
        assert [r["strategy"] for r in runs] == ["constant", "cosine-floor"]

    def test_unknown_strategy_rejected(self):
        with pytest.raises(SystemExit):
            _parse_run_plan(_plan({"strategy": "nope"}), "concept")

    def test_concept_rejects_automagic3(self):
        with pytest.raises(SystemExit):
            _parse_run_plan(
                _plan({"strategy": "constant", "optimizer": "Automagic3"}),
                "concept",
            )

    def test_strategy_rejected_for_non_concept(self):
        with pytest.raises(SystemExit):
            _parse_run_plan(_plan({"strategy": "constant"}), "character")


class TestPlanRunSpecs:
    """(output dir, run lora name, overrides) per plan run."""

    def test_single_run_is_flat(self):
        runs = _parse_run_plan(_plan({"optimizer": "Automagic3"}), "character")
        specs = _plan_run_specs("My-LoRA", runs)
        assert len(specs) == 1
        dir_name, name, overrides = specs[0]
        assert (dir_name, name) == (".", "My-LoRA")
        assert overrides == {"optimizer": "Automagic3"}
        assert "label" not in overrides  # label is naming, not a training param

    def test_multi_run_numbered_dirs_with_labels(self):
        runs = _parse_run_plan(_plan({}, {}, {}), "character")
        specs = _plan_run_specs("My-LoRA", runs)
        assert [d for d, _n, _o in specs] == ["run-1", "run-2", "run-3"]
        assert [n for _d, n, _o in specs] == ["My-LoRA-A", "My-LoRA-B", "My-LoRA-C"]

    def test_custom_labels_in_output_name(self):
        runs = _parse_run_plan(_plan({"label": "fast"}, {"label": "slow"}), "character")
        specs = _plan_run_specs("My-LoRA", runs)
        assert [d for d, _n, _o in specs] == ["run-1", "run-2"]
        assert [n for _d, n, _o in specs] == ["My-LoRA-fast", "My-LoRA-slow"]


class TestCheckPlanArgs:
    """CLI conflicts: a plan owns the per-run fields."""

    def test_clean_plan_passes(self):
        _check_plan_args(_args(run_plan=_plan({"optimizer": "Automagic3"})))

    def test_default_flags_allowed(self):
        # Flags equal to their CLI defaults count as unspecified.
        _check_plan_args(
            _args(
                run_plan=_plan({}),
                optimizer=SHARED_DEFAULTS["optimizer"],
                scheduler=SHARED_DEFAULTS["scheduler"],
            )
        )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"strategy": "constant"},
            {"max_steps": 400},
            {"lr": 0.0001},
            {"optimizer": "AdamW"},
            {"scheduler": "constant"},
        ],
    )
    def test_conflicts_rejected(self, kwargs):
        with pytest.raises(SystemExit):
            _check_plan_args(_args(run_plan=_plan({}), **kwargs))

    def test_invalid_plan_json_rejected_early(self):
        with pytest.raises(SystemExit):
            _check_plan_args(_args(run_plan="{oops"))


class TestApplyRunOverrides:
    def test_none_fields_do_not_clobber(self):
        params = {"optimizer": "AdamW8Bit", "scheduler": "cosine"}
        out = _apply_run_overrides(params, {"optimizer": "Automagic3", "scheduler": None})
        assert out["optimizer"] == "Automagic3"
        assert out["scheduler"] == "cosine"  # None override keeps the default

    def test_set_fields_override(self):
        params = {"max_steps": None, "learning_rate": 0.0002, "strategy": None}
        out = _apply_run_overrides(
            params,
            {"max_steps": 400, "learning_rate": 0.0001, "strategy": "constant"},
        )
        assert (out["max_steps"], out["learning_rate"], out["strategy"]) == (
            400, 0.0001, "constant",
        )

    def test_per_run_budget_feeds_phase_plan(self):
        # The point of the plan: each run's own budget/optimizer drives phases.
        from scripts.train import _plan_phases

        params = _apply_run_overrides(
            {"batch_size": 4, "learning_rate": 0.0002, "optimizer": "Automagic3"},
            {"max_steps": 400},
        )
        phases = _plan_phases(params, "character", None, params["max_steps"])
        assert len(phases) == 1  # Automagic3 collapses the plan
        assert phases[0]["steps"] == 400

        params2 = _apply_run_overrides(
            {"batch_size": 4, "learning_rate": 0.0002, "optimizer": "AdamW8Bit"},
            {"max_steps": 400},
        )
        phases2 = _plan_phases(params2, "character", None, params2["max_steps"])
        assert [p["steps"] for p in phases2] == [300, 100]  # character 75/25