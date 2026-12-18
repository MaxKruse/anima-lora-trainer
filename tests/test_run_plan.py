"""Run plans (--run-plan): user-defined A/B/C... comparison runs.

A plan is a list of runs, each an explicit phase list (per-phase steps,
LR, scheduler) plus an optional optimizer / concept strategy, that
scripts/train.py executes sequentially - one LoRA per run, flat output
(out/<Name>-<Label>.safetensors, no run dirs), runs whose final model
exists are skipped. An A/B comparison run is a one-element phase list; a
run can also be a custom two-phase plan. It generalizes the concept
strategy sweep; the concept sweep itself stays the CLI default path.

These exercise the pure plan helpers without a GPU.
"""

import json

import pytest

from scripts.train import (
    _apply_run_overrides,
    _chain_run_phases,
    _check_plan_args,
    _parse_run_plan,
    _plan_run_specs,
)


def _args(*flags):
    """Args namespace from the REAL CLI parser - a hand-rolled namespace
    would mirror the code's own attribute-name bugs instead of catching
    them (the --lr flag lands on args.learning_rate, not args.lr)."""
    from scripts.cli_args import build_parser

    return build_parser().parse_args(["--type", "character", *flags])


def _plan(*runs) -> str:
    return json.dumps({"runs": list(runs)})


def _phase(steps=400, lr=0.0002, scheduler="constant", **extra):
    ph = {"steps": steps, "learning_rate": lr, "scheduler": scheduler}
    ph.update(extra)
    return ph


class TestParseRunPlan:
    def test_valid_plan_normalized(self):
        runs = _parse_run_plan(
            _plan(
                {"label": "A", "optimizer": "Automagic3", "phases": [_phase(400)]},
                {"optimizer": "AdamW8Bit", "phases": [_phase(400, 0.0001, "cosine")]},
            ),
            "character",
        )
        assert [r["label"] for r in runs] == ["A", "B"]
        assert runs[0]["optimizer"] == "Automagic3"
        assert runs[0]["phases"][0]["steps"] == 400
        # Unspecified fields are absent, so type defaults apply downstream.
        assert "strategy" not in runs[1]
        assert runs[1]["phases"][0]["learning_rate"] == 0.0001

    def test_labels_auto_assigned(self):
        runs = _parse_run_plan(
            _plan(
                {"phases": [_phase()]},
                {"phases": [_phase()]},
                {"phases": [_phase()]},
            ),
            "character",
        )
        assert [r["label"] for r in runs] == ["A", "B", "C"]

    @pytest.mark.parametrize("label", ["../x", "a/b", "a b", "x" * 17, "a.b"])
    def test_label_charset_rejected(self, label):
        # Labels flow into LoRA names and file paths; keep them safe.
        with pytest.raises(SystemExit):
            _parse_run_plan(
                _plan({"label": label, "phases": [_phase()]}), "character"
            )

    def test_label_charset_accepts_safe_labels(self):
        runs = _parse_run_plan(
            _plan({"label": "run-1_v2", "phases": [_phase()]}), "character"
        )
        assert runs[0]["label"] == "run-1_v2"

    @pytest.mark.parametrize("value", [float("nan"), float("inf")])
    def test_non_finite_phase_learning_rate_rejected(self, value):
        with pytest.raises(SystemExit):
            _parse_run_plan(_plan({"phases": [_phase(lr=value)]}), "character")

    def test_duplicate_labels_rejected(self):
        with pytest.raises(SystemExit):
            _parse_run_plan(
                _plan(
                    {"label": "A", "phases": [_phase()]},
                    {"label": "A", "phases": [_phase()]},
                ),
                "character",
            )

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

    def test_character_requires_phases(self):
        # Character/style runs must give an explicit phase list.
        with pytest.raises(SystemExit):
            _parse_run_plan(_plan({"optimizer": "Automagic3"}), "character")

    def test_bad_phase_steps_rejected(self):
        with pytest.raises(SystemExit):
            _parse_run_plan(_plan({"phases": [_phase(steps=0)]}), "character")
        with pytest.raises(SystemExit):
            _parse_run_plan(_plan({"phases": [_phase(steps="abc")]}), "character")

    def test_bad_phase_lr_rejected(self):
        with pytest.raises(SystemExit):
            _parse_run_plan(_plan({"phases": [_phase(lr=-1)]}), "character")

    def test_phase_requires_scheduler(self):
        with pytest.raises(SystemExit):
            _parse_run_plan(
                _plan({"phases": [{"steps": 400, "learning_rate": 0.0002}]}),
                "character",
            )

    def test_empty_phases_list_rejected(self):
        with pytest.raises(SystemExit):
            _parse_run_plan(_plan({"phases": []}), "character")

    def test_phase_optional_fields_pass_through(self):
        runs = _parse_run_plan(
            _plan(
                {"phases": [_phase(600, 0.0001, "cosine_with_min_lr", min_lr_ratio=0.1)]},
            ),
            "character",
        )
        assert runs[0]["phases"][0]["min_lr_ratio"] == 0.1

    def test_concept_run_requires_strategy(self):
        with pytest.raises(SystemExit):
            _parse_run_plan(_plan({"phases": [_phase()]}), "concept")

    def test_concept_plan_accepts_strategies(self):
        runs = _parse_run_plan(
            _plan({"strategy": "constant"}, {"strategy": "cosine-floor"}),
            "concept",
        )
        assert [r["strategy"] for r in runs] == ["constant", "cosine-floor"]
        # Concept runs may omit phases (the strategy schedule applies).
        assert runs[0]["phases"] is None

    def test_concept_phases_optional_but_valid(self):
        runs = _parse_run_plan(
            _plan({"strategy": "constant", "phases": [_phase(400, 0.0001, "constant")]}),
            "concept",
        )
        assert runs[0]["phases"][0]["steps"] == 400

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
            _parse_run_plan(
                _plan({"strategy": "constant", "phases": [_phase()]}), "character"
            )


class TestPlanRunSpecs:
    """Spec dicts {dir, name, overrides, phases} per plan run; flat output."""

    def test_single_run_is_flat(self):
        runs = _parse_run_plan(
            _plan({"optimizer": "Automagic3", "phases": [_phase()]}), "character"
        )
        specs = _plan_run_specs("My-LoRA", runs)
        assert len(specs) == 1
        assert specs[0]["dir"] == "."
        assert specs[0]["name"] == "My-LoRA"
        assert specs[0]["overrides"] == {"optimizer": "Automagic3"}
        assert specs[0]["phases"] == [_phase()]

    def test_multi_run_flat_with_labels(self):
        runs = _parse_run_plan(
            _plan(
                {"phases": [_phase()]},
                {"phases": [_phase()]},
                {"phases": [_phase()]},
            ),
            "character",
        )
        specs = _plan_run_specs("My-LoRA", runs)
        assert [s["dir"] for s in specs] == [".", ".", "."]
        assert [s["name"] for s in specs] == ["My-LoRA-A", "My-LoRA-B", "My-LoRA-C"]

    def test_custom_labels_in_output_name(self):
        runs = _parse_run_plan(
            _plan(
                {"label": "fast", "phases": [_phase()]},
                {"label": "slow", "phases": [_phase()]},
            ),
            "character",
        )
        specs = _plan_run_specs("My-LoRA", runs)
        assert [s["dir"] for s in specs] == [".", "."]
        assert [s["name"] for s in specs] == ["My-LoRA-fast", "My-LoRA-slow"]

    def test_label_and_phases_not_in_overrides(self):
        runs = _parse_run_plan(
            _plan({"label": "fast", "phases": [_phase()]}), "character"
        )
        specs = _plan_run_specs("My-LoRA", runs)
        assert "label" not in specs[0]["overrides"]
        assert "phases" not in specs[0]["overrides"]

    def test_multi_run_work_dirs_are_unique(self):
        runs = _parse_run_plan(
            _plan({"phases": [_phase()]}, {"phases": [_phase()]}),
            "character",
        )
        specs = _plan_run_specs("My-LoRA", runs)
        assert [spec.get("work_dir") for spec in specs] == [
            ".work/A",
            ".work/B",
        ]


class TestCheckPlanArgs:
    """CLI conflicts: a plan owns the per-run fields."""

    def test_clean_plan_passes(self):
        _check_plan_args(
            _args("--run-plan", _plan({"optimizer": "Automagic3", "phases": [_phase()]}))
        )

    @pytest.mark.parametrize(
        "flags",
        [
            ["--strategy", "constant"],
            ["--max-steps", "400"],
            ["--lr", "0.0001"],
            ["--learning-rate", "0.0001"],
            ["--optimizer", "AdamW"],
            ["--scheduler", "constant"],
        ],
    )
    def test_conflicts_rejected(self, flags):
        with pytest.raises(SystemExit):
            _check_plan_args(
                _args("--run-plan", _plan({"phases": [_phase()]}), *flags)
            )

    def test_invalid_plan_json_rejected_early(self):
        with pytest.raises(SystemExit):
            _check_plan_args(_args("--run-plan", "{oops"))


class TestApplyRunOverrides:
    def test_none_fields_do_not_clobber(self):
        params = {"optimizer": "AdamW8Bit", "scheduler": "cosine"}
        out = _apply_run_overrides(params, {"optimizer": "Automagic3", "scheduler": None})
        assert out["optimizer"] == "Automagic3"
        assert out["scheduler"] == "cosine"  # None override keeps the default

    def test_set_fields_override(self):
        params = {"optimizer": "AdamW8Bit", "strategy": None}
        out = _apply_run_overrides(
            params, {"optimizer": "Automagic3", "strategy": "constant"}
        )
        assert (out["optimizer"], out["strategy"]) == ("Automagic3", "constant")


class TestChainRunPhases:
    """Run-plan phases are chained for execution: the first phase starts
    from scratch, later ones initialize from the previous phase's model."""

    def test_first_phase_starts_fresh(self):
        chained = _chain_run_phases([{"steps": 100}, {"steps": 50}])
        assert chained[0]["init_from_previous"] is False
        assert chained[1]["init_from_previous"] is True

    def test_single_phase_starts_fresh(self):
        chained = _chain_run_phases([{"steps": 100}])
        assert len(chained) == 1
        assert chained[0]["init_from_previous"] is False

    def test_preserves_fields_without_mutating_input(self):
        ph = {"steps": 100, "learning_rate": 0.0002, "scheduler": "cosine"}
        chained = _chain_run_phases([ph])
        assert chained[0] == {**ph, "init_from_previous": False}
        assert ph == {"steps": 100, "learning_rate": 0.0002, "scheduler": "cosine"}