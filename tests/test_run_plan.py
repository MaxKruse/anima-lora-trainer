"""Independent A/B/C run plans with optional per-run steps and LR."""

import json

import pytest

from scripts.train import _apply_run_overrides, _check_plan_args, _parse_run_plan, _plan_run_specs


def _args(*flags):
    from scripts.cli_args import build_parser

    return build_parser().parse_args(["--type", "character", *flags])


def _plan(*runs) -> str:
    return json.dumps({"runs": list(runs)})


class TestParseRunPlan:
    def test_valid_plan_normalized(self):
        runs = _parse_run_plan(
            _plan(
                {"label": "A", "max_steps": 400, "learning_rate": 0.0002},
                {"learning_rate": 0.0001},
            )
        )
        assert [r["label"] for r in runs] == ["A", "B"]
        assert runs[0]["max_steps"] == 400
        assert runs[0]["learning_rate"] == 0.0002
        assert runs[1]["learning_rate"] == 0.0001
        assert "max_steps" not in runs[1]

    def test_labels_auto_assigned(self):
        runs = _parse_run_plan(_plan({}, {}, {}))
        assert [r["label"] for r in runs] == ["A", "B", "C"]

    @pytest.mark.parametrize("label", ["../x", "a/b", "a b", "x" * 17, "a.b"])
    def test_label_charset_rejected(self, label):
        with pytest.raises(SystemExit):
            _parse_run_plan(_plan({"label": label}))

    def test_label_charset_accepts_safe_labels(self):
        runs = _parse_run_plan(_plan({"label": "run-1_v2"}))
        assert runs[0]["label"] == "run-1_v2"

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, 0, True])
    def test_invalid_learning_rate_rejected(self, value):
        with pytest.raises(SystemExit):
            _parse_run_plan(_plan({"learning_rate": value}))

    @pytest.mark.parametrize("value", [0, -1, 1.5, "400", True])
    def test_invalid_steps_rejected(self, value):
        with pytest.raises(SystemExit):
            _parse_run_plan(_plan({"max_steps": value}))

    @pytest.mark.parametrize(
        "field,value",
        [("phases", [{"steps": 400}]), ("optimizer", "AdamW8Bit"), ("scheduler", "cosine"), ("strategy", "constant")],
    )
    def test_removed_fields_rejected(self, field, value):
        with pytest.raises(SystemExit):
            _parse_run_plan(_plan({field: value}))

    def test_duplicate_labels_rejected(self):
        with pytest.raises(SystemExit):
            _parse_run_plan(_plan({"label": "A"}, {"label": "A"}))

    def test_empty_runs_rejected(self):
        with pytest.raises(SystemExit):
            _parse_run_plan(_plan())

    def test_bad_json_rejected(self):
        with pytest.raises(SystemExit):
            _parse_run_plan("{not json")

    def test_wrong_shape_rejected(self):
        with pytest.raises(SystemExit):
            _parse_run_plan(json.dumps([{"label": "A"}]))

    def test_run_not_an_object_rejected(self):
        with pytest.raises(SystemExit):
            _parse_run_plan(json.dumps({"runs": ["A"]}))


class TestPlanRunSpecs:
    def test_single_run_is_flat(self):
        runs = _parse_run_plan(_plan({"max_steps": 400, "learning_rate": 0.0002}))
        specs = _plan_run_specs("My-LoRA", runs)
        assert len(specs) == 1
        assert specs[0]["dir"] == "."
        assert specs[0]["name"] == "My-LoRA"
        assert specs[0]["overrides"] == {"max_steps": 400, "learning_rate": 0.0002}
        assert "phases" not in specs[0]

    def test_multi_run_flat_with_labels(self):
        runs = _parse_run_plan(_plan({}, {}, {}))
        specs = _plan_run_specs("My-LoRA", runs)
        assert [s["name"] for s in specs] == ["My-LoRA-A", "My-LoRA-B", "My-LoRA-C"]
        assert [spec.get("work_dir") for spec in specs] == [".work/A", ".work/B", ".work/C"]

    def test_custom_labels_in_output_name(self):
        runs = _parse_run_plan(_plan({"label": "fast"}, {"label": "slow"}))
        specs = _plan_run_specs("My-LoRA", runs)
        assert [s["name"] for s in specs] == ["My-LoRA-fast", "My-LoRA-slow"]


class TestCheckPlanArgs:
    def test_clean_plan_passes(self):
        _check_plan_args(_args("--run-plan", _plan({"max_steps": 400})))

    @pytest.mark.parametrize("flags", [["--max-steps", "400"], ["--lr", "0.0001"], ["--learning-rate", "0.0001"]])
    def test_conflicts_rejected(self, flags):
        with pytest.raises(SystemExit):
            _check_plan_args(_args("--run-plan", _plan({}), *flags))

    def test_invalid_plan_json_rejected_early(self):
        with pytest.raises(SystemExit):
            _check_plan_args(_args("--run-plan", "{oops"))


class TestApplyRunOverrides:
    def test_none_fields_do_not_clobber(self):
        params = {"max_steps": 800, "learning_rate": 0.0002}
        out = _apply_run_overrides(params, {"max_steps": None, "learning_rate": 0.0001})
        assert out == {"max_steps": 800, "learning_rate": 0.0001}
