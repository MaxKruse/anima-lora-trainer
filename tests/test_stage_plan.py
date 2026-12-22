"""Stage plans: sequential continuation training of one LoRA."""

import json

import pytest

from scripts.stage_plan import (
    build_stage_phases,
    parse_stage_plan,
    resolve_stages,
    stage_index_for_step,
    stage_names,
    stage_output_name,
    total_steps,
)


def _plan(*stages) -> str:
    return json.dumps({"stages": list(stages)})


class TestParseStagePlan:
    def test_valid_plan_normalized(self):
        stages = parse_stage_plan(
            _plan(
                {"max_steps": 400, "learning_rate": 0.0002},
                {"learning_rate": 0.0001},
                {},
            )
        )
        assert stages == [
            {"max_steps": 400, "learning_rate": 0.0002},
            {"learning_rate": 0.0001},
            {},
        ]

    def test_learning_rate_is_float(self):
        stages = parse_stage_plan(_plan({"learning_rate": 1}))
        assert stages[0]["learning_rate"] == 1.0
        assert isinstance(stages[0]["learning_rate"], float)

    def test_label_is_rejected(self):
        with pytest.raises(ValueError):
            parse_stage_plan(_plan({"label": "A"}))

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, 0, True, "0.1"])
    def test_invalid_learning_rate_rejected(self, value):
        with pytest.raises(ValueError):
            parse_stage_plan(_plan({"learning_rate": value}))

    @pytest.mark.parametrize("value", [0, -1, 1.5, "400", True])
    def test_invalid_steps_rejected(self, value):
        with pytest.raises(ValueError):
            parse_stage_plan(_plan({"max_steps": value}))

    @pytest.mark.parametrize(
        "field,value",
        [("phases", [{"steps": 400}]), ("optimizer", "AdamW8Bit"), ("scheduler", "cosine")],
    )
    def test_unknown_stage_fields_rejected(self, field, value):
        with pytest.raises(ValueError):
            parse_stage_plan(_plan({field: value}))

    def test_empty_stages_rejected(self):
        with pytest.raises(ValueError):
            parse_stage_plan(_plan())

    def test_bad_json_rejected(self):
        with pytest.raises(ValueError):
            parse_stage_plan("{not json")

    def test_wrong_shape_rejected(self):
        with pytest.raises(ValueError):
            parse_stage_plan(json.dumps([{"max_steps": 400}]))
        with pytest.raises(ValueError):
            parse_stage_plan(json.dumps({"runs": [{}]}))

    def test_stage_not_an_object_rejected(self):
        with pytest.raises(ValueError):
            parse_stage_plan(json.dumps({"stages": ["A"]}))


class TestResolveStages:
    def test_missing_steps_use_default_delta(self):
        resolved = resolve_stages(
            [{}, {"max_steps": 100}], default_steps=500, base_learning_rate=0.0002
        )
        assert [s["steps"] for s in resolved] == [500, 100]
        assert [s["cumulative_step"] for s in resolved] == [500, 600]

    def test_learning_rate_inherits_previous_stage(self):
        resolved = resolve_stages(
            [
                {"max_steps": 100},
                {"max_steps": 100, "learning_rate": 0.0001},
                {"max_steps": 100},
            ],
            default_steps=500,
            base_learning_rate=0.0002,
        )
        assert [s["learning_rate"] for s in resolved] == [0.0002, 0.0001, 0.0001]
        assert [s["learning_rate_set"] for s in resolved] == [False, True, False]

    def test_first_stage_can_override_the_base_learning_rate(self):
        resolved = resolve_stages(
            [{"max_steps": 100, "learning_rate": 0.0003}],
            default_steps=500,
            base_learning_rate=0.0002,
        )
        assert resolved[0]["learning_rate"] == 0.0003
        assert resolved[0]["learning_rate_set"] is True

    def test_empty_plan_rejected(self):
        with pytest.raises(ValueError):
            resolve_stages([], default_steps=500, base_learning_rate=0.0002)


class TestOutputNames:
    def test_first_stage_keeps_the_base_name(self):
        assert stage_output_name("My-LoRA", 0) == "My-LoRA"

    def test_later_stages_are_numbered_from_two(self):
        assert stage_output_name("My-LoRA", 1) == "My-LoRA_stage2"
        assert stage_output_name("My-LoRA", 2) == "My-LoRA_stage3"

    def test_stage_names_list(self):
        stages = resolve_stages(
            [{"max_steps": 10}, {"max_steps": 20}, {"max_steps": 30}],
            default_steps=1,
            base_learning_rate=0.0002,
        )
        assert stage_names("LoRA", stages) == ["LoRA", "LoRA_stage2", "LoRA_stage3"]
        assert total_steps(stages) == 60


class TestStageIndexForStep:
    steps = resolve_stages(
        [{"max_steps": 500}, {"max_steps": 300}, {"max_steps": 200}],
        default_steps=1,
        base_learning_rate=0.0002,
    )

    @pytest.mark.parametrize(
        "step,expected", [(1, 0), (500, 0), (501, 1), (800, 1), (801, 2), (1000, 2)]
    )
    def test_stage_containing_the_step(self, step, expected):
        assert stage_index_for_step(self.steps, step) == expected


class TestBuildStagePhases:
    def test_phases_carry_stage_steps_and_rates(self):
        stages = resolve_stages(
            [{"max_steps": 400}, {"max_steps": 600, "learning_rate": 0.0001}],
            default_steps=1,
            base_learning_rate=0.0002,
        )
        assert build_stage_phases(stages) == [
            {"steps": 400, "learning_rate": 0.0002, "init_from_previous": False, "scheduler": "constant"},
            {"steps": 600, "learning_rate": 0.0001, "init_from_previous": True, "scheduler": "constant"},
        ]
