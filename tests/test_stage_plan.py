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
        stages = parse_stage_plan(_plan({"learning_rate": 0.0005}))
        assert stages[0]["learning_rate"] == 0.0005
        assert isinstance(stages[0]["learning_rate"], float)

    def test_optimizer_and_scheduler_fields_are_kept(self):
        stages = parse_stage_plan(
            _plan(
                {
                    "optimizer": "AdamW",
                    "scheduler": "cosine",
                    "lr_warmup_steps": 0.1,
                    "lr_decay_steps": 200,
                    "lr_scheduler_num_cycles": 2,
                    "lr_scheduler_power": 1.5,
                    "lr_scheduler_timescale": 50,
                    "lr_scheduler_min_lr_ratio": 0.05,
                }
            )
        )
        assert stages[0] == {
            "optimizer": "adamw",
            "scheduler": "cosine",
            "lr_warmup_steps": 0.1,
            "lr_decay_steps": 200,
            "lr_scheduler_num_cycles": 2,
            "lr_scheduler_power": 1.5,
            "lr_scheduler_timescale": 50,
            "lr_scheduler_min_lr_ratio": 0.05,
        }

    def test_unknown_optimizer_or_scheduler_rejected(self):
        with pytest.raises(ValueError):
            parse_stage_plan(_plan({"optimizer": "prodigy"}))
        with pytest.raises(ValueError):
            parse_stage_plan(_plan({"scheduler": "reduce_lr_on_plateau"}))

    def test_autolithium_optimizer_rejected(self):
        with pytest.raises(ValueError):
            parse_stage_plan(_plan({"optimizer": "autolithium"}))

    @pytest.mark.parametrize(
        "field,value",
        [
            ("lr_warmup_steps", -1),
            ("lr_warmup_steps", float("nan")),
            ("lr_warmup_steps", True),
            ("lr_decay_steps", -0.1),
            ("lr_scheduler_num_cycles", 0),
            ("lr_scheduler_num_cycles", 1.5),
            ("lr_scheduler_power", 0),
            ("lr_scheduler_timescale", 0),
            ("lr_scheduler_min_lr_ratio", -0.1),
            ("lr_scheduler_min_lr_ratio", 1.1),
        ],
    )
    def test_invalid_scheduler_parameter_rejected(self, field, value):
        with pytest.raises(ValueError):
            parse_stage_plan(_plan({field: value}))

    def test_constant_scheduler_rejects_warmup(self):
        with pytest.raises(ValueError):
            parse_stage_plan(_plan({"scheduler": "constant", "lr_warmup_steps": 10}))

    def test_label_is_rejected(self):
        with pytest.raises(ValueError):
            parse_stage_plan(_plan({"label": "A"}))

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, 0, True, "0.1"])
    def test_invalid_learning_rate_rejected(self, value):
        with pytest.raises(ValueError):
            parse_stage_plan(_plan({"learning_rate": value}))

    @pytest.mark.parametrize("value", [0.000009, 0.0011])
    def test_learning_rate_outside_caps_rejected(self, value):
        with pytest.raises(ValueError):
            parse_stage_plan(_plan({"learning_rate": value}))

    @pytest.mark.parametrize("value", [0.00001, 0.001])
    def test_learning_rate_at_caps_accepted(self, value):
        stages = parse_stage_plan(_plan({"learning_rate": value}))
        assert stages[0]["learning_rate"] == value

    @pytest.mark.parametrize("value", [0, -1, 1.5, "400", True])
    def test_invalid_steps_rejected(self, value):
        with pytest.raises(ValueError):
            parse_stage_plan(_plan({"max_steps": value}))

    @pytest.mark.parametrize(
        "field,value",
        [("phases", [{"steps": 400}]), ("strategy", "constant"), ("optimizer_args", ["a=1"])],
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

    @pytest.mark.parametrize("value", [0.000009, 0.0011])
    def test_base_learning_rate_outside_caps_rejected(self, value):
        with pytest.raises(ValueError):
            resolve_stages([{}], default_steps=100, base_learning_rate=value)

    @pytest.mark.parametrize("value", [0.00001, 0.001])
    def test_base_learning_rate_at_caps_accepted(self, value):
        resolved = resolve_stages([{}], default_steps=100, base_learning_rate=value)
        assert resolved[0]["learning_rate"] == value

    def test_optimizer_and_scheduler_default_to_the_base(self):
        resolved = resolve_stages(
            [{}], default_steps=500, base_learning_rate=0.0002
        )
        stage = resolved[0]
        assert stage["optimizer"] == "Automagic3"
        assert stage["scheduler"] == "constant"
        assert stage["lr_warmup_steps"] == 0
        assert stage["lr_decay_steps"] == 0
        assert stage["lr_scheduler_num_cycles"] == 1
        assert stage["lr_scheduler_power"] == 1.0
        assert stage["lr_scheduler_timescale"] is None
        assert stage["lr_scheduler_min_lr_ratio"] is None

    def test_adamw_stage_keeps_its_scheduler_parameters(self):
        resolved = resolve_stages(
            [
                {
                    "max_steps": 100,
                    "optimizer": "adamw8bit",
                    "scheduler": "cosine",
                    "lr_warmup_steps": 0.1,
                }
            ],
            default_steps=500,
            base_learning_rate=0.0002,
        )
        assert resolved[0]["optimizer"] == "AdamW8bit"
        assert resolved[0]["scheduler"] == "cosine"
        assert resolved[0]["lr_warmup_steps"] == 0.1

    def test_min_lr_scheduler_gets_a_usable_default(self):
        resolved = resolve_stages(
            [
                {"optimizer": "adamw", "scheduler": "cosine_with_min_lr"},
                {"optimizer": "adamw", "scheduler": "warmup_stable_decay"},
            ],
            default_steps=100,
            base_learning_rate=0.0002,
        )
        assert resolved[0]["lr_scheduler_min_lr_ratio"] == 0.1
        assert resolved[1]["lr_scheduler_min_lr_ratio"] == 0.0

    def test_optimizer_and_scheduler_inherit_from_the_previous_stage(self):
        resolved = resolve_stages(
            [
                {"optimizer": "adamw", "scheduler": "cosine"},
                {},
                {"optimizer": "automagic5"},
                {},
                {"optimizer": "adamw"},
            ],
            default_steps=100,
            base_learning_rate=0.0002,
        )
        assert [s["optimizer"] for s in resolved] == [
            "AdamW", "AdamW", "Automagic5", "Automagic5", "AdamW"
        ]
        assert [s["scheduler"] for s in resolved] == [
            "cosine", "cosine", "constant", "constant", "constant"
        ]

    def test_self_adaptive_optimizer_forces_a_constant_scheduler(self):
        resolved = resolve_stages(
            [{"optimizer": "automagic3", "scheduler": "cosine"}],
            default_steps=100,
            base_learning_rate=0.0002,
        )
        assert resolved[0]["scheduler"] == "constant"


class TestOutputNames:
    def test_single_stage_keeps_the_base_name(self):
        assert stage_output_name("My-LoRA", 0, 1) == "My-LoRA"

    def test_earlier_stages_are_numbered_from_one(self):
        assert stage_output_name("My-LoRA", 0, 3) == "My-LoRA_stage1"
        assert stage_output_name("My-LoRA", 1, 3) == "My-LoRA_stage2"

    def test_final_stage_gets_the_clean_name(self):
        assert stage_output_name("My-LoRA", 2, 3) == "My-LoRA"

    def test_stage_names_list(self):
        stages = resolve_stages(
            [{"max_steps": 10}, {"max_steps": 20}, {"max_steps": 30}],
            default_steps=1,
            base_learning_rate=0.0002,
        )
        assert stage_names("LoRA", stages) == ["LoRA_stage1", "LoRA_stage2", "LoRA"]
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
            {
                "steps": 400,
                "learning_rate": 0.0002,
                "optimizer": "Automagic3",
                "scheduler": "constant",
                "lr_warmup_steps": 0,
                "lr_decay_steps": 0,
                "lr_scheduler_num_cycles": 1,
                "lr_scheduler_power": 1.0,
                "lr_scheduler_timescale": None,
                "lr_scheduler_min_lr_ratio": None,
                "init_from_previous": False,
            },
            {
                "steps": 600,
                "learning_rate": 0.0001,
                "optimizer": "Automagic3",
                "scheduler": "constant",
                "lr_warmup_steps": 0,
                "lr_decay_steps": 0,
                "lr_scheduler_num_cycles": 1,
                "lr_scheduler_power": 1.0,
                "lr_scheduler_timescale": None,
                "lr_scheduler_min_lr_ratio": None,
                "init_from_previous": True,
            },
        ]
