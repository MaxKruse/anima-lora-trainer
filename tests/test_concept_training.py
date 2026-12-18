"""Concept training: single-phase strategy runs, sweeping all strategies by default.

A concept LoRA (a pose/composition concept, not a character or a style)
trains as one kohya run per strategy:

  constant:        400 steps, constant at the start LR (bs=4)
  cosine-floor:    600 steps, cosine from the start LR floored at half of
                   it (cosine_with_min_lr, min_lr_ratio 0.5) (bs=4)
  cosine-restarts: 800 steps, cosine with 4 restarts (cosine_with_restarts,
                   num_cycles 4) (bs=4)

Step budgets scale with batch size using the character budget factors
(bs4=1000, bs3=1350, bs2=2000, bs1=4000 -> factors 1.0 / 1.35 / 2.0 / 4.0),
so each strategy keeps its total exposure constant across batch sizes.

The default concept run sweeps all strategies: strategy i lands in
out/sweep-i/ as {lora_name}-Sweep{i}. A single strategy (--strategy)
runs plain like character/style.
"""

import pytest

from scripts.cli_args import build_parser, parse_params
from scripts.constants import CONCEPT_DEFAULTS, CONCEPT_STRATEGIES
from scripts.train import (
    _build_config_from_params,
    _build_kohya_args,
    _check_concept_args,
    _concept_run_specs,
)
from scripts.validation import (
    build_training_phases,
    calculate_concept_steps,
    calculate_max_steps,
)


# ===========================================================================
# 1. calculate_concept_steps - strategy budgets per batch size
# ===========================================================================

class TestConceptSteps:
    """Strategy step budgets, bs=4 base values scaled by character factors."""

    def test_bs4_budgets(self):
        assert calculate_concept_steps("constant", 4) == 400
        assert calculate_concept_steps("cosine-floor", 4) == 600
        assert calculate_concept_steps("cosine-restarts", 4) == 800

    def test_bs3_scales_with_character_factor(self):
        assert calculate_concept_steps("constant", 3) == 540
        assert calculate_concept_steps("cosine-floor", 3) == 810
        assert calculate_concept_steps("cosine-restarts", 3) == 1080

    def test_bs2_scales_with_character_factor(self):
        assert calculate_concept_steps("constant", 2) == 800
        assert calculate_concept_steps("cosine-floor", 2) == 1200
        assert calculate_concept_steps("cosine-restarts", 2) == 1600

    def test_bs1_scales_with_character_factor(self):
        assert calculate_concept_steps("constant", 1) == 1600
        assert calculate_concept_steps("cosine-floor", 1) == 2400
        assert calculate_concept_steps("cosine-restarts", 1) == 3200

    def test_unknown_batch_size_falls_back_to_bs4(self):
        assert calculate_concept_steps("constant", 8) == 400

    def test_unknown_strategy_raises(self):
        with pytest.raises(KeyError):
            calculate_concept_steps("nope", 4)


# ===========================================================================
# 2. calculate_max_steps dispatch for concept
# ===========================================================================

class TestConceptMaxSteps:
    """calculate_max_steps routes concept to the strategy budget."""

    def test_dispatches_to_strategy_budget(self):
        assert calculate_max_steps(4, "concept", "cosine-floor") == 600

    def test_requires_strategy(self):
        with pytest.raises(ValueError):
            calculate_max_steps(4, "concept")


# ===========================================================================
# 3. build_training_phases - single-phase concept plans
# ===========================================================================

class TestConceptPhases:
    """Concept runs are a single phase; the strategy owns the LR schedule."""

    def test_single_phase_constant(self):
        phases = build_training_phases("concept", 4, None, 0.0001, "cosine", "constant")
        assert len(phases) == 1
        p = phases[0]
        assert p["steps"] == 400
        assert p["learning_rate"] == 0.0001
        assert p["scheduler"] == "constant"
        assert p["init_from_previous"] is False
        assert "min_lr_ratio" not in p
        assert "num_cycles" not in p

    def test_single_phase_cosine_floor(self):
        p = build_training_phases("concept", 4, None, 0.0001, "cosine", "cosine-floor")[0]
        assert p["steps"] == 600
        assert p["scheduler"] == "cosine_with_min_lr"
        assert p["min_lr_ratio"] == 0.5

    def test_single_phase_cosine_restarts(self):
        p = build_training_phases("concept", 4, None, 0.0001, "cosine", "cosine-restarts")[0]
        assert p["steps"] == 800
        assert p["scheduler"] == "cosine_with_restarts"
        assert p["num_cycles"] == 4

    def test_explicit_max_steps_overrides_strategy_budget(self):
        p = build_training_phases("concept", 4, 900, 0.0001, "cosine", "cosine-floor")[0]
        assert p["steps"] == 900
        assert p["scheduler"] == "cosine_with_min_lr"

    def test_strategy_budget_scales_with_batch_size(self):
        p = build_training_phases("concept", 3, None, 0.0001, "cosine", "constant")[0]
        assert p["steps"] == 540

    def test_requires_strategy(self):
        with pytest.raises(ValueError):
            build_training_phases("concept", 4, None, 0.0001)


# ===========================================================================
# 4. Strategy table and defaults
# ===========================================================================

class TestConceptConstants:
    """The strategy table is the single source of truth for concept plans."""

    def test_strategies_are_ordered_and_complete(self):
        assert list(CONCEPT_STRATEGIES) == ["constant", "cosine-floor", "cosine-restarts"]
        assert CONCEPT_STRATEGIES["constant"]["steps_bs4"] == 400
        assert CONCEPT_STRATEGIES["cosine-floor"]["steps_bs4"] == 600
        assert CONCEPT_STRATEGIES["cosine-restarts"]["steps_bs4"] == 800

    def test_concept_defaults_match_style_except_max_steps(self):
        from scripts.constants import STYLE_DEFAULTS

        # Concept keeps AdamW8Bit: the strategies own the LR schedule and
        # reject the self-adapting default.
        assert CONCEPT_DEFAULTS == {
            **STYLE_DEFAULTS,
            "max_steps": None,
            "optimizer": "AdamW8Bit",
        }
        assert CONCEPT_DEFAULTS["network_dim"] == 16
        assert CONCEPT_DEFAULTS["learning_rate"] == 0.0001


# ===========================================================================
# 5. CLI: type choice, --strategy, concept defaults, arg conflict checks
# ===========================================================================

class TestConceptCli:
    """--type concept parsing and the concept-only argument rules."""

    @staticmethod
    def _parse(type_="concept", *extra):
        parser = build_parser()
        args = parser.parse_args(
            ["--type", type_, "--dataset", "datasets/x", *extra]
        )
        return args

    def test_parser_accepts_concept(self):
        assert self._parse().type == "concept"
        assert self._parse().strategy is None

    def test_parser_strategy_choice(self):
        assert self._parse("concept", "--strategy", "cosine-floor").strategy == "cosine-floor"

    def test_concept_parse_params_defaults(self):
        args = self._parse()
        p = parse_params(args, "concept")
        assert p["network_dim"] == 16
        assert p["learning_rate"] == 0.0001
        assert p["strategy"] is None
        assert p["max_steps"] is None

    def test_concept_parse_params_strategy(self):
        args = self._parse("concept", "--strategy", "constant")
        assert parse_params(args, "concept")["strategy"] == "constant"


class TestConceptArgChecks:
    """Concept-only CLI combinations that would conflict are rejected."""

    @staticmethod
    def _args(*extra):
        return TestConceptCli._parse("concept", *extra)

    def test_strategy_rejected_outside_concept(self):
        args = TestConceptCli._parse("character", "--strategy", "constant")
        with pytest.raises(SystemExit):
            _check_concept_args(args)

    def test_scheduler_rejected_for_concept(self):
        with pytest.raises(SystemExit):
            _check_concept_args(self._args("--scheduler", "linear"))

    def test_automagic3_optimizer_rejected_for_concept(self):
        # Automagic3 owns the LR schedule; concept strategies define their
        # own, so the combination is refused at CLI parse time.
        with pytest.raises(SystemExit):
            _check_concept_args(self._args("--optimizer", "Automagic3"))

    def test_max_steps_rejected_for_sweep(self):
        with pytest.raises(SystemExit):
            _check_concept_args(self._args("--max-steps", "500"))

    def test_max_steps_allowed_with_single_strategy(self):
        _check_concept_args(self._args("--strategy", "constant", "--max-steps", "500"))

    def test_default_concept_args_pass(self):
        _check_concept_args(self._args())

    def test_character_style_args_pass(self):
        _check_concept_args(TestConceptCli._parse("character"))
        _check_concept_args(TestConceptCli._parse("style"))


# ===========================================================================
# 6. Sweep run specs: numbered dirs and names
# ===========================================================================

class TestConceptRunSpecs:
    """(output dir name, run lora name) per strategy of a concept run."""

    def test_sweep_gets_numbered_dirs_and_names(self):
        specs = _concept_run_specs(
            "TrapDomsGirl-Concept", ["constant", "cosine-floor", "cosine-restarts"]
        )
        assert specs == [
            ("sweep-1", "TrapDomsGirl-Concept-Sweep1"),
            ("sweep-2", "TrapDomsGirl-Concept-Sweep2"),
            ("sweep-3", "TrapDomsGirl-Concept-Sweep3"),
        ]

    def test_single_strategy_runs_plain(self):
        assert _concept_run_specs(
            "TrapDomsGirl-Concept", ["constant"]
        ) == [(".", "TrapDomsGirl-Concept")]


# ===========================================================================
# 7. Kohya args: num_cycles wiring
# ===========================================================================

class TestKohyaArgsNumCycles:
    """cosine_with_restarts phases pass num_cycles to kohya."""

    @staticmethod
    def _build(params, tmp_path, phase):
        from argparse import Namespace

        class _Parser:
            def parse_args(self, argv=None):
                return Namespace()

        return _build_kohya_args(
            params, phase, "Name", [], _Parser(), tmp_path / "tb", None
        )

    @staticmethod
    def _params(**overrides):
        p = {
            "dataset_config": "ds.toml",
            "output_dir": "out",
            "network_dim": 16,
            "network_alpha": 1,
            "batch_size": 4,
            "optimizer": "AdamW8Bit",
            "scheduler": "cosine",
            "timestep_sampling": "sigmoid",
            "mixed_precision": "bf16",
        }
        p.update(overrides)
        return p

    def test_num_cycles_passed_through(self, tmp_path):
        phase = {
            "steps": 800,
            "learning_rate": 0.0001,
            "init_from_previous": False,
            "scheduler": "cosine_with_restarts",
            "num_cycles": 4,
        }
        args = self._build(self._params(), tmp_path, phase)
        assert args.lr_scheduler == "cosine_with_restarts"
        assert args.lr_scheduler_num_cycles == 4

    def test_no_num_cycles_without_strategy_key(self, tmp_path):
        phase = {
            "steps": 400,
            "learning_rate": 0.0001,
            "init_from_previous": False,
            "scheduler": "constant",
        }
        args = self._build(self._params(), tmp_path, phase)
        assert getattr(args, "lr_scheduler_num_cycles", None) is None


# ===========================================================================
# 8. training_config.json records the strategy
# ===========================================================================

class TestConceptConfig:
    """training_config.json records the strategy and its single-phase plan."""

    @staticmethod
    def _params(**overrides):
        p = {
            "network_dim": 16,
            "network_alpha": 1,
            "learning_rate": 0.0001,
            "batch_size": 4,
            "max_steps": 800,
            "strategy": "cosine-restarts",
            "optimizer": "AdamW8Bit",
            "scheduler": "cosine",
        }
        p.update(overrides)
        return p

    def test_config_records_strategy_and_single_phase(self):
        config = _build_config_from_params(self._params(), "concept")
        assert config["strategy"] == "cosine-restarts"
        assert len(config["phases"]) == 1
        assert config["phases"][0]["scheduler"] == "cosine_with_restarts"
        assert config["phases"][0]["num_cycles"] == 4
        assert sum(p["steps"] for p in config["phases"]) == 800

    def test_non_concept_config_has_no_strategy(self):
        p = self._params(max_steps=1000, strategy=None, learning_rate=0.0002)
        config = _build_config_from_params(p, "character")
        assert config["strategy"] is None
