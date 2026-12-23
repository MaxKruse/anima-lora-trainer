"""CLI parsing in scripts/cli_args.py."""

import pytest

from scripts.cli_args import build_parser, derive_lora_name, parse_params


class TestDeriveLoraName:
    """Default --name derived from the dataset folder name.

    Non-alphanumeric runs (spaces, '-', '_', ...) separate words; each
    word is capitalized and joined into CamelCase. Character names get
    the '-Anima' suffix, style names '-Style-Anima'.
    """

    def test_character_single_word(self):
        assert derive_lora_name("akumi", "character") == "Akumi-Anima"

    def test_style_underscore_separated(self):
        assert derive_lora_name("some_name", "style") == "SomeName-Style-Anima"

    def test_style_space_separated(self):
        assert derive_lora_name("blob cg", "style") == "BlobCg-Style-Anima"

    def test_character_hyphen_separated(self):
        assert derive_lora_name("blob-cg", "character") == "BlobCg-Anima"

    def test_concept_suffix(self):
        assert derive_lora_name("trap_doms_girl", "concept") == "TrapDomsGirl-Concept"

    def test_mixed_separators_and_digits(self):
        assert derive_lora_name("my_style-2 pack", "style") == "MyStyle2Pack-Style-Anima"

    def test_existing_case_preserved_after_first_letter(self):
        assert derive_lora_name("BLOB", "character") == "BLOB-Anima"

    def test_no_alnum_words_falls_back_to_raw_name(self):
        # Raw name kept, suffix appended as-is: '---' + '-Anima'.
        assert derive_lora_name("---", "character") == "----Anima"


def _parse(argv):
    parser = build_parser()
    args = parser.parse_args(["--type", "character", "--dataset", "datasets/x", *argv])
    return parse_params(args, "character")


def test_qwen_image_vae_2d_default_on():
    params = _parse([])
    assert params["qwen_image_vae_2d"] is True


def test_qwen_image_vae_2d_opt_out():
    params = _parse(["--no-qwen-image-vae-2d"])
    assert params["qwen_image_vae_2d"] is False


def test_rebalance_enabled_by_default():
    params = _parse([])
    assert params["rebalance_buckets"] is True


def test_no_rebalance_buckets_disables():
    params = _parse(["--no-rebalance-buckets"])
    assert params["rebalance_buckets"] is False


def test_default_optimizer_is_automagic3():
    # Character/style default to the self-adapting optimizer.
    assert _parse([])["optimizer"] == "Automagic3"


def test_optimizer_flag_accepts_automagic5():
    # Optional experimental self-adapting optimizer; the default stays am3.
    assert _parse(["--optimizer", "automagic5"])["optimizer"] == "Automagic5"


def test_optimizer_flag_accepts_automagic3():
    assert _parse(["--optimizer", "automagic3"])["optimizer"] == "Automagic3"


def test_optimizer_flag_rejects_autolithium():
    # AutoLithium was removed from the trainer's optimizer set.
    with pytest.raises(SystemExit):
        _parse(["--optimizer", "autolithium"])


def test_optimizer_flag_is_case_insensitive():
    assert _parse(["--optimizer", "Automagic5"])["optimizer"] == "Automagic5"


def test_optimizer_flag_accepts_adamw_optimizers():
    assert _parse(["--optimizer", "adamw"])["optimizer"] == "AdamW"
    assert _parse(["--optimizer", "AdamW8Bit"])["optimizer"] == "AdamW8bit"


def test_optimizer_flag_rejects_other_optimizers():
    # Only the optimizers the app exposes are wired into the trainer.
    with pytest.raises(SystemExit):
        _parse(["--optimizer", "Lion"])


def test_nan_lr_rejected():
    # NaN passes a <= 0 check; reject non-finite at the boundary.
    with pytest.raises(SystemExit):
        _parse(["--lr", "nan"])


@pytest.mark.parametrize(
    "argv",
    [
        ["--lr", "0"],
        ["--lr", "-0.001"],
        ["--lr", "inf"],
        ["--alpha", "0"],
        ["--alpha", "nan"],
        ["--batch-size", "0"],
        ["--network-dim", "0"],
        ["--max-steps", "0"],
        ["--max-steps", "-5"],
        ["--repeats", "-1"],
    ],
)
def test_nonpositive_or_nonfinite_training_numbers_rejected(argv):
    with pytest.raises(SystemExit):
        _parse(argv)


@pytest.mark.parametrize("value", ["0.000009", "0.0011"])
def test_learning_rate_outside_caps_rejected(value):
    with pytest.raises(SystemExit):
        _parse(["--lr", value])


@pytest.mark.parametrize("value", ["0.00001", "0.001"])
def test_learning_rate_at_caps_accepted(value):
    assert _parse(["--lr", value])["learning_rate"] == float(value)


def test_concept_uses_automagic3_default():
    parser = build_parser()
    args = parser.parse_args(["--type", "concept", "--dataset", "datasets/x"])
    params = parse_params(args, "concept")
    assert params["optimizer"] == "Automagic3"
    assert params["network_dim"] == 4
    assert params["learning_rate"] == 0.0002


@pytest.mark.parametrize("flag,value", [("--strategy", "constant"), ("--scheduler", "cosine")])
def test_removed_training_options_are_rejected(flag, value):
    with pytest.raises(SystemExit):
        _parse([flag, value])


def test_rebalance_buckets_flag_removed():
    """Rebalance is on by default; the no-op --rebalance-buckets opt-in is gone."""
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["--type", "character", "--dataset", "datasets/x", "--rebalance-buckets"]
        )
