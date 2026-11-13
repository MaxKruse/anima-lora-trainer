"""CLI parsing in scripts/cli_args.py."""

import pytest

from scripts.cli_args import build_parser, parse_params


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


def test_rebalance_buckets_flag_removed():
    """Rebalance is on by default; the no-op --rebalance-buckets opt-in is gone."""
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["--type", "character", "--dataset", "datasets/x", "--rebalance-buckets"]
        )
