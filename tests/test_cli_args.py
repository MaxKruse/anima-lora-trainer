"""CLI parsing in scripts/cli_args.py."""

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
